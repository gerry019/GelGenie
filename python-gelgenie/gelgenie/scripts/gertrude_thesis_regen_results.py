# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Quick test-set evaluation for a trained GelGenie segmentation model.

Runs the model (eval mode, no gradients) on every ``test_images`` folder found under a data root,
and for each image writes a 4-panel visual comparison (image / ground truth / prediction / error map)
plus per-class Dice scores. Results are summarised per dataset and overall.

Re-uses the training-time pieces so preprocessing exactly matches training: ``model_eval_load`` for the
checkpoint, ``ImageMaskDataset`` for image/mask loading, normalisation and 32-px padding, and
``multiclass_dice_coeff`` for the mean band-well Dice used in the training logs.

Dice conventions (per image):
  * ``band_dice`` / ``well_dice``: standard binary Dice for that class. If the ground truth has NO pixels
    of the class, Dice is reported as NaN (undefined) rather than 1 or 0, and the predicted pixel
    fraction of that class is recorded in ``pred_<class>_pct_when_gt_empty`` instead, since some masks
    (e.g. band-only legacy labels) were never annotated for wells.
  * ``fg_dice_training_metric``: mean of band and well Dice via ``multiclass_dice_coeff`` (the same function
    and empty-mask convention used for the "Dice Score" in the training logs, and the 'Mean Band-Well Dice
    Score' of ``core_functions.segment_and_quantitate``), for comparison.
  * ``fg_binary_dice``: Dice on bands and wells merged into one foreground class (the 'Merged Foreground
    Dice Score' of ``segment_and_quantitate``); band/well mix-ups do not count as errors.

Thesis-style metrics are also computed (same conventions as ``core_functions.segment_and_plot``):
foreground Dice (in the thesis this is the mean of band and well Dice, not a merged-foreground Dice),
MultiClass Dice (mean over all classes including background),
and precision/recall per class and for the binary foreground (bands + wells as one class). Mean ± SD over the
images is written to ``thesis_table.csv`` / ``thesis_table.md``.

Every run is named: results go to ``<output_root>/<run_name>/`` along with ``run_info.toml`` (the arguments
and the image list). ``--test_set`` picks a named subset of the multi-class test partition (see TEST_SETS).

Example (GGV2 env, which has the fork installed in editable mode):
    python python-gelgenie/gelgenie/scripts/gertrude_thesis_regen_results.py \\
        --model_dir /path/to/3Class-Gel-Segmentation-Expanded-Aug-2026 --epoch 998 \\
        --data_root /path/to/data --run_name c2026_e998_main_test --test_set main
"""

import os
import sys
import time
from os.path import join
from types import SimpleNamespace

import rich_click as click

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import toml
import torch
import torch.nn.functional as F
from matplotlib.patches import Patch

import gelgenie
from gelgenie.segmentation.data_handling.dataloaders import ImageMaskDataset
from gelgenie.segmentation.evaluation import model_eval_load
from gelgenie.segmentation.helper_functions.dice_score import multiclass_dice_coeff

# Display colours, matching the QuPath extension (GelGenieClasses: Gel Band 0xA3690D, Well 0x33CC33)
CLASS_COLOURS = {1: (163, 105, 13), 2: (51, 204, 51)}
CLASS_NAMES = {1: 'band', 2: 'well'}
# Error map colours
ERROR_COLOURS = {
    'band_tp': (163, 105, 13),   # correct band (same as band colour)
    'well_tp': (51, 204, 51),    # correct well
    'missed': (230, 25, 75),     # GT foreground predicted as background (false negative)
    'extra': (0, 130, 200),      # background predicted as foreground (false positive)
    'confused': (255, 225, 25),  # band <-> well confusion
}


# Named subsets of the multi-class test partition (dataset-name substrings / image stems).
NO_WELL_IMAGES = ['132', 'UVP01947May172019', '25_NEB']  # test masks without visible/labelled wells
TEST_SETS = {
    # 22 images: every zenodo test folder
    'multiclass_partition': dict(datasets=['zenodo_oct_2026'], exclude_datasets=[], exclude_images=[]),
    # 15 images: partition minus External group E and the no-well images
    'main': dict(datasets=['zenodo_oct_2026'], exclude_datasets=['external_gels'], exclude_images=NO_WELL_IMAGES),
    # 4 images: External group E
    'external1': dict(datasets=['external_gels'], exclude_datasets=[], exclude_images=[]),
    # 3 images: Oncimmune (band-only labels)
    'external2': dict(datasets=['oncimmune'], exclude_datasets=[], exclude_images=[]),
}
DEFAULT_OUTPUT_ROOT = '/Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/model_eval/prototyping'


def precision_recall(pred, gt):
    """Binary precision/recall with the empty-set conventions of core_functions.segment_and_plot."""
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    recall = (1.0 if fp == 0 else 0.0) if tp + fn == 0 else tp / (tp + fn)
    precision = (1.0 if fn == 0 else 0.0) if tp + fp == 0 else tp / (tp + fp)
    return precision, recall


def pick_device(requested):
    if requested != 'auto':
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def find_test_sets(data_root):
    """Returns {dataset_name: (image_dir, mask_dir)} for every folder holding test_images + test_masks."""
    sets = {}
    for dirpath, dirnames, _ in os.walk(data_root):
        if 'test_images' in dirnames and 'test_masks' in dirnames:
            name = os.path.relpath(dirpath, data_root)
            sets[name] = (join(dirpath, 'test_images'), join(dirpath, 'test_masks'))
    return dict(sorted(sets.items()))


def binary_dice(pred, gt):
    """Binary Dice; NaN when the ground truth is empty (undefined)."""
    gt_sum = gt.sum()
    if gt_sum == 0:
        return float('nan')
    return float(2.0 * np.logical_and(pred, gt).sum() / (pred.sum() + gt_sum))


def display_stretch(image):
    """Percentile contrast stretch for display only (does not affect the model input)."""
    lo, hi = np.percentile(image, [0.5, 99.5])
    return np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)


def overlay(gray, label_map, alpha=0.55):
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for cls, colour in CLASS_COLOURS.items():
        sel = label_map == cls
        rgb[sel] = (1 - alpha) * rgb[sel] + alpha * np.array(colour) / 255.0
    return rgb


def error_map(gray, pred, gt):
    rgb = np.repeat(gray[..., None], 3, axis=2) * 0.35  # dimmed gel underneath
    regions = {
        'band_tp': (pred == 1) & (gt == 1),
        'well_tp': (pred == 2) & (gt == 2),
        'missed': (pred == 0) & (gt > 0),
        'extra': (pred > 0) & (gt == 0),
        'confused': (pred > 0) & (gt > 0) & (pred != gt),
    }
    for key, sel in regions.items():
        rgb[sel] = np.array(ERROR_COLOURS[key]) / 255.0
    return rgb


def save_comparison(path, title, gray, gt, pred):
    h, w = gray.shape
    aspect = w / h
    panels = [('Image', np.repeat(gray[..., None], 3, axis=2)),
              ('Ground truth', overlay(gray, gt)),
              ('Prediction', overlay(gray, pred)),
              ('Errors', error_map(gray, pred, gt))]
    if aspect > 1.8:  # wide gels: stack panels vertically
        fig, axes = plt.subplots(4, 1, figsize=(14, 4 * 14 / aspect + 1.5), layout='constrained')
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 14 / aspect + 1.2), layout='constrained')
    for ax, (name, img) in zip(np.ravel(axes), panels):
        ax.imshow(img, interpolation='nearest')
        ax.set_title(name, fontsize=11)
        ax.axis('off')
    legend = [Patch(color=np.array(c) / 255, label=l) for l, c in
              [('band (correct)', ERROR_COLOURS['band_tp']), ('well (correct)', ERROR_COLOURS['well_tp']),
               ('missed (FN)', ERROR_COLOURS['missed']), ('extra (FP)', ERROR_COLOURS['extra']),
               ('band/well confused', ERROR_COLOURS['confused'])]]
    fig.legend(handles=legend, loc='outside lower center', ncol=5, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mean_sd(series):
    return f'{series.mean():.3f} ± {series.std(ddof=1):.3f}'


def make_thesis_table(df, num_classes):
    """Foreground / Band / Well x Dice / Precision / Recall, as mean ± SD over images."""
    cols = {'Foreground': ('fg_dice_training_metric', 'fg_precision', 'fg_recall')}
    for cls in range(1, num_classes):
        c = CLASS_NAMES[cls]
        cols[c.capitalize()] = (f'{c}_dice', f'{c}_precision', f'{c}_recall')
    table = pd.DataFrame({name: [mean_sd(df[m]) for m in metrics] for name, metrics in cols.items()},
                         index=['Dice', 'Precision', 'Recall'])
    table.index.name = 'Metric'
    return table


def fmt(x):
    return '  n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.3f}'


def evaluate(args):
    device = pick_device(args.device)
    config = toml.load(join(args.model_dir, 'config.toml'))
    num_classes = config['model']['classes']
    n_channels = config['model'].get('in_channels', 1)
    data_cfg = config.get('data', {})

    print(f'gelgenie code loaded from: {os.path.dirname(gelgenie.__file__)}')
    print(f'Model: {args.model_dir} (epoch {args.epoch}, {num_classes} classes) | device: {device}')

    # model_eval_load expects <exp_folder>/config.toml and <exp_folder>/checkpoints/
    model = model_eval_load(args.model_dir, args.epoch).to(device)
    model.eval()

    datasets, exclude_datasets, exclude_images = list(args.datasets), [], list(args.exclude_images)
    if args.test_set:
        preset = TEST_SETS[args.test_set]
        datasets = datasets or preset['datasets']
        exclude_datasets = preset['exclude_datasets']
        exclude_images += preset['exclude_images']

    test_sets = find_test_sets(args.data_root)
    if datasets:
        test_sets = {k: v for k, v in test_sets.items() if any(d in k for d in datasets)}
    test_sets = {k: v for k, v in test_sets.items() if not any(d in k for d in exclude_datasets)}
    if not test_sets:
        sys.exit(f'No test_images/test_masks folders found under {args.data_root}')

    out_root = join(args.output_root, args.run_name)
    if os.path.exists(out_root) and os.listdir(out_root) and not args.overwrite:
        sys.exit(f'Run folder {out_root} already exists and is not empty: pick a new --run_name or pass --overwrite')
    os.makedirs(out_root, exist_ok=True)
    rows = []

    for set_name, (img_dir, mask_dir) in test_sets.items():
        set_out = join(out_root, set_name.replace(os.sep, '__'))
        os.makedirs(set_out, exist_ok=True)
        dataset = ImageMaskDataset(img_dir, mask_dir, n_channels, padding=False, individual_padding=True,
                                   minmax_norm=data_cfg.get('minmax_norm', False),
                                   num_classes=num_classes,
                                   invert_images=any(d in set_name for d in (args.invert or [])))
        keep = [i for i, f in enumerate(dataset.image_names)
                if os.path.basename(f).split('.')[0] not in exclude_images]
        print(f'\n[{set_name}] {len(keep)}/{len(dataset)} images{" (inverted)" if dataset.invert_images else ""}')

        for idx in keep:
            sample = dataset[idx]
            name = sample['image_name']
            h, w = sample['image_height'], sample['image_width']
            padded = sample['image']  # C,H,W (padded)
            top = (padded.shape[1] - h) // 2
            left = (padded.shape[2] - w) // 2

            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = model(padded.unsqueeze(0).to(device)).float().cpu()
            if device.type == 'mps':
                torch.mps.synchronize()
            runtime = time.perf_counter() - t0

            logits = logits[:, :, top:top + h, left:left + w]  # unpad
            pred = logits.argmax(dim=1)[0].numpy()
            confidence = F.softmax(logits, dim=1).max(dim=1)[0][0].numpy()
            gt = sample['mask'][top:top + h, left:left + w].numpy()
            gray = sample['image'][0, top:top + h, left:left + w].numpy()

            # training-log-comparable foreground Dice (bands + wells averaged, GelGenie convention)
            pred_oh = F.one_hot(torch.from_numpy(pred).long().unsqueeze(0), num_classes).permute(0, 3, 1, 2).float()
            gt_oh = F.one_hot(torch.from_numpy(gt).long().unsqueeze(0), num_classes).permute(0, 3, 1, 2).float()
            fg_training = float(multiclass_dice_coeff(pred_oh[:, 1:], gt_oh[:, 1:]))
            multiclass_dice = float(multiclass_dice_coeff(pred_oh, gt_oh))

            row = {'dataset': set_name, 'image': name, 'height': h, 'width': w,
                   'runtime_s': round(runtime, 3), 'fg_dice_training_metric': fg_training,
                   'multiclass_dice': multiclass_dice}
            for cls in range(1, num_classes):
                cname = CLASS_NAMES[cls]
                d = binary_dice(pred == cls, gt == cls)
                row[f'{cname}_dice'] = d
                row[f'gt_{cname}_pct'] = 100.0 * (gt == cls).mean()
                row[f'pred_{cname}_pct_when_gt_empty'] = 100.0 * (pred == cls).mean() if np.isnan(d) else np.nan
                row[f'{cname}_precision'], row[f'{cname}_recall'] = precision_recall(pred == cls, gt == cls)
                row[f'mean_conf_pred_{cname}'] = float(confidence[pred == cls].mean()) if (pred == cls).any() else np.nan
            # binary foreground Dice (any band/well vs background), ignores band/well confusion
            row['fg_binary_dice'] = binary_dice(pred > 0, gt > 0)
            row['fg_precision'], row['fg_recall'] = precision_recall(pred > 0, gt > 0)
            row['band_well_confusion_pct_of_gt_fg'] = 100.0 * ((pred > 0) & (gt > 0) & (pred != gt)).sum() / max((gt > 0).sum(), 1)
            rows.append(row)

            title = (f'{set_name} / {name}   |   band Dice {fmt(row["band_dice"])}   '
                     f'well Dice {fmt(row.get("well_dice"))}   fg Dice {fmt(row["fg_binary_dice"])}')
            save_comparison(join(set_out, f'{name}.png'), title, display_stretch(gray), gt, pred)
            print(f'  {name:45.45s} band {fmt(row["band_dice"])}  well {fmt(row.get("well_dice"))}  '
                  f'fg {fmt(row["fg_binary_dice"])}  ({runtime:.2f}s)')

    df = pd.DataFrame(rows)
    df.to_csv(join(out_root, 'per_image_metrics.csv'), index=False)

    metric_cols = ['band_dice', 'well_dice', 'fg_binary_dice', 'fg_dice_training_metric', 'multiclass_dice',
                   'band_well_confusion_pct_of_gt_fg']
    metric_cols = [c for c in metric_cols if c in df]
    summary = df.groupby('dataset')[metric_cols].mean()
    summary['n_images'] = df.groupby('dataset').size()
    summary['n_images_with_gt_wells'] = df.groupby('dataset')['well_dice'].count() if 'well_dice' in df else 0
    summary.loc['ALL (image-weighted)'] = list(df[metric_cols].mean()) + [len(df), df['well_dice'].count() if 'well_dice' in df else 0]
    summary.to_csv(join(out_root, 'summary_by_dataset.csv'))

    thesis_table = make_thesis_table(df, num_classes)
    thesis_table.to_csv(join(out_root, 'thesis_table.csv'))
    md = '\n'.join(['| Metric | ' + ' | '.join(thesis_table.columns) + ' |',
                    '|---' * (len(thesis_table.columns) + 1) + '|']
                   + [f'| {i} | ' + ' | '.join(r) + ' |' for i, r in thesis_table.iterrows()])
    md += f"\n\nMultiClass Dice: {mean_sd(df['multiclass_dice'])}  (n = {len(df)} images)\n"
    md += ("\nThe Foreground Dice above is the thesis convention: the mean of band and well Dice per image. "
           f"Dice on merged foreground (bands + wells as one class): {mean_sd(df['fg_binary_dice'])}\n")
    with open(join(out_root, 'thesis_table.md'), 'w') as f:
        f.write(f'# {args.run_name}\n\nModel `{args.model_dir}` epoch {args.epoch}, test set `{args.test_set}`.'
                f' Mean ± SD (sample SD, ddof=1) over images.\n\n' + md)
    with open(join(out_root, 'run_info.toml'), 'w') as f:
        toml.dump({'run_name': args.run_name, 'model_dir': args.model_dir, 'epoch': str(args.epoch),
                   'data_root': args.data_root, 'test_set': args.test_set or '', 'datasets': datasets,
                   'exclude_datasets': exclude_datasets, 'exclude_images': exclude_images,
                   'invert': list(args.invert), 'device': str(device),
                   'date': time.strftime('%Y-%m-%d %H:%M'),
                   'images': [f"{r['dataset']}/{r['image']}" for r in rows]}, f)

    pd.set_option('display.width', 200)
    print('\nMean metrics (NaN-aware: well Dice averaged only over images whose GT has wells)')
    print(summary.round(3).to_string())
    print(f'\nThesis-style table (n = {len(df)} images, mean ± SD):')
    print(md)
    print(f'\nOutputs written to {out_root}')


@click.command(help=__doc__)
@click.option('--model_dir', required=True, help='Experiment folder with config.toml and checkpoints/')
@click.option('--epoch', default='best', show_default=True,
              help="Checkpoint epoch, or 'best' (highest val Dice in logs)")
@click.option('--data_root', required=True, help='Root searched for */test_images + */test_masks folders')
@click.option('--run_name', required=True, help='Name of this run: results go to <output_root>/<run_name>/')
@click.option('--output_root', default=DEFAULT_OUTPUT_ROOT, show_default=True,
              help='Folder holding one sub-folder per named run')
@click.option('--test_set', type=click.Choice(list(TEST_SETS)), default=None,
              help='Named test subset (main = 15-image main test set). Omit to run every test folder found')
@click.option('--datasets', multiple=True,
              help='Substring restricting which test sets are run (repeat the flag for several)')
@click.option('--exclude_images', multiple=True,
              help='Image stem (filename without extension) to skip (repeat the flag for several)')
@click.option('--overwrite', is_flag=True, help='Allow writing into an existing, non-empty run folder')
@click.option('--invert', multiple=True,
              help='Substring of test sets to invert before inference, for dark-bands-on-light gels '
                   '(repeat the flag for several)')
@click.option('--device', default='auto', show_default=True, help="auto (mps > cuda > cpu), or e.g. 'cpu'")
def main(model_dir, epoch, data_root, run_name, output_root, test_set, datasets, exclude_images, overwrite,
         invert, device):
    evaluate(SimpleNamespace(model_dir=model_dir, epoch=epoch, data_root=data_root, run_name=run_name,
                             output_root=output_root, test_set=test_set, datasets=list(datasets),
                             exclude_images=list(exclude_images), overwrite=overwrite,
                             invert=list(invert), device=device))


if __name__ == '__main__':
    main()

# Main test set run (15 images; reproduces thesis Table 4.9):
# conda activate GGV2
# python /Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/gertrude_gelgenie_fork/python-gelgenie/gelgenie/scripts/gertrude_thesis_regen_results.py \
#   --model_dir /Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/models/C2026-3Class-Gel-Segmentation-Expanded-Aug-2026 \
#   --epoch 998 \
#   --data_root /Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/data \
#   --run_name c2026_e998_main_test_set \
#   --test_set main


