# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Quick test-set evaluation for one or more trained GelGenie segmentation models.

Runs each model (eval mode, no gradients) on every ``test_images`` folder found under a data root,
and for each image writes a comparison figure (image and ground truth, then each model's prediction and
error map) plus per-class Dice scores. Results are summarised per model and dataset, and the models are
compared side by side in ``comparison_table.md``.

2-class models (background / band, e.g. the 2023 and 2024 GelGenie models) are scored on bands only:
ground-truth wells count as background for them, as in the masks they were trained on. Compare them with
3-class models on the Band rows; their well and foreground rows are left out of the comparison table.

``--epoch best`` picks, among the epochs that have a saved checkpoint, the one with the highest validation
Dice in the training logs (fine-tuned models carry their parent's log rows, whose checkpoints are elsewhere).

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
Several models: repeat --model_dir (and --epoch, once per model, or once for all; default best).
"""

import glob
import os
import re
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


def save_comparison(path, title, gray, gt, model_results):
    """
    Image and ground truth, then a prediction and error map per model.
    :param model_results: list of (panel title, prediction, ground truth the model is scored against)
    """
    h, w = gray.shape
    aspect = w / h
    panels = [('Image', np.repeat(gray[..., None], 3, axis=2)),
              ('Ground truth', overlay(gray, gt))]
    for name, pred, model_gt in model_results:
        panels += [(f'{name}: prediction', overlay(gray, pred)), (f'{name}: errors', error_map(gray, pred, model_gt))]
    if aspect > 1.8 and len(panels) == 4:  # wide gels: stack panels vertically
        fig, axes = plt.subplots(4, 1, figsize=(14, 4 * 14 / aspect + 1.5), layout='constrained', squeeze=False)
    else:
        rows = len(panels) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(14, rows * 7 / aspect + 1.2), layout='constrained', squeeze=False)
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
    if series.isna().all():
        return 'n/a'
    return f'{series.mean():.3f} ± {series.std(ddof=1):.3f}'


def available_epochs(model_dir):
    epochs = set()
    for f in os.listdir(join(model_dir, 'checkpoints')):
        match = re.fullmatch(r'checkpoint_epoch_(\d+)\.pth', f)
        if match:
            epochs.add(int(match.group(1)))
    return epochs


def resolve_epoch(model_dir, epoch):
    """'best' = the highest validation Dice in the training logs among epochs with a saved checkpoint."""
    if epoch != 'best':
        return int(epoch)
    saved = available_epochs(model_dir)
    stats = pd.concat([pd.read_csv(f) for f in glob.glob(join(model_dir, 'training_logs', 'training_stats*.csv'))],
                      ignore_index=True)
    stats = stats[stats['Epoch'].isin(saved)]
    if stats.empty:
        sys.exit(f'No logged epoch of {model_dir} has a checkpoint (saved: {sorted(saved)})')
    return int(stats.loc[stats['Dice Score'].idxmax(), 'Epoch'])


def comparison_table(df, labels, model_classes):
    """Metrics (rows) x models (columns), mean ± SD over images.  Well and foreground rows are n/a for 2-class models."""
    rows = {'Band Dice': 'band_dice', 'Band Precision': 'band_precision', 'Band Recall': 'band_recall',
            'Well Dice': 'well_dice', 'Well Precision': 'well_precision', 'Well Recall': 'well_recall',
            'Merged Foreground Dice': 'fg_binary_dice', 'Mean Band-Well Dice (thesis Foreground)': 'fg_dice_training_metric',
            'Foreground Precision': 'fg_precision', 'Foreground Recall': 'fg_recall'}
    table = {}
    for label in labels:
        model_df = df[df['model'] == label]
        table[label] = [mean_sd(model_df[col]) if col in model_df and (model_classes[label] > 2 or col.startswith('band'))
                        else 'n/a' for col in rows.values()]
    table = pd.DataFrame(table, index=list(rows))
    table.index.name = 'Metric'
    return table


def to_markdown(table):
    return '\n'.join(['| ' + table.index.name + ' | ' + ' | '.join(table.columns) + ' |',
                      '|---' * (len(table.columns) + 1) + '|']
                     + [f'| {i} | ' + ' | '.join(r) + ' |' for i, r in table.iterrows()])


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
    print(f'gelgenie code loaded from: {os.path.dirname(gelgenie.__file__)}')

    epochs = list(args.epochs) or ['best']
    if len(epochs) == 1:
        epochs = epochs * len(args.model_dirs)
    if len(epochs) != len(args.model_dirs):
        sys.exit('Give one --epoch per --model_dir, or a single one for all of them.')
    labels = list(args.labels) or [os.path.basename(os.path.normpath(m)) for m in args.model_dirs]
    if len(labels) != len(args.model_dirs) or len(set(labels)) != len(labels):
        sys.exit('Give one unique --label per --model_dir.')

    models, model_classes, model_epochs, preprocessing = {}, {}, {}, set()
    for label, model_dir, epoch in zip(labels, args.model_dirs, epochs):
        config = toml.load(join(model_dir, 'config.toml'))
        model_classes[label] = config['model']['classes']
        model_epochs[label] = resolve_epoch(model_dir, epoch)
        preprocessing.add((config['model'].get('in_channels', 1), config.get('data', {}).get('minmax_norm', False)))
        # model_eval_load expects <exp_folder>/config.toml and <exp_folder>/checkpoints/
        models[label] = model_eval_load(model_dir, model_epochs[label]).to(device)
        models[label].eval()
        print(f'Model {label}: {model_dir} (epoch {model_epochs[label]}, {model_classes[label]} classes)')
    print(f'Device: {device}')
    if len(preprocessing) > 1:
        sys.exit(f'The models need different image preprocessing (in_channels, minmax_norm): {preprocessing}')
    n_channels, minmax_norm = preprocessing.pop()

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
    rows, image_list = [], []

    for set_name, (img_dir, mask_dir) in test_sets.items():
        set_out = join(out_root, set_name.replace(os.sep, '__'))
        os.makedirs(set_out, exist_ok=True)
        # masks may hold wells even when every model is 2-class, so they are read as 3-class
        dataset = ImageMaskDataset(img_dir, mask_dir, n_channels, padding=False, individual_padding=True,
                                   minmax_norm=minmax_norm, num_classes=3,
                                   invert_images=any(d in set_name for d in (args.invert or [])))
        keep = [i for i, f in enumerate(dataset.image_names)
                if os.path.basename(f).split('.')[0] not in exclude_images]
        print(f'\n[{set_name}] {len(keep)}/{len(dataset)} images{" (inverted)" if dataset.invert_images else ""}')

        for idx in keep:
            sample = dataset[idx]
            name = sample['image_name']
            image_list.append(f'{set_name}/{name}')
            h, w = sample['image_height'], sample['image_width']
            padded = sample['image']  # C,H,W (padded)
            top = (padded.shape[1] - h) // 2
            left = (padded.shape[2] - w) // 2
            gt_full = sample['mask'][top:top + h, left:left + w].numpy()
            gray = sample['image'][0, top:top + h, left:left + w].numpy()
            figure_panels = []

            for label, model in models.items():
                num_classes = model_classes[label]
                # 2-class models never learnt wells: score them on bands only, with wells as background
                gt = gt_full if num_classes > 2 else np.where(gt_full == 1, 1, 0).astype(gt_full.dtype)

                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits = model(padded.unsqueeze(0).to(device)).float().cpu()
                if device.type == 'mps':
                    torch.mps.synchronize()
                runtime = time.perf_counter() - t0

                logits = logits[:, :, top:top + h, left:left + w]  # unpad
                pred = logits.argmax(dim=1)[0].numpy()
                confidence = F.softmax(logits, dim=1).max(dim=1)[0][0].numpy()

                # training-log-comparable Dice (mean of band and well Dice for 3 classes, GelGenie convention)
                pred_oh = F.one_hot(torch.from_numpy(pred).long().unsqueeze(0), num_classes).permute(0, 3, 1, 2).float()
                gt_oh = F.one_hot(torch.from_numpy(gt).long().unsqueeze(0), num_classes).permute(0, 3, 1, 2).float()
                fg_training = float(multiclass_dice_coeff(pred_oh[:, 1:], gt_oh[:, 1:]))
                multiclass_dice = float(multiclass_dice_coeff(pred_oh, gt_oh))

                row = {'model': label, 'epoch': model_epochs[label], 'dataset': set_name, 'image': name,
                       'height': h, 'width': w, 'runtime_s': round(runtime, 3),
                       'fg_dice_training_metric': fg_training, 'multiclass_dice': multiclass_dice}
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

                panel_title = f'{label} (band {fmt(row["band_dice"])}'
                panel_title += f', well {fmt(row.get("well_dice"))})' if num_classes > 2 else ', bands only)'
                figure_panels.append((panel_title, pred, gt))
                print(f'  {name:40.40s} {label:20.20s} band {fmt(row["band_dice"])}  well {fmt(row.get("well_dice"))}  '
                      f'fg {fmt(row["fg_binary_dice"])}  ({runtime:.2f}s)')

            save_comparison(join(set_out, f'{name}.png'), f'{set_name} / {name}', display_stretch(gray), gt_full,
                            figure_panels)

    df = pd.DataFrame(rows)
    df.to_csv(join(out_root, 'per_image_metrics.csv'), index=False)

    metric_cols = ['band_dice', 'well_dice', 'fg_binary_dice', 'fg_dice_training_metric', 'multiclass_dice',
                   'band_well_confusion_pct_of_gt_fg']
    metric_cols = [c for c in metric_cols if c in df]
    summaries = []
    for label in labels:
        model_df = df[df['model'] == label]
        summary = model_df.groupby('dataset')[metric_cols].mean()
        summary['n_images'] = model_df.groupby('dataset').size()
        n_wells = model_df.groupby('dataset')['well_dice'].count() if 'well_dice' in model_df else 0
        summary['n_images_with_gt_wells'] = n_wells
        summary.loc['ALL (image-weighted)'] = (list(model_df[metric_cols].mean())
                                               + [len(model_df), model_df['well_dice'].count() if 'well_dice' in model_df else 0])
        summaries.append(summary.assign(model=label).set_index('model', append=True).swaplevel())
    summary = pd.concat(summaries)
    summary.to_csv(join(out_root, 'summary_by_dataset.csv'))

    md = f'# {args.run_name}\n\nTest set `{args.test_set}`, {len(image_list)} images. Mean ± SD (sample SD, ddof=1) over images.\n'
    for label, model_dir in zip(labels, args.model_dirs):
        model_df = df[df['model'] == label]
        thesis_table = make_thesis_table(model_df, model_classes[label])
        thesis_table.to_csv(join(out_root, f'thesis_table_{label}.csv'))
        md += f'\n## {label}\n\nModel `{model_dir}` epoch {model_epochs[label]}, {model_classes[label]} classes.\n\n'
        md += to_markdown(thesis_table)
        md += f"\n\nMultiClass Dice: {mean_sd(model_df['multiclass_dice'])}\n"
        if model_classes[label] > 2:
            md += ("\nThe Foreground Dice above is the thesis convention: the mean of band and well Dice per image. "
                   f"Dice on merged foreground (bands + wells as one class): {mean_sd(model_df['fg_binary_dice'])}\n")
        else:
            md += '\n2-class model: scored on bands only (ground-truth wells count as background).\n'
    with open(join(out_root, 'thesis_table.md'), 'w') as f:
        f.write(md)

    comparison = comparison_table(df, labels, model_classes)
    comparison.to_csv(join(out_root, 'comparison_table.csv'))
    comparison_md = (f'# {args.run_name}: model comparison\n\nTest set `{args.test_set}`, {len(image_list)} images, '
                     'mean ± SD over images. 2-class models are scored on bands only, so compare them on the Band '
                     'rows.\n\n' + to_markdown(comparison) + '\n')
    with open(join(out_root, 'comparison_table.md'), 'w') as f:
        f.write(comparison_md)

    with open(join(out_root, 'run_info.toml'), 'w') as f:
        toml.dump({'run_name': args.run_name,
                   'models': [{'label': l, 'model_dir': m, 'epoch': model_epochs[l], 'classes': model_classes[l]}
                              for l, m in zip(labels, args.model_dirs)],
                   'data_root': args.data_root, 'test_set': args.test_set or '', 'datasets': datasets,
                   'exclude_datasets': exclude_datasets, 'exclude_images': exclude_images,
                   'invert': list(args.invert), 'device': str(device),
                   'date': time.strftime('%Y-%m-%d %H:%M'), 'images': image_list}, f)

    pd.set_option('display.width', 200)
    print('\nMean metrics (NaN-aware: well Dice averaged only over images whose GT has wells)')
    print(summary.round(3).to_string())
    print('\n' + md)
    print('\n' + comparison_md)
    print(f'Outputs written to {out_root}')


@click.command(help=__doc__)
@click.option('--model_dir', required=True, multiple=True,
              help='Experiment folder with config.toml and checkpoints/ (repeat the flag for several models)')
@click.option('--epoch', multiple=True,
              help="Checkpoint epoch, or 'best' (highest val Dice among saved checkpoints).  One per --model_dir, "
                   "or one for all of them.  [default: best]")
@click.option('--label', multiple=True,
              help='Name for each model in tables and figures, one per --model_dir (default: folder name)')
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
def main(model_dir, epoch, label, data_root, run_name, output_root, test_set, datasets, exclude_images, overwrite,
         invert, device):
    evaluate(SimpleNamespace(model_dirs=list(model_dir), epochs=list(epoch), labels=list(label),
                             data_root=data_root, run_name=run_name,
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
#
# 2-class GelGenie models (2023, 2024) alongside Gertrude's 3-class model, best epochs:
# M=/Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/models
# python /Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/gertrude_gelgenie_fork/python-gelgenie/gelgenie/scripts/gertrude_thesis_regen_results.py \
#   --model_dir $M/C2026-3Class-Gel-Segmentation-Expanded-Aug-2026 --label C2026 \
#   --model_dir $M/G2023 --label G2023 \
#   --model_dir $M/G2024 --label G2024 \
#   --data_root /Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/data \
#   --run_name c2026_g2023_g2024_best_main_test_set \
#   --test_set main


