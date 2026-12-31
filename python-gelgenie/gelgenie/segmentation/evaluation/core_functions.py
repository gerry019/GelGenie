# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Evaluation pipelines: run segmentation methods on sets of gels, then score, plot and tabulate the results.

  * evaluate(): with ground-truth masks.  Scores every method (metrics.segmentation_metrics), saves its
    label maps, a comparison figure per gel and the metric tables (evaluation.tables).
  * evaluate_benchmarks(): evaluate() on several test sets (e.g. the main one and the most difficult gels), with a summary.
  * segment(): without masks.  Saves the label maps and a comparison figure per gel.

The older interface used by the paper's scripts (segment_and_quantitate, segment_and_plot) is in
evaluation.legacy_paper_functions.

Building blocks, for scripts that need something else: evaluation.models (Method, load_model, classical_methods,
precomputed_method), evaluation.test_sets (GelSet, select_gel_sets, PRESETS), evaluation.predict, plotting.evaluation_figures,
evaluation.tables and evaluation.run_folder.

Output layout of evaluate() (segment() writes the first two):
    figures/<dataset>/<image>.png                                             comparison figures
    per_model/<method>/<dataset>/<image>/<image>_raw_mask.tif, ...            only with model_outputs=True: every
                                                                              file one method made for one gel
                                                                              (see evaluation_figures.save_label_maps)
    metrics/<group>/per_image.csv, summary.csv, summary.md, by_dataset.csv   one folder per metric group
    metrics/macro_dice/summary.csv                                            mean Dice per class, then over classes
    metrics/objects_found/per_image.csv, summary.csv                          bands and wells found (object_metrics)
    metrics/darkened/per_image.csv, summary.csv                               only with darkening: Dice on darker gels
    comparison_table.md                                                       all groups side by side
    run_info.toml                                                             if run_info is given
"""

import os
from collections import defaultdict

import numpy as np
import torch
from rich import print as rprint
from tqdm import tqdm

from gelgenie.segmentation.data_handling.dataloaders import ImageDataset, ImageMaskDataset
from gelgenie.segmentation.evaluation.models import ImageSettings, describe, image_settings
from gelgenie.segmentation.evaluation.predict import predict, unpad_slices
from gelgenie.segmentation.evaluation.run_folder import write_run_info
from gelgenie.segmentation.evaluation.tables import (benchmark_markdown, comparison_markdown, summarise_darkened,
                                                    summarise_objects, write_extra_tables, write_group_tables,
                                                    write_macro_dice)
from gelgenie.segmentation.evaluation.test_sets import select_gel_sets
from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty
from gelgenie.segmentation.helper_functions.segments import KNOWN_SEGMENTS, scored_segments, to_model_labels, to_shared_labels
from gelgenie.segmentation.metrics.object_metrics import count_found_objects, find_labelled_objects
from gelgenie.segmentation.metrics.segmentation_metrics import GROUPS, class_dice_scores, score_image
from gelgenie.segmentation.plotting.evaluation_figures import (class_colours, display_stretch, save_comparison_figure,
                                                               save_label_maps)


def classical_methods_allowed(methods, mask_classes=2):
    """
    Watershed and multi-Otsu only separate bands from background, so they are only compared on band-only
    evaluations: every model band-only and masks without wells (mask_classes = 2).  Prints a warning otherwise.
    """
    band_only = all(list(m.segments) == ['band'] for m in methods)
    if mask_classes > 2 or not band_only:
        rprint('[bold yellow]Classical methods (watershed, multi-Otsu) only segment bands, so they are switched off '
               'for multi-class evaluations.[/bold yellow]')
        return False
    return True


def _prepare(methods, device, colours):
    """Checks the methods and moves the models to the device."""
    labels = [m.label for m in methods]
    if len(set(labels)) != len(labels):
        raise ValueError(f'Every method needs its own label: got {labels}.')
    device = torch.device(device)
    for method in methods:
        if method.is_model:
            method.net.to(device).eval()
    return device, colours or class_colours()


def _folder_name(name):
    return name.replace('/', '__').replace(os.sep, '__')


def _load_gel_set(gel_set, settings, with_masks):
    """
    Dataset of one GelSet, or None if empty.  Images are prepared with the given ImageSettings and padded to a multiple
    of 32; masks are in the shared labels.
    """
    paths = gel_set.images()
    if not paths:
        rprint(f'[bold yellow]No images left in {gel_set.name} after exclusions: skipped.[/bold yellow]')
        return None
    options = dict(padding=False, individual_padding=True, image_names=paths, invert_images=gel_set.invert,
                   **settings._asdict())
    if with_masks:
        # segments = band + well: masks are kept in the shared labels (0 background, 1 band, 2 well)
        return ImageMaskDataset(gel_set.image_dir, gel_set.mask_dir, segments=list(KNOWN_SEGMENTS), **options)
    return ImageDataset(gel_set.image_dir, **options)


def model_output_folder(output_folder, method_label, dataset, image_name):
    """Folder of one method's outputs for one gel (model_outputs=True): per_model/<method>/<dataset>/<image>/."""
    return os.path.join(output_folder, 'per_model', method_label, _folder_name(dataset), image_name)


def _panel_title(method, scores):
    parts = [f'{name} {scores[name]["dice"]:.3f}' for name in KNOWN_SEGMENTS if name in scores]
    return f'{method.label} (Dice: {", ".join(parts)})' if parts else method.label


def _darkened_scores(method, dataset, index, gt, factor, device, tta, scored):
    """Dice of the scored classes (bands and wells) of a model on a darkened copy of a gel."""
    prediction = predict(method, dataset.darkened(factor)[index], None, device, tta)
    return {f'{name}_dice': value for name, value in class_dice_scores(prediction.labels, gt, scored).items()}


def _run(methods, gel_sets, output_folder, score, tta, percentile_norm, minmax_norm, device, colours, figures,
         model_outputs, confidence_figures, hausdorff, run_info, darkening=()):
    """
    The loop shared by evaluate() and segment(): runs every method on every gel and saves the figures and model
    outputs.  With score, also scores each prediction against the gel's mask.
    :return: {metric group, 'objects_found' or 'darkened': list of per-image rows} (empty without score)
    """
    device, colours = _prepare(methods, device, colours)
    method_settings = [image_settings(m.preprocessing, minmax_norm, percentile_norm) for m in methods]
    base_settings = image_settings(ImageSettings(), minmax_norm, percentile_norm)  # for figures and classical methods
    create_dir_if_empty(output_folder)
    rows, images = defaultdict(list), []

    for gel_set in gel_sets:
        if score and not gel_set.mask_dir:
            raise ValueError(f'Gel set {gel_set.name} has no mask folder: use segment() for gels without masks.')
        dataset = _load_gel_set(gel_set, base_settings, with_masks=score)
        if dataset is None:
            continue
        # the same gels, prepared the way each model needs them
        datasets = {settings: dataset.with_preprocessing(**settings._asdict())
                    for settings in {base_settings, *method_settings}}
        set_folder = _folder_name(gel_set.name)
        for index in tqdm(range(len(dataset)), desc=gel_set.name):
            samples = {settings: prepared[index] for settings, prepared in datasets.items()}
            sample = samples[base_settings]
            name = sample['image_name']
            rows_slice, cols_slice = unpad_slices(sample)
            gray = sample['image'][0, rows_slice, cols_slice].numpy()
            gt = sample['mask'][rows_slice, cols_slice].numpy().astype(np.uint8) if score else None
            labelled = find_labelled_objects(gt, dataset.raw_grey(dataset.image_names[index])) if score else None
            gt_boundaries = {}  # ground-truth boundaries, computed once per gel for the Hausdorff distances
            images.append(f'{gel_set.name}/{name}')
            panels = []
            for method, settings in zip(methods, method_settings):
                image_folder = None
                if model_outputs:
                    image_folder = model_output_folder(output_folder, method.label, gel_set.name, name)
                    create_dir_if_empty(image_folder)
                prediction = predict(method, samples[settings], gray, device, tta, work_folder=image_folder)
                if model_outputs:
                    save_label_maps(image_folder, name, prediction.labels, prediction.confidence, colours,
                                    confidence_figures)
                if not score:
                    panels.append((method.label, prediction.labels, None))
                    continue
                scored = scored_segments(method.segments, sample['band_only'])
                scores = score_image(prediction.labels, gt, scored, prediction.confidence, hausdorff,
                                     gt_boundaries)
                base = {'method': method.label, 'dataset': gel_set.name, 'image': name, 'height': gt.shape[0],
                        'width': gt.shape[1], 'runtime_s': prediction.runtime_s}
                for group, values in scores.items():
                    rows[group].append({**base, **values})
                gel = {key: base[key] for key in ('method', 'dataset', 'image')}
                rows['objects_found'] += [{**gel, **counts} for counts in
                                          count_found_objects(prediction.labels, labelled, scored)]
                if darkening and method.is_model:  # other methods have no network to run again
                    original = {f'{name}_dice': scores[name]['dice'] for name in scored}
                    rows['darkened'].append({**gel, 'darkened': 1, **original})
                    rows['darkened'] += [{**gel, 'darkened': factor, **_darkened_scores(method, datasets[settings], index, gt,
                                                                                       factor, device, tta, scored)}
                                         for factor in darkening]
                if figures:
                    # the ground truth the method is scored against: classes it does not segment count as background
                    method_gt = to_shared_labels(to_model_labels(gt, method.segments), method.segments)
                    panels.append((_panel_title(method, scores), prediction.labels, method_gt))
            if figures:
                figure_folder = os.path.join(output_folder, 'figures', set_folder)
                create_dir_if_empty(figure_folder)
                save_comparison_figure(os.path.join(figure_folder, f'{name}.png'), f'{gel_set.name} / {name}',
                                       display_stretch(gray), panels, gt, colours)

    if run_info is not None:
        write_run_info(output_folder, {**run_info, 'methods': [{**describe(method), **settings._asdict()}
                                                               for method, settings in zip(methods, method_settings)],
                                       'gel_sets': [_describe_set(s) for s in gel_sets], 'images': images})
    return rows


def _describe_set(gel_set):
    return {'name': gel_set.name, 'image_dir': gel_set.image_dir, 'mask_dir': gel_set.mask_dir or '',
            'invert': gel_set.invert, 'exclude_images': list(gel_set.exclude_images)}


def evaluate(methods, gel_sets, output_folder, tta=False, percentile_norm=None, minmax_norm=None, device='cpu',
             colours=None, figures=True, model_outputs=False, confidence_figures=True, hausdorff=True, title=None,
             run_info=None, darkening=()):
    """
    Runs every method on every gel, scores it against the ground truth and writes the results (see module docstring).
    :param methods: list of evaluation.models.Method (labels must differ)
    :param gel_sets: list of evaluation.test_sets.GelSet, each with a mask folder
    :param output_folder: Folder for all outputs (created if needed)
    :param tta: Test-time augmentation (flips) for models
    :param percentile_norm: Percentile-normalise images, for every model (None: as each model was trained)
    :param minmax_norm: Min-max normalise images, for every model (None: as each model was trained)
    :param device: Device for models ('cpu', 'mps', 'cuda' or a torch.device)
    :param colours: {1: band RGB, 2: well RGB} for maps and figures
    :param figures: Save a comparison figure per gel
    :param model_outputs: Save each method's label maps and confidence maps, in per_model/<method>/<dataset>/<image>/
    :param confidence_figures: With model_outputs, also save the two confidence figures (the .tif is always saved)
    :param hausdorff: Compute Hausdorff distances (the slowest metric)
    :param title: Title of comparison_table.md
    :param run_info: dict of settings to save in run_info.toml (None: no file), with the methods and gels added
    :param darkening: List of darkening factors, each a separate test.  For every factor, the models are run again on
                      copies of the gels with all pixel values divided by it.  (4, 16) scores each gel three times: as it
                      is, 4x darker (a dim exposure) and 16x darker (12-bit camera data saved in a 16-bit file, which
                      only uses 1/16 of the range).  Empty: only the original gels
    :return: {metric group, 'objects_found' or 'darkened': per-image pandas DataFrame}
    """
    rows = _run(methods, gel_sets, output_folder, True, tta, percentile_norm, minmax_norm, device, colours, figures,
                model_outputs, confidence_figures, hausdorff, run_info, darkening)
    labels = [m.label for m in methods]
    metrics_folder = os.path.join(output_folder, 'metrics')
    tables = {group: write_group_tables(metrics_folder, group, rows[group], labels) for group in GROUPS if rows[group]}
    write_macro_dice(metrics_folder, tables, labels)
    for name, summarise_rows in (('objects_found', summarise_objects), ('darkened', summarise_darkened)):
        if rows[name]:
            tables[name] = write_extra_tables(metrics_folder, name, rows[name], summarise_rows)
    with open(os.path.join(output_folder, 'comparison_table.md'), 'w') as f:
        f.write(comparison_markdown(tables, title or os.path.basename(os.path.normpath(output_folder)), labels))
    return tables


def evaluate_benchmarks(methods, data_root, output_folder, benchmarks=('main', 'most_difficult_gels', 'validation'),
                        darkening=(4, 16), title=None, run_info=None, **settings):
    """
    Runs evaluate() on several test sets and writes their main scores to benchmark_summary.md.  The first benchmark is
    the one to report: its results go straight into output_folder, and the others into
    output_folder/additional_benchmarks/<name>/.
    :param data_root: Folder searched for the gels (see test_sets.select_gel_sets)
    :param benchmarks: Names of test_sets.PRESETS, or a dict {name: list of GelSet}
    :param darkening: List of darkening factors, each a separate test (see evaluate())
    :param settings: Other settings of evaluate(), used for every benchmark
    :return: {benchmark: tables returned by evaluate()}
    """
    if not isinstance(benchmarks, dict):
        benchmarks = {name: select_gel_sets(data_root, name) for name in benchmarks}
    title = title or os.path.basename(os.path.normpath(output_folder))
    results = {}
    for number, (name, gel_sets) in enumerate(benchmarks.items()):
        folder = output_folder if number == 0 else os.path.join(output_folder, 'additional_benchmarks', name)
        info = None if run_info is None else {**run_info, 'test_set': name, 'darkening': list(darkening)}
        results[name] = evaluate(methods, gel_sets, folder, title=title if number == 0 else f'{title}: {name}',
                                 run_info=info, darkening=darkening, **settings)
    with open(os.path.join(output_folder, 'benchmark_summary.md'), 'w') as f:
        f.write(benchmark_markdown(results, f'{title}: benchmarks', [m.label for m in methods]))
    return results


def segment(methods, gel_sets, output_folder, tta=False, percentile_norm=None, minmax_norm=None, device='cpu',
            colours=None, figures=True, model_outputs=False, confidence_figures=True, run_info=None):
    """
    Runs every method on every gel without scoring: saves a comparison figure per gel and, with model_outputs, each
    method's label maps.
    Same parameters as evaluate(); gel sets need no mask folder.
    """
    _run(methods, gel_sets, output_folder, False, tta, percentile_norm, minmax_norm, device, colours, figures,
         model_outputs, confidence_figures, False, run_info)
