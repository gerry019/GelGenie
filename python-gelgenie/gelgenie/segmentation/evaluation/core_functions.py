# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Evaluation pipelines: run segmentation methods on sets of gels, then score, plot and tabulate the results.

  * evaluate(): with ground-truth masks.  Scores every method (metrics.segmentation_metrics), saves its
    label maps, a comparison figure per gel and the metric tables (evaluation.tables).
  * segment(): without masks.  Saves the label maps and a comparison figure per gel.
  * segment_and_quantitate() / segment_and_plot(): the older interface (pre-loaded models plus folders), kept for the
    paper scripts.  They build Methods and GelSets and call the two functions above.

Building blocks, for scripts that need something else: evaluation.models (Method, load_model, classical_methods,
precomputed_method), evaluation.test_sets (GelSet, select_gel_sets, PRESETS), evaluation.predict, plotting.evaluation_figures,
evaluation.tables and evaluation.run_folder.

Output layout of evaluate() (segment() writes the first two):
    figures/<dataset>/<image>.png                                             comparison figures
    per_model/<method>/<dataset>/<image>/<image>_raw_mask.tif, ...            only with model_outputs=True: every
                                                                              file one method made for one gel
                                                                              (see evaluation_figures.save_label_maps)
    metrics/<group>/per_image.csv, summary.csv, summary.md, by_dataset.csv   one folder per metric group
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
from gelgenie.segmentation.evaluation.models import (classical_methods, describe, model_method, precomputed_method,
                                                     shared_preprocessing)
from gelgenie.segmentation.evaluation.predict import predict, unpad_slices
from gelgenie.segmentation.evaluation.run_folder import write_run_info
from gelgenie.segmentation.evaluation.tables import comparison_markdown, write_group_tables
from gelgenie.segmentation.evaluation.test_sets import gel_sets_from_folders
from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty
from gelgenie.segmentation.helper_functions.segments import KNOWN_SEGMENTS, to_model_labels, to_shared_labels
from gelgenie.segmentation.metrics.segmentation_metrics import GROUPS, score_image
from gelgenie.segmentation.plotting.evaluation_figures import (DEFAULT_BAND_COLOUR, DEFAULT_WELL_COLOUR,
                                                               class_colours, display_stretch, save_comparison_figure,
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


def _prepare(methods, device, colours, minmax_norm):
    """Checks the methods, moves the models to the device and works out the image settings."""
    labels = [m.label for m in methods]
    if len(set(labels)) != len(labels):
        raise ValueError(f'Every method needs its own label: got {labels}.')
    device = torch.device(device)
    for method in methods:
        if method.is_model:
            method.net.to(device).eval()
    preprocessing = shared_preprocessing(methods)
    if minmax_norm is not None:
        preprocessing['minmax_norm'] = minmax_norm
    return device, colours or class_colours(), preprocessing


def _folder_name(name):
    return name.replace('/', '__').replace(os.sep, '__')


def _load_gel_set(gel_set, preprocessing, percentile_norm, with_masks):
    """Dataset of one GelSet (images padded to a multiple of 32, masks in the shared labels), or None if empty."""
    paths = gel_set.images()
    if not paths:
        rprint(f'[bold yellow]No images left in {gel_set.name} after exclusions: skipped.[/bold yellow]')
        return None
    settings = dict(padding=False, individual_padding=True, image_names=paths, percentile_norm=percentile_norm,
                    minmax_norm=preprocessing['minmax_norm'], invert_images=gel_set.invert)
    if with_masks:
        # segments = band + well: masks are kept in the shared labels (0 background, 1 band, 2 well)
        return ImageMaskDataset(gel_set.image_dir, gel_set.mask_dir, preprocessing['n_channels'],
                                segments=list(KNOWN_SEGMENTS), **settings)
    return ImageDataset(gel_set.image_dir, preprocessing['n_channels'], **settings)


def _model_output_folder(output_folder, method, set_folder, image_name):
    """Creates and returns per_model/<method>/<dataset>/<image>/."""
    folder = os.path.join(output_folder, 'per_model', method.label, set_folder, image_name)
    create_dir_if_empty(folder)
    return folder


def _panel_title(method, scores):
    parts = [f'{name} {scores[name]["dice"]:.3f}' for name in KNOWN_SEGMENTS if name in scores]
    return f'{method.label} (Dice: {", ".join(parts)})' if parts else method.label


def _run(methods, gel_sets, output_folder, score, tta, percentile_norm, minmax_norm, device, colours, figures,
         model_outputs, confidence_figures, hausdorff, run_info):
    """
    The loop shared by evaluate() and segment(): runs every method on every gel and saves the figures and model
    outputs.  With score, also scores each prediction against the gel's mask.
    :return: {metric group: list of per-image rows} (empty without score)
    """
    device, colours, preprocessing = _prepare(methods, device, colours, minmax_norm)
    create_dir_if_empty(output_folder)
    rows, images = defaultdict(list), []

    for gel_set in gel_sets:
        if score and not gel_set.mask_dir:
            raise ValueError(f'Gel set {gel_set.name} has no mask folder: use segment() for gels without masks.')
        dataset = _load_gel_set(gel_set, preprocessing, percentile_norm, with_masks=score)
        if dataset is None:
            continue
        set_folder = _folder_name(gel_set.name)
        for index in tqdm(range(len(dataset)), desc=gel_set.name):
            sample = dataset[index]
            name = sample['image_name']
            rows_slice, cols_slice = unpad_slices(sample)
            gray = sample['image'][0, rows_slice, cols_slice].numpy()
            gt = sample['mask'][rows_slice, cols_slice].numpy().astype(np.uint8) if score else None
            gt_boundaries = {}  # ground-truth boundaries, computed once per gel for the Hausdorff distances
            images.append(f'{gel_set.name}/{name}')
            panels = []
            for method in methods:
                image_folder = _model_output_folder(output_folder, method, set_folder, name) if model_outputs else None
                prediction = predict(method, sample, gray, device, tta, work_folder=image_folder)
                if model_outputs:
                    save_label_maps(image_folder, name, prediction.labels, prediction.confidence, colours,
                                    confidence_figures)
                if not score:
                    panels.append((method.label, prediction.labels, None))
                    continue
                scores = score_image(prediction.labels, gt, method.segments, prediction.confidence, hausdorff,
                                     gt_boundaries)
                base = {'method': method.label, 'dataset': gel_set.name, 'image': name, 'height': gt.shape[0],
                        'width': gt.shape[1], 'runtime_s': prediction.runtime_s}
                for group, values in scores.items():
                    rows[group].append({**base, **values})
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
        write_run_info(output_folder, {**run_info, 'methods': [describe(m) for m in methods],
                                       'gel_sets': [_describe_set(s) for s in gel_sets], 'images': images})
    return rows


def _describe_set(gel_set):
    return {'name': gel_set.name, 'image_dir': gel_set.image_dir, 'mask_dir': gel_set.mask_dir or '',
            'invert': gel_set.invert, 'exclude_images': list(gel_set.exclude_images)}


def evaluate(methods, gel_sets, output_folder, tta=False, percentile_norm=False, minmax_norm=None, device='cpu',
             colours=None, figures=True, model_outputs=False, confidence_figures=True, hausdorff=True, title=None,
             run_info=None):
    """
    Runs every method on every gel, scores it against the ground truth and writes the results (see module docstring).
    :param methods: list of evaluation.models.Method (labels must differ)
    :param gel_sets: list of evaluation.test_sets.GelSet, each with a mask folder
    :param output_folder: Folder for all outputs (created if needed)
    :param tta: Test-time augmentation (flips) for models
    :param percentile_norm: Percentile-normalise images
    :param minmax_norm: Min-max normalise images (None: as the models were trained)
    :param device: Device for models ('cpu', 'mps', 'cuda' or a torch.device)
    :param colours: {1: band RGB, 2: well RGB} for maps and figures
    :param figures: Save a comparison figure per gel
    :param model_outputs: Save each method's label maps and confidence maps, in per_model/<method>/<dataset>/<image>/
    :param confidence_figures: With model_outputs, also save the two confidence figures (the .tif is always saved)
    :param hausdorff: Compute Hausdorff distances (the slowest metric)
    :param title: Title of comparison_table.md
    :param run_info: dict of settings to save in run_info.toml (None: no file), with the methods and gels added
    :return: {metric group: per-image pandas DataFrame}
    """
    rows = _run(methods, gel_sets, output_folder, True, tta, percentile_norm, minmax_norm, device, colours, figures,
                model_outputs, confidence_figures, hausdorff, run_info)
    labels = [m.label for m in methods]
    metrics_folder = os.path.join(output_folder, 'metrics')
    tables = {group: write_group_tables(metrics_folder, group, rows[group], labels) for group in GROUPS if rows[group]}
    with open(os.path.join(output_folder, 'comparison_table.md'), 'w') as f:
        f.write(comparison_markdown(tables, title or os.path.basename(os.path.normpath(output_folder)), labels))
    return tables


def segment(methods, gel_sets, output_folder, tta=False, percentile_norm=False, minmax_norm=None, device='cpu',
            colours=None, figures=True, model_outputs=False, confidence_figures=True, run_info=None):
    """
    Runs every method on every gel without scoring: saves a comparison figure per gel and, with model_outputs, each
    method's label maps.
    Same parameters as evaluate(); gel sets need no mask folder.
    """
    _run(methods, gel_sets, output_folder, False, tta, percentile_norm, minmax_norm, device, colours, figures,
         model_outputs, confidence_figures, False, run_info)


def _methods_from_models(models, model_names, run_classical_techniques, nnunet_models_and_folders, mask_classes):
    methods = [model_method(model, name) for model, name in zip(models, model_names)]
    if run_classical_techniques and classical_methods_allowed(methods, mask_classes):
        methods += classical_methods()
    for name, folder in nnunet_models_and_folders or []:
        methods.append(precomputed_method(name, folder))
    return methods


def segment_and_quantitate(models, model_names, input_folder, mask_folder, output_folder,
                           minmax_norm=False, percentile_norm=False, multi_augment=False, images_per_row=None,
                           run_classical_techniques=False, nnunet_models_and_folders=None,
                           band_colour=DEFAULT_BAND_COLOUR, well_colour=DEFAULT_WELL_COLOUR, num_classes: int = 3,
                           invert_images=False, image_names=None, device='cpu', run_info=None, model_outputs=False):
    """
    Segments the gels in input_folder with pre-loaded models and scores them against the masks in mask_folder
    (older interface to evaluate(); see the module docstring for the outputs).
    :param models: Pre-loaded PyTorch segmentation models (what they segment comes from their .segments, else from
                   their number of output channels)
    :param model_names: Name for each model (list)
    :param input_folder: Folder of gel images, or a list of folders
    :param mask_folder: Matching folder(s) of ground-truth masks
    :param output_folder: Output folder
    :param minmax_norm: Min-max normalise images before segmentation
    :param percentile_norm: Percentile normalise images before segmentation
    :param multi_augment: Test-time augmentation
    :param images_per_row: No longer used (comparison figures have two columns)
    :param run_classical_techniques: Also run watershed and multi-Otsu (band-only: skipped unless every model is
                                     band-only and num_classes is 2)
    :param nnunet_models_and_folders: List of (name, folder) of pre-computed band label maps, e.g. from nnU-Net
    :param band_colour: Band colour in maps and figures (RGB)
    :param well_colour: Well colour in maps and figures (RGB)
    :param num_classes: Classes labelled in the masks (2: bands only, 3: bands and wells)
    :param invert_images: Invert the images before segmentation
    :param image_names: Only process these image files (default: every image in input_folder)
    :param device: Device for the models
    :param run_info: Settings for run_info.toml (None: no file)
    :param model_outputs: Also save each model's label maps (per_model/<model>/<dataset>/<image>/)
    :return: {metric group: per-image pandas DataFrame}
    """
    methods = _methods_from_models(models, model_names, run_classical_techniques, nnunet_models_and_folders,
                                   num_classes)
    gel_sets = gel_sets_from_folders(input_folder, mask_folder, invert_images, image_names)
    return evaluate(methods, gel_sets, output_folder, tta=multi_augment, percentile_norm=percentile_norm,
                    minmax_norm=minmax_norm, device=device, colours=class_colours(band_colour, well_colour),
                    run_info=run_info, model_outputs=model_outputs)


def segment_and_plot(models, model_names, input_folder, output_folder, minmax_norm=False, percentile_norm=False,
                     multi_augment=False, images_per_row=None, run_classical_techniques=False,
                     nnunet_models_and_folders=None, band_colour=DEFAULT_BAND_COLOUR, well_colour=DEFAULT_WELL_COLOUR,
                     invert_images=False, image_names=None, device='cpu', model_outputs=False):
    """
    Segments the gels in input_folder with pre-loaded models, without scoring (older interface to segment()).
    Parameters as for segment_and_quantitate.  Classical methods only run if every model is band-only.
    """
    methods = _methods_from_models(models, model_names, run_classical_techniques, nnunet_models_and_folders, 2)
    gel_sets = gel_sets_from_folders(input_folder, None, invert_images, image_names)
    segment(methods, gel_sets, output_folder, tta=multi_augment, percentile_norm=percentile_norm,
            minmax_norm=minmax_norm, device=device, colours=class_colours(band_colour, well_colour),
            model_outputs=model_outputs)
