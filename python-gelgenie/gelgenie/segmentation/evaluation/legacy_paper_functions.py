# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
The older evaluation interface, kept so the scripts that produced the paper's results (figures_and_plots/
nat_comms_2025_figures) still run.  Both functions are deprecated: new code should call
evaluation.core_functions.evaluate() or segment() with Methods (evaluation.models) and GelSets (evaluation.test_sets),
which these functions build from pre-loaded models and folders.
"""

import warnings

from gelgenie.segmentation.evaluation.core_functions import classical_methods_allowed, evaluate, segment
from gelgenie.segmentation.evaluation.models import classical_methods, model_method, precomputed_method
from gelgenie.segmentation.evaluation.test_sets import gel_sets_from_folders
from gelgenie.segmentation.plotting.evaluation_figures import DEFAULT_BAND_COLOUR, DEFAULT_WELL_COLOUR, class_colours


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
    (older interface to evaluate(); see evaluation.core_functions for the outputs).
    Deprecated: kept for the paper's scripts.  New code should use evaluate().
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
    warnings.warn('segment_and_quantitate is kept for the paper\'s scripts: use '
                  'evaluation.core_functions.evaluate() instead.',
                  DeprecationWarning, stacklevel=2)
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
    Deprecated: kept for the paper's scripts.  New code should use segment().
    """
    warnings.warn('segment_and_plot is kept for the paper\'s scripts: use evaluation.core_functions.segment() instead.',
                  DeprecationWarning, stacklevel=2)
    methods = _methods_from_models(models, model_names, run_classical_techniques, nnunet_models_and_folders, 2)
    gel_sets = gel_sets_from_folders(input_folder, None, invert_images, image_names)
    segment(methods, gel_sets, output_folder, tta=multi_augment, percentile_norm=percentile_norm,
            minmax_norm=minmax_norm, device=device, colours=class_colours(band_colour, well_colour),
            model_outputs=model_outputs)
