# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import rich_click as click
import sys


def model_eval_load(exp_folder, eval_epoch):
    """
    Loads a trained model from an experiment folder, ready for inference (on the CPU, in eval mode).
    :param exp_folder: Experiment folder (containing config.toml, checkpoints/ and training_logs/)
    :param eval_epoch: Which checkpoint to load: an epoch number, 'best', 'best_all_stages' or 'best_from_<N>'
                       (see helper_functions.training_logs.select_epoch)
    :return: The model (its .segments attribute says what it segments)
    """
    import toml
    import torch
    from os.path import join
    from gelgenie.segmentation.networks import model_configure
    from gelgenie.segmentation.helper_functions.training_logs import select_epoch

    model_config = toml.load(join(exp_folder, 'config.toml'))['model']
    model, _, _ = model_configure(**model_config)
    sel_epoch = select_epoch(exp_folder, eval_epoch)

    checkpoint = torch.load(f=join(exp_folder, 'checkpoints', 'checkpoint_epoch_%s.pth' % sel_epoch),
                            map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint['network'])
    model.eval()

    return model


@click.command()
@click.option('--model_and_epoch', '-me', multiple=True, required=True, type=(str, str),
              help="Experiment folder and epoch to evaluate (repeat for several models).  The folder is relative to "
                   "--model_folder if that is given.  Epoch: a number, 'best' (best of the latest fine-tuning round), "
                   "'best_all_stages' or 'best_from_<N>' (best from epoch N on).")
@click.option('--model_folder', '-p', default=None,
              help='Folder holding the experiment folders.')
@click.option('--input_folder', '-i', default=None,
              help='Folder of input images, or a single image.')
@click.option('--output_folder', '-o', required=True,
              help='Output folder (with --run_name: the folder that holds one sub-folder per named run).')
@click.option('--run_name', default=None,
              help='Name of this run: results go to <output_folder>/<run_name>/ with a run_info.toml.')
@click.option('--overwrite', is_flag=True, help='With --run_name: allow writing into an existing, non-empty run folder.')
@click.option('--mask_folder', default=None,
              help='Ground-truth masks matching --input_folder (scores the models).')
@click.option('--run_quant_analysis', is_flag=True,
              help='Score the models against --mask_folder (implied when --mask_folder or --data_root is given).')
@click.option('--data_root', default=None,
              help='Instead of --input_folder: evaluate on every */test_images + */test_masks folder under this root.')
@click.option('--test_set', default=None,
              help='With --data_root: a named subset (main, most_difficult_gels, validation, multiclass_partition, external1, '
                   'external2).')
@click.option('--datasets', multiple=True,
              help='With --data_root: only test folders whose path contains this text (repeat for several).')
@click.option('--exclude_images', multiple=True,
              help='Image name (without extension) to leave out (repeat for several).')
@click.option('--invert', multiple=True,
              help="Invert the images (dark bands on a light background) of test folders whose name contains this "
                   "text (repeat for several); 'all' inverts every image.")
@click.option('--multi_augment', is_flag=True,
              help='Run test-time augmentation (flips) on input images.')
@click.option('--classical_analysis', is_flag=True,
              help='Also run classical analyses (watershed, multi-Otsu) for comparison.  They only segment bands, '
                   'so they are skipped unless every model is band-only and the masks have no wells.')
@click.option('--band_colour', default=(163, 106, 13), type=(int, int, int), show_default=True,
              help='Colour for bands in maps and figures.')
@click.option('--well_colour', default=(0, 255, 0), type=(int, int, int), show_default=True,
              help='Colour for wells in maps and figures.')
@click.option('--add_map_from_file', default=None, type=(str, str), multiple=True,
              help='Name and folder of pre-computed band label maps (<image name>.tif per gel, e.g. from nnU-Net) '
                   'to compare as an extra method.')
@click.option('--device', default='cpu', show_default=True,
              help="Device for the models: cpu, mps, cuda or auto (cuda > mps > cpu).")
@click.option('--model_outputs', is_flag=True,
              help='Also save each model\'s label map (_raw_mask.tif, the input of the lane pipelines), coloured map '
                   'and confidence maps, in per_model/<model>/<dataset>/<image>/.')
def segmentation_pipeline(model_and_epoch, model_folder, input_folder, output_folder, run_name, overwrite,
                          mask_folder, run_quant_analysis, data_root, test_set, datasets, exclude_images, invert,
                          multi_augment, classical_analysis, band_colour, well_colour, add_map_from_file, device,
                          model_outputs):
    """
    Segments gels with one or more trained models and, given ground-truth masks, scores them.

    Simplest use, one model on one gel:

    \b
    quick_seg -me path/to/model_folder best -i path/to/gel.png -o path/to/output

    This saves a figure of the gel with the model's bands (and wells) in figures/.  Add --model_outputs for the
    label map files, and --mask_folder to score the model against ground-truth masks.
    """
    from os.path import basename, dirname, isdir, isfile, join, normpath
    from gelgenie.segmentation.evaluation.core_functions import classical_methods_allowed, evaluate, segment
    from gelgenie.segmentation.plotting.evaluation_figures import class_colours
    from gelgenie.segmentation.evaluation.models import (classical_methods, load_model, pick_device,
                                                         precomputed_method)
    from gelgenie.segmentation.evaluation.run_folder import prepare_run_folder
    from gelgenie.segmentation.evaluation.test_sets import gel_sets_from_folders, select_gel_sets

    if data_root:
        try:
            gel_sets = select_gel_sets(data_root, test_set, datasets, exclude_images=exclude_images, invert=invert)
        except ValueError as error:
            raise click.BadParameter(str(error), param_hint='--data_root/--test_set')
    else:
        image_paths = None  # None selects every image in the input folder
        if input_folder and isfile(input_folder):
            image_paths = [input_folder]
            input_folder = dirname(input_folder)
        elif not input_folder or not isdir(input_folder):
            raise click.BadParameter(f'{input_folder} is not an image or a folder.', param_hint='--input_folder')
        if run_quant_analysis and not mask_folder:
            raise click.BadParameter('Scoring needs ground-truth masks.', param_hint='--mask_folder')
        gel_sets = gel_sets_from_folders(input_folder, mask_folder, bool(invert), image_paths, exclude_images)
    scoring = bool(data_root or mask_folder)

    device = pick_device(device)
    methods = []
    for experiment, epoch in model_and_epoch:
        exp_folder = join(model_folder, experiment) if model_folder else experiment
        methods.append(load_model(exp_folder, epoch, label=basename(normpath(experiment))))
    if classical_analysis and classical_methods_allowed(methods):
        methods += classical_methods()
    for name, folder in add_map_from_file:
        methods.append(precomputed_method(name, folder))

    if run_name:
        output_folder = prepare_run_folder(output_folder, run_name, overwrite)
    colours = class_colours(band_colour, well_colour)
    run_info = {'run_name': run_name, 'data_root': data_root or '', 'test_set': test_set or '', 'scored': scoring,
                'tta': multi_augment, 'device': str(device), 'model_outputs': model_outputs} if run_name else None
    if scoring:
        evaluate(methods, gel_sets, output_folder, tta=multi_augment, device=device, colours=colours,
                 model_outputs=model_outputs, title=run_name, run_info=run_info)
    else:
        segment(methods, gel_sets, output_folder, tta=multi_augment, device=device, colours=colours,
                model_outputs=model_outputs, run_info=run_info)


if __name__ == '__main__':
    segmentation_pipeline(sys.argv[1:])  # for use when debugging with pycharm
