# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import rich_click as click
import sys
import toml

def model_eval_load(exp_folder, eval_epoch):
    """
    Loads a trained model from an experiment folder, ready for inference (on the CPU, in eval mode).
    :param exp_folder: Experiment folder (containing config.toml, checkpoints/ and training_logs/)
    :param eval_epoch: Which checkpoint to load: an epoch number, 'best', 'best_last_stage' or 'best_from_<N>'
                       (see helper_functions.training_logs.select_epoch)
    :return: The model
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
@click.option('--model_and_epoch', '-me', multiple=True,
              help="Experiments and epochs to evaluate.  Epoch: a number, 'best', 'best_last_stage' (best of the "
                   "latest fine-tuning round) or 'best_from_<N>' (best from epoch N on).", type=(str, str))
@click.option('--model_folder', '-p', default=None,
              help='Path to folder containing model config.')
@click.option('--input_folder', '-i', default=None,
              help='Path to a folder of input images, or to a single image.')
@click.option('--output_folder', '-o', default=None,
              help='Path to folder containing output images.')
@click.option('--multi_augment', is_flag=True,
              help='Set this flag to run test-time augmentation on input images.')
@click.option('--run_quant_analysis', is_flag=True,
              help='Set this flag to run quantitative analysis comparing output images with target masks.')
@click.option('--mask_folder', default=None,
              help='Path to ground truth mask data corresponding to input images.')
@click.option('--classical_analysis', is_flag=True,
              help='Set this flag to also run classical analyses (watershed, multi-Otsu) for comparison purposes. '
                   'They only segment bands, so they are skipped for multi-class (e.g. band + well) models.')
@click.option('--band_colour', default=None, type=(int, int, int), # For pixel map output
              help='Colour to use for bands in segmentation map. Default is brown/golden (163, 106, 13).')
@click.option('--well_colour', default=None, type=(int, int, int), # For pixel map output
              help='Colour to use for wells in segmentation map. Default is green (0, 255, 0).')
@click.option('--add_map_from_file', default=None, type=(str, str), multiple=True,
              help='Tuple with 1) the name of a pre-computed model and 2) path to its precomputed segmentation maps '
                   'for the dataset in question. These maps will be added to the output '
                   'images and quantified as normal.')


def segmentation_pipeline(model_and_epoch, model_folder, input_folder, output_folder, multi_augment,
                          run_quant_analysis, mask_folder, classical_analysis, band_colour, well_colour, add_map_from_file):

    from os.path import join, isfile, isdir, dirname
    from gelgenie.segmentation.evaluation.core_functions import segment_and_plot, segment_and_quantitate
    from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty

    image_names = None  # None selects every image in the input folder
    if input_folder and isfile(input_folder):
        image_names = [input_folder]
        input_folder = dirname(input_folder)
    elif not input_folder or not isdir(input_folder):
        raise click.BadParameter(f'{input_folder} is not an image or a folder.', param_hint='--input_folder')

    experiment_names, eval_epochs = zip(*model_and_epoch)

    models = []

    for experiment, eval_epoch in zip(experiment_names, eval_epochs):
        exp_folder = join(model_folder, experiment)
        model = model_eval_load(exp_folder, eval_epoch)
        models.append(model)

    create_dir_if_empty(output_folder)

    if band_colour is None:
        band_colour = (163, 106, 13) # Default band colour
    if well_colour is None:
        well_colour = (0, 255, 0) # Default well colour
    

    if run_quant_analysis:
        num_classes = toml.load(join(model_folder, experiment_names[0], 'config.toml'))['model']['classes']
        segment_and_quantitate(models, list(experiment_names), input_folder, mask_folder, output_folder,
                               multi_augment=multi_augment, run_classical_techniques=classical_analysis,
                               band_colour=band_colour, well_colour=well_colour, nnunet_models_and_folders=add_map_from_file, num_classes=num_classes,
                               image_names=image_names)
    else:
        segment_and_plot(models, list(experiment_names), input_folder, output_folder, multi_augment=multi_augment,
                         run_classical_techniques=classical_analysis, band_colour=band_colour, well_colour=well_colour,
                         nnunet_models_and_folders=add_map_from_file, image_names=image_names)


if __name__ == '__main__':
    segmentation_pipeline(sys.argv[1:])  # for use when debugging with pycharm
