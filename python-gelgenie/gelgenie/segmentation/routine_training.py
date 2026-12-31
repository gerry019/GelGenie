# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import sys
import rich_click as click
import os


@click.command()
# config param
@click.option('--parameter_config', default=None, help='[Path] location of TOML parameters file, '
                                                       'containing configs for this experiment')
@click.option('--user_default_config', '-u', default=None, help='[String] Default user training config to use')
# model params
@click.option('--model_name', default=None, help='[String] Which model is used (e.g. smp_unet, smp_unetplusplus, monai_attunet)')
@click.option('--load_checkpoint', default=None,
              help='[Bool/String] Load model with specific epoch number from a .pth file in the model checkpoints folder')
@click.option('--fine_tune', type=click.BOOL, default=None,
              help='[Bool] With --load_checkpoint: start a new training stage (fine-tuning), so its epochs can be '
                   'told apart from those of the starting model')
@click.option('--classes', type=click.INT, default=None, help='[int] Number of classes/probabilities per pixel')
# processing params
@click.option('--base_hardware', default=None, help='[String] Label for where training runs, saved with the run config')
@click.option('--device', default=None,
              help='[String] Which processor is used [CPU/GPU/MPS/TPU]; GPU uses CUDA, or Apple Silicon if no CUDA')
# training params
@click.option('--epochs', type=click.INT, default=None, help='[int] Number of epochs desired')
@click.option('--seed', type=click.INT, default=None,
              help='[int] Runs with the same seed start from the same weights and see the images in the same order')
@click.option('--lr', type=click.FLOAT, default=None, help='[float] Learning Rate')
@click.option('--save_checkpoint', type=click.BOOL, default=None, help='[Bool] Whether checkpoints are saved')
@click.option('--checkpoint_frequency', type=click.INT, default=None, help='[int] How often checkpoints are saved')
@click.option('--model_cleanup_frequency', type=click.INT, default=None,
              help='[int] How often checkpoints are cleanup during training')
@click.option('--grad_scaler', type=click.BOOL, default=None,
              help='[Bool] Set to true to enable mixed precision gradient scaling (should improve performance)')
@click.option('--base_dir', default=None, help='[Path] Directory for output exports')
@click.option('--optimizer_type', default=None, help='[String] Type of optimizer to be used [adam/rmsprop]')
@click.option('--scheduler_type', default=None,
              help='[String (false for none)] Which scheduler is used during training')
@click.option('--loss', default=None, type=click.STRING,
              help='[String] Components of the Loss function [CrossEntropy/Dice/Both]')
@click.option('--wandb_track', default=None, type=click.BOOL, help='[Bool] Set to false to turn off wandb logging')
# data params
# essential
@click.option('--dir_train_img', type=click.STRING, default=None, help='[Path] Directory of training images')
@click.option('--dir_train_mask', default=None, help='[Path] Directory of training masks')
@click.option('--split_training_dataset', type=click.BOOL, default=None,
              help='[Bool] Turn on training dataset splitting')
@click.option('--dir_val_img', type=click.STRING, default=None, help='[Path] Directory of validation images')
@click.option('--dir_val_mask', type=click.STRING, default=None, help='[Path] Directory of validation masks')
# non-essential
@click.option('--num_workers', type=click.INT, default=None,
              help='[int] How many workers for dataloader simultaneously ,'
                   '(parallel dataloader threads, speed up data processing)')
@click.option('--batch_size', type=click.INT, default=None, help='[int] Batch size for dataloader')
@click.option('--val_percent', '--validation', type=click.INT, default=None,
              help='[int] % of the data that is used as validation (0-100)')
@click.option('--in_channels', type=click.INT, default=None, help='[int] Number of colour channels for model input')
@click.option('--apply_augmentations', type=click.BOOL, default=None,
              help='[Bool] Whether augmentations are applied to training images')
@click.option('--padding', type=click.BOOL, default=None, help='[Bool] Whether padding is applied to training images')
@click.option('--smart_batching', type=click.BOOL, default=None,
              help='[Bool] Batch training images of similar size, and only pad them to the largest of their batch')
def segmentation_network_trainer(parameter_config, user_default_config, **kwargs):
    import toml
    from gelgenie.segmentation.training.environment_setup import get_user_config, \
        cli_sort_and_classify, merge_configs, apply_defaults, environment_checks
    from gelgenie.segmentation.training.core_training import TrainingHandler

    kwargs = {k: v for (k, v) in kwargs.items() if v is not None}  # filters out none values i.e. not specified params
    cli_params = cli_sort_and_classify(kwargs)  # sorts params into their respective config sections

    # priority, lowest to highest: global defaults < user default config < parameter config < CLI options
    user_params = get_user_config(user_default_config) if user_default_config else {}
    file_params = toml.load(parameter_config) if parameter_config else {}
    combined_params = apply_defaults(merge_configs(user_params, file_params, cli_params))

    environment_checks(combined_params)  # checks for any issues/problems
    # TODO: add click command that prints out defaults

    # the trainer saves the settings to the experiment folder (config.toml, or config_from_epoch_<N>.toml)
    main_trainer = TrainingHandler(base_dir=combined_params['base_dir'],
                                   experiment_name=combined_params['experiment_name'],
                                   training_parameters=combined_params['training'],
                                   data_parameters=combined_params['data'],
                                   model_parameters=combined_params['model'],
                                   processing_parameters=combined_params['processing'])
    main_trainer.full_training()


if __name__ == '__main__':
    segmentation_network_trainer(sys.argv[1:])  # for use when debugging with pycharm
