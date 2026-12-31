# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import toml
import os
import copy
from rich import print as rprint

from gelgenie.segmentation.helper_functions.segments import complete_model_config
from gelgenie.segmentation.helper_functions.training_logs import current_metric_name, selection_metric_choices

training_folder = os.path.abspath(os.path.join(__file__, os.path.pardir))
defaults_folder = os.path.join(training_folder, 'config_files', 'defaults')
global_default_config = toml.load(os.path.join(defaults_folder,
                                               'global_defaults.toml'))


# settings with no global default (their absence means something), and the config section they belong to
settings_without_defaults = {'dir_val_img': 'data', 'dir_val_mask': 'data'}

user_default_configs = {'matthew': 'MA_default.toml', 'gertrude': 'GZB_default.toml'}


def get_user_config(user):
    """
    Loads a user's default config from the defaults folder.
    :param user: User name, one of the keys of `user_default_configs`
    :return: Dictionary of training parameters
    """
    if user not in user_default_configs:
        raise RuntimeError(f'User {user} not recognized, available users: {", ".join(user_default_configs)}')
    return toml.load(os.path.join(defaults_folder, user_default_configs[user]))


def cli_sort_and_classify(params):
    """
    Sorts CLI inputs into the config sections they belong to, as laid out in the global defaults.
    :param params: CLI params (no inner dictionaries)
    :return: Parameters dictionary with one sub-dictionary per section, plus any top-level settings
    """
    sorted_params = {}
    for key, val in params.items():
        if key in global_default_config and not isinstance(global_default_config[key], dict):
            sorted_params[key] = val  # top-level setting, e.g. experiment_name or base_dir
            continue
        sections = [root_key for root_key, root_content in global_default_config.items()
                    if isinstance(root_content, dict) and key in root_content]
        if key in settings_without_defaults:
            sections = [settings_without_defaults[key]]
        if not sections:
            raise RuntimeError(f'CLI option {key} does not match any setting in the global defaults.')
        sorted_params.setdefault(sections[0], {})[key] = val
    return sorted_params


def merge_configs(*configs):
    """
    Merges configs key by key, so a later config only overrides the settings it actually contains.
    Nested sections (e.g. [training.scheduler_specs]) are merged the same way.  No input is modified.
    :param configs: Parameter dictionaries, from lowest to highest priority
    :return: New merged parameters dictionary
    """
    merged = {}
    for config in configs:
        for key, val in config.items():
            if key == 'model' and isinstance(val, dict) and isinstance(merged.get(key), dict):
                merged[key] = _merge_model_sections(merged[key], val)
            elif isinstance(val, dict) and isinstance(merged.get(key), dict):
                merged[key] = merge_configs(merged[key], val)
            else:
                merged[key] = copy.deepcopy(val)
    return merged


def _merge_model_sections(lower, higher):
    """
    Merges two [model] sections.  `segments` and `classes` both describe the output channels, so a config that sets
    only one of them replaces both: e.g. segments = ["well"] in a parameter config overrides classes = 3 from a
    user default config, instead of clashing with it.
    """
    lower = dict(lower)
    if 'segments' in higher and 'classes' not in higher:
        lower.pop('classes', None)
    if 'classes' in higher and 'segments' not in higher:
        lower.pop('segments', None)
    return merge_configs(lower, higher)


def _check_defined(params, section=None):
    for key, val in params.items():
        if isinstance(val, dict):
            _check_defined(val, key)
        elif isinstance(val, str) and 'UNDEFINED' in val:
            raise RuntimeError(f'{key} in {section} needs to be defined.' if section else f'{key} needs to be defined.')


def apply_defaults(params):
    """
    Fills in default values for any settings missing from the input dictionary.  Neither the input nor
    the global defaults are modified.
    :param params: Full parameters dictionary
    :return: New parameters dictionary with defaults applied
    """
    new_params = merge_configs(global_default_config, params)
    _check_defined(new_params)
    # segments and classes are filled in from each other and checked (see helper_functions.segments)
    try:
        new_params['model'] = complete_model_config(new_params['model'])
    except ValueError as error:
        raise RuntimeError(str(error)) from None
    # the damper needs one value per class, so its default depends on the number of classes
    new_params['training'].setdefault('class_loss_weight_damper', [1.0] * new_params['model']['classes'])
    return new_params


def environment_checks(params):
    """
    Performs a series of checks to ensure that the parameters are valid and that the environment is set up correctly.
    Parameters are modified in-place.
    :param params: Input parameters dictionary
    :return: None
    """
    if 'dir_train_mask' not in params['data'] or 'dir_train_img' not in params['data']:
        raise RuntimeError('Need to specify training input and mask file paths')

    data = params['data']
    if data['split_training_dataset']:
        if data.get('dir_val_img') or data.get('dir_val_mask'):
            raise RuntimeError('Cannot both request a training dataset split and provide validation image/mask folders')
        data['dir_val_img'], data['dir_val_mask'] = [], []  # the validation set is taken from the training folder
    elif 'dir_val_img' not in data or 'dir_val_mask' not in data:
        # an empty list is allowed, and trains without a validation set
        raise RuntimeError('Need to specify validation input/mask folders or enable training dataset split')

    damper = params['training']['class_loss_weight_damper']
    if len(damper) != params['model']['classes']:
        raise RuntimeError(f'class_loss_weight_damper has {len(damper)} values, but the model has '
                           f'{params["model"]["classes"]} classes: give one value per class.')

    seed = params['training']['seed']
    if seed is not False and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32):
        raise RuntimeError(f'seed must be a whole number from 0 to 2^32 - 1, or false for a different run each time, got {seed}.')

    metric, choices = params['training']['selection_metric'], selection_metric_choices(params['model']['segments'])
    if current_metric_name(metric) not in choices:
        raise RuntimeError(f'selection_metric {metric} not recognised, choose one of: {", ".join(choices)}')

    # the device is picked when training starts (devices.select_device), with a fallback if it is unavailable

    if params['data']['padding'] is False and int(params['data']['batch_size']) != 1:
        rprint(
            f'[bold magenta]Image padding normalisation switched off but batch_size set to {params["data"]["batch_size"]}, now set to 1[/bold magenta]')
        params['data']['batch_size'] = 1

    if (params['model']['model_name'] == 'UNetPlusPlus' or params['model']['model_name'] == 'UNet') and \
            params['data']['padding'] is False:
        rprint(f'[bold magenta]The SMP Model {params["model"]["model_name"]} is being used but padding is turned off,\n'
               f'consider turning it on if image size error occurs[/bold magenta]')
