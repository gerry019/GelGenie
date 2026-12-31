# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Training configuration: shipped configs, defaults and the CLI > config file > defaults priority order."""

from pathlib import Path

import pytest
import toml

from gelgenie.segmentation.networks import available_models
from gelgenie.segmentation.training import environment_setup as es

CONFIG_DIR = Path(es.training_folder) / 'config_files'
SHIPPED_CONFIGS = sorted((CONFIG_DIR / 'specific_models').glob('**/*.toml'))


def minimal_config(**training):
    return {'experiment_name': 'test', 'base_dir': 'runs',
            'processing': {'base_hardware': 'PC', 'device': 'cpu'},
            'data': {'dir_train_img': 'i', 'dir_train_mask': 'm', 'dir_val_img': 'vi', 'dir_val_mask': 'vm'},
            'model': {'model_name': 'smp_unet', 'classes': 3},
            'training': dict(training)}


@pytest.mark.parametrize('path', SHIPPED_CONFIGS, ids=lambda p: p.stem)
def test_shipped_config_is_complete_and_valid(path):
    params = es.apply_defaults(toml.load(path))
    es.environment_checks(params)
    assert params['model']['model_name'] in available_models
    for section in ('data', 'model'):  # catches misspelt settings
        known = {*es.global_default_config[section], 'dir_val_img', 'dir_val_mask', 'segments', 'encoder_name'}
        assert set(params[section]) <= known


@pytest.mark.parametrize('user', sorted(es.user_default_configs))
def test_user_default_config_uses_a_registered_model(user):
    assert es.get_user_config(user)['model']['model_name'] in available_models


@pytest.mark.parametrize('user', sorted(es.user_default_configs))
def test_user_default_config_is_complete_and_valid(user):
    params = es.apply_defaults(es.get_user_config(user))
    es.environment_checks(params)
    no_global_default = ('class_loss_weight_damper', 'scheduler_specs')
    for key in params['training']:  # catches misspelt or outdated settings
        assert key in es.global_default_config['training'] or key in no_global_default, key


def test_undefined_required_values_raise():
    config = minimal_config()
    del config['data']['dir_train_img']
    with pytest.raises(RuntimeError, match='dir_train_img'):
        es.apply_defaults(config)


def test_config_file_values_override_defaults():
    params = es.apply_defaults(minimal_config(epochs=600, optimizer_type='rmsprop'))
    assert params['training']['epochs'] == 600
    assert params['training']['optimizer_type'] == 'rmsprop'
    assert params['training']['lr'] == es.global_default_config['training']['lr']


def test_cli_option_overrides_only_that_value():
    cli_params = es.cli_sort_and_classify({'lr': 1e-3})
    # mirrors routine_training.segmentation_network_trainer
    params = es.apply_defaults(es.merge_configs(minimal_config(epochs=600, optimizer_type='rmsprop'), cli_params))
    assert params['training']['lr'] == 1e-3
    assert params['training']['epochs'] == 600
    assert params['training']['optimizer_type'] == 'rmsprop'


@pytest.mark.parametrize('option, section', [
    ('lr', 'training'),
    ('model_cleanup_frequency', 'training'),
    ('val_percent', 'data'),  # --validation is kept as an alias
])
def test_cli_options_reach_their_section(option, section):
    assert option in es.cli_sort_and_classify({option: 1}).get(section, {})


def test_every_cli_option_has_a_config_section():
    from gelgenie.segmentation.routine_training import segmentation_network_trainer
    options = [p.name for p in segmentation_network_trainer.params
               if p.name not in ('parameter_config', 'user_default_config')]
    es.cli_sort_and_classify({option: 1 for option in options})  # raises if an option matches no setting


def test_unknown_cli_option_raises():
    with pytest.raises(RuntimeError, match='not_a_setting'):
        es.cli_sort_and_classify({'not_a_setting': 1})


def test_merge_configs_merges_nested_sections_key_by_key():
    low = {'training': {'lr': 1, 'scheduler_specs': {'restart_period': 100, 't_mult': 2}}}
    high = {'training': {'scheduler_specs': {'restart_period': 50}}}
    merged = es.merge_configs(low, high)
    assert merged['training'] == {'lr': 1, 'scheduler_specs': {'restart_period': 50, 't_mult': 2}}
    assert low['training']['scheduler_specs']['restart_period'] == 100  # inputs are not modified


def test_apply_defaults_leaves_global_defaults_unchanged():
    before = toml.dumps(es.global_default_config)
    es.apply_defaults(minimal_config(epochs=600))
    assert toml.dumps(es.global_default_config) == before


def test_defaults_cover_every_training_setting_the_trainer_reads():
    training = es.global_default_config['training']
    for key in ('model_cleanup_frequency', 'model_cleanup_metric', 'checkpoint_frequency', 'restart_wandb'):
        assert key in training, key


def test_padding_off_forces_batch_size_of_one():
    config = minimal_config()
    config['data'].update(padding=False, batch_size=4)
    params = es.apply_defaults(config)
    es.environment_checks(params)
    assert params['data']['batch_size'] == 1


def test_split_training_dataset_can_be_enabled():
    config = minimal_config()
    del config['data']['dir_val_img'], config['data']['dir_val_mask']
    config['data']['split_training_dataset'] = True
    es.environment_checks(es.apply_defaults(config))


@pytest.mark.parametrize('classes', [2, 3])
def test_class_loss_weight_damper_defaults_to_one_value_per_class(classes):
    config = minimal_config()
    config['model']['classes'] = classes
    params = es.apply_defaults(config)
    es.environment_checks(params)
    assert params['training']['class_loss_weight_damper'] == [1.0] * classes


def test_class_loss_weight_damper_of_the_wrong_length_raises():
    params = es.apply_defaults(minimal_config(class_loss_weight_damper=[1.0, 0.5]))  # 3-class model
    with pytest.raises(RuntimeError, match='class_loss_weight_damper'):
        es.environment_checks(params)


@pytest.mark.parametrize('seed', [False, 0, 42])
def test_valid_seeds(seed):
    es.environment_checks(es.apply_defaults(minimal_config(seed=seed)))


@pytest.mark.parametrize('seed', [True, -1, 1.5, '42', 2 ** 32])
def test_invalid_seed_raises(seed):
    with pytest.raises(RuntimeError, match='seed'):
        es.environment_checks(es.apply_defaults(minimal_config(seed=seed)))


def test_mask_comparison_configs_only_differ_in_their_training_masks():
    old, new = (toml.load(CONFIG_DIR / 'specific_models' / 'three_class_2027' / f'c2027_{masks}_masks_percentile_groupnorm.toml')
                for masks in ('old', 'v2'))
    assert old['training']['seed'] is not False
    assert old['training']['selection_metric'] == old['training']['model_cleanup_metric'] == 'Macro Foreground Dice Score'
    for config in (old, new):
        del config['experiment_name'], config['data']['dir_train_mask']
    assert old == new


def test_segments_set_the_number_of_classes():
    params = es.apply_defaults({'experiment_name': 'x', 'base_dir': 'y',
                                'data': {'dir_train_img': 'a', 'dir_train_mask': 'b'},
                                'model': {'model_name': 'dummy', 'segments': ['band', 'well']}})
    assert params['model']['classes'] == 3
    assert params['training']['class_loss_weight_damper'] == [1.0, 1.0, 1.0]


def test_old_configs_get_segments_from_the_number_of_classes():
    for classes, segments in ((2, ['band']), (3, ['band', 'well'])):
        params = es.apply_defaults({'experiment_name': 'x', 'base_dir': 'y',
                                    'data': {'dir_train_img': 'a', 'dir_train_mask': 'b'},
                                    'model': {'model_name': 'dummy', 'classes': classes}})
        assert params['model']['segments'] == segments


def test_segments_in_a_later_config_replace_classes_from_an_earlier_one():
    merged = es.merge_configs({'model': {'model_name': 'dummy', 'classes': 3}}, {'model': {'segments': ['well']}})
    params = es.apply_defaults({'experiment_name': 'x', 'base_dir': 'y',
                                'data': {'dir_train_img': 'a', 'dir_train_mask': 'b'}, **merged})
    assert params['model']['segments'] == ['well'] and params['model']['classes'] == 2


@pytest.mark.parametrize('model, message', [({'classes': 3, 'segments': ['well']}, 'output channels'),
                                            ({'segments': ['bands']}, 'Unknown segment'),
                                            ({'segments': ['band', 'band']}, 'each class once'),
                                            ({'classes': 4}, 'segments')])
def test_inconsistent_segments_raise(model, message):
    with pytest.raises(RuntimeError, match=message):
        es.apply_defaults({'experiment_name': 'x', 'base_dir': 'y', 'data': {'dir_train_img': 'a', 'dir_train_mask': 'b'},
                           'model': {'model_name': 'dummy', **model}})
