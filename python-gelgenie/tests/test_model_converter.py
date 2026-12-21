# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Converting a two-class checkpoint into a starting point for a three-class model."""

import pytest
import torch
from click.testing import CliRunner

from gelgenie.segmentation.helper_functions.two_three_class_model_converter import convert_checkpoint, main
from gelgenie.segmentation.networks import model_configure

UNET = dict(model_name='smp_unet', encoder_name='resnet18', in_channels=1)


@pytest.fixture
def two_class_checkpoint(tmp_path):
    net, _, _ = model_configure(classes=2, **UNET)
    path = tmp_path / 'checkpoint_epoch_7.pth'
    torch.save({'network': net.state_dict(), 'optimizer': {}, 'scheduler': {}, 'epoch': 7}, path)
    return path, net.state_dict()


def test_everything_but_the_segmentation_head_is_copied(two_class_checkpoint, tmp_path):
    path, old = two_class_checkpoint
    copied, initialised = convert_checkpoint(path, tmp_path / 'new.pth')
    assert initialised and all('segmentation_head' in name for name in initialised)
    new = torch.load(tmp_path / 'new.pth')
    assert set(new) == {'network', 'epoch', 'segments'}
    assert new['epoch'] == 7 and new['segments'] == ['band', 'well']
    assert all(torch.equal(new['network'][name], old[name]) for name in copied)
    model_configure(classes=3, **UNET)[0].load_state_dict(new['network'])  # strict: every layer is there and fits


def test_without_output_nothing_is_saved(two_class_checkpoint, tmp_path):
    before = set(tmp_path.iterdir())
    result = CliRunner().invoke(main, ['--checkpoint', str(two_class_checkpoint[0])])
    assert result.exit_code == 0, result.output
    assert 'segmentation_head' in result.output
    assert set(tmp_path.iterdir()) == before


def test_the_original_checkpoint_is_never_overwritten(two_class_checkpoint):
    path, _ = two_class_checkpoint
    before = path.read_bytes()
    result = CliRunner().invoke(main, ['--checkpoint', str(path), '--output', str(path)])
    assert result.exit_code == 1 and 'overwrite' in result.output
    assert path.read_bytes() == before


@pytest.mark.slow
def test_training_starts_from_a_converted_checkpoint(two_class_checkpoint, make_gel_set, tmp_path):
    from test_training import make_trainer
    checkpoints = tmp_path / 'runs' / 'run' / 'checkpoints'
    checkpoints.mkdir(parents=True)
    convert_checkpoint(two_class_checkpoint[0], checkpoints / 'checkpoint_epoch_7.pth')
    converted = torch.load(checkpoints / 'checkpoint_epoch_7.pth')['network']

    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', load_checkpoint=7, epochs=8, fine_tune=True,
                           model=UNET, lr=3e-4, scheduler_type='CosineAnnealingWarmRestarts', scheduler_specs={'restart_period': 5})
    assert all(torch.equal(value.cpu(), converted[name]) for name, value in trainer.net.state_dict().items())
    assert (trainer.stage, trainer.current_epoch) == (1, 8)
    assert trainer.optimizer.param_groups[0]['lr'] == 3e-4 and trainer.scheduler.T_0 == 5  # from the config
    trainer.full_training()
    assert (checkpoints / 'checkpoint_epoch_8.pth').exists()
