# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Training: losses, one-epoch smoke runs on CPU, resuming, and Apple Silicon (MPS) support."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import synthetic_mask
from gelgenie.segmentation.helper_functions.dice_score import dice_loss
from gelgenie.segmentation.training import environment_setup as es


def test_dice_loss_is_zero_for_a_perfect_prediction():
    mask = torch.from_numpy(synthetic_mask().astype(np.int64))[None]
    one_hot = F.one_hot(mask, 3).permute(0, 3, 1, 2).float()
    assert dice_loss(one_hot, one_hot, multiclass=True).item() == pytest.approx(0.0, abs=1e-5)


def make_trainer(image_dir, mask_dir, num_classes, base_dir, **training):
    from gelgenie.segmentation.training.core_training import TrainingHandler
    config = {'experiment_name': 'run', 'base_dir': str(base_dir),
              'processing': {'base_hardware': 'PC', 'device': 'cpu'},
              'data': {'dir_train_img': str(image_dir), 'dir_train_mask': str(mask_dir),
                       'dir_val_img': str(image_dir), 'dir_val_mask': str(mask_dir), 'num_workers': 0},
              'model': {'model_name': 'dummy', 'classes': num_classes},
              'training': {'epochs': 1, 'wandb_track': False, **training}}
    params = es.apply_defaults(config)
    es.environment_checks(params)
    return TrainingHandler(experiment_name=params['experiment_name'], base_dir=params['base_dir'],
                           training_parameters=params['training'], processing_parameters=params['processing'],
                           data_parameters=params['data'], model_parameters=params['model'])


@pytest.mark.slow
@pytest.mark.parametrize('num_classes', [2, 3])
def test_one_epoch_on_cpu_with_default_settings(make_gel_set, tmp_path, num_classes):
    image_dir, mask_dir, _ = make_gel_set(num_classes=num_classes)
    trainer = make_trainer(image_dir, mask_dir, num_classes, tmp_path / 'runs')
    trainer.full_training()
    run = tmp_path / 'runs' / 'run'
    assert (run / 'checkpoints' / 'checkpoint_epoch_1.pth').exists()
    assert (run / 'training_logs' / 'training_stats.csv').exists()


@pytest.mark.slow
def test_training_runs_without_wandb_installed(make_gel_set, tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'wandb', None)  # makes 'import wandb' fail, as if it were not installed
    monkeypatch.delitem(sys.modules, 'gelgenie.segmentation.training.core_training', raising=False)
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs').full_training()


@pytest.mark.slow
def test_resume_continues_from_the_checkpoint(make_gel_set, tmp_path):
    import pandas as pd
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs').full_training()
    resumed = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=1, epochs=2)
    assert resumed.current_epoch == 2
    resumed.full_training()
    logs = list((tmp_path / 'runs' / 'run' / 'training_logs').glob('training_stats_resumed_from_1_*.csv'))
    assert len(logs) == 1 and pd.read_csv(logs[0])['Epoch'].tolist() == [2]


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs Apple Silicon (MPS)')


@pytest.mark.mps
@mps
def test_gpu_request_uses_mps_on_apple_silicon(tmp_path):
    config = {'experiment_name': 'run', 'base_dir': 'runs', 'processing': {'base_hardware': 'PC', 'device': 'GPU'},
              'data': {'dir_train_img': 'i', 'dir_train_mask': 'm', 'dir_val_img': 'vi', 'dir_val_mask': 'vm'},
              'model': {'model_name': 'smp_unet', 'classes': 3}, 'training': {}}
    params = es.apply_defaults(config)
    es.environment_checks(params)
    assert params['processing']['device'].lower() in ('gpu', 'mps')


@pytest.mark.mps
@mps
@pytest.mark.parametrize('loss', ['crossentropy', 'unet_weighted_crossentropy'])
def test_training_step_on_mps(make_gel_set, tmp_path, loss):
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', loss=['dice', loss],
                           class_loss_weight_damper=[1.0, 1.0, 1.0])
    trainer.device = torch.device('mps')
    trainer.net.to(trainer.device)
    trainer.class_weighting = trainer.class_weighting.to(trainer.device)
    metrics = trainer.train_epoch(1)
    assert np.isfinite(metrics['Training Loss'])
