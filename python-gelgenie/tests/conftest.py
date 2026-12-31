# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the GelGenie test suite.

Ground rules (see tests/README.md):
- Tests only ever write inside pytest's tmp_path, and every test runs with tmp_path as the working directory.
- Never import or run modules wholesale: several scripts in the repo move or overwrite files when imported.
- Tests describe correct behaviour. Known bugs are not marked or skipped: a failing test is the bug report.
"""

import copy
import os

os.environ.setdefault('MPLBACKEND', 'Agg')  # no GUI windows, works on headless CI

import numpy as np
import pytest
import tifffile
import toml
import torch
import torch.nn as nn

# Pixel intensities (as a fraction of the dtype maximum) for each class in synthetic gels.
# ThresholdModel inverts this mapping, so it acts as a 'perfect' segmentation model.
CLASS_INTENSITY = {0: 0.12, 1: 0.6, 2: 0.9}
THRESHOLDS = (0.35, 0.75)


def synthetic_mask(shape=(96, 128), num_classes=3, wells=True):
    """Mask with three lanes: a well at the top (class 2, if requested) and two bands (class 1) per lane."""
    mask = np.zeros(shape, dtype=np.uint8)
    h, w = shape
    lane_width = w // 6
    for lane in range(3):
        x0 = lane_width // 2 + lane * 2 * lane_width
        if num_classes >= 3 and wells:
            mask[h // 12:h // 12 + 4, x0:x0 + lane_width] = 2
        for frac in (0.4, 0.7):
            y0 = int(h * frac) + lane * 2
            mask[y0:y0 + 5, x0:x0 + lane_width] = 1
    return mask


def image_from_mask(mask, dtype=np.uint8, noise=0.0, seed=0):
    """Grey levels per class from CLASS_INTENSITY. Noise (std, as a fraction of the dtype maximum) stays well
    within the ThresholdModel margins, but gives classical methods the spread of grey levels real gels have."""
    max_val = np.iinfo(dtype).max
    image = np.zeros(mask.shape, dtype=np.float64)
    for cls, frac in CLASS_INTENSITY.items():
        image[mask == cls] = frac
    if noise:
        image += np.clip(np.random.default_rng(seed).normal(0, noise, mask.shape), -0.1, 0.1)
    return (np.clip(image, 0, 1) * max_val).round().astype(dtype)


@pytest.fixture
def make_gel_set(tmp_path):
    """Factory writing a folder of synthetic gel images and matching masks. Returns (image_dir, mask_dir, names)."""

    def _make(name='set', n=2, num_classes=3, shapes=None, dtype=np.uint8, wells=True, noise=0.0, band_only=0):
        # the first band_only gels have visible wells, but masks with only their bands (B_<name>)
        image_dir, mask_dir = tmp_path / name / 'images', tmp_path / name / 'masks'
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        shapes = shapes or [(96, 128)] * n
        names = []
        for i, shape in enumerate(shapes):
            mask = synthetic_mask(shape, num_classes, wells)
            gel_name = f'{name}_gel_{i}'
            tifffile.imwrite(image_dir / f'{gel_name}.tif', image_from_mask(mask, dtype, noise, seed=i))
            if i < band_only:
                tifffile.imwrite(mask_dir / f'B_{gel_name}.tif', synthetic_mask(shape, num_classes, wells=False))
            else:
                tifffile.imwrite(mask_dir / f'{gel_name}.tif', mask)
            names.append(gel_name)
        return image_dir, mask_dir, names

    return _make


class ThresholdModel(nn.Module):
    """Stand-in segmentation model that recovers synthetic masks exactly by thresholding intensity."""

    def __init__(self, n_classes=3):
        super().__init__()
        self.n_classes = n_classes
        self.n_channels = 1

    def forward(self, x):
        fg = (x > THRESHOLDS[0]).float()
        if self.n_classes == 2:
            channels = [1 - fg, fg]
        else:
            well = (x > THRESHOLDS[1]).float()
            channels = [1 - fg, fg - well, well]
        return torch.cat(channels, dim=1) * 10.0


@pytest.fixture
def make_experiment(tmp_path):
    """Factory writing a training experiment folder (config.toml, checkpoints/, training_logs/) for a model."""
    from gelgenie.segmentation.networks import model_configure
    import pandas as pd

    def _make(model_config, epochs=(1,), dice_scores=None, name='experiment', log_files=None, fill=None):
        folder = tmp_path / name
        (folder / 'checkpoints').mkdir(parents=True)
        (folder / 'training_logs').mkdir()
        with open(folder / 'config.toml', 'w') as f:
            toml.dump({'model': model_config}, f)
        nets = {}
        for epoch in epochs:
            net, _, _ = model_configure(**copy.deepcopy(model_config))
            if fill is not None:  # makes checkpoints from different epochs distinguishable
                with torch.no_grad():
                    for p in net.parameters():
                        p.fill_(fill(epoch))
            torch.save({'network': net.state_dict(), 'epoch': epoch},
                       folder / 'checkpoints' / f'checkpoint_epoch_{epoch}.pth')
            nets[epoch] = net
        log_files = log_files or {'training_stats.csv': list(epochs)}
        for file_name, file_epochs in log_files.items():
            scores = [dice_scores[e] if dice_scores else 0.5 for e in file_epochs]
            pd.DataFrame({'Epoch': file_epochs, 'Dice Score': scores}).to_csv(
                folder / 'training_logs' / file_name, index=False)
        return folder, nets

    return _make


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Run every test inside its tmp_path and restore the global training defaults afterwards."""
    monkeypatch.chdir(tmp_path)
    from gelgenie.segmentation.training import environment_setup
    monkeypatch.setattr(environment_setup, 'global_default_config',
                        copy.deepcopy(environment_setup.global_default_config))
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def pytest_addoption(parser):
    group = parser.getgroup('gelgenie', 'Real-model checks (tests/test_real_model.py)')
    group.addoption('--model-dir', help='trained experiment folder (config.toml, checkpoints/, training_logs/)')
    group.addoption('--data-dir', help='folder with test_images/ and test_masks/, e.g. .../matthew_gels')
    group.addoption('--min-dice', type=float, default=0.8, help='minimum mean band Dice (default 0.8)')
