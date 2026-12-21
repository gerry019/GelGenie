# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks against a real trained model and real labelled gels. Skipped unless both are given:

    pytest tests/test_real_model.py --model-dir /path/to/experiment --data-dir /path/to/matthew_gels

The model and data are only read; all outputs go to pytest's tmp_path.
"""

from pathlib import Path

import pandas as pd
import pytest
import toml

from gelgenie.segmentation.evaluation import model_eval_load
from gelgenie.segmentation.evaluation.core_functions import evaluate
from gelgenie.segmentation.evaluation.models import load_model
from gelgenie.segmentation.evaluation.test_sets import gel_sets_from_folders

pytestmark = pytest.mark.needs_data


@pytest.fixture
def real_paths(request):
    model_dir, data_dir = request.config.getoption('--model-dir'), request.config.getoption('--data-dir')
    if not (model_dir and data_dir):
        pytest.skip('pass --model-dir and --data-dir to run')
    return Path(model_dir), Path(data_dir)


def test_best_epoch_checkpoint_exists_and_loads(real_paths):
    model_dir, _ = real_paths
    model = model_eval_load(str(model_dir), 'best')
    assert model.n_classes == len(model.segments) + 1
    assert model.n_classes == toml.load(model_dir / 'config.toml')['model']['classes']


@pytest.mark.slow
def test_band_dice_on_labelled_test_gels(real_paths, request, tmp_path):
    model_dir, data_dir = real_paths
    output = tmp_path / 'out'
    gels = gel_sets_from_folders(str(data_dir / 'test_images'), str(data_dir / 'test_masks'))
    evaluate([load_model(str(model_dir), 'best', label='model')], gels, str(output))
    summary = pd.read_csv(output / 'metrics' / 'band' / 'summary.csv').set_index(['method', 'metric'])
    assert summary.loc[('model', 'dice'), 'mean'] >= request.config.getoption('--min-dice')
