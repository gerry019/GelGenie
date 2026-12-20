# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks against a real trained model and real labelled gels. Skipped unless both are configured:

    GELGENIE_TEST_MODEL_DIR   experiment folder (config.toml, checkpoints/, training_logs/)
    GELGENIE_TEST_DATA_DIR    folder containing test_images/ and test_masks/ (e.g. .../zenodo_oct_2026/matthew_gels)
    GELGENIE_TEST_MIN_DICE    optional, minimum mean band Dice (default 0.8)

The model and data are only read; all outputs go to pytest's tmp_path.
"""

import os
from pathlib import Path

import pandas as pd
import pytest
import toml

from gelgenie.segmentation.evaluation import model_eval_load
from gelgenie.segmentation.evaluation.core_functions import segment_and_quantitate

MODEL_DIR = os.environ.get('GELGENIE_TEST_MODEL_DIR')
DATA_DIR = os.environ.get('GELGENIE_TEST_DATA_DIR')

pytestmark = [
    pytest.mark.needs_data,
    pytest.mark.skipif(not (MODEL_DIR and DATA_DIR),
                       reason='set GELGENIE_TEST_MODEL_DIR and GELGENIE_TEST_DATA_DIR to run'),
]


def test_best_epoch_checkpoint_exists_and_loads():
    model = model_eval_load(MODEL_DIR, 'best')
    classes = toml.load(Path(MODEL_DIR) / 'config.toml')['model']['classes']
    assert model.n_classes == classes


@pytest.mark.slow
def test_band_dice_on_labelled_test_gels(tmp_path):
    classes = toml.load(Path(MODEL_DIR) / 'config.toml')['model']['classes']
    model = model_eval_load(MODEL_DIR, 'best')
    output = tmp_path / 'out'
    segment_and_quantitate([model], ['model'], str(Path(DATA_DIR) / 'test_images'),
                           str(Path(DATA_DIR) / 'test_masks'), str(output), num_classes=classes)
    table = pd.read_csv(output / 'metrics' / 'Band Dice Score.csv', index_col='Image')
    assert table.loc['mean', 'model'] >= float(os.environ.get('GELGENIE_TEST_MIN_DICE', 0.8))
