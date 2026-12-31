# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading training logs (old and new column names, stages) and choosing the checkpoint epoch ('best' rules)."""

import numpy as np
import pandas as pd
import pytest
import toml
import torch
import torch.nn.functional as F

from gelgenie.segmentation.helper_functions.training_logs import load_training_logs, select_epoch
from gelgenie.segmentation.metrics.validation_dice import validation_dice_scores


def write_experiment(folder, logs, checkpoints):
    """logs: {file name: DataFrame}; checkpoints: epochs with an (empty) checkpoint file."""
    (folder / 'training_logs').mkdir(parents=True)
    (folder / 'checkpoints').mkdir()
    for name, table in logs.items():
        table.to_csv(folder / 'training_logs' / name, index=False)
    for epoch in checkpoints:
        (folder / 'checkpoints' / f'checkpoint_epoch_{epoch}.pth').touch()
    return folder


def test_old_column_names_are_translated(tmp_path):
    old = pd.DataFrame({'Epoch': [1, 2], 'Dice Score': [0.4, 0.6], 'Class 1 (Bands) Validation Dice score': [0.5, 0.7],
                        'Foreground Validation Dice score mean': [0.4, 0.6]})
    logs = load_training_logs(write_experiment(tmp_path / 'exp', {'training_stats.csv': old}, []))
    assert logs['Mean Band-Well Dice Score'].tolist() == [0.4, 0.6]
    assert logs['Band Dice Score'].tolist() == [0.5, 0.7]
    assert 'Foreground Validation Dice score mean' not in logs
    assert logs['Stage'].tolist() == [0, 0]  # older logs have no stages


def test_an_epoch_logged_twice_keeps_the_latest_session(tmp_path):
    first = pd.DataFrame({'Epoch': [1, 2, 3], 'Dice Score': [0.1, 0.2, 0.3]})
    rerun = pd.DataFrame({'Epoch': [3, 4], 'Dice Score': [0.9, 0.4]})  # resumed from epoch 2
    folder = write_experiment(tmp_path / 'exp', {'training_stats.csv': first,
                                                 'training_stats_resumed_from_2_20260101_120000.csv': rerun}, [])
    logs = load_training_logs(folder)
    assert logs['Epoch'].tolist() == [1, 2, 3, 4]
    assert logs.loc[logs['Epoch'] == 3, 'Mean Band-Well Dice Score'].item() == 0.9


def test_best_ignores_epochs_without_a_checkpoint(tmp_path):
    # like the 2024 fine-tuned model: its log carries the parent's rows, whose best checkpoint is not in this folder
    log = pd.DataFrame({'Epoch': range(1, 7), 'Dice Score': [0.1, 0.2, 0.9, 0.3, 0.5, 0.4]})
    folder = write_experiment(tmp_path / 'exp', {'training_stats.csv': log}, checkpoints=[5, 6])
    assert select_epoch(folder, 'best') == 5


def test_best_from_an_epoch_on(tmp_path):
    log = pd.DataFrame({'Epoch': range(1, 7), 'Dice Score': [0.1, 0.2, 0.9, 0.3, 0.5, 0.4]})
    folder = write_experiment(tmp_path / 'exp', {'training_stats.csv': log}, checkpoints=range(1, 7))
    assert select_epoch(folder, 'best') == 3
    assert select_epoch(folder, 'best_from_4') == 5


def test_best_only_considers_the_latest_fine_tuning_round(tmp_path):
    first = pd.DataFrame({'Epoch': [1, 2], 'Mean Band-Well Dice Score': [0.5, 0.9], 'Stage': [0, 0]})
    fine_tune = pd.DataFrame({'Epoch': [3, 4], 'Mean Band-Well Dice Score': [0.7, 0.6], 'Stage': [1, 1]})
    folder = write_experiment(tmp_path / 'exp', {
        'training_stats.csv': first, 'training_stats_fine_tune_1_from_2_20260101_120000.csv': fine_tune},
        checkpoints=[1, 2, 3, 4])
    assert select_epoch(folder, 'best') == 3
    assert select_epoch(folder, 'best_all_stages') == 2


MACRO = {'selection_metric': 'Macro Foreground Dice Score'}


@pytest.mark.parametrize('configs, resumed_from, best', [
    ({}, [], 1), ({'config.toml': {}}, [], 1),  # experiments from before the setting existed
    ({'config.toml': MACRO}, [], 2),
    # the latest session decides, even if it went back to an earlier checkpoint
    ({'config.toml': {}, 'config_from_epoch_2.toml': {}, 'config_from_epoch_1.toml': MACRO}, [2, 1], 2)])
def test_best_follows_the_selection_metric_of_the_config(tmp_path, configs, resumed_from, best):
    log = pd.DataFrame({'Epoch': [1, 2, 3], 'Mean Band-Well Dice Score': [0.9, 0.5, 0.6],
                        'Macro Foreground Dice Score': [np.nan, 0.8, 0.7]})
    sessions = {f'training_stats_resumed_from_{epoch}_20270101_12000{i}.csv': log for i, epoch in enumerate(resumed_from)}
    folder = write_experiment(tmp_path / 'exp', {'training_stats.csv': log, **sessions}, checkpoints=[1, 2, 3])
    for name, training in configs.items():
        (folder / name).write_text(toml.dumps({'training': training}))
    assert select_epoch(folder, 'best') == select_epoch(folder, 'best_all_stages') == best
    assert select_epoch(folder, 'best_from_3') == 3


def test_unknown_epoch_option_raises(tmp_path):
    folder = write_experiment(tmp_path / 'exp', {'training_stats.csv': pd.DataFrame({'Epoch': [1], 'Dice Score': [1]})},
                              [1])
    assert select_epoch(folder, '12') == 12
    with pytest.raises(ValueError):
        select_epoch(folder, 'latest')


def old_log_dice(pred, true, eps=1e-6):
    """The 'Dice Score' of older training logs, written out by hand: per image and class (2|A∩B| + eps) /
    (|A| + |B| + eps), averaged over images, then over classes."""
    per_class = []
    for c in range(pred.shape[1]):
        per_image = [(2 * (p[c] * t[c]).sum() + eps) / (p[c].sum() + t[c].sum() + eps) for p, t in zip(pred, true)]
        per_class.append(np.mean([v.item() for v in per_image]))
    return np.mean(per_class)


def test_validation_dice_matches_the_older_training_metric():
    """'Mean Band-Well Dice Score' must equal the old 'Dice Score', so old and new log rows can be compared."""
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 3, 16, 20, generator=generator)
    masks = torch.randint(0, 3, (3, 16, 20), generator=generator)
    masks[1][masks[1] == 2] = 0  # an image without wells
    logits[1, 2] = -10  # ...and no predicted wells either: Dice 1 for that class
    scores = validation_dice_scores(logits, masks)

    pred = F.one_hot(logits.argmax(1), 3).permute(0, 3, 1, 2).float()
    true = F.one_hot(masks, 3).permute(0, 3, 1, 2).float()
    assert scores['Mean Band-Well Dice Score'].item() == pytest.approx(
        old_log_dice(pred[:, 1:], true[:, 1:]), abs=1e-6)
    assert scores['Band Dice Score'].item() == pytest.approx(
        old_log_dice(pred[:, 1:2], true[:, 1:2]), abs=1e-6)
    merged_pred, merged_true = (logits.argmax(1) > 0).float(), (masks > 0).float()
    expected = np.mean([(2 * (p * t).sum() / (p.sum() + t.sum())).item() for p, t in zip(merged_pred, merged_true)])
    assert scores['Merged Foreground Dice Score'].item() == pytest.approx(expected, abs=1e-5)


def test_two_class_dice_scores_are_all_the_band_dice():
    logits = torch.randn(2, 2, 8, 8, generator=torch.Generator().manual_seed(1))
    masks = torch.randint(0, 2, (2, 8, 8), generator=torch.Generator().manual_seed(2))
    scores = validation_dice_scores(logits, masks)
    assert 'Well Dice Score' not in scores
    assert scores['Mean Band-Well Dice Score'] == pytest.approx(scores['Band Dice Score'].item())
    assert scores['Merged Foreground Dice Score'] == pytest.approx(scores['Band Dice Score'].item())


def test_well_only_dice_scores_are_named_after_wells():
    logits = torch.randn(2, 2, 8, 8, generator=torch.Generator().manual_seed(3))
    masks = torch.randint(0, 2, (2, 8, 8), generator=torch.Generator().manual_seed(4))
    scores = validation_dice_scores(logits, masks, segments=['well'])
    assert 'Band Dice Score' not in scores
    assert scores['Mean Band-Well Dice Score'] == pytest.approx(scores['Well Dice Score'].item())
