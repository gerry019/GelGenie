# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Reading training logs (training_logs/training_stats*.csv) and choosing which checkpoint epoch to use.

A training folder can hold several log files: one per training session (the first run, each resume and each
fine-tuning round).  Every row is one epoch.  Since late 2026 each row also has a 'Stage' column: 0 for the first
training run and 1, 2, ... for each fine-tuning round, so the epochs of a fine-tuned model can be told apart from
those of the model it started from.  Older logs have no 'Stage' column and are read as stage 0.
"""

import glob
import os
import re
from os.path import join

import pandas as pd
import toml

MEAN_BAND_WELL_DICE = 'Mean Band-Well Dice Score'  # picks the best epoch, unless the config has another selection_metric
MACRO_FOREGROUND_DICE = 'Macro Foreground Dice Score'  # the same calculation as in evaluation (segmentation_metrics.macro_dice)
MERGED_FOREGROUND_DICE = 'Merged Foreground Dice Score'
CLASS_DICE_NAMES = {1: 'Band Dice Score', 2: 'Well Dice Score'}  # other classes: 'Class <index> Dice Score'

# column names used in logs written before late 2026, and what they are called now
LEGACY_COLUMNS = {
    'Dice Score': MEAN_BAND_WELL_DICE,  # was the mean of the per-class foreground Dice, i.e. Mean Band-Well Dice
    'Class 1 (Bands) Validation Dice score': CLASS_DICE_NAMES[1],
    'Class 2 (Wells) Validation Dice score': CLASS_DICE_NAMES[2],
}
# legacy columns that only duplicated another one
LEGACY_DUPLICATES = ['Foreground Validation Dice score mean']  # 0.5 * (band + well): the same as 'Dice Score'


SEGMENT_DICE_NAMES = {'band': CLASS_DICE_NAMES[1], 'well': CLASS_DICE_NAMES[2]}


def class_dice_name(segment):
    """Log column of a class's validation Dice: segment is a name ('band', 'well') or a shared class index."""
    if isinstance(segment, str):
        return SEGMENT_DICE_NAMES[segment]
    return CLASS_DICE_NAMES.get(segment, f'Class {segment} Dice Score')


def macro_dice_name(name):
    """Log column of a macro Dice (see segmentation_metrics.macro_dice): name is 'band', 'well' or 'foreground'."""
    return f'Macro {name.capitalize()} Dice Score'


def darkened_dice_name(segment, factor):
    """
    Log column of a class's macro Dice on validation gels that are `factor` times darker: 'Macro Band Dice Score (4x darker)'.
    Logs from before 2027 have 'Band Dice Score (4x darker)', which follows the older rules (see metrics.validation_dice).
    """
    return f'{macro_dice_name(segment)} ({factor:g}x darker)'


def selection_metric_choices(segments):
    """The logged validation scores that can pick the best epoch of a model with these segments."""
    return [MACRO_FOREGROUND_DICE, MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE] + \
           [name(segment) for segment in segments for name in (macro_dice_name, class_dice_name)]


def current_metric_name(name):
    """Translates a metric name from an older log or config (e.g. 'Dice Score') to the current one."""
    return LEGACY_COLUMNS.get(name, name)


def _session_order(path):
    """
    Sort key putting log files in the order they were written: the first run's training_stats.csv first, then
    the later sessions by the timestamp at the end of their name.
    """
    name = os.path.basename(path)
    timestamp = re.search(r'(\d{8}_\d{6})\.csv$', name)
    return (name != 'training_stats.csv', timestamp.group(1) if timestamp else '', name)


def _session_logs(exp_folder):
    """Paths of an experiment's log files, one per session, in the order they were written."""
    return sorted(glob.glob(join(exp_folder, 'training_logs', 'training_stats*.csv')), key=_session_order)


def load_training_logs(exp_folder):
    """
    Reads every training log of an experiment into one table, one row per epoch, in training order.
    Older column names are translated to the current ones.  If an epoch was logged more than once (training was
    resumed from an earlier checkpoint), the latest entry is kept.
    :param exp_folder: Experiment folder (containing training_logs/)
    :return: pandas DataFrame with an 'Epoch' and a 'Stage' column
    """
    files = _session_logs(exp_folder)
    if not files:
        raise FileNotFoundError(f'No training logs (training_logs/training_stats*.csv) found in {exp_folder}')
    tables = []
    for f in files:
        table = pd.read_csv(f).drop(columns=LEGACY_DUPLICATES, errors='ignore').rename(columns=LEGACY_COLUMNS)
        if 'Stage' not in table:
            table['Stage'] = 0
        tables.append(table)
    logs = pd.concat(tables, ignore_index=True)
    return logs.drop_duplicates('Epoch', keep='last').sort_values('Epoch').reset_index(drop=True)


def saved_checkpoint_epochs(exp_folder):
    """Epoch numbers with a checkpoint_epoch_<N>.pth file in the experiment's checkpoints folder."""
    epochs = set()
    for f in os.listdir(join(exp_folder, 'checkpoints')):
        match = re.fullmatch(r'checkpoint_epoch_(\d+)\.pth', f)
        if match:
            epochs.add(int(match.group(1)))
    return epochs


def selection_metric(exp_folder):
    """
    The validation metric that picks an experiment's best epoch: selection_metric in the config of its latest logged session.
    Experiments from before this setting existed use the Mean Band-Well Dice.
    """
    checkpoint = re.search(r'_from_(\d+)_\d{8}_\d{6}\.csv$', _session_logs(exp_folder)[-1])  # none for the first run
    path = join(exp_folder, f'config_from_epoch_{checkpoint.group(1)}.toml' if checkpoint else 'config.toml')
    config = toml.load(path) if os.path.isfile(path) else {}
    return current_metric_name(config.get('training', {}).get('selection_metric', MEAN_BAND_WELL_DICE))


EPOCH_SPEC_HELP = ("an epoch number, 'best' (highest validation score, by the selection_metric of the experiment's config "
                   "or else the Mean Band-Well Dice, among saved checkpoints of the "
                   "latest fine-tuning round, or of the whole run if it was never fine-tuned), 'best_all_stages' "
                   "(the same, across all training stages) or 'best_from_<N>' (only from epoch N onwards, across "
                   "stages, e.g. for older fine-tuned models whose logs have no stage information)")


def select_epoch(exp_folder, epoch_spec, metric=None):
    """
    Works out which checkpoint epoch to load.  'best' options only consider epochs that still have a saved
    checkpoint, since old checkpoints are usually cleaned up during training, and a value of the metric.
    :param exp_folder: Experiment folder (containing checkpoints/ and training_logs/)
    :param epoch_spec: See EPOCH_SPEC_HELP
    :param metric: Validation metric to maximise for the 'best' options (None: the experiment's selection_metric)
    :return: Epoch number (int)
    """
    spec = str(epoch_spec)
    if spec.isdigit():
        return int(spec)
    if not spec.startswith('best'):
        raise ValueError(f'Epoch {epoch_spec} not recognised: give {EPOCH_SPEC_HELP}.')

    logs = load_training_logs(exp_folder)
    if spec == 'best':  # the latest fine-tuning round (older logs without stages are all stage 0)
        logs = logs[logs['Stage'] == logs['Stage'].max()]
    elif spec.startswith('best_from_') and spec[len('best_from_'):].isdigit():
        logs = logs[logs['Epoch'] >= int(spec[len('best_from_'):])]
    elif spec != 'best_all_stages':
        raise ValueError(f'Epoch {epoch_spec} not recognised: give {EPOCH_SPEC_HELP}.')

    metric = current_metric_name(metric) if metric else selection_metric(exp_folder)
    if metric not in logs:
        raise ValueError(f'The training logs of {exp_folder} have no {metric} column, so no best epoch can be chosen.')
    saved = saved_checkpoint_epochs(exp_folder)
    candidates = logs[logs['Epoch'].isin(saved)].dropna(subset=[metric])
    if candidates.empty:
        raise ValueError(f'No logged epoch matching {epoch_spec} has a saved checkpoint in {exp_folder} '
                         f'(saved: {sorted(saved)}).')
    best_row = candidates[metric].idxmax() if 'Loss' not in metric else candidates[metric].idxmin()
    return int(candidates.loc[best_row, 'Epoch'])
