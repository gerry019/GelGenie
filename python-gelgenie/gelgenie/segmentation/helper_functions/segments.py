# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
What a model segments: the `segments` setting of a model config.

Ground-truth masks always use one shared label space: 0 = background, 1 = band, 2 = well (the class order of the
QuPath extension's GelGenieClasses).  A model can segment any of these classes.  Its config lists them, in the order
of its output channels after the background channel:

    segments = ["band"]           # 2 output channels: background, band (all models before late 2026)
    segments = ["well"]           # 2 output channels: background, well
    segments = ["band", "well"]   # 3 output channels: background, band, well

Old configs only give `classes` (the number of output channels): 2 means ["band"] and 3 means ["band", "well"].

Masks are converted to a model's own labels for training (`to_model_labels`: a well-only model sees wells as 1 and
bands as background), and a model's predictions are converted back to the shared labels for evaluation
(`to_shared_labels`), so every model is scored against the same ground truth.
"""

import numpy as np

SHARED_LABELS = {'background': 0, 'band': 1, 'well': 2}
IGNORE_LABEL = 255  # mask pixels the losses skip (only set by the signal-aware augmentations, never in mask files)
KNOWN_SEGMENTS = tuple(name for name in SHARED_LABELS if name != 'background')  # ('band', 'well')
DEFAULT_SEGMENTS = {2: ['band'], 3: ['band', 'well']}  # for configs that only give the number of classes


def resolve_segments(segments=None, classes=None):
    """
    Works out and checks what a model segments.
    :param segments: List of class names (see module docstring), or None
    :param classes: Number of output channels, or None
    :return: List of class names, e.g. ['band', 'well']
    """
    if segments is None:
        if classes is None:
            return list(DEFAULT_SEGMENTS[2])
        if int(classes) not in DEFAULT_SEGMENTS:
            raise ValueError(f'A model with {classes} classes needs a `segments` setting saying what each output '
                             f'channel is (e.g. segments = ["band", "well"]).')
        return list(DEFAULT_SEGMENTS[int(classes)])

    if isinstance(segments, str):
        segments = [segments]
    segments = [str(s).lower() for s in segments]
    unknown = [s for s in segments if s not in KNOWN_SEGMENTS]
    if unknown:
        raise ValueError(f'Unknown segment(s) {unknown}: choose from {list(KNOWN_SEGMENTS)} '
                         f'(the background is always channel 0 and is not listed).')
    if not segments or len(set(segments)) != len(segments):
        raise ValueError(f'segments must list each class once, and at least one class: got {segments}.')
    if classes is not None and int(classes) != len(segments) + 1:
        raise ValueError(f'The model config gives classes = {classes} but segments = {segments}, which means '
                         f'{len(segments) + 1} output channels (background + {len(segments)}).')
    return segments


def model_segments(model_config):
    """Segments of a model from its [model] config section (a dict with 'segments' and/or 'classes')."""
    return resolve_segments(model_config.get('segments'), model_config.get('classes'))


def complete_model_config(model_config):
    """
    Returns a copy of a [model] config section with both `segments` and `classes` filled in and checked.
    """
    config = dict(model_config)
    config['segments'] = model_segments(config)
    config['classes'] = len(config['segments']) + 1
    return config


def scored_segments(segments, band_only):
    """The classes that a model can be scored on in a gel: not wells, if the gel only has band labels (a B_ mask)."""
    return [name for name in segments if name != 'well' or not band_only]


def to_model_labels(mask, segments):
    """
    Converts a mask from the shared labels (0 background, 1 band, 2 well) to a model's labels (0 background, then
    1, 2, ... for each entry of segments).  Classes the model does not segment become background.
    """
    mask = np.asarray(mask)
    if tuple(segments) == KNOWN_SEGMENTS:  # band + well models use the shared labels
        return mask
    out = np.zeros_like(mask)
    for model_label, name in enumerate(segments, start=1):
        out[mask == SHARED_LABELS[name]] = model_label
    return out


def to_shared_labels(labels, segments):
    """Converts a model's labels (0 background, 1.. for each entry of segments) to the shared labels."""
    labels = np.asarray(labels)
    if tuple(segments) == KNOWN_SEGMENTS:
        return labels
    out = np.zeros_like(labels)
    for model_label, name in enumerate(segments, start=1):
        out[labels == model_label] = SHARED_LABELS[name]
    return out

