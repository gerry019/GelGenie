# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Dice during training: the soft Dice loss, and the Dice scores logged for each validation epoch.

Training convention (kept from the older training logs, so old and new log rows can be compared): Dice is
(2|A∩B| + eps) / (|A| + |B| + eps), so a class that is empty in both the prediction and the ground truth scores 1.
Evaluation (helper_functions.segmentation_metrics) instead reports NaN when the ground truth has no pixels of a class.

Everything stays on the device (no .item() calls), so training and validation do not stall a TPU.
"""

import torch.nn.functional as F

from .segments import resolve_segments
from .training_logs import MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE, class_dice_name

EPSILON = 1e-6


def _dice(pred, true):
    """Dice of boolean/0-1 tensors shaped [N, ..., H, W], averaged over N.  Extra middle dimensions are kept."""
    pred, true = pred.float(), true.float()
    intersection = (pred * true).sum(dim=(-2, -1))
    total = pred.sum(dim=(-2, -1)) + true.sum(dim=(-2, -1))
    return ((2 * intersection + EPSILON) / (total + EPSILON)).mean(dim=0)


def dice_loss(probabilities, true_one_hot):
    """
    Soft Dice loss for training: 1 - the mean over classes (background included) of the Dice of each class, with the
    pixels of the whole batch pooled together.
    :param probabilities: Softmax output, [N, C, H, W]
    :param true_one_hot: One-hot ground truth, [N, C, H, W]
    :return: 0-d tensor between 0 (perfect) and 1
    """
    if probabilities.shape != true_one_hot.shape:
        raise ValueError(f'Dice loss inputs differ in shape: {tuple(probabilities.shape)} and '
                         f'{tuple(true_one_hot.shape)}')
    dims = (0, 2, 3)  # pool the batch and the pixels, keep the classes
    intersection = (probabilities * true_one_hot).sum(dim=dims)
    total = probabilities.sum(dim=dims) + true_one_hot.sum(dim=dims)
    return 1 - ((2 * intersection + EPSILON) / (total + EPSILON)).mean()


def validation_dice_scores(logits, true_masks, segments=None):
    """
    Dice scores for one validation batch.
    :param logits: Network output, [N, C, H, W]
    :param true_masks: Class index masks in the model's labels, [N, H, W]
    :param segments: What the model segments, e.g. ['well'] (names the per-class scores; defaults from C)
    :return: dict of metric name -> 0-d tensor: one Dice per segmented class (e.g. 'Band Dice Score'), their mean
             ('Mean Band-Well Dice Score', which picks the best epoch) and the Dice of all foreground classes
             merged into one ('Merged Foreground Dice Score').  For a single-class model (band-only or well-only)
             all three are that class's Dice.
    """
    num_classes = logits.shape[1]
    segments = resolve_segments(segments, num_classes)
    predicted = logits.argmax(dim=1)
    pred_one_hot = F.one_hot(predicted, num_classes).permute(0, 3, 1, 2)
    true_one_hot = F.one_hot(true_masks, num_classes).permute(0, 3, 1, 2)

    per_class = _dice(pred_one_hot[:, 1:], true_one_hot[:, 1:])  # one value per segmented class
    scores = {class_dice_name(name): per_class[i] for i, name in enumerate(segments)}
    scores[MEAN_BAND_WELL_DICE] = per_class.mean()
    scores[MERGED_FOREGROUND_DICE] = _dice(predicted > 0, true_masks > 0)
    return scores


def as_one_hot(logits_or_mask, num_classes):
    """One-hot [N, C, H, W] float tensor from logits [N, C, H, W] (via argmax) or a class index mask [N, H, W]."""
    indices = logits_or_mask.argmax(dim=1) if logits_or_mask.dim() == 4 else logits_or_mask
    return F.one_hot(indices, num_classes).permute(0, 3, 1, 2).float()
