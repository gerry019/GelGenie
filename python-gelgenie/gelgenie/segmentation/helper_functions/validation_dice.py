# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Dice scores logged during training validation, for any number of classes.

Convention (the same as the 'Dice Score' of older training logs, so old and new log rows can be compared): Dice is
computed per image and per class as (2|A∩B| + eps) / (|A| + |B| + eps), so an image where both the prediction and the
ground truth are empty for a class scores 1, then averaged over the images of the batch.

Everything stays on the device (no .item() calls), so validation does not stall a TPU.
"""

import torch.nn.functional as F

from .training_logs import MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE, class_dice_name

EPSILON = 1e-6


def _dice(pred, true):
    """Dice of boolean/0-1 tensors shaped [N, ..., H, W], averaged over N.  Extra middle dimensions are kept."""
    pred, true = pred.float(), true.float()
    intersection = (pred * true).sum(dim=(-2, -1))
    total = pred.sum(dim=(-2, -1)) + true.sum(dim=(-2, -1))
    return ((2 * intersection + EPSILON) / (total + EPSILON)).mean(dim=0)


def validation_dice_scores(logits, true_masks):
    """
    Dice scores for one validation batch.
    :param logits: Network output, [N, C, H, W]
    :param true_masks: Class index masks, [N, H, W]
    :return: dict of metric name -> 0-d tensor: one Dice per foreground class (e.g. 'Band Dice Score'), their mean
             ('Mean Band-Well Dice Score', which picks the best epoch) and the Dice of all foreground classes
             merged into one ('Merged Foreground Dice Score').  For a 2-class model all three are the band Dice.
    """
    num_classes = logits.shape[1]
    predicted = logits.argmax(dim=1)
    pred_one_hot = F.one_hot(predicted, num_classes).permute(0, 3, 1, 2)
    true_one_hot = F.one_hot(true_masks, num_classes).permute(0, 3, 1, 2)

    per_class = _dice(pred_one_hot[:, 1:], true_one_hot[:, 1:])  # one value per foreground class
    scores = {class_dice_name(c): per_class[c - 1] for c in range(1, num_classes)}
    scores[MEAN_BAND_WELL_DICE] = per_class.mean()
    scores[MERGED_FOREGROUND_DICE] = _dice(predicted > 0, true_masks > 0)
    return scores


def as_one_hot(logits_or_mask, num_classes):
    """One-hot [N, C, H, W] float tensor from logits [N, C, H, W] (via argmax) or a class index mask [N, H, W]."""
    indices = logits_or_mask.argmax(dim=1) if logits_or_mask.dim() == 4 else logits_or_mask
    return F.one_hot(indices, num_classes).permute(0, 3, 1, 2).float()

