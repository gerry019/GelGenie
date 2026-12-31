# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Per-image segmentation metrics for evaluation, all computed on 2D label maps in the shared labels
(0 background, 1 band, 2 well; see helper_functions.segments).

Metric groups (each is saved to its own folder by the evaluation pipeline):
  * band / well: the class on its own (every other pixel counts as background), for each class the model segments.
  * mean_band_well: the mean of the band and well values of each metric.  Only for models that segment both.
  * merged_foreground: bands and wells merged into one foreground class, then scored.  Only for models that segment
    both: band/well mix-ups do not count as errors here.
A single-class model (band-only or well-only) only gets its own class's group.

Empty-mask rules (the same in every group):
  * Dice, recall, F1, Hausdorff distance and HD95 are NaN when the ground truth has no pixels of the class: there is
    nothing to find, and some masks were never labelled for wells.  The predicted area is still recorded
    (pred_pct), so false positives on such images can be checked.
  * Precision is NaN when the model predicts no pixels of the class.
  * Hausdorff distances are the image diagonal when the ground truth has the class but the prediction does not.
  * Means over images skip NaN values, and the number of images behind each mean is reported with it.
  * mean_band_well values are NaN when either class value is NaN, so an image without wells drops out of the
    combined mean instead of counting as its band score alone.

Macro Dice (macro_dice, used by both training validation and evaluation): the mean Dice of each class over the gels that have
that class, then the mean of the class means.  Unlike mean_band_well, the band score also counts gels without well labels.
It belongs to a set of gels, so it has no per-gel value.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries

from gelgenie.segmentation.helper_functions.segments import KNOWN_SEGMENTS, SHARED_LABELS

GROUPS = ('band', 'well', 'mean_band_well', 'merged_foreground')
# metrics shown in summary tables (each group also has its raw counts, see score_class)
SUMMARY_METRICS = ('dice', 'precision', 'recall', 'f1', 'hausdorff', 'hd95')
METRIC_TITLES = {'dice': 'Dice', 'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1',
                 'hausdorff': 'Hausdorff distance (px)', 'hd95': 'HD95 (px)'}
GROUP_TITLES = {'band': 'Band', 'well': 'Well', 'mean_band_well': 'Mean Band-Well',
                'merged_foreground': 'Merged Foreground (bands + wells as one class)'}


def confusion_counts(pred, gt):
    """True positives, false positives, false negatives and true negatives of two binary masks."""
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return tp, fp, fn, pred.size - tp - fp - fn


def dice(tp, fp, fn):
    """Binary Dice from confusion counts; NaN when the ground truth is empty."""
    return float('nan') if tp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def class_dice_scores(pred, gt, segments):
    """Dice of each class of `segments` in one gel (label maps in the shared labels, without padding): {class: Dice or NaN}."""
    return {name: dice(*confusion_counts(pred == SHARED_LABELS[name], gt == SHARED_LABELS[name])[:3]) for name in segments}


def macro_dice(class_scores):
    """
    Combines the Dice of many gels into one score (see module docstring).
    :param class_scores: {class: Dice of every gel}, with NaN where the class cannot be scored
    :return: {class: mean Dice} plus 'foreground', the mean of the class means.  A class without any scored gels is NaN and
             left out of 'foreground'.
    """
    def mean(values):  # without the NaN values; NaN if there are no others
        return float(pd.Series(list(values), dtype=float).mean())

    means = {name: mean(values) for name, values in class_scores.items()}
    return {**means, 'foreground': mean(means.values())}


def precision_recall_f1(tp, fp, fn):
    """Precision (NaN without predictions), recall (NaN without ground truth) and their F1 (NaN if either is)."""
    precision = tp / (tp + fp) if tp + fp else float('nan')
    recall = tp / (tp + fn) if tp + fn else float('nan')
    if np.isnan(precision) or np.isnan(recall):
        f1 = float('nan')
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def boundary_points(mask):
    """Pixel coordinates of the outer boundary of a 2D binary mask."""
    return np.argwhere(find_boundaries(np.asarray(mask, bool).view(np.uint8), mode='outer'))


class Boundary:
    """The outer boundary of a binary mask, with a KD-tree of its points (for nearest-point distances)."""

    def __init__(self, mask):
        self.shape = np.shape(mask)[:2]
        self.points = boundary_points(mask)
        self.tree = cKDTree(self.points) if len(self.points) else None


def hausdorff_distances(gt_mask, pred_mask, gt_boundary=None):
    """
    Symmetric Hausdorff distance and HD95 (95th percentile instead of the maximum, as in MedPy) between the outer
    boundaries of two 2D binary masks, in pixels.  NaN when the ground truth is empty; the image diagonal (the
    largest possible distance) when only the prediction is empty.
    :param gt_boundary: Boundary(gt_mask), if already computed (e.g. when scoring several methods on one gel)
    :return: (hausdorff distance, hd95)
    """
    gt, pred_points = gt_boundary or Boundary(gt_mask), boundary_points(pred_mask)
    if len(gt.points) == 0:
        return float('nan'), float('nan')
    if len(pred_points) == 0:
        diagonal = float(np.hypot(*gt.shape))
        return diagonal, diagonal
    gt_to_pred = cKDTree(pred_points).query(gt.points)[0]  # distance from each gt point to its nearest prediction
    pred_to_gt = gt.tree.query(pred_points)[0]
    hd = max(gt_to_pred.max(), pred_to_gt.max())
    hd95 = max(np.percentile(gt_to_pred, 95), np.percentile(pred_to_gt, 95))
    return float(hd), float(hd95)


def score_class(pred, gt, hausdorff=True, gt_boundary=None):
    """
    Every metric for one binary class (pred and gt are boolean masks).
    :param gt_boundary: Boundary(gt), if already computed
    :return: dict with dice, precision, recall, f1, hausdorff, hd95, tp, fp, fn, tn, gt_pct and pred_pct
             (the share of image pixels in the ground truth / prediction, in %)
    """
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    tp, fp, fn, tn = confusion_counts(pred, gt)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    hd, hd95 = hausdorff_distances(gt, pred, gt_boundary) if hausdorff else (float('nan'), float('nan'))
    return {'dice': dice(tp, fp, fn), 'precision': precision, 'recall': recall, 'f1': f1, 'hausdorff': hd, 'hd95': hd95,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'gt_pct': 100.0 * (tp + fn) / pred.size, 'pred_pct': 100.0 * (tp + fp) / pred.size}


def metric_groups(segments):
    """The metric groups a model gets: one per class it segments, plus the combined groups if it segments both."""
    groups = [name for name in KNOWN_SEGMENTS if name in segments]
    if len(groups) == 2:
        groups += ['mean_band_well', 'merged_foreground']
    return groups


def score_image(pred, gt, segments, confidence=None, hausdorff=True, gt_boundaries=None):
    """
    Scores one image.
    :param pred: Predicted label map in the shared labels (2D)
    :param gt: Ground-truth label map in the shared labels (2D)
    :param segments: What the model segments, e.g. ['band'] (decides which groups are scored)
    :param confidence: Optional per-pixel confidence map (max softmax probability), adds mean_confidence per class
    :param hausdorff: Set to False to skip the (slower) Hausdorff distances
    :param gt_boundaries: A dict kept for one gel across methods: the ground-truth boundaries are computed by the
                          first method and reused by the others
    :return: {group: {metric: value}} for the groups in metric_groups(segments)
    """
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.shape != gt.shape:
        raise ValueError(f'Prediction {pred.shape} and ground truth {gt.shape} differ in size.')
    gt_boundaries = {} if gt_boundaries is None else gt_boundaries

    def boundary(group, gt_mask):
        if hausdorff and group not in gt_boundaries:
            gt_boundaries[group] = Boundary(gt_mask)
        return gt_boundaries.get(group)

    scores = {}
    for name in (s for s in KNOWN_SEGMENTS if s in segments):
        label = SHARED_LABELS[name]
        selected, gt_class = pred == label, gt == label
        scores[name] = score_class(selected, gt_class, hausdorff, boundary(name, gt_class))
        if confidence is not None:
            scores[name]['mean_confidence'] = float(confidence[selected].mean()) if selected.any() else float('nan')
    if 'band' in scores and 'well' in scores:
        scores['mean_band_well'] = {m: (scores['band'][m] + scores['well'][m]) / 2 for m in SUMMARY_METRICS}
        foreground = gt > 0
        merged = score_class(pred > 0, foreground, hausdorff, boundary('merged_foreground', foreground))
        # share of ground-truth foreground found but given the wrong class (band <-> well)
        merged['band_well_confusion_pct'] = (100.0 * np.count_nonzero(foreground & (pred > 0) & (pred != gt))
                                             / max(np.count_nonzero(foreground), 1))
        scores['merged_foreground'] = merged
    return scores
