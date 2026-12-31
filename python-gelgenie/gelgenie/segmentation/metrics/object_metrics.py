# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
How many labelled bands and wells a model finds.  Dice counts pixels, so it barely changes when a model misses small or
faint bands; these scores count each band or well once.

  * An object is a connected region of one class, of at least MIN_AREA pixels.
  * A labelled object is found if at least FOUND_COVER of it is predicted as its class.
  * A predicted object is false if less than FALSE_OVERLAP of it lies on labelled pixels of its class.
  * A band is faint if its contrast (its median grey level minus that of its surroundings) is below FAINT_CONTRAST of
    the full range of the image file.  This uses the grey levels of the file, before any normalisation, so the same
    bands count as faint for every model.

A predicted object that covers several labelled bands counts as finding all of them: merged bands are not penalised.

Dice is undefined in a gel without any labelled wells, so false wells in these gels are also counted separately
(false_objects_in_empty_gels).  Gels with band-only (B_) masks are not among them: their wells are unknown, not absent.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from gelgenie.segmentation.helper_functions.segments import KNOWN_SEGMENTS, SHARED_LABELS

MIN_AREA = 20
FOUND_COVER = 0.5
FALSE_OVERLAP = 0.1
FAINT_CONTRAST = 0.02
RING = (4, 9)  # the surroundings of a band: between 4 and 9 pixels from its edge


@dataclass
class LabelledObjects:
    """The labelled objects of one class in one gel."""
    labels: np.ndarray  # H x W: 0, or the number of the object
    ids: np.ndarray  # the numbers of the objects that are large enough to count
    faint: np.ndarray = None  # whether each of them is faint (bands only)


def _object_contrast(labels, box, number, ground_truth, grey):
    """Median grey level of an object minus that of the unlabelled pixels around it (NaN if there are none)."""
    margin = RING[1] + 1
    window = tuple(slice(max(side.start - margin, 0), side.stop + margin) for side in box)
    inside = labels[window] == number
    ring = (ndi.binary_dilation(inside, iterations=RING[1]) & ~ndi.binary_dilation(inside, iterations=RING[0])
            & (ground_truth[window] == 0))
    return np.median(grey[window][inside]) - np.median(grey[window][ring]) if ring.any() else np.nan


def find_labelled_objects(ground_truth, grey):
    """
    The labelled objects of a gel.  Only depends on the gel, so it can be computed once and reused for every prediction.
    :param ground_truth: Label map in the shared labels (2D)
    :param grey: The gel's grey levels as a fraction of the file's full range, not normalised (ImageDataset.raw_grey)
    :return: {'band': LabelledObjects, 'well': LabelledObjects}
    """
    found = {}
    for name in KNOWN_SEGMENTS:
        labels, _ = ndi.label(ground_truth == SHARED_LABELS[name])
        ids = np.flatnonzero(np.bincount(labels.ravel())[1:] >= MIN_AREA) + 1
        objects = LabelledObjects(labels, ids)
        if name == 'band':
            boxes = ndi.find_objects(labels)
            objects.faint = np.array([_object_contrast(labels, boxes[i - 1], i, ground_truth, grey) < FAINT_CONTRAST
                                      for i in ids], dtype=bool)
        found[name] = objects
    return found


def count_found_objects(prediction, labelled, segments):
    """
    Counts the labelled objects a prediction finds, and its false objects.
    :param prediction: Label map in the shared labels (2D)
    :param labelled: find_labelled_objects() of the gel
    :param segments: What the model segments
    :return: list of dicts, one per class: class, labelled, found, predicted, false, gt_pct and pred_pct (labelled and predicted
             share of the gel's area, in %) and, for bands, faint, faint_found
    """
    rows = []
    for name in (s for s in KNOWN_SEGMENTS if s in segments):
        objects, predicted = labelled[name], prediction == SHARED_LABELS[name]
        flat = objects.labels.ravel()
        # counting only the selected pixels is much faster than bincount with weights
        size = np.bincount(flat)
        cover = np.bincount(flat[predicted.ravel()], minlength=len(size)) / np.maximum(size, 1)
        found = cover[objects.ids] >= FOUND_COVER

        predicted_flat = ndi.label(predicted)[0].ravel()
        area = np.bincount(predicted_flat)
        overlap = np.bincount(predicted_flat[flat > 0], minlength=len(area)) / np.maximum(area, 1)
        counted = area >= MIN_AREA
        counted[0] = False  # the background
        row = {'class': name, 'labelled': len(objects.ids), 'found': int(found.sum()),
               'predicted': int(counted.sum()), 'false': int((counted & (overlap < FALSE_OVERLAP)).sum()),
               'gt_pct': 100.0 * np.count_nonzero(flat) / flat.size, 'pred_pct': 100.0 * np.count_nonzero(predicted) / flat.size}
        if objects.faint is not None:
            row.update(faint=int(objects.faint.sum()), faint_found=int((found & objects.faint).sum()))
        rows.append(row)
    return rows


def false_objects_in_empty_gels(table):
    """
    False objects of one class in the gels that are known not to have any (no labelled pixels).
    :param table: DataFrame with the class's rows of count_found_objects(), one per gel that can be scored on it
    :return: dict with empty_gels (their number), empty_gels_with_false, false_per_empty_gel (mean number of false objects) and
             false_area_pct (mean share of their area predicted as the class, in %; includes objects below MIN_AREA)
    """
    empty = table[table['gt_pct'] == 0]
    return {'empty_gels': len(empty), 'empty_gels_with_false': int((empty['false'] > 0).sum()),
            'false_per_empty_gel': empty['false'].mean(), 'false_area_pct': empty['pred_pct'].mean()}


def percentage(part, total):
    """part as a % of total; NaN if total is 0."""
    return 100.0 * part / total if total else float('nan')
