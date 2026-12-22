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
    :return: list of dicts, one per class: class, labelled, found, predicted, false and, for bands, faint, faint_found
    """
    rows = []
    for name in (s for s in KNOWN_SEGMENTS if s in segments):
        objects, predicted = labelled[name], prediction == SHARED_LABELS[name]
        flat = objects.labels.ravel()
        cover = np.bincount(flat, weights=predicted.ravel()) / np.maximum(np.bincount(flat), 1)
        found = cover[objects.ids] >= FOUND_COVER

        predicted_flat = ndi.label(predicted)[0].ravel()
        area = np.bincount(predicted_flat)
        overlap = np.bincount(predicted_flat, weights=flat > 0) / np.maximum(area, 1)
        counted = area >= MIN_AREA
        counted[0] = False  # the background
        row = {'class': name, 'labelled': len(objects.ids), 'found': int(found.sum()),
               'predicted': int(counted.sum()), 'false': int((counted & (overlap < FALSE_OVERLAP)).sum())}
        if objects.faint is not None:
            row.update(faint=int(objects.faint.sum()), faint_found=int((found & objects.faint).sum()))
        rows.append(row)
    return rows


def percentage(part, total):
    """part as a % of total; NaN if total is 0."""
    return 100.0 * part / total if total else float('nan')
