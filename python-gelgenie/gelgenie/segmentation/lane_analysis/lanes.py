# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Finds the bands and wells in a label map (0 background, 1 band, 2 well) and organises the bands into lanes.

There are two ways to find lanes:
  * from wells: each well starts a lane, which runs straight down to the next well below it or to the bottom of the
    gel.  Bands outside every lane are left unassigned.
  * from bands: bands at a similar horizontal position form a lane, and a straight line fitted through them gives the
    lane's axis.  Wells are not needed.

The QuPath extension follows the same rules in BandSorter.java.
"""

from dataclasses import dataclass, field

import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import convex_hull_image

from gelgenie.segmentation.helper_functions.segments import SHARED_LABELS

# Detections below these limits are removed before lanes are looked for
MIN_CONFIDENCE = 0.8  # mean model confidence over the band or well
MIN_AREA_FRACTION = {'band': 0.000075, 'well': 0.0000875}  # fraction of the image area

SPLIT_BAND_RATIO = 0.5  # two bands of a lane are one split band if their vertical / horizontal distance is below this

# Lanes found from bands
CLUSTER_DISTANCE = 0.6  # largest horizontal gap between bands of a lane, as a fraction of the median band width
MIN_WIDTH_FRACTION = 0.5  # bands narrower than this fraction of the lane's widest band do not count for its axis
MIN_COVERAGE = 0.15  # an axis is reliable if its bands span at least this fraction of the gel height
NEIGHBOURS = 2  # lanes without a reliable axis take the mean slope of this many nearest reliable lanes
LANE_MARGIN = 20  # pixels added to the widest band to get the lane width


@dataclass(eq=False)
class Detection:
    """A connected region of band or well pixels."""
    coords: np.ndarray  # (row, column) of each pixel
    y: float  # centroid
    x: float
    top: int
    left: int
    bottom: int
    right: int
    size: float = None  # bands: size in bp or kDa, from the ladder

    @property
    def width(self):
        return self.right - self.left


@dataclass(eq=False)
class Lane:
    """A lane: its bands, and either the well it starts from or a fitted axis x = slope * y + intercept."""
    bands: list
    number: int = None  # 1, 2, ... from left to right
    well: Detection = None
    slope: float = 0.0
    intercept: float = None
    width: float = None
    top: float = 0
    bottom: float = None

    @property
    def origin(self):
        """(y, x) from which migration is measured: the well's centroid, or the lane axis at the top of the image."""
        return (self.well.y, self.well.x) if self.well else (0.0, self.intercept)

    @property
    def outline(self):
        """Corners of the lane as (x, y), clockwise from the top left."""
        if self.well:
            sides = [(self.well.left, self.well.right)] * 2
        else:
            centres = [self.slope * y + self.intercept for y in (self.top, self.bottom)]
            sides = [(x - self.width / 2, x + self.width / 2) for x in centres]
        (top_left, top_right), (bottom_left, bottom_right) = sides
        return [(top_left, self.top), (top_right, self.top), (bottom_right, self.bottom), (bottom_left, self.bottom)]

    def migration(self, band):
        """Straight-line distance in pixels from the lane's origin to the band's centroid."""
        y, x = self.origin
        return float(np.hypot(band.y - y, band.x - x))


@dataclass
class GelLanes:
    """The lanes found in a gel."""
    method: str  # 'wells' or 'bands'
    lanes: list
    wells: list
    unassigned: list = field(default_factory=list)  # bands outside every lane
    removed: dict = field(default_factory=dict)  # detections removed by the filters: {'band': [...], 'well': [...]}

    @property
    def bands(self):
        return [band for lane in self.lanes for band in lane.bands]


def find_regions(mask, row_offset=0, column_offset=0):
    """Detections of a binary mask, in reading order.  The offsets are added when the mask is a crop of the gel."""
    offset = np.array([row_offset, column_offset])
    detections = []
    for region in regionprops(label(mask)):
        (y, x), box = region.centroid + offset, region.bbox
        detections.append(Detection(region.coords + offset, float(y), float(x), box[0] + row_offset,
                                    box[1] + column_offset, box[2] + row_offset, box[3] + column_offset))
    return detections


def filter_detections(detections, min_area=0, confidence=None):
    """
    Splits detections into those to keep and those to remove (too small, or too low a mean confidence).
    :param min_area: Smallest area in pixels
    :param confidence: Confidence map of the gel (None: no confidence filter)
    :return: kept, removed
    """
    kept, removed = [], []
    for detection in detections:
        confident = confidence is None or np.mean(confidence[tuple(detection.coords.T)]) >= MIN_CONFIDENCE
        (kept if confident and len(detection.coords) >= min_area else removed).append(detection)
    return kept, removed


def merge_split_bands(bands):
    """
    Joins bands of a lane that lie side by side: these are fragments of one band.  Each pair of fragments is replaced
    by its convex hull.
    """
    pairs = [(a, b) for i, a in enumerate(bands) for b in bands[i + 1:]
             if abs(a.y - b.y) < SPLIT_BAND_RATIO * max(abs(a.x - b.x), 0.001)]
    if not pairs:
        return bands
    top, left = min(b.top for b in bands), min(b.left for b in bands)
    shape = max(b.bottom for b in bands) - top, max(b.right for b in bands) - left

    def draw(*detections):
        mask = np.zeros(shape, dtype=bool)
        for detection in detections:
            mask[detection.coords[:, 0] - top, detection.coords[:, 1] - left] = True
        return mask

    lane_mask = draw(*bands)
    for pair in pairs:
        lane_mask |= convex_hull_image(draw(*pair))
    return find_regions(lane_mask, top, left)


def lanes_from_wells(wells, bands, gel_height):
    """
    One lane per well.  A band belongs to the lane that contains its centroid (the leftmost, if lanes overlap).
    :return: lanes, bands outside every lane
    """
    lanes, unassigned = [], list(bands)
    for well in sorted(wells, key=lambda w: w.x):
        below = [w.top for w in wells if w.top > well.bottom and w.left < well.right and w.right > well.left]
        bottom = min(below, default=gel_height)
        inside = [b for b in unassigned if well.left <= b.x <= well.right and well.bottom <= b.y <= bottom]
        unassigned = [b for b in unassigned if b not in inside]
        lanes.append(Lane(merge_split_bands(inside), well=well, top=well.bottom, bottom=bottom))
    return sorted(lanes, key=lambda lane: lane.well.left), unassigned


def lanes_from_bands(bands, gel_height):
    """Groups bands into lanes by horizontal position, then fits an axis and a width to each lane."""
    if not bands:
        return []
    # A gap between neighbouring bands above max_gap starts a new lane (the same as DBSCAN with min_samples = 1).
    x = np.array([b.x for b in bands])
    max_gap = np.median([b.width for b in bands]) * CLUSTER_DISTANCE
    order = np.argsort(x, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(x[order]) > max_gap) + 1)
    lanes = [Lane(merge_split_bands([bands[i] for i in sorted(group)]), bottom=gel_height) for group in groups]
    lanes.sort(key=_mean_x)
    _fit_axes(lanes, gel_height)
    _set_widths(lanes)
    return lanes


def _mean_x(lane):
    return float(np.mean([b.x for b in lane.bands]))


def _fit_axes(lanes, gel_height):
    """
    Fits x = slope * y + intercept to the band centroids of each lane.  Lanes with too few bands, or bands that span
    too little of the gel, take their slope from the nearest reliable lanes (vertical if there are none).
    """
    reliable, others = [], []
    for lane in lanes:
        widest = max(b.width for b in lane.bands)
        wide = [b for b in lane.bands if b.width >= MIN_WIDTH_FRACTION * widest]
        y, x = [b.y for b in wide], [b.x for b in wide]
        if len(wide) >= 2 and (max(y) - min(y)) / gel_height >= MIN_COVERAGE:
            lane.slope, lane.intercept = (float(c) for c in np.polyfit(y, x, 1))
            reliable.append(lane)
        else:
            others.append((lane, wide if len(wide) >= 2 else lane.bands))

    for lane, anchors in others:
        nearest = sorted(reliable, key=lambda r: abs(_mean_x(r) - _mean_x(lane)))[:NEIGHBOURS]
        if nearest:
            lane.slope = float(np.mean([r.slope for r in nearest]))
        else:  # a vertical lane through its first band
            anchors = lane.bands[:1]
        lane.intercept = float(np.mean([b.x for b in anchors]) - lane.slope * np.mean([b.y for b in anchors]))


def _set_widths(lanes):
    """Lane width: the widest band plus a margin, narrowed where neighbouring lanes would overlap."""
    for lane in lanes:
        lane.width = float(max(b.width for b in lane.bands) + LANE_MARGIN)
    for left, right in zip(lanes, lanes[1:]):
        gap = min((right.slope - left.slope) * y + right.intercept - left.intercept for y in (left.top, left.bottom))
        overlap = (left.width + right.width) / 2 - gap  # at the top or bottom, whichever is worse
        if overlap > 0:
            left.width, right.width = max(left.width - overlap, 0), max(right.width - overlap, 0)


def find_lanes(label_map, method='auto', confidence=None, area_filter=True):
    """
    Finds the lanes of a gel.
    :param label_map: Label map (0 background, 1 band, 2 well)
    :param method: 'wells', 'bands' or 'auto' (from wells if the gel has any, otherwise from bands)
    :param confidence: Confidence map, to remove detections the model was unsure of (None: no confidence filter)
    :param area_filter: Remove very small detections
    :return: GelLanes, with lanes numbered from left to right
    """
    if label_map.ndim != 2:
        raise ValueError(f'The label map should have one channel, but its shape is {label_map.shape}.')
    if confidence is not None and confidence.shape != label_map.shape:
        raise ValueError(f'The label map and confidence map have different shapes: {label_map.shape} and '
                         f'{confidence.shape}.')
    kept, removed = {}, {}
    for name, min_fraction in MIN_AREA_FRACTION.items():
        min_area = min_fraction * label_map.size if area_filter else 0
        kept[name], removed[name] = filter_detections(find_regions(label_map == SHARED_LABELS[name]), min_area,
                                                      confidence)
    if method == 'auto':
        method = 'wells' if kept['well'] else 'bands'
    if method == 'wells':
        lanes, unassigned = lanes_from_wells(kept['well'], kept['band'], label_map.shape[0])
    elif method == 'bands':
        lanes, unassigned = lanes_from_bands(kept['band'], label_map.shape[0]), []
    else:
        raise ValueError(f"method should be 'auto', 'wells' or 'bands', got {method}.")

    for number, lane in enumerate(lanes, start=1):
        lane.number = number
        lane.bands.sort(key=lambda b: b.y)
    return GelLanes(method, lanes, kept['well'], unassigned, removed)
