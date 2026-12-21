# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Band sizes from ladder lanes.  Between two neighbouring ladder bands, the logarithm of the size is taken to change
linearly with migration distance.  Bands outside the ladder's range get no size.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Ladder:
    lane: object  # the lanes.Lane holding the ladder
    migrations: np.ndarray  # increasing
    log_sizes: np.ndarray  # log10 of the size at each migration

    def size_at(self, migration):
        """Size at a migration distance (NaN outside the ladder's range)."""
        return float(10 ** np.interp(migration, self.migrations, self.log_sizes, left=np.nan, right=np.nan))


def calibrate(lane, sizes):
    """
    Builds a Ladder from a lane, and gives its bands their known sizes.
    :param lane: Lane with at least two bands
    :param sizes: Size of each band in bp or kDa, from top to bottom
    """
    if len(lane.bands) < 2:
        raise ValueError(f'Lane {lane.number} cannot be a ladder: it has fewer than two bands.')
    if len(sizes) != len(lane.bands):
        raise ValueError(f'Lane {lane.number} has {len(lane.bands)} bands, but {len(sizes)} ladder sizes were given.')
    if min(sizes) <= 0:
        raise ValueError('Ladder sizes must be above 0.')
    for band, size in zip(lane.bands, sizes):
        band.size = float(size)
    migrations = np.array([lane.migration(band) for band in lane.bands])
    order = np.argsort(migrations)
    return Ladder(lane, migrations[order], np.log10(np.array(sizes, dtype=float))[order])


def suggest_ladder(lanes):
    """The lane with the most bands (the leftmost, if there are several), or None if no lane has two bands."""
    best = max(lanes, key=lambda lane: len(lane.bands), default=None)
    return best if best and len(best.bands) >= 2 else None


def assign_sizes(lanes, ladder_by_lane):
    """
    Estimates the size of every band outside the ladder lanes.
    :param ladder_by_lane: {lane number: Ladder}, where each ladder lane maps to its own Ladder; bands of other lanes
                           get no size
    """
    for lane in lanes:
        ladder = ladder_by_lane.get(lane.number)
        if ladder is None or ladder.lane is lane:  # no ladder, or the ladder lane itself
            continue
        for band in lane.bands:
            band.size = ladder.size_at(lane.migration(band))
