# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""The outputs of the lane analysis of a gel: a figure, a table of all bands (.csv) and a text report."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon

from gelgenie.segmentation.helper_functions.segments import SHARED_LABELS

# display colours (RGB) of kept and removed detections
COLOURS = {'band': (255, 255, 255), 'well': (90, 190, 255),
           'removed band': (230, 25, 25), 'removed well': (255, 150, 0)}

TABLE_COLUMNS = ['image_name', 'lane_id', 'band_idx', 'origin_y', 'origin_x', 'band_centroid_y', 'band_centroid_x',
                 'migration_px_euclidean', 'size_bp_kDa', 'size_note', 'calibration_ladder_lane']


def lane_figure(label_map, gel, ladder_by_lane=None, title=''):
    """
    Two panels: the detections (with those removed by the filters), and the numbered lanes with the migration of each
    band from the lane's origin.  Ladder lanes are outlined in yellow.
    """
    image = np.zeros(label_map.shape + (3,), dtype=np.uint8)
    for name in ('band', 'well'):
        image[label_map == SHARED_LABELS[name]] = COLOURS[name]
        for detection in gel.removed.get(name, []):
            image[tuple(detection.coords.T)] = COLOURS[f'removed {name}']
    ladder_lanes = {ladder.lane.number for ladder in (ladder_by_lane or {}).values()}

    fig, (left, right) = plt.subplots(1, 2, figsize=(20, 8), layout='constrained')
    left.imshow(image)
    legend = [Patch(facecolor=np.array(colour) / 255, edgecolor='black', label=name) for name, colour in COLOURS.items()]
    left.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, 0), ncols=len(COLOURS))
    left.set_title('Detections')

    right.imshow(image // 2)  # dimmed
    colours = plt.colormaps['tab20']
    for lane in gel.lanes:
        colour, is_ladder = colours(lane.number % 20), lane.number in ladder_lanes
        right.add_patch(Polygon(lane.outline, facecolor=(*colour[:3], 0.25),
                                edgecolor='yellow' if is_ladder else colour, linewidth=3 if is_ladder else 1))
        origin_y, origin_x = lane.origin
        for band in lane.bands:
            right.plot([origin_x, band.x], [origin_y, band.y], '-', color=colour, linewidth=1)
            right.plot(band.x, band.y, 'o', color=colour, markersize=4)
        right.text(np.mean([x for x, _ in lane.outline[:2]]), lane.top,
                   f'{lane.number} (ladder)' if is_ladder else lane.number,
                   ha='center', va='bottom', fontsize=9, color='black',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow' if is_ladder else 'white'))
    right.set(xlim=left.get_xlim(), ylim=left.get_ylim())
    right.set_title(f'{len(gel.lanes)} lanes, found from {gel.method}', pad=20)  # above the lane numbers
    for ax in (left, right):
        ax.axis('off')
    fig.suptitle(title)
    return fig


def band_table(gel, ladder_by_lane, image_name):
    """One row per band in a lane.  Bands without a size have an empty size_bp_kDa, and size_note says why."""
    rows = []
    for lane in gel.lanes:
        ladder = ladder_by_lane.get(lane.number)
        for index, band in enumerate(lane.bands, start=1):
            if ladder is None:
                note = 'no ladder'
            elif ladder.lane is lane:
                note = 'ladder band'
            else:
                note = 'outside ladder range' if np.isnan(band.size) else 'estimated'
            rows.append([image_name, lane.number, index, *lane.origin, band.y, band.x, lane.migration(band), band.size,
                         note, ladder.lane.number if ladder else None])
    return pd.DataFrame(rows, columns=TABLE_COLUMNS).astype({'size_bp_kDa': float, 'calibration_ladder_lane': 'Int64'})


def text_report(gel, table, notes, source):
    """Readable summary of the analysis of a gel."""
    removed = ', '.join(f'{len(found)} {name}s' for name, found in gel.removed.items())
    lines = [f'Lane analysis of {source}', '',
             f'Lanes found from: {gel.method}',
             f'Lanes: {len(gel.lanes)} ({sum(not lane.bands for lane in gel.lanes)} without bands)',
             f'Wells: {len(gel.wells)}',
             f'Bands in lanes: {len(gel.bands)}',
             f'Bands outside all lanes (not measured): {len(gel.unassigned)}',
             f'Removed by the filters: {removed}', *notes]
    for lane in gel.lanes:
        lines += ['', f'Lane {lane.number}: {len(lane.bands)} bands']
        for row in table[table['lane_id'] == lane.number].itertuples():
            size = '' if np.isnan(row.size_bp_kDa) else f'{row.size_bp_kDa:.0f} bp/kDa, '
            lines.append(f'  Band {row.band_idx}: {row.migration_px_euclidean:.1f} px, {size}{row.size_note}')
    return '\n'.join(lines) + '\n'
