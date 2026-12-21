# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Lane analysis: finding lanes from wells or bands, split bands, filters, ladder sizes and the command-line script."""

import numpy as np
import pandas as pd
import pytest
import tifffile
from click.testing import CliRunner

from conftest import synthetic_mask
from gelgenie.segmentation.lane_analysis.ladder import assign_sizes, calibrate, suggest_ladder
from gelgenie.segmentation.lane_analysis.lanes import find_lanes
from gelgenie.segmentation.lane_analysis.run_lane_analysis import analyse_gel, main, parse_lane_numbers


def draw(rectangles, shape=(400, 300)):
    """Label map from (label, top, left, height, width) rectangles."""
    mask = np.zeros(shape, dtype=np.uint8)
    for label, top, left, height, width in rectangles:
        mask[top:top + height, left:left + width] = label
    return mask


def ladder_gel(wells=True):
    """Lane 1: a ladder of four bands; lane 2: one band halfway between ladder bands 2 and 3, and one below them all."""
    rectangles = [(1, top, 40, 6, 40) for top in (100, 150, 200, 250)] + [(1, 175, 140, 6, 40), (1, 350, 140, 6, 40)]
    if wells:
        rectangles += [(2, 20, 40, 6, 40), (2, 20, 140, 6, 40)]
    return draw(rectangles)


@pytest.mark.parametrize('wells, expected', [(True, 'wells'), (False, 'bands')])
def test_auto_uses_wells_if_there_are_any(wells, expected):
    gel = find_lanes(synthetic_mask((192, 256), wells=wells), area_filter=False)
    assert gel.method == expected
    assert [lane.number for lane in gel.lanes] == [1, 2, 3]
    assert [len(lane.bands) for lane in gel.lanes] == [2, 2, 2]
    centres = [np.mean([b.x for b in lane.bands]) for lane in gel.lanes]
    assert centres == sorted(centres)


def test_well_lanes_end_at_the_next_well_below():
    """Gels with two combs: bands belong to the well above them."""
    gel = find_lanes(draw([(2, 10, 50, 6, 40), (1, 100, 50, 6, 40), (2, 200, 50, 6, 40), (1, 300, 50, 6, 40)]))
    assert [[round(b.y) for b in lane.bands] for lane in gel.lanes] == [[102], [302]]


def test_bands_outside_well_lanes_are_reported_as_unassigned():
    gel = find_lanes(draw([(2, 10, 50, 6, 40), (1, 100, 50, 6, 40), (1, 100, 200, 6, 40)]))
    assert len(gel.bands) == 1 and len(gel.unassigned) == 1


def test_gels_without_bands_or_wells_give_no_lanes():
    empty = np.zeros((50, 50), np.uint8)
    assert find_lanes(empty).lanes == []
    assert find_lanes(empty, 'wells').lanes == []


@pytest.mark.parametrize('method', ['wells', 'bands'])
def test_split_bands_are_merged(method):
    """Two fragments side by side become one band; bands above each other stay apart."""
    gel = find_lanes(draw([(2, 10, 50, 6, 60), (1, 100, 50, 6, 28), (1, 100, 82, 6, 28), (1, 200, 50, 6, 60)]), method)
    assert len(gel.lanes) == 1
    first, second = gel.lanes[0].bands
    assert (first.left, first.right, first.top, first.bottom) == (50, 110, 100, 106)
    assert round(second.y) == 202


def test_tilted_lanes_get_a_tilted_axis_and_lend_it_to_short_lanes():
    tilted = [(1, top, 40 + top // 10, 6, 40) for top in (50, 150, 250, 350)]
    gel = find_lanes(draw(tilted + [(1, 150, 175, 6, 40)]), 'bands')
    full, single = gel.lanes
    assert full.slope == pytest.approx(0.1, abs=0.01)
    assert single.slope == full.slope
    assert single.slope * single.bands[0].y + single.intercept == pytest.approx(single.bands[0].x)


def test_lanes_drawn_from_bands_do_not_overlap():
    gel = find_lanes(draw([(1, top, left, 6, 40) for left in (20, 65, 110) for top in (50, 150, 250)]), 'bands')
    assert len(gel.lanes) == 3
    for a, b in zip(gel.lanes, gel.lanes[1:]):
        assert a.outline[1][0] <= b.outline[0][0] + 1e-6


def test_small_and_unsure_detections_are_removed():
    mask = draw([(1, 100, 50, 6, 40), (1, 200, 50, 6, 40), (1, 300, 50, 1, 2)])
    confidence = np.ones(mask.shape, np.float32)
    confidence[200:206] = 0.5
    gel = find_lanes(mask, confidence=confidence)
    assert [round(b.y) for b in gel.bands] == [102]
    assert len(gel.removed['band']) == 2
    assert len(find_lanes(mask, area_filter=False).bands) == 3
    with pytest.raises(ValueError, match='different shapes'):
        find_lanes(mask, confidence=confidence[:-1])


@pytest.mark.parametrize('wells', [True, False])
def test_sizes_are_interpolated_between_ladder_bands(wells):
    gel = find_lanes(ladder_gel(wells))
    ladder_lane, sample = gel.lanes
    assert suggest_ladder(gel.lanes) is ladder_lane
    ladder = calibrate(ladder_lane, [1000, 400, 100, 50])
    assign_sizes(gel.lanes, {1: ladder, 2: ladder})
    assert [b.size for b in ladder_lane.bands] == [1000, 400, 100, 50]
    assert sample.bands[0].size == pytest.approx(200, rel=1e-6)  # halfway on a log scale
    assert np.isnan(sample.bands[1].size)  # below the ladder: not extrapolated


@pytest.mark.parametrize('sizes, message', [([1000, 500], 'has 4 bands'), ([1000, 500, 0, 10], 'above 0')])
def test_wrong_ladder_sizes_are_rejected(sizes, message):
    with pytest.raises(ValueError, match=message):
        calibrate(find_lanes(ladder_gel()).lanes[0], sizes)


def test_lane_numbers_are_parsed():
    assert parse_lane_numbers('1, 4-6') == [1, 4, 5, 6]
    assert parse_lane_numbers('') == []


@pytest.fixture
def gel_folder(tmp_path):
    """Two gels in subfolders, laid out as by quick_seg --model_outputs."""
    for name, wells in (('a', True), ('b', False)):
        folder = tmp_path / 'masks' / 'set' / name
        folder.mkdir(parents=True)
        tifffile.imwrite(folder / f'{name}_raw_mask.tif', ladder_gel(wells))
    return tmp_path / 'masks'


def test_script_analyses_subfolders_without_prompts(gel_folder, tmp_path):
    result = CliRunner().invoke(main, ['--input_folder', str(gel_folder), '--output_folder', str(tmp_path / 'out'),
                                       '--non_interactive', '--ladder_sizes', '1000,400,100,50'])
    assert result.exit_code == 0, result.output
    for name in ('a', 'b'):
        folder = tmp_path / 'out' / 'set' / name
        assert {p.name for p in folder.iterdir()} == {f'{name}_{x}' for x in ('lanes.png', 'distances.csv', 'report.txt')}
        table = pd.read_csv(folder / f'{name}_distances.csv')
        assert table['size_note'].tolist() == ['ladder band'] * 4 + ['estimated', 'outside ladder range']
        assert table['size_bp_kDa'][4] == pytest.approx(200, rel=1e-4)
        assert np.isnan(table['size_bp_kDa'][5])
    assert '2 of 2 gels analysed' in (tmp_path / 'out' / 'analysis_log.txt').read_text()


def test_gels_without_a_usable_ladder_still_get_distances(gel_folder, tmp_path):
    mask = gel_folder / 'set' / 'a' / 'a_raw_mask.tif'
    for sizes in (None, [1000, 500]):
        _, table, notes = analyse_gel(mask, tmp_path / 'out', ladder_sizes=sizes)
        assert len(table) == 6 and table['migration_px_euclidean'].gt(0).all()
        assert table['size_bp_kDa'].isna().all() and set(table['size_note']) == {'no ladder'}
        assert any('No sizes estimated' in note for note in notes)


def test_confidence_maps_are_found_next_to_the_masks(gel_folder, tmp_path):
    mask = gel_folder / 'set' / 'a' / 'a_raw_mask.tif'
    confidence = np.ones((400, 300), np.float32)
    confidence[340:] = 0.5  # the lowest band
    tifffile.imwrite(mask.with_name('a_confidence_map.tif'), confidence)
    assert len(analyse_gel(mask, tmp_path / 'out')[1]) == 5
    assert len(analyse_gel(mask, tmp_path / 'out', confidence_filter=False)[1]) == 6


def test_prompts_accept_several_ladders_and_ask_again_after_mistakes(tmp_path):
    folder = tmp_path / 'masks'
    folder.mkdir()
    bands = [(1, top, left, 6, 40) for left in (20, 120, 220) for top in (100, 200)]
    tifffile.imwrite(folder / 'gel_raw_mask.tif', draw(bands))
    answers = ['n', '9', '1,3', '1000', '1000,100', '500,50', '2', '']  # lane 9 and a single size are mistakes
    result = CliRunner().invoke(main, ['--input_folder', str(folder), '--output_folder', str(tmp_path / 'out')],
                                input='\n'.join(answers) + '\n')
    assert result.exit_code == 0, result.output
    table = pd.read_csv(tmp_path / 'out' / 'gel_distances.csv')
    assert table['calibration_ladder_lane'].tolist() == [1, 1, 1, 1, 3, 3]
    assert table['size_bp_kDa'].tolist() == pytest.approx([1000, 100, 1000, 100, 500, 50])


def test_one_unreadable_gel_does_not_stop_the_others(gel_folder, tmp_path):
    (gel_folder / 'broken_raw_mask.tif').write_text('not an image')
    result = CliRunner().invoke(main, ['--input_folder', str(gel_folder), '--output_folder', str(tmp_path / 'out'),
                                       '--non_interactive'])
    assert result.exit_code == 1
    log = (tmp_path / 'out' / 'analysis_log.txt').read_text()
    assert '2 of 3 gels analysed' in log and 'FAILED' in log
