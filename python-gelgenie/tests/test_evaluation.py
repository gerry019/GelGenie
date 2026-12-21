# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluation: Dice metrics, the segment_and_quantitate / segment_and_plot pipelines and the quick_seg CLI.

A ThresholdModel recovers the synthetic masks exactly, so a correct pipeline must report perfect scores and
reproduce the ground-truth masks pixel for pixel (which also checks padding and unpadding).
"""

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
from PIL import Image

from conftest import ThresholdModel
from gelgenie.segmentation.evaluation.core_functions import (hausdorff_distances, segment_and_plot,
                                                             segment_and_quantitate)
from gelgenie.segmentation.helper_functions.dice_score import dice_coeff, multiclass_dice_coeff


def test_dice_hand_calculated_values():
    a = torch.zeros(4, 4)
    b = torch.zeros(4, 4)
    a[0, :4] = 1  # 4 pixels
    b[0, 2:4] = 1
    b[1, :2] = 1  # 4 pixels, 2 overlapping
    assert dice_coeff(a, b).item() == pytest.approx(0.5, abs=1e-5)
    assert dice_coeff(a, a).item() == pytest.approx(1.0, abs=1e-5)
    assert dice_coeff(torch.zeros(4, 4), torch.zeros(4, 4)).item() == pytest.approx(1.0)


def test_multiclass_dice_averages_classes():
    pred = torch.zeros(1, 2, 4, 4)
    true = torch.zeros(1, 2, 4, 4)
    pred[0, 0, 0, :2] = 1
    true[0, 0, 0, :2] = 1  # class 0 perfect
    pred[0, 1, 1, :2] = 1
    true[0, 1, 2, :2] = 1  # class 1 no overlap
    assert multiclass_dice_coeff(pred, true).item() == pytest.approx(0.5, abs=1e-5)


def square(shape=(40, 40), top=10, left=10, size=10):
    mask = np.zeros(shape, bool)
    mask[top:top + size, left:left + size] = True
    return mask


def test_hausdorff_of_a_shifted_square():
    assert hausdorff_distances(square(), square(left=13)) == pytest.approx((3.0, 3.0))
    assert hausdorff_distances(square(), square()) == (0.0, 0.0)


def test_hd95_ignores_a_single_outlier():
    pred = square(shape=(100, 100), size=40)
    pred[90, 90] = True  # one stray pixel far from everything
    gt = square(shape=(100, 100), size=40)
    hd, hd95 = hausdorff_distances(gt, pred)
    assert hd > 30
    assert hd95 == 0


def test_hausdorff_empty_mask_conventions():
    empty, diagonal = np.zeros((30, 40), bool), 50.0
    assert hausdorff_distances(empty, empty) == (0.0, 0.0)
    assert hausdorff_distances(square(shape=(30, 40)), empty) == pytest.approx((diagonal, diagonal))
    assert hausdorff_distances(empty, square(shape=(30, 40))) == pytest.approx((diagonal, diagonal))
    assert np.isnan(hausdorff_distances(empty, square(shape=(30, 40)), empty_gt_is_undefined=True)).all()


def test_well_hausdorff_is_left_out_for_gels_without_wells(make_gel_set, tmp_path):
    with_wells = make_gel_set(name='wells', n=1)
    without_wells = make_gel_set(name='no_wells', n=1, wells=False)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(3)], ['model'], [str(with_wells[0]), str(without_wells[0])],
                           [str(with_wells[1]), str(without_wells[1])], str(output), num_classes=3)
    table = pd.read_csv(output / 'metrics' / 'Well Hausdorff Distance.csv', index_col='Image')
    assert table['model'].isna().sum() == 1  # the gel without wells
    assert table.loc['mean', 'model'] == 0  # the mean only covers the gel with wells
    mean_table = pd.read_csv(output / 'metrics' / 'Mean Band-Well Hausdorff Distance.csv', index_col='Image')
    assert mean_table['model'].isna().sum() == 1


def read_metric(output, name, model='model'):
    table = pd.read_csv(output / 'metrics' / f'{name}.csv', index_col='Image')
    return table.loc['mean', model]


@pytest.mark.parametrize('num_classes', [2, 3])
def test_quantitation_with_perfect_model(make_gel_set, tmp_path, num_classes):
    image_dir, mask_dir, names = make_gel_set(num_classes=num_classes, shapes=[(96, 128), (95, 130)])
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(num_classes)], ['model'], str(image_dir), str(mask_dir), str(output),
                           num_classes=num_classes)
    for metric in ('Merged Foreground Dice Score', 'Band Dice Score', 'Precision', 'Recall', 'Foreground F1'):
        assert read_metric(output, metric) == pytest.approx(1.0, abs=1e-4), metric
    if num_classes == 3:
        assert read_metric(output, 'Well Dice Score') == pytest.approx(1.0, abs=1e-4)
        assert read_metric(output, 'Mean Band-Well Dice Score') == pytest.approx(1.0, abs=1e-4)
    else:
        assert not (output / 'metrics' / 'Mean Band-Well Dice Score.csv').exists()
        assert not (output / 'metrics' / 'Well HD95.csv').exists()
    hausdorff = ['Hausdorff Distance', 'HD95', 'Band Hausdorff Distance', 'Band HD95']
    if num_classes == 3:
        hausdorff += ['Well Hausdorff Distance', 'Well HD95', 'Mean Band-Well Hausdorff Distance', 'Mean Band-Well HD95']
    for metric in hausdorff:
        assert read_metric(output, metric) == 0, metric
    for name in names:
        saved = tifffile.imread(output / 'model' / f'{name}_raw_mask.tif')
        assert np.array_equal(saved, tifffile.imread(mask_dir / f'{name}.tif'))
        assert (output / 'model' / f'{name}_confidence_map.tif').exists()


def test_quantitation_alongside_classical_methods(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=2, noise=0.03)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(2)], ['model'], str(image_dir), str(mask_dir), str(output),
                           run_classical_techniques=True, num_classes=2)
    table = pd.read_csv(output / 'metrics' / 'Merged Foreground Dice Score.csv', index_col='Image')
    assert list(table.columns) == ['model', 'watershed', 'multiotsu']
    assert table.loc['mean', 'model'] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize('mask_classes, model_classes', [(3, 3), (2, 3), (3, 2)])
def test_classical_methods_are_skipped_for_multiclass_quantitation(make_gel_set, tmp_path, mask_classes,
                                                                    model_classes):
    """Watershed and multi-Otsu only find bands, so they are never compared on band + well evaluations."""
    image_dir, mask_dir, _ = make_gel_set(num_classes=mask_classes, n=1)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(model_classes)], ['model'], str(image_dir), str(mask_dir), str(output),
                           run_classical_techniques=True, num_classes=mask_classes)
    table = pd.read_csv(output / 'metrics' / 'Merged Foreground Dice Score.csv', index_col='Image')
    assert list(table.columns) == ['model']
    assert not (output / 'watershed').exists() and not (output / 'multiotsu').exists()


def test_classical_methods_are_skipped_for_multiclass_plotting(make_gel_set, tmp_path):
    image_dir, _, _ = make_gel_set(num_classes=3, n=1)
    output = tmp_path / 'out'
    segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(output), run_classical_techniques=True)
    assert not (output / 'watershed').exists() and not (output / 'multiotsu').exists()


class EmptyModel(ThresholdModel):
    def forward(self, x):
        out = super().forward(x)
        out[:, 0] = 100.0  # everything predicted as background
        return out


def test_metrics_stay_finite_when_nothing_is_predicted(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    output = tmp_path / 'out'
    segment_and_quantitate([EmptyModel(2)], ['model'], str(image_dir), str(mask_dir), str(output), num_classes=2)
    assert read_metric(output, 'Merged Foreground Dice Score') == pytest.approx(0.0, abs=1e-4)
    assert np.isfinite(read_metric(output, 'Hausdorff Distance'))


class SwappedClassModel(ThresholdModel):
    def forward(self, x):
        return super().forward(x)[:, [0, 2, 1]]  # every band predicted as a well and every well as a band


def test_merged_foreground_dice_ignores_band_well_mixups(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    output = tmp_path / 'out'
    segment_and_quantitate([SwappedClassModel(3)], ['model'], str(image_dir), str(mask_dir), str(output),
                           num_classes=3)
    assert read_metric(output, 'Merged Foreground Dice Score') == pytest.approx(1.0, abs=1e-4)
    assert read_metric(output, 'Hausdorff Distance') == 0  # same foreground outline
    for metric in ('Band Dice Score', 'Well Dice Score', 'Mean Band-Well Dice Score'):
        assert read_metric(output, metric) == pytest.approx(0.0, abs=1e-4), metric


def test_segment_and_plot_reproduces_masks(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(num_classes=3)
    output = tmp_path / 'out'
    segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(output))
    for name in names:
        saved = tifffile.imread(output / 'model' / f'{name}_raw_mask.tif')
        assert np.array_equal(saved, tifffile.imread(mask_dir / f'{name}.tif'))
    assert len(list((output / 'method_comparison').glob('*.png'))) == len(names)


@pytest.mark.parametrize('function', ['segment_and_plot', 'segment_and_quantitate'])
def test_requested_map_colours_are_used(make_gel_set, tmp_path, function):
    image_dir, mask_dir, names = make_gel_set(num_classes=3, n=1)
    output = tmp_path / 'out'
    colours = dict(band_colour=(10, 20, 30), well_colour=(200, 100, 50))
    if function == 'segment_and_plot':
        segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(output), **colours)
    else:
        segment_and_quantitate([ThresholdModel(3)], ['model'], str(image_dir), str(mask_dir), str(output),
                               num_classes=3, **colours)
    mask = tifffile.imread(mask_dir / f'{names[0]}.tif')
    rgba = np.array(Image.open(output / 'model' / f'{names[0]}_map_only.png'))
    assert tuple(rgba[mask == 1][0][:3]) == colours['band_colour']
    assert tuple(rgba[mask == 2][0][:3]) == colours['well_colour']
    assert (rgba[mask == 0][:, 3] == 0).all()  # background transparent


def test_test_time_augmentation_keeps_a_perfect_result(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(num_classes=3, n=1)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(3)], ['model'], str(image_dir), str(mask_dir), str(output),
                           multi_augment=True, num_classes=3)
    assert read_metric(output, 'Merged Foreground Dice Score') == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize('single_image', [False, True])
def test_quick_seg_cli(make_gel_set, make_experiment, tmp_path, single_image):
    from click.testing import CliRunner
    from gelgenie.segmentation.evaluation import segmentation_pipeline
    image_dir, _, names = make_gel_set(num_classes=3)
    folder, _ = make_experiment({'model_name': 'dummy', 'classes': 3}, epochs=(1,), name='exp')
    target = image_dir / f'{names[0]}.tif' if single_image else image_dir
    output = tmp_path / 'out'
    result = CliRunner().invoke(segmentation_pipeline, ['-me', 'exp', '1', '-p', str(folder.parent),
                                                        '-i', str(target), '-o', str(output)])
    assert result.exit_code == 0, result.output + repr(result.exception)
    produced = sorted(p.name for p in (output / 'exp').glob('*_raw_mask.tif'))
    expected = names[:1] if single_image else names
    assert produced == sorted(f'{n}_raw_mask.tif' for n in expected)
