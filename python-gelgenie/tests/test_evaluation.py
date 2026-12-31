# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluation: per-image metrics and their empty-mask rules, what each model is scored on (its segments), the
evaluate / segment pipelines with their output layout, the older segment_and_quantitate / segment_and_plot
interface (legacy_paper_functions, deprecated), test-set selection and the quick_seg CLI.

A ThresholdModel recovers the synthetic masks exactly, so a correct pipeline must report perfect scores and
reproduce the ground-truth masks pixel for pixel (which also checks padding and unpadding).
"""

import numpy as np
import pandas as pd
import pytest
import tifffile
import toml
from PIL import Image

from conftest import ThresholdModel, synthetic_mask
from gelgenie.segmentation.evaluation.core_functions import evaluate, evaluate_benchmarks, segment
from gelgenie.segmentation.evaluation.legacy_paper_functions import segment_and_plot, segment_and_quantitate
from gelgenie.segmentation.evaluation.models import ImageSettings, classical_methods, load_model, model_method
from gelgenie.segmentation.evaluation.run_folder import prepare_run_folder
from gelgenie.segmentation.evaluation.test_sets import GelSet, gel_sets_from_folders, select_gel_sets
from gelgenie.segmentation.helper_functions.segments import resolve_segments, to_model_labels, to_shared_labels
from gelgenie.segmentation.metrics.segmentation_metrics import (class_dice_scores, hausdorff_distances, macro_dice, metric_groups,
                                                                  score_class, score_image)


# ---------------------------------------------------------------- metrics

def square(shape=(40, 40), top=10, left=10, size=10):
    mask = np.zeros(shape, bool)
    mask[top:top + size, left:left + size] = True
    return mask


def test_class_scores_hand_calculated():
    pred, gt = square(size=10), square(left=15, size=10)  # 100 pixels each, 50 overlapping
    scores = score_class(pred, gt)
    assert scores['dice'] == pytest.approx(0.5)
    assert scores['precision'] == pytest.approx(0.5) and scores['recall'] == pytest.approx(0.5)
    assert scores['f1'] == pytest.approx(scores['dice'])
    assert (scores['tp'], scores['fp'], scores['fn']) == (50, 50, 50)
    assert scores['gt_pct'] == pytest.approx(100 * 100 / 1600)


def test_empty_ground_truth_gives_undefined_scores():
    empty = np.zeros((40, 40), bool)
    scores = score_class(square(), empty)
    for metric in ('dice', 'recall', 'f1', 'hausdorff', 'hd95'):
        assert np.isnan(scores[metric]), metric
    assert scores['precision'] == 0  # predictions exist, all wrong
    assert scores['pred_pct'] > 0


def test_empty_prediction_gives_undefined_precision():
    scores = score_class(np.zeros((40, 40), bool), square())
    assert np.isnan(scores['precision']) and np.isnan(scores['f1'])
    assert scores['dice'] == 0 and scores['recall'] == 0
    assert scores['hausdorff'] == pytest.approx(np.hypot(40, 40))  # nothing found: the largest possible distance


def test_hausdorff_of_a_shifted_square():
    assert hausdorff_distances(square(), square(left=13)) == pytest.approx((3.0, 3.0))
    assert hausdorff_distances(square(), square()) == (0.0, 0.0)


def test_hd95_ignores_a_single_outlier():
    pred = square(shape=(100, 100), size=40)
    pred[90, 90] = True  # one stray pixel far from everything
    hd, hd95 = hausdorff_distances(square(shape=(100, 100), size=40), pred)
    assert hd > 30
    assert hd95 == 0


def gel_labels():
    """Shared labels: a band block and a well block."""
    labels = np.zeros((40, 40), np.uint8)
    labels[20:30, 5:35] = 1
    labels[2:6, 5:35] = 2
    return labels


@pytest.mark.parametrize('segments, groups', [(['band'], ['band']), (['well'], ['well']),
                                              (['band', 'well'], ['band', 'well', 'mean_band_well',
                                                                  'merged_foreground'])])
def test_models_are_only_scored_on_what_they_segment(segments, groups):
    assert metric_groups(segments) == groups
    gt = gel_labels()
    pred = np.where(np.isin(gt, [{'band': 1, 'well': 2}[s] for s in segments]), gt, 0)  # perfect for its classes
    scores = score_image(pred, gt, segments)
    assert list(scores) == groups
    for group in groups:
        assert scores[group]['dice'] == pytest.approx(1.0), group


def test_mean_band_well_and_merged_foreground_differ_on_mixups():
    gt = gel_labels()
    swapped = np.select([gt == 1, gt == 2], [2, 1], 0)  # every band called a well and every well a band
    scores = score_image(swapped, gt, ['band', 'well'])
    assert scores['mean_band_well']['dice'] == 0
    assert scores['merged_foreground']['dice'] == pytest.approx(1.0)
    assert scores['merged_foreground']['hausdorff'] == 0
    assert scores['merged_foreground']['band_well_confusion_pct'] == pytest.approx(100.0)


def test_mean_band_well_is_undefined_without_ground_truth_wells():
    gt = gel_labels()
    gt[gt == 2] = 0
    scores = score_image(gt, gt, ['band', 'well'])
    assert scores['band']['dice'] == pytest.approx(1.0)
    assert np.isnan(scores['well']['dice'])
    for metric in ('dice', 'hausdorff', 'hd95'):
        assert np.isnan(scores['mean_band_well'][metric]), metric


# ---------------------------------------------------------------- segments

def test_macro_dice_averages_each_class_over_the_gels_that_have_it():
    gt = np.zeros((20, 20), np.uint8)
    gt[2:4, :10], gt[10:14, :10] = 2, 1
    missed_well = np.where(gt == 2, 0, gt)
    band_gel = np.where(gt == 2, 0, gt)  # a gel without wells
    false_well = band_gel.copy()
    false_well[0, 0] = 2
    half_band = np.zeros_like(gt)
    half_band[10:12, :10] = 1  # Dice 2/3

    assert class_dice_scores(missed_well, gt, ['band', 'well']) == {'band': 1, 'well': 0}
    assert np.isnan(class_dice_scores(false_well, band_gel, ['well'])['well'])
    assert np.isnan(class_dice_scores(gt, np.zeros_like(gt), ['band'])['band'])

    def score(empty_gel_prediction):
        gels = [(gt, gt, ['band', 'well']), (missed_well, gt, ['band', 'well']),
                (empty_gel_prediction, band_gel, ['band', 'well']),
                (half_band, band_gel, ['band'])]  # the last one has a band-only mask
        scores = {'band': [], 'well': []}
        for pred, truth, scored in gels:
            for name, value in class_dice_scores(pred, truth, scored).items():
                scores[name].append(value)
        return macro_dice(scores)

    expected = {'band': (3 + 2 / 3) / 4, 'well': 0.5, 'foreground': ((3 + 2 / 3) / 4 + 0.5) / 2}
    assert score(band_gel) == pytest.approx(expected)
    assert score(false_well) == score(band_gel)  # a false well where there are none does not count
    assert macro_dice({'band': [0.5], 'well': [np.nan]})['foreground'] == 0.5


def test_false_wells_in_gels_without_wells(make_gel_set, tmp_path):
    from gelgenie.segmentation.metrics.object_metrics import false_objects_in_empty_gels
    table = pd.DataFrame({'gt_pct': [0, 0, 1], 'pred_pct': [2, 0, 5], 'false': [3, 0, 9]})
    assert false_objects_in_empty_gels(table) == {'empty_gels': 2, 'empty_gels_with_false': 1,
                                                         'false_per_empty_gel': 1.5, 'false_area_pct': 1}

    image_dir, mask_dir, names = make_gel_set(n=3, band_only=1)
    tifffile.imwrite(mask_dir / f'{names[2]}.tif', synthetic_mask(wells=False))  # now its three visible wells are false
    evaluate([model_method(ThresholdModel(3), 'm')], [GelSet('set', str(image_dir), str(mask_dir))], str(tmp_path / 'out'),
             figures=False)
    summary = pd.read_csv(tmp_path / 'out/metrics/objects_found/summary.csv').set_index('class').loc['well']
    assert (summary['empty_gels'], summary['empty_gels_with_false'], summary['false_per_empty_gel']) == (1, 1, 3)
    macro = pd.read_csv(tmp_path / 'out/metrics/macro_dice/summary.csv').set_index('class')
    assert macro['dice'].tolist() == [1, 1, 1] and macro.loc[['band', 'well'], 'n'].tolist() == [3, 1]
    text = (tmp_path / 'out' / 'comparison_table.md').read_text()
    assert '| Gels without wells: with false wells | 1/1 (100.0%) |' in text and '| Macro Well Dice | 1.000 (n=1) |' in text


def test_segments_defaults_and_label_conversion():
    assert resolve_segments(None, 2) == ['band'] and resolve_segments(None, 3) == ['band', 'well']
    labels = gel_labels()
    assert (to_model_labels(labels, ['well']) == (labels == 2)).all()
    assert (to_shared_labels((labels == 2).astype(np.uint8), ['well']) == np.where(labels == 2, 2, 0)).all()
    assert (to_shared_labels(labels, ['band', 'well']) == labels).all()


def single_class_model(segment):
    """Perfect band-only or well-only model (outputs: background, that class), built from ThresholdModel."""
    import torch

    class _SingleClass(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = ThresholdModel(3)
            self.n_classes, self.n_channels = 2, 1
            self.keep = 1 if segment == 'band' else 2

        def forward(self, x):
            out = self.inner(x)  # background, band, well
            other = 3 - self.keep
            return torch.stack([out[:, 0] + out[:, other], out[:, self.keep]], dim=1)  # the other class: background

    return _SingleClass()


# ---------------------------------------------------------------- bands and wells found

def test_objects_found_hand_calculated():
    from gelgenie.segmentation.metrics.object_metrics import count_found_objects, find_labelled_objects
    gt, grey = np.zeros((120, 120), np.uint8), np.full((120, 120), 0.1)
    for top, brightness in ((20, 0.5), (50, 0.5), (80, 0.115)):  # two bright bands and a faint one (contrast 1.5%)
        gt[top:top + 6, 20:50] = 1
        grey[top:top + 6, 20:50] = brightness
    gt[5:9, 20:50] = 2
    gt[110, 100:105] = 1  # 5 pixels: too small to count
    pred = np.zeros_like(gt)
    pred[20:24, 20:50] = 1  # covers 4 of 6 rows: found
    pred[50:52, 20:50] = 1  # 2 of 6 rows: not found, but not false either
    pred[80:86, 20:50] = 2  # wrong class: the faint band is missed, and this is a false well
    pred[50:56, 80:110] = 1  # nothing there: false
    bands, wells = count_found_objects(pred, find_labelled_objects(gt, grey), ['band', 'well'])
    areas = [(row.pop('gt_pct'), row.pop('pred_pct')) for row in (bands, wells)]
    assert np.allclose(areas, np.array([(545, 360), (120, 180)]) / 144)  # % of 120 x 120 pixels
    assert bands == {'class': 'band', 'labelled': 3, 'found': 1, 'predicted': 3, 'false': 1, 'faint': 1, 'faint_found': 0}
    assert wells == {'class': 'well', 'labelled': 1, 'found': 0, 'predicted': 1, 'false': 1}


def test_objects_of_an_empty_gel():
    from gelgenie.segmentation.metrics.object_metrics import count_found_objects, find_labelled_objects
    empty = np.zeros((40, 40), np.uint8)
    for row in count_found_objects(empty, find_labelled_objects(empty, empty / 1.0), ['band', 'well']):
        assert row['labelled'] == row['found'] == row['predicted'] == row['false'] == 0


@pytest.mark.parametrize('normalise', [False, True])
def test_darkened_gels(make_gel_set, tmp_path, normalise):
    """A fixed-threshold model fails on dark gels, unless they are normalised after darkening."""
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    tables = evaluate([model_method(ThresholdModel(3), 'm')], gel_sets_from_folders(str(image_dir), str(mask_dir)),
                      str(tmp_path / 'out'), darkening=[16], minmax_norm=normalise, figures=False)
    dice = tables['darkened'].groupby('darkened')['band_dice'].mean()
    assert dice[1] == pytest.approx(1)
    assert dice[16] == pytest.approx(1 if normalise else 0)
    assert 'Band Dice, 16x darker' in (tmp_path / 'out' / 'comparison_table.md').read_text()


def test_each_model_gets_the_images_it_was_trained_on(make_gel_set, tmp_path):
    """Models with different normalisations can be compared in one run, also on darkened gels."""
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    plain, stretched = (model_method(ThresholdModel(3), label) for label in ('plain', 'stretched'))
    stretched.preprocessing = ImageSettings(percentile_norm=True)
    gel_sets = gel_sets_from_folders(str(image_dir), str(mask_dir))
    tables = evaluate([plain, stretched], gel_sets, str(tmp_path / 'out'), darkening=[16], figures=False, run_info={})
    dice = tables['darkened'].groupby(['method', 'darkened'])['band_dice'].mean()
    assert dice['plain', 1] == pytest.approx(1) and dice['plain', 16] == pytest.approx(0)
    assert dice['stretched', 1] == pytest.approx(1) and dice['stretched', 16] == pytest.approx(1)
    recorded = toml.load(tmp_path / 'out' / 'run_info.toml')['methods']
    assert [method['percentile_norm'] for method in recorded] == [False, True]

    tables = evaluate([plain, stretched], gel_sets, str(tmp_path / 'forced'), darkening=[16], figures=False,
                      percentile_norm=False)  # an explicit setting applies to every model
    dice = tables['darkened'].groupby(['method', 'darkened'])['band_dice'].mean()
    assert dice['stretched', 16] == pytest.approx(0)


def test_load_model_reads_the_image_settings_of_the_training_config(make_experiment):
    folder, _ = make_experiment({'model_name': 'dummy', 'classes': 3, 'in_channels': 1})
    assert load_model(str(folder), 1).preprocessing == ImageSettings()
    config = toml.load(folder / 'config.toml')
    config['data'] = {'percentile_norm': True}
    (folder / 'config.toml').write_text(toml.dumps(config))
    assert load_model(str(folder), 1).preprocessing == ImageSettings(percentile_norm=True)


# ---------------------------------------------------------------- pipelines

def read_summary(output, group):
    return pd.read_csv(output / 'metrics' / group / 'summary.csv').set_index(['method', 'metric'])


def model_output(output, method, name, suffix, dataset='set'):
    """A file of one method's outputs for one gel: per_model/<method>/<dataset>/<image>/<image><suffix>."""
    return output / 'per_model' / method / dataset / name / f'{name}{suffix}'


def test_evaluate_band_only_well_only_and_three_class_models(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(num_classes=3, shapes=[(96, 128), (95, 130)])
    methods = [model_method(ThresholdModel(3), 'both'), model_method(single_class_model('band'), 'bands', ['band']),
               model_method(single_class_model('well'), 'wells', ['well'])]
    output = tmp_path / 'out'
    tables = evaluate(methods, gel_sets_from_folders(str(image_dir), str(mask_dir)), str(output), model_outputs=True)

    assert set(tables) == {'band', 'well', 'mean_band_well', 'merged_foreground', 'objects_found'}
    found = tables['objects_found'].groupby(['method', 'class'])[['labelled', 'found', 'false']].sum()
    assert found.index.tolist() == [('bands', 'band'), ('both', 'band'), ('both', 'well'), ('wells', 'well')]
    assert (found['found'] == found['labelled']).all() and (found['false'] == 0).all()
    assert set(tables['band']['method']) == {'both', 'bands'}
    assert set(tables['well']['method']) == {'both', 'wells'}
    assert set(tables['mean_band_well']['method']) == {'both'}
    for group, methods_in_group in (('band', ['both', 'bands']), ('well', ['both', 'wells']),
                                    ('mean_band_well', ['both']), ('merged_foreground', ['both'])):
        summary = read_summary(output, group)
        for method in methods_in_group:
            assert summary.loc[(method, 'dice'), 'mean'] == pytest.approx(1.0), (group, method)
            assert summary.loc[(method, 'hausdorff'), 'mean'] == 0
            assert summary.loc[(method, 'dice'), 'n'] == 2
        for file in ('per_image.csv', 'summary.md', 'by_dataset.csv'):
            assert (output / 'metrics' / group / file).exists()

    for name in names:
        on_disk = tifffile.imread(mask_dir / f'{name}.tif')
        both = tifffile.imread(model_output(output, 'both', name, '_raw_mask.tif'))
        wells = tifffile.imread(model_output(output, 'wells', name, '_raw_mask.tif'))
        bands = tifffile.imread(model_output(output, 'bands', name, '_raw_mask.tif'))
        assert np.array_equal(both, on_disk)
        assert np.array_equal(wells, np.where(on_disk == 2, 2, 0))  # well-only output lands on the well label
        assert np.array_equal(bands, np.where(on_disk == 1, 1, 0))
        # everything one model made for one gel sits in that gel's folder
        assert sorted(p.name for p in model_output(output, 'both', name, '').parent.iterdir()) == sorted(
            f'{name}{suffix}' for suffix in ('_raw_mask.tif', '_map_only.png', '_confidence_map.tif',
                                             '_confidence_viridis.png', '_confidence_overlay.png'))
        assert (output / 'figures' / 'set' / f'{name}.png').exists()

    comparison = (output / 'comparison_table.md').read_text()
    band_section = comparison.split('## Band')[1].split('##')[0]
    assert 'bands' in band_section and 'wells' not in band_section
    assert 'wells' not in comparison.split('## Mean Band-Well')[1].split('##')[0]


def test_gels_without_wells_drop_out_of_well_means(make_gel_set, tmp_path):
    with_wells = make_gel_set(name='wells', n=1)
    without_wells = make_gel_set(name='no_wells', n=1, wells=False)
    output = tmp_path / 'out'
    tables = segment_and_quantitate([ThresholdModel(3)], ['model'], [str(with_wells[0]), str(without_wells[0])],
                                    [str(with_wells[1]), str(without_wells[1])], str(output))
    assert tables['well']['dice'].isna().sum() == 1
    summary = read_summary(output, 'well')
    assert summary.loc[('model', 'dice'), 'n'] == 1 and summary.loc[('model', 'dice'), 'mean'] == pytest.approx(1)
    assert read_summary(output, 'mean_band_well').loc[('model', 'hausdorff'), 'n'] == 1
    assert '(n=1)' in (output / 'metrics' / 'well' / 'summary.md').read_text()
    by_dataset = pd.read_csv(output / 'metrics' / 'band' / 'by_dataset.csv')
    assert sorted(by_dataset['dataset']) == ['no_wells', 'wells']


@pytest.mark.parametrize('num_classes', [2, 3])
def test_segment_and_quantitate_with_a_perfect_model(make_gel_set, tmp_path, num_classes):
    image_dir, mask_dir, names = make_gel_set(num_classes=num_classes, shapes=[(96, 128), (95, 130)])
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(num_classes)], ['model'], str(image_dir), str(mask_dir), str(output),
                           num_classes=num_classes, model_outputs=True)
    assert read_summary(output, 'band').loc[('model', 'dice'), 'mean'] == pytest.approx(1.0)
    groups = sorted(p.name for p in (output / 'metrics').iterdir())
    assert groups == (['band', 'macro_dice', 'objects_found'] if num_classes == 2
                      else ['band', 'macro_dice', 'mean_band_well', 'merged_foreground', 'objects_found', 'well'])
    for name in names:
        saved = tifffile.imread(model_output(output, 'model', name, '_raw_mask.tif'))
        assert np.array_equal(saved, tifffile.imread(mask_dir / f'{name}.tif'))


def test_model_outputs_are_off_by_default(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(num_classes=3)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(3)], ['model'], str(image_dir), str(mask_dir), str(output),
                           run_classical_techniques=True)
    assert not (output / 'per_model').exists()
    assert len(list((output / 'figures' / 'set').glob('*.png'))) == len(names)
    assert (output / 'metrics' / 'band' / 'summary.csv').exists()


def test_band_only_model_ignores_ground_truth_wells(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(2)], ['model'], str(image_dir), str(mask_dir), str(output))
    # ThresholdModel(2) calls bands and wells foreground, so it finds every band but wrongly marks the wells
    band = read_summary(output, 'band')
    assert band.loc[('model', 'recall'), 'mean'] == pytest.approx(1.0)
    assert band.loc[('model', 'precision'), 'mean'] < 1
    assert not (output / 'metrics' / 'well').exists()


def test_quantitation_alongside_classical_methods(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(num_classes=2, noise=0.03)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(2)], ['model'], str(image_dir), str(mask_dir), str(output),
                           run_classical_techniques=True, num_classes=2, model_outputs=True)
    table = pd.read_csv(output / 'metrics' / 'band' / 'per_image.csv')
    assert list(dict.fromkeys(table['method'])) == ['model', 'watershed', 'multiotsu']
    assert read_summary(output, 'band').loc[('model', 'dice'), 'mean'] == pytest.approx(1.0)
    # the classical methods' diagnostic images go into the gel's folder too
    assert model_output(output, 'watershed', names[0], '_watershed_intermediates.png').exists()
    assert model_output(output, 'multiotsu', names[0], '_multiotsu_intermediate.png').exists()
    assert model_output(output, 'watershed', names[0], '_raw_mask.tif').exists()


@pytest.mark.parametrize('mask_classes, model_classes', [(3, 3), (2, 3), (3, 2)])
def test_classical_methods_are_skipped_for_multiclass_quantitation(make_gel_set, tmp_path, mask_classes,
                                                                    model_classes):
    """Watershed and multi-Otsu only find bands, so they are never compared on band + well evaluations."""
    image_dir, mask_dir, _ = make_gel_set(num_classes=mask_classes, n=1)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(model_classes)], ['model'], str(image_dir), str(mask_dir), str(output),
                           run_classical_techniques=True, num_classes=mask_classes, model_outputs=True)
    assert set(pd.read_csv(output / 'metrics' / 'band' / 'per_image.csv')['method']) == {'model'}
    assert not (output / 'per_model' / 'watershed').exists()


def test_classical_methods_are_skipped_for_multiclass_plotting(make_gel_set, tmp_path):
    image_dir, _, _ = make_gel_set(num_classes=3, n=1)
    output = tmp_path / 'out'
    segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(output), run_classical_techniques=True,
                     model_outputs=True)
    assert (output / 'per_model' / 'model').exists()
    assert not (output / 'per_model' / 'watershed').exists()


class EmptyModel(ThresholdModel):
    def forward(self, x):
        out = super().forward(x)
        out[:, 0] = 100.0  # everything predicted as background
        return out


def test_nothing_predicted(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    output = tmp_path / 'out'
    segment_and_quantitate([EmptyModel(2)], ['model'], str(image_dir), str(mask_dir), str(output), num_classes=2)
    summary = read_summary(output, 'band')
    assert summary.loc[('model', 'dice'), 'mean'] == 0
    assert summary.loc[('model', 'precision'), 'n'] == 0  # undefined without predictions
    assert np.isfinite(summary.loc[('model', 'hausdorff'), 'mean'])


def test_segment_reproduces_masks_without_scoring(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(num_classes=3)
    output = tmp_path / 'out'
    segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(output), model_outputs=True)
    for name in names:
        saved = tifffile.imread(model_output(output, 'model', name, '_raw_mask.tif'))
        assert np.array_equal(saved, tifffile.imread(mask_dir / f'{name}.tif'))
    assert len(list((output / 'figures' / 'set').glob('*.png'))) == len(names)
    assert not (output / 'metrics').exists()


@pytest.mark.parametrize('function', ['segment_and_plot', 'segment_and_quantitate'])
def test_requested_map_colours_are_used(make_gel_set, tmp_path, function):
    image_dir, mask_dir, names = make_gel_set(num_classes=3, n=1)
    output = tmp_path / 'out'
    colours = dict(band_colour=(10, 20, 30), well_colour=(200, 100, 50), model_outputs=True)
    if function == 'segment_and_plot':
        segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(output), **colours)
    else:
        segment_and_quantitate([ThresholdModel(3)], ['model'], str(image_dir), str(mask_dir), str(output), **colours)
    mask = tifffile.imread(mask_dir / f'{names[0]}.tif')
    rgba = np.array(Image.open(model_output(output, 'model', names[0], '_map_only.png')))
    assert tuple(rgba[mask == 1][0][:3]) == colours['band_colour']
    assert tuple(rgba[mask == 2][0][:3]) == colours['well_colour']
    assert (rgba[mask == 0][:, 3] == 0).all()  # background transparent


def test_test_time_augmentation_keeps_a_perfect_result(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=3, n=1)
    output = tmp_path / 'out'
    segment_and_quantitate([ThresholdModel(3)], ['model'], str(image_dir), str(mask_dir), str(output),
                           multi_augment=True)
    assert read_summary(output, 'merged_foreground').loc[('model', 'dice'), 'mean'] == pytest.approx(1.0)


def test_duplicate_method_labels_raise(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(n=1)
    with pytest.raises(ValueError, match='own label'):
        evaluate([model_method(ThresholdModel(3), 'm'), model_method(ThresholdModel(3), 'm')],
                 gel_sets_from_folders(str(image_dir), str(mask_dir)), str(tmp_path / 'out'))


# ---------------------------------------------------------------- test sets and run folders

def make_data_root(make_gel_set, tmp_path):
    """data/zenodo/<lab>/test_images + test_masks for two labs, plus an external set."""
    import shutil
    root = tmp_path / 'data'
    for lab, n in (('zenodo/lab_a', 2), ('zenodo/lab_b', 1), ('external', 1)):
        image_dir, mask_dir, _ = make_gel_set(name=lab.replace('/', '_'), n=n)
        target = root / lab
        target.mkdir(parents=True)
        shutil.copytree(image_dir, target / 'test_images')
        shutil.copytree(mask_dir, target / 'test_masks')
    return root


def test_select_gel_sets_filters_and_excludes(make_gel_set, tmp_path):
    root = make_data_root(make_gel_set, tmp_path)
    sets = select_gel_sets(root)
    assert [s.name for s in sets] == ['external', 'zenodo/lab_a', 'zenodo/lab_b']
    sets = select_gel_sets(root, datasets=['zenodo'], exclude_images=['zenodo_lab_a_gel_0'], invert=['lab_b'])
    assert [s.name for s in sets] == ['zenodo/lab_a', 'zenodo/lab_b']
    assert [len(s.images()) for s in sets] == [1, 1]
    assert [s.invert for s in sets] == [False, True]
    with pytest.raises(ValueError, match='No matching'):
        select_gel_sets(root, datasets=['nothing'])


def test_preset_with_listed_validation_and_test_gels(make_gel_set, tmp_path, monkeypatch):
    import shutil
    from gelgenie.segmentation.evaluation import test_sets
    root = make_data_root(make_gel_set, tmp_path)
    for kind in ('images', 'masks'):
        shutil.copytree(root / 'zenodo/lab_a' / f'test_{kind}', root / 'zenodo/lab_a' / f'val_{kind}')
    preset = dict(datasets=['zenodo'], exclude_datasets=[], exclude_images=[], splits=('test', 'val'),
                  gels={('lab_a', 'val'): ['zenodo_lab_a_gel_1'], ('lab_b', 'test'): ['zenodo_lab_b_gel_0']})
    monkeypatch.setitem(test_sets.PRESETS, 'picked', preset)
    sets = select_gel_sets(root, 'picked')
    assert [(s.name, len(s.images())) for s in sets] == [('zenodo/lab_b', 1), ('zenodo/lab_a/val', 1)]
    assert len(select_gel_sets(root)) == 3  # validation folders are only used by presets that ask for them

    evaluate_benchmarks([model_method(ThresholdModel(3), 'm')], str(root), str(tmp_path / 'out'),
                        {'all': select_gel_sets(root), 'picked': sets}, darkening=(), run_info={}, figures=False)
    summary = (tmp_path / 'out' / 'benchmark_summary.md').read_text()
    assert '## all (4 gels)' in summary and '## picked (2 gels)' in summary
    assert toml.load(tmp_path / 'out' / 'additional_benchmarks' / 'picked' / 'run_info.toml')['test_set'] == 'picked'

    preset['gels'][('lab_b', 'test')] = ['missing']
    with pytest.raises(ValueError, match='missing'):
        select_gel_sets(root, 'picked')


def test_run_folder_refuses_to_overwrite(tmp_path):
    folder = prepare_run_folder(tmp_path, 'run')
    (tmp_path / 'run' / 'file.txt').write_text('x')
    with pytest.raises(FileExistsError):
        prepare_run_folder(tmp_path, 'run')
    assert prepare_run_folder(tmp_path, 'run', overwrite=True) == folder


def test_evaluate_writes_run_info(make_gel_set, tmp_path):
    image_dir, mask_dir, names = make_gel_set(n=1)
    output = tmp_path / 'out'
    evaluate([model_method(ThresholdModel(3), 'm')], [GelSet('set', str(image_dir), str(mask_dir))], str(output),
             run_info={'run_name': 'test'}, figures=False)
    info = toml.load(output / 'run_info.toml')
    assert info['run_name'] == 'test'
    assert info['methods'][0]['segments'] == ['band', 'well']
    assert info['images'] == [f'set/{names[0]}']


# ---------------------------------------------------------------- quick_seg CLI

@pytest.mark.parametrize('single_image', [False, True])
def test_quick_seg_cli(make_gel_set, make_experiment, tmp_path, single_image):
    from click.testing import CliRunner
    from gelgenie.segmentation.evaluation import segmentation_pipeline
    image_dir, _, names = make_gel_set(num_classes=3)
    folder, _ = make_experiment({'model_name': 'dummy', 'classes': 3}, epochs=(1,), name='exp')
    target = image_dir / f'{names[0]}.tif' if single_image else image_dir
    output = tmp_path / 'out'
    result = CliRunner().invoke(segmentation_pipeline, ['-me', 'exp', '1', '-p', str(folder.parent),
                                                        '-i', str(target), '-o', str(output), '--model_outputs'])
    assert result.exit_code == 0, result.output + repr(result.exception)
    produced = sorted(p.name for p in (output / 'per_model' / 'exp' / 'set').glob('*/*_raw_mask.tif'))
    expected = names[:1] if single_image else names
    assert produced == sorted(f'{n}_raw_mask.tif' for n in expected)


def test_quick_seg_cli_simplest_use(make_gel_set, make_experiment, tmp_path):
    """The example in quick_seg --help and the README: one model folder and epoch, one image, one output folder."""
    from click.testing import CliRunner
    from gelgenie.segmentation.evaluation import segmentation_pipeline
    image_dir, _, names = make_gel_set(num_classes=3, n=1)
    folder, _ = make_experiment({'model_name': 'dummy', 'classes': 3}, epochs=(1,), name='exp')
    output = tmp_path / 'out'
    result = CliRunner().invoke(segmentation_pipeline, ['-me', str(folder), 'best', '-i',
                                                        str(image_dir / f'{names[0]}.tif'), '-o', str(output)])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert sorted(str(p.relative_to(output)) for p in output.rglob('*') if p.is_file()) == [
        f'figures/set/{names[0]}.png']


def test_quick_seg_cli_writes_run_info_without_masks(make_gel_set, make_experiment, tmp_path):
    from click.testing import CliRunner
    from gelgenie.segmentation.evaluation import segmentation_pipeline
    image_dir, _, names = make_gel_set(n=1)
    folder, _ = make_experiment({'model_name': 'dummy', 'classes': 3}, epochs=(1,), name='exp')
    result = CliRunner().invoke(segmentation_pipeline, ['-me', str(folder), 'best', '-i', str(image_dir),
                                                        '-o', str(tmp_path / 'runs'), '--run_name', 'no_masks'])
    assert result.exit_code == 0, result.output + repr(result.exception)
    info = toml.load(tmp_path / 'runs' / 'no_masks' / 'run_info.toml')
    assert info['scored'] is False
    assert info['images'] == [f'set/{names[0]}']


def test_quick_seg_cli_on_a_data_root_with_several_models(make_gel_set, make_experiment, tmp_path):
    from click.testing import CliRunner
    from gelgenie.segmentation.evaluation import segmentation_pipeline
    root = make_data_root(make_gel_set, tmp_path)
    three, _ = make_experiment({'model_name': 'dummy', 'classes': 3}, epochs=(1,), name='three')
    wells, _ = make_experiment({'model_name': 'dummy', 'segments': ['well']}, epochs=(1,), name='wells')
    result = CliRunner().invoke(segmentation_pipeline, [
        '-me', str(three), '1', '-me', str(wells), 'best', '--data_root', str(root), '--datasets', 'zenodo',
        '-o', str(tmp_path / 'runs'), '--run_name', 'cli_run'])
    assert result.exit_code == 0, result.output + repr(result.exception)
    run = tmp_path / 'runs' / 'cli_run'
    info = toml.load(run / 'run_info.toml')
    assert [m['segments'] for m in info['methods']] == [['band', 'well'], ['well']]
    assert len(info['images']) == 3
    assert set(pd.read_csv(run / 'metrics' / 'well' / 'per_image.csv')['method']) == {'three', 'wells'}
    assert set(pd.read_csv(run / 'metrics' / 'band' / 'per_image.csv')['method']) == {'three'}


def test_older_interface_is_marked_deprecated(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(n=1)
    with pytest.warns(DeprecationWarning, match='evaluate'):
        segment_and_quantitate([ThresholdModel(3)], ['model'], str(image_dir), str(mask_dir), str(tmp_path / 'a'))
    with pytest.warns(DeprecationWarning, match='segment'):
        segment_and_plot([ThresholdModel(3)], ['model'], str(image_dir), str(tmp_path / 'b'))


@pytest.mark.parametrize('band_only', [1, 2])
def test_wells_are_not_scored_in_band_only_gels(make_gel_set, tmp_path, band_only):
    image_dir, mask_dir, _ = make_gel_set(n=2, band_only=band_only)
    tables = evaluate([model_method(ThresholdModel(3), 'perfect')], [GelSet('set', str(image_dir), str(mask_dir))],
                      str(tmp_path / 'out'), darkening=(4,))
    assert len(tables['band']) == 2 and (tables['band']['dice'] == 1).all()
    assert len(tables.get('well', [])) == 2 - band_only
    objects = tables['objects_found']
    assert (objects['false'] == 0).all() and (objects['class'] == 'well').sum() == 2 - band_only
