# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
gertrude_thesis_regen_results.py followed by a lane analysis of every gel, without prompts.

Edit the settings below, then run:  python gertrude_thesis_with_lane_analysis.py  (in the GGV2 env).

The evaluation outputs are those of gertrude_thesis_regen_results.py, plus each model's label maps (per_model/).  The
lane analysis (segmentation/lane_analysis) then runs on each model's label map of each gel and, with
LANES_ON_GROUND_TRUTH, on its ground-truth mask, as a reference for the models' lanes.  Its outputs go to
<run>/lane_analysis/<model or ground_truth>/<dataset>/<gel>/ (figure, band table, report), plus:
  * lane_summary.csv: one row per gel and source: lanes, how they were found, bands, bands outside all lanes, notes;
  * lane_counts.md: the number of lanes per gel for each source, side by side.

Without LADDER_SIZES no sizes are estimated, only migration distances: the test gels use different ladders.  With it,
the lane with the most bands is the ladder of each gel, and gels whose ladder has a different number of bands get no
sizes.  Models that do not segment wells (G2023, G2024) find lanes from the band positions.
"""

import os

import pandas as pd

from gelgenie.segmentation.data_handling.dataloaders import find_masks
from gelgenie.segmentation.evaluation.core_functions import evaluate_benchmarks, model_output_folder
from gelgenie.segmentation.evaluation.models import load_model, pick_device
from gelgenie.segmentation.evaluation.run_folder import prepare_run_folder
from gelgenie.segmentation.evaluation.tables import to_markdown
from gelgenie.segmentation.evaluation.test_sets import select_gel_sets
from gelgenie.segmentation.helper_functions.general_functions import image_stem
from gelgenie.segmentation.lane_analysis.run_lane_analysis import analyse_gels, write_log
from gelgenie.segmentation.plotting.evaluation_figures import MASK_SUFFIX
from gertrude_thesis_regen_results import thesis_table  # same folder

# ------------------------------------------------------------------ settings
BASE = '/Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26'

# (label, experiment folder, epoch): epoch is a number, 'best', 'best_all_stages' or 'best_from_<N>'
MODELS = [
    ('C2026', f'{BASE}/models/C2026-3Class-Gel-Segmentation-Expanded-Aug-2026', 998),
    ('G2023', f'{BASE}/models/G2023', 'best'),
    ('G2024', f'{BASE}/models/G2024', 'best'),
]

DATA_ROOT = f'{BASE}/data'          # searched for */test_images + */test_masks folders
TEST_SET = 'main'                   # 'main' (thesis 15-image set), 'multiclass_partition', 'external1', 'external2'
                                    # or None for every test folder found
EXTRA_BENCHMARKS = ['most_difficult_gels', 'validation']   # also evaluated, without a lane analysis
DARKENING = [4, 16]                 # list of separate tests: also score the gels with all pixel values divided by 4 (a dim
                                    # exposure), and by 16 (like 12-bit data saved in a 16-bit file).  []: off
DATASETS = []                       # keep only test folders whose path contains one of these, e.g. ['matthew_gels']
EXCLUDE_IMAGES = []                 # image names (no extension) to skip
INVERT = []                         # invert test folders whose path contains one of these ('all': every folder)

OUTPUT_ROOT = f'{BASE}/model_eval/prototyping'
RUN_NAME = 'c2026_g2023_g2024_best_main_test_set_lanes'
OVERWRITE = False                   # allow writing into an existing, non-empty run folder
DEVICE = 'auto'                     # 'auto' (cuda > mps > cpu), 'cpu', 'mps' or 'cuda'

# Lane analysis
LANE_METHOD = 'auto'                # 'auto' (wells if a gel has any, else bands), 'wells' or 'bands'
LADDER_SIZES = None                 # sizes of the ladder bands, top to bottom, e.g. [10000, 8000, ...], or None
LANES_ON_GROUND_TRUTH = True        # also analyse the ground-truth masks
AREA_FILTER = True                  # remove very small bands and wells
CONFIDENCE_FILTER = True            # remove model detections with a mean confidence below 0.8
# ---------------------------------------------------------------------------


def lane_analysis(run_folder, methods, gel_sets):
    """
    Runs the lane analysis of every model's label map of every gel (and of its ground-truth mask) and writes
    lane_summary.csv, lane_counts.md and analysis_log.txt.
    :return: lane_summary as a DataFrame
    """
    lane_folder = os.path.join(run_folder, 'lane_analysis')

    def job(source, gel_set, image, label_map=None):
        """(<source>/<dataset>/<gel>, label map, output folder), with folders laid out as evaluation's per_model/."""
        folder = model_output_folder(run_folder, source, gel_set.name, image_stem(image))
        name = os.path.relpath(folder, os.path.join(run_folder, 'per_model'))
        return name, label_map or os.path.join(folder, image_stem(image) + MASK_SUFFIX), os.path.join(lane_folder, name)

    model_jobs, truth_jobs = [], []
    for gel_set in gel_sets:
        images = gel_set.images()
        model_jobs += [job(method.label, gel_set, image) for method in methods for image in images]
        if LANES_ON_GROUND_TRUTH:
            masks = find_masks(gel_set.image_dir, gel_set.mask_dir, images)
            truth_jobs += [job('ground_truth', gel_set, image, mask) for image, mask in zip(images, masks)]

    settings = dict(method=LANE_METHOD, ladder_sizes=LADDER_SIZES, interactive=False, area_filter=AREA_FILTER)
    results = analyse_gels(model_jobs, confidence_filter=CONFIDENCE_FILTER, **settings)
    results += analyse_gels(truth_jobs, confidence_filter=False, **settings)  # masks have no confidence map
    write_log(os.path.join(lane_folder, 'analysis_log.txt'), results)

    rows = []
    for name, outcome in results:
        source, dataset, gel = name.split(os.sep)
        row = {'source': source, 'dataset': dataset, 'gel': gel}
        if isinstance(outcome, Exception):
            row['notes'] = f'FAILED: {outcome}'
        else:
            lanes, table, notes = outcome
            row.update(lanes=len(lanes.lanes), found_from=lanes.method, bands=len(table),
                       bands_outside_lanes=len(lanes.unassigned), sized_bands=int(table['size_bp_kDa'].notna().sum()),
                       notes='; '.join(notes))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(lane_folder, 'lane_summary.csv'), index=False)

    counts = summary.assign(gel=summary['dataset'] + '/' + summary['gel']).pivot(index='gel', columns='source',
                                                                                 values='lanes')
    counts = counts[summary['source'].unique()].map(lambda n: '-' if pd.isna(n) else int(n))  # '-': failed
    with open(os.path.join(lane_folder, 'lane_counts.md'), 'w') as f:
        f.write(f'# Lanes found per gel\n\nLane method `{LANE_METHOD}`; ground truth = the gel\'s mask.\n\n'
                + to_markdown(counts, index_name='Gel') + '\n')
    return summary


if __name__ == '__main__':
    device = pick_device(DEVICE)
    methods = [load_model(folder, epoch, label) for label, folder, epoch in MODELS]
    gel_sets = select_gel_sets(DATA_ROOT, TEST_SET, DATASETS, exclude_images=EXCLUDE_IMAGES, invert=INVERT)
    benchmarks = {TEST_SET or 'all': gel_sets, **{name: select_gel_sets(DATA_ROOT, name) for name in EXTRA_BENCHMARKS}}
    run_folder = prepare_run_folder(OUTPUT_ROOT, RUN_NAME, OVERWRITE)
    for method in methods:
        print(f'Model {method.label}: {method.folder} (epoch {method.epoch}, segments {method.segments})')
    print(f'Device: {device}')

    run_info = {'run_name': RUN_NAME, 'data_root': DATA_ROOT, 'device': str(device),
                'model_outputs': True, 'lane_method': LANE_METHOD, 'ladder_sizes': LADDER_SIZES or [],
                'lanes_on_ground_truth': LANES_ON_GROUND_TRUTH, 'area_filter': AREA_FILTER,
                'confidence_filter': CONFIDENCE_FILTER}
    # the label maps (per_model/) are the input of the lane analysis
    results = evaluate_benchmarks(methods, DATA_ROOT, run_folder, benchmarks, DARKENING, title=RUN_NAME,
                                  run_info=run_info, device=device, model_outputs=True)
    tables = results[TEST_SET or 'all']

    check = (f'# {RUN_NAME}: thesis Table 4.9 layout\n\nTest set `{TEST_SET}`.  Mean ± SD over gels (sample SD).\n\n'
             'Sources: Foreground Dice = Mean Band-Well Dice (metrics/mean_band_well); Foreground Precision and '
             'Recall = Merged Foreground (metrics/merged_foreground); Band and Well = metrics/band and metrics/well.\n')
    for method in methods:
        if 'band' in method.segments and 'well' in method.segments:
            check += (f'\n## {method.label}\n\nModel `{method.folder}` epoch {method.epoch}.\n\n'
                      + to_markdown(thesis_table(tables, method.label)) + '\n')
    with open(os.path.join(run_folder, 'thesis_table_check.md'), 'w') as f:
        f.write(check)

    summary = lane_analysis(run_folder, methods, gel_sets)

    print('\n' + open(os.path.join(run_folder, 'comparison_table.md')).read())
    print('\n' + check)
    print('\n' + open(os.path.join(run_folder, 'lane_analysis', 'lane_counts.md')).read())
    failed = summary['notes'].fillna('').str.startswith('FAILED').sum()
    print(f'Lane analysis: {len(summary) - failed} of {len(summary)} gels analysed.  Outputs written to {run_folder}')
