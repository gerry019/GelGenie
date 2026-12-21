# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Regenerates the test-set results of Gertrude's thesis (Table 4.9) and compares models on the same gels.

Edit the settings below, then run:  python gertrude_thesis_regen_results.py  (in the GGV2 env).

Each model is scored on the classes it segments: band and well on their own and, for band + well models, Mean
Band-Well and Merged Foreground.  The results go to <OUTPUT_ROOT>/<RUN_NAME>/ (metrics/<group>/,
comparison_table.md, figures/).  thesis_table_check.md lays out each band + well model like thesis Table 4.9.  The
thesis's 'Foreground' row mixes two metric groups: its Dice is the Mean Band-Well Dice, and its precision and recall
are the Merged Foreground values.
"""

import os

import pandas as pd

from gelgenie.segmentation.evaluation.core_functions import evaluate
from gelgenie.segmentation.evaluation.models import load_model, pick_device
from gelgenie.segmentation.evaluation.run_folder import prepare_run_folder
from gelgenie.segmentation.evaluation.tables import mean_sd_text, summarise, to_markdown
from gelgenie.segmentation.evaluation.test_sets import select_gel_sets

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
DATASETS = []                       # keep only test folders whose path contains one of these, e.g. ['matthew_gels']
EXCLUDE_IMAGES = []                 # image names (no extension) to skip
INVERT = []                         # invert test folders whose path contains one of these ('all': every folder)

OUTPUT_ROOT = f'{BASE}/model_eval/prototyping'
RUN_NAME = 'c2026_g2023_g2024_best_main_test_set'
OVERWRITE = False                   # allow writing into an existing, non-empty run folder
DEVICE = 'auto'                     # 'auto' (cuda > mps > cpu), 'cpu', 'mps' or 'cuda'
MODEL_OUTPUTS = False               # also save each model's label and confidence maps (per_model/)
# ---------------------------------------------------------------------------

# Table 4.9 layout: row -> {column: (metric group, metric)}
THESIS_TABLE = {
    'Foreground': {'Dice': ('mean_band_well', 'dice'), 'Precision': ('merged_foreground', 'precision'),
                   'Recall': ('merged_foreground', 'recall')},
    'Band': {'Dice': ('band', 'dice'), 'Precision': ('band', 'precision'), 'Recall': ('band', 'recall')},
    'Well': {'Dice': ('well', 'dice'), 'Precision': ('well', 'precision'), 'Recall': ('well', 'recall')},
}


def thesis_table(tables, label):
    """Table 4.9 for one band + well model: metrics as rows, Foreground/Band/Well as columns, as mean ± SD text."""
    columns = {}
    for row, cells in THESIS_TABLE.items():
        columns[row] = []
        for group, metric in cells.values():
            summary = summarise(tables[group][tables[group]['method'] == label], [metric]).iloc[0]
            columns[row].append(mean_sd_text(summary['mean'], summary['sd'], int(summary['n'])))
    return pd.DataFrame(columns, index=['Dice', 'Precision', 'Recall'])


if __name__ == '__main__':
    device = pick_device(DEVICE)
    methods = [load_model(folder, epoch, label) for label, folder, epoch in MODELS]
    gel_sets = select_gel_sets(DATA_ROOT, TEST_SET, DATASETS, exclude_images=EXCLUDE_IMAGES, invert=INVERT)
    run_folder = prepare_run_folder(OUTPUT_ROOT, RUN_NAME, OVERWRITE)
    for method in methods:
        print(f'Model {method.label}: {method.folder} (epoch {method.epoch}, segments {method.segments})')
    print(f'Device: {device}')

    run_info = {'run_name': RUN_NAME, 'data_root': DATA_ROOT, 'test_set': TEST_SET or '', 'device': str(device),
                'model_outputs': MODEL_OUTPUTS}
    tables = evaluate(methods, gel_sets, run_folder, device=device, model_outputs=MODEL_OUTPUTS, title=RUN_NAME,
                      run_info=run_info)

    check = (f'# {RUN_NAME}: thesis Table 4.9 layout\n\nTest set `{TEST_SET}`.  Mean ± SD over gels (sample SD).\n\n'
             'Sources: Foreground Dice = Mean Band-Well Dice (metrics/mean_band_well); Foreground Precision and '
             'Recall = Merged Foreground (metrics/merged_foreground); Band and Well = metrics/band and metrics/well.\n')
    for method in methods:
        if 'band' in method.segments and 'well' in method.segments:
            check += (f'\n## {method.label}\n\nModel `{method.folder}` epoch {method.epoch}.\n\n'
                      + to_markdown(thesis_table(tables, method.label)) + '\n')
    with open(os.path.join(run_folder, 'thesis_table_check.md'), 'w') as f:
        f.write(check)

    print('\n' + open(os.path.join(run_folder, 'comparison_table.md')).read())
    print('\n' + check)
    print(f'Outputs written to {run_folder}')
