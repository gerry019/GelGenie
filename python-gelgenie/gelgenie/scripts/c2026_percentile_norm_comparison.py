# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
C2026 against C2026-2 on the thesis test set, as in gertrude_thesis_regen_results.py, but with every gel
percentile-normalised before it goes to the models (0.1-99.9% of its pixel values stretched to 0-1).

Edit the settings below, then run:  python c2026_percentile_norm_comparison.py  (in the GGV2 env).

Neither model was trained with percentile normalisation, so this only shows its effect at inference.  The results go to
<OUTPUT_ROOT>/<RUN_NAME>/ (metrics/<group>/, comparison_table.md, figures/).  Compare them with the c2026_new_comp run,
which has the same models and gels without the normalisation.
"""

from gelgenie.segmentation.evaluation.core_functions import evaluate
from gelgenie.segmentation.evaluation.models import load_model, pick_device
from gelgenie.segmentation.evaluation.run_folder import prepare_run_folder
from gelgenie.segmentation.evaluation.test_sets import select_gel_sets

# ------------------------------------------------------------------ settings
BASE = '/Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26'

# (label, experiment folder, epoch): epoch is a number, 'best', 'best_all_stages' or 'best_from_<N>'
MODELS = [
    ('C2026', f'{BASE}/models/C2026-3Class-Gel-Segmentation-Expanded-Aug-2026', 998),
    ('C2026-2', f'{BASE}/models/c2026_from_scratch_smart_batching_dec_2026', 520),  # the epoch used in c2026_new_comp
]

DATA_ROOT = f'{BASE}/data'          # searched for */test_images + */test_masks folders
TEST_SET = 'main'                   # 'main' (thesis 15-image set), 'multiclass_partition', 'external1', 'external2'
                                    # or None for every test folder found
PERCENTILE_NORM = True

OUTPUT_ROOT = f'{BASE}/model_eval/prototyping'
RUN_NAME = 'c2026_new_comp_percentile_norm'
OVERWRITE = False                   # allow writing into an existing, non-empty run folder
DEVICE = 'auto'                     # 'auto' (cuda > mps > cpu), 'cpu', 'mps' or 'cuda'
MODEL_OUTPUTS = False               # also save each model's label and confidence maps (per_model/)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    device = pick_device(DEVICE)
    methods = [load_model(folder, epoch, label) for label, folder, epoch in MODELS]
    gel_sets = select_gel_sets(DATA_ROOT, TEST_SET)
    run_folder = prepare_run_folder(OUTPUT_ROOT, RUN_NAME, OVERWRITE)

    run_info = {'run_name': RUN_NAME, 'data_root': DATA_ROOT, 'test_set': TEST_SET or '', 'device': str(device),
                'percentile_norm': PERCENTILE_NORM, 'model_outputs': MODEL_OUTPUTS}
    evaluate(methods, gel_sets, run_folder, percentile_norm=PERCENTILE_NORM, device=device,
             model_outputs=MODEL_OUTPUTS, title=RUN_NAME, run_info=run_info)

    with open(f'{run_folder}/comparison_table.md') as f:
        print('\n' + f.read())
    print(f'Outputs written to {run_folder}')
