# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
C2026, C2026-2 and the percentile normalisation + GroupNorm model on the validation gels (original, 4x and 16x darker).
Run with:  python c2027_percentile_groupnorm_validation.py  (in the GGV2 env).
"""

from gelgenie.segmentation.evaluation.core_functions import evaluate
from gelgenie.segmentation.evaluation.models import load_model, pick_device
from gelgenie.segmentation.evaluation.run_folder import prepare_run_folder
from gelgenie.segmentation.evaluation.test_sets import select_gel_sets

BASE = '/Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26'
RUN_NAME = 'c2027_full_comparison_first_batch'
MODELS = [  # (label, experiment folder, epoch)
    ('C2026', 'C2026-3Class-Gel-Segmentation-Expanded-Aug-2026', 998),
    ('C2026-2', 'c2026_from_scratch_smart_batching_dec_2026', 520),
    ('C2026-2-100', 'c2026_from_scratch_smart_batching_dec_2026', 100),
    ('C2027-GN', 'c2027_percentile_groupnorm', 100),
    ('C2027-Aug', 'c2027_signal_augs', 100),
    ('C2027-GN-Aug', 'c2027_percentile_groupnorm_signal_augs', 100),
    ('C2027-Multi', 'c2027_multi_transform', 100),
    ('C2027-GN-Aug-Best', 'c2027_percentile_groupnorm_signal_augs', 'best'),
    ('C2027-Multi-Best', 'c2027_multi_transform', 'best')
]

if __name__ == '__main__':
    methods = [load_model(f'{BASE}/models/{folder}', epoch, label) for label, folder, epoch in MODELS]
    run_folder = prepare_run_folder(f'{BASE}/model_eval/prototyping', RUN_NAME)
    evaluate(methods, select_gel_sets(f'{BASE}/data', 'validation'), run_folder, device=pick_device('auto'),
             darkening=(4, 16), run_info={'run_name': RUN_NAME, 'test_set': 'validation', 'darkening': [4, 16]})
