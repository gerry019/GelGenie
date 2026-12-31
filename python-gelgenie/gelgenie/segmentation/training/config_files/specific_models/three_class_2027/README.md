# Three-class training configs (2027)

Training configs for the three-class (background / band / well) models go here, one `.toml` per run.
The configs used for the original Nature Communications 2025 paper are in `../nat_comms_2025_configs/`.

- `c2027_v2_masks_percentile_groupnorm.toml` trains on the gelgenie_2027 dataset, with the corrected v2 masks.
- `c2027_old_masks_percentile_groupnorm.toml` is its control: the same gels and settings, with the training masks from before the corrections.
  Both are validated on the v2 masks. The main comparison is epoch 300 of both; the `best` epoch of each is the second one.
  Both use our default seed (`seed = 8`), so they start from the same weights and see the gels in the same order. To repeat the pair, run both
  with another seed (`--seed 9`).
- `early_attempts_with_old_masks/` holds the first four 2027 configs, which used the 185 training gels and masks of zenodo_oct_2026.
- The `c2026_from_scratch*.toml` configs repeat Gertrude's C2026 model on those same gels.
