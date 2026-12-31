# GelGenie tests

From `python-gelgenie/`:

```bash
pip install -e ".[dev]"
pytest # run all tests, including slow training runs
pytest -m "not slow"  # skip training runs, much faster
```

That's all you normally need (about 30 s). The ONNX tests skip unless the `onnx` extra is installed.

| File | Covers |
|---|---|
| `test_package_safety.py` | Static (never imports) check that no package module changes files when imported; `legacy/` is not installed; console scripts exist |
| `test_configs.py` | Shipped configs, defaults, the CLI > config file > defaults priority order, and `segments` / `classes` |
| `test_models.py` | Every registered architecture builds and runs; `model_eval_load` (fixed and `best` epoch, resumed logs); TorchScript and ONNX exports match PyTorch |
| `test_data.py` | Image loading (8/16-bit, RGB(A)), normalisation, inversion, padding round trips, mask checks, masks converted to each model's labels (band-only, well-only), pairing images with masks across folders, augmentations (also that dataloader workers draw different ones), batches, train/val split |
| `test_lane_analysis.py` | Finding lanes from wells or bands, split bands, filters, ladder sizes, and the command-line script with and without prompts |
| `test_model_converter.py` | Converting a two-class checkpoint to three classes, and training from the result |
| `test_evaluation.py` | Metrics and their empty-mask rules, which metric groups each model gets (band-only, well-only, band + well), `evaluate` / `segment` output layout (per-gel model outputs, off by default), the deprecated `segment_and_quantitate` / `segment_and_plot`, bands and wells found, darkened gels, benchmarks, classical baselines, map colours, test-time augmentation, test-set selection, run folders, the `quick_seg` CLI (incl. several models on a data root) |
| `test_training.py` | Losses, one-epoch CPU runs, a well-only model, the extra validation scores and example figures, running without wandb, resuming and fine-tuning stages, seeded runs, the Macro Dice (the same in training and evaluation) and choosing the best epoch, device choice (MPS, a stand-in TPU) |
| `test_training_logs.py` | Reading old and new training logs, the `best` / `best_all_stages` / `best_from_<N>` epoch rules and their `selection_metric`, validation Dice |
| `test_real_model.py` | A real trained model on real labelled gels (skipped unless configured, see below) |

## Ground rules

- **Tests only write inside pytest's temporary folders.** Every test also runs with its temporary folder as the
  working directory. Never point a test at real data folders for writing.
- **Never import modules wholesale** to "smoke test" them: several scripts move or overwrite files on import.
  `test_package_safety.py` checks this statically instead.
- **Tests describe correct behaviour.** Known bugs are not marked as expected failures or skipped: a failing
  test is the bug report. Skips are only for missing hardware, optional packages or local data.
- Synthetic gels come from `conftest.py`: each class has a fixed grey level, and `ThresholdModel` recovers the
  masks exactly, so a correct evaluation pipeline must report perfect scores.

## Real model tests

`test_real_model.py` loads a trained model and segments labelled test gels. It only reads both, and is skipped
unless you point it at them:

```bash
pytest tests/test_real_model.py --model-dir /path/to/experiment_folder --data-dir /path/to/matthew_gels
```

The data folder must contain `test_images/` and `test_masks/`. The mean band Dice (`metrics/band/summary.csv`) must reach 0.8 (change with
`--min-dice`). The 3-class C2026 model scores 0.859 on the 8 `matthew_gels` test gels.

## To do: GitHub runners

`.github/workflows/python-tests.yml` runs everything except `needs_data` on CPU for each push. Still to set up:

- [ ] **Real-model workflow**, run by hand (`workflow_dispatch`) or nightly rather than on every push, so pushes stay fast:
  - [ ] Download the public 2-class checkpoints from Hugging Face (`mattaq/GelGenie-Universal-Dec-2023`,
        `mattaq/GelGenie-Universal-FineTune-May-2024`) and cache them between runs (`actions/cache`).
  - [ ] Provide a few small labelled gels: either commit them under `tests/` or fetch specific files from the
        Zenodo dataset ([10.5281/zenodo.13218469](https://doi.org/10.5281/zenodo.13218469)).
  - [ ] Pass them with `--model-dir` / `--data-dir` and set a Dice floor per model (`--min-dice`).
  - [ ] 3-class model: not public yet. Either host it in a private Hugging Face repo with an access token stored
        as a GitHub secret, or add it once it is released.
- [ ] **MPS:** keep the `mps` tests local for now. As far as we know, GitHub's Apple Silicon runners don't expose
      the GPU to PyTorch; check before relying on them.
