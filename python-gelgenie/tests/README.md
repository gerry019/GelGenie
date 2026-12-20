# GelGenie tests

```bash
pip install -e ".[dev]"            # from python-gelgenie/; add ,onnx to include the ONNX export tests
pytest                             # whole suite (about 30 s on a laptop)
pytest -m "not slow"               # skip training runs
pytest tests/test_data.py -k pad   # one file / matching tests
```

| File | Covers |
|---|---|
| `test_package_safety.py` | Static (never imports) check that no package module changes files when imported; `legacy/` is not installed; console scripts exist |
| `test_configs.py` | Shipped configs, defaults, and the CLI > config file > defaults priority order |
| `test_models.py` | Every registered architecture builds and runs; `model_eval_load` (fixed and `best` epoch, resumed logs); TorchScript and ONNX exports match PyTorch |
| `test_data.py` | Image loading (8/16-bit, RGB(A)), normalisation, inversion, padding round trips, mask checks, folder pairing, augmentations, train/val split |
| `test_evaluation.py` | Dice maths, `segment_and_quantitate` / `segment_and_plot` with a perfect stand-in model, classical baselines, map colours, test-time augmentation, the `quick_seg` CLI |
| `test_training.py` | Losses, one-epoch CPU runs, running without wandb, resuming, MPS |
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

`test_real_model.py` loads a trained model and segments labelled test gels. It only reads both.

```bash
GELGENIE_TEST_MODEL_DIR=/path/to/experiment_folder \
GELGENIE_TEST_DATA_DIR=/path/to/zenodo_oct_2026/matthew_gels \
pytest tests/test_real_model.py
```

`GELGENIE_TEST_DATA_DIR` must contain `test_images/` and `test_masks/`. The band Dice threshold defaults to 0.8
(`GELGENIE_TEST_MIN_DICE`). The 3-class C2026 model scores 0.859 on the 8 `matthew_gels` test gels.

## To do: GitHub runners

`.github/workflows/python-tests.yml` runs everything except `needs_data` on CPU for each push. Still to set up:

- [ ] **Real-model workflow**, run by hand (`workflow_dispatch`) or nightly rather than on every push, so pushes stay fast:
  - [ ] Download the public 2-class checkpoints from Hugging Face (`mattaq/GelGenie-Universal-Dec-2023`,
        `mattaq/GelGenie-Universal-FineTune-May-2024`) and cache them between runs (`actions/cache`).
  - [ ] Provide a few small labelled gels: either commit them under `tests/` or fetch specific files from the
        Zenodo dataset ([10.5281/zenodo.13218469](https://doi.org/10.5281/zenodo.13218469)).
  - [ ] Point `GELGENIE_TEST_MODEL_DIR` / `GELGENIE_TEST_DATA_DIR` at them and set a Dice floor per model
        (`GELGENIE_TEST_MIN_DICE`).
  - [ ] 3-class model: not public yet. Either host it in a private Hugging Face repo with an access token stored
        as a GitHub secret, or add it once it is released.
- [ ] **MPS:** keep the `mps` tests local for now. As far as we know, GitHub's Apple Silicon runners don't expose
      the GPU to PyTorch; check before relying on them.
