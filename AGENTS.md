# AGENTS.md — GelGenie

Orientation guide for AI agents (and humans) working in this repository. Read this first.

## Overview

**GelGenie** is an AI-based system for gel-electrophoresis image analysis: it segments gel images
with deep learning models and automates the downstream band-quantitation workflow. The project has
two independent components:

- **`python-gelgenie/`** — a PyTorch package for preparing datasets, building segmentation
  architectures, and training / evaluating / running models.
- **`qupath-gelgenie/`** — a [QuPath](https://qupath.github.io) extension (Java + JavaFX) that gives
  end users a one-click GUI for running GelGenie models and analysing/exporting the results.

> **⚠️ The `qupath/` directory at the repo root is NOT part of GelGenie.** It is an untracked local
> clone of the upstream QuPath application (currently v0.7.0), kept only as a reference for QuPath's own build,
> CI, and API patterns. **Never edit files under `qupath/`** — it is not committed to this repo
> (`git ls-files qupath/` returns nothing).

### Current development context

This checkout is a **fork** (`origin = gerry019/GelGenie`, Gertrude's fork). Since the last upstream
commit by Matthew (`23fae2f`, Jul 2025), Gertrude extended GelGenie to **3-class segmentation**
(background / bands / **wells**) so that lanes can eventually be anchored to gel wells. That work is
functional but partly incomplete on the Java side and carries some leftover debug code — see
[Known issues](#known-issues) and `ROADMAP.md`.

## Repository layout

```
├── python-gelgenie/     # PyTorch training/inference package (see below)
├── qupath-gelgenie/     # QuPath Java extension (see below)
├── catalog.json         # QuPath extension catalog (points Extension Manager at release jars)
├── logo/                # Branding assets
├── README.md            # User-facing project README
├── ROADMAP.md           # Phased plan for upcoming work + git integration strategy
└── qupath/              # ⚠️ Untracked upstream QuPath clone — reference only, do not edit
```

## Python component (`python-gelgenie/`)

Package root is `python-gelgenie/gelgenie/`, split into:

- **`classical_tools/`** — non-ML segmentation (watershed / multi-Otsu), the classical baseline in evaluation.
- **`segmentation/`** — the deep-learning core:
  - `networks/` — U-Net / MONAI model gateways (`model_configure`).
  - `data_handling/` — datasets (`ImageDataset`, `ImageMaskDataset`), augmentations, dataloader prep.
  - `training/` — `core_training.py` (`TrainingHandler`), `devices.py` (all CPU/CUDA/MPS/TPU differences), setup
    helpers, and a large
    `config_files/` tree of TOML configs (`defaults/`, and `specific_models/` with `nat_comms_2025_configs/` and
    the new `three_class_2027/`).
  - `evaluation/` — inference/eval (`core_functions.py`), the standalone lane pipelines
    (`quantitative_analysis_well_guided.py`, `quantitative_analysis_well_independent.py`), and the
    `quick_seg` CLI.
  - `helper_functions/`, `checkpoint_handling/` (2→3-class transfer-learning scripts).
- **`model_packaging/`** — `export_model` CLI (TorchScript/ONNX for QuPath) and `bioimage_io/`
  (BioImage.IO/DeepImageJ packaging + ImageJ macros). Export is due a review alongside the QuPath side.
- **`legacy/`** — reference-only code, **excluded from the installed package** (`pyproject.toml`) and not
  maintained: `data_scripts/` (incl. the `data_split.py` that moves files on import), `eddie/`,
  `nnunet_scripting_analysis/`, `notebook_testing_and_evaluation/`. Never import these to "test" them.

Sibling non-package dirs: `tests/` (pytest suite, see below) and `figures_and_plots/` (`nat_comms_2025_figures/` = the original paper's
analysis, `other_visualizations/`) is reproducibility material, not part of the installed package.

### Install & run

```bash
# Install PyTorch first per https://pytorch.org/get-started/locally/ (OS/GPU-specific), then:
pip install -e python-gelgenie
```

Packaging lives in `pyproject.toml` (dependencies with minimum versions, extras `wandb`/`onnx`/`plotting`/`all`/`dev`,
entry points). There is no `requirements.txt`. Requires Python 3.12+.

CLI entry points:

| Command          | Purpose                                    |
|------------------|--------------------------------------------|
| `gelseg_train`   | Train a segmentation model                 |
| `quick_seg`      | Run inference / evaluation on a folder     |
| `export_model`   | Export a model (e.g. to TorchScript)       |

**Tests:** `pip install -e ".[dev]"` then `pytest` from `python-gelgenie/` (~30 s, synthetic gels only). Rules
are in `tests/README.md`: tests write only to `tmp_path`, never import modules wholesale, and known bugs are
**left failing** (no xfail/skip): the red tests are the current bug list. CI: `.github/workflows/python-tests.yml`
(CPU, skips `needs_data`). Real-model checks: `pytest tests/test_real_model.py --model-dir ... --data-dir ...`.

**Training is TOML-config-driven.** Configs live under `segmentation/training/config_files/`.
Parameters are merged in priority order: **CLI flags > `--parameter_config` > `--user_default_config`
> `global_defaults.toml`**. Sections are merged key by key (`environment_setup.merge_configs`). The paper configs
(`nat_comms_2025_configs/`) contain hardcoded EDDIE-cluster absolute paths; training has no other EDDIE-specific
settings (the batch tools are in `legacy/eddie/`).

**Devices:** `device = "gpu"` uses CUDA, or MPS on Apple Silicon; `"tpu"` uses `torch_xla` (Colab and Google Cloud
TPU VMs). Every device difference lives in `training/devices.py`; the training loop has no device branches. TPU runs
are only checked by hand (tests use a stand-in `torch_xla`). wandb is optional; set `wandb_project`/`wandb_entity`
in the config.

**Training stages and 'best' epochs:** starting from a checkpoint with `fine_tune = true` begins a new stage (the first
run is stage 0). A plain resume stays in the checkpoint's stage. Each log row has a `Stage` column, and each session
writes its own `training_logs/training_stats*.csv`. `helper_functions/training_logs.py` reads all of them and
translates old column names (`Dice Score` → `Mean Band-Well Dice Score`). `select_epoch` / `model_eval_load` accept an
epoch number, `best` (latest fine-tuning round), `best_all_stages` or `best_from_<N>`. Every `best` option only considers
epochs with a saved checkpoint and maximises validation Mean Band-Well Dice.

## Java component (`qupath-gelgenie/`)

A standalone Gradle project (its own wrapper) implementing a QuPath extension. Key classes:

- **`GelGenie.java`** — extension entry point; registers the `Extensions > GelGenie` menu.
- **`ui/UIController.java`** (+ `resources/.../ui/gelgenie_control.fxml`) — the main control panel:
  model/device selection, inference, background correction, band visualisation & editing toggles,
  embedded bar chart.
- **`ui/TableController.java`** (+ `gelgenie_table.fxml`) — the data table; `computeTableColumns()`
  does the band **volume quantitation** (raw + global/local/rolling-ball background-corrected, plus
  normalisation). `ui/BandEntry.java` is its row model.
- **`models/`** — `ModelInterfacing` (downloads the HuggingFace model registry), `GelGenieModel`
  (per-model descriptor, incl. `num_classes`), `ModelRunner` (inference: an **OpenCV/ONNX** path and
  a **DJL/TorchScript** path).
- **`djl_processing/`** — Deep Java Library translators & transforms (`GelSegmentationTranslator`,
  `NnUNetSegmentationTranslator`, `ChannelSquisher`, `ImageInvert`, `DivisibleSizePad`, `MpsSupport`).
- **`tools/`** — `SegmentationMap` (export label images), `BandSorter` (group bands into lanes via
  X-overlap sweep, assign `LaneID`/`BandID`), comparators `CentroidCompareX` / `LaneBandCompare`,
  `ImageTools` (pixel extraction).
- **`graphics/EmbeddedBarChart.java`** — band-volume bar charts & intensity histograms.

### Build

```bash
cd qupath-gelgenie
./gradlew build        # produces build/libs/qupath-gelgenie-<version>.jar (shadow/fat jar)
./gradlew test         # runs the JUnit 5 suite (currently just GelGenieClassesTest)
```

- Targets **QuPath 0.7.0** (`settings.gradle.kts`), via plugin
  `io.github.qupath.qupath-extension-settings` v0.2.1 and `com.gradleup.shadow` 8.3.5.
- Extension coordinates: `group = io.github.mattaq31`, `version = 2.0.0` (unreleased; release builds take it from the git tag).
- **JDK:** the toolchain defaults to JDK 25, which the local Gradle (8.14.2) can't parse — the build
  dies with `IllegalArgumentException: 25.0.3` before compiling. Run under JDK 21/22, e.g.
  `JAVA_HOME=<jdk22> ./gradlew build`. (`gradlew` may lack the executable bit; invoke as `sh ./gradlew`.)
- **Tests** need no `build.gradle.kts` wiring: `testImplementation(libs.junit)` (JUnit 5.11.0) is
  declared and `useJUnitPlatform()` + the toolchain come from the `qupath-conventions` plugin. Put
  tests under `src/test/java/qupath/ext/gelgenie/...`.

### Running QuPath + the extension together (IntelliJ dev setup)

There are **two nested git repos**: this GelGenie fork (`gertrude_gelgenie_fork/`, tracks
`qupath-gelgenie/`) and the untracked upstream **`qupath/`** clone (its own repo — never commit there).

- **Open the GelGenie fork as the IntelliJ project** (`gertrude_gelgenie_fork/`, or `qupath-gelgenie/` —
  IntelliJ finds the fork's `.git` at the parent). This makes the **fork** the VCS root, so all
  extension commits/branches land in the right place. In Settings → Version Control, unregister the
  nested `qupath/` root so the reference clone doesn't clutter changelists.
- **Link both Gradle builds** in the Gradle tool window: `qupath-gelgenie/` (edit/test the extension)
  and `qupath/` (launch). The `qupath/include-extra` file already `includeBuild`s `../qupath-gelgenie`,
  so running `qupath-app`'s **`run`** task (it applies the `application` plugin, mainClass
  `qupath.QuPath`) compiles the *live* extension source and starts QuPath with GelGenie loaded.
  QuPath is a **multi-project** build, so in the Gradle tool window the task is nested under
  `QuPath → qupath-app → Tasks → application → run` (not the top node) — easiest is a hand-made Gradle
  Run Configuration: tasks `run` (or `:qupath-app:run`), Gradle project = the `qupath` build.
  Set the **Gradle JVM to 21/22** (Settings → Build Tools → Gradle) or it dies with the JDK-25 error
  above. Verified working: the run launches with **Extensions → GelGenie** present in the menu.
- Do **not** invert the composite build (extension `includeBuild`ing `../qupath`): the extension's
  settings resolve QuPath from Maven, so that route needs dependency substitution, collides two
  `libs` version catalogs, and commits a dev-only local path — more fragile for no gain.

### Distribution

Build jar → attach to a GitHub **Release** tagged `vX.Y.Z` → add/update the matching entry in the
root **`catalog.json`**, which QuPath's Extension Manager reads to install/update the extension.

## 3-class model status (bands / wells / background)

Class indices: **0 = background, 1 = Gel Band, 2 = Well**. Gertrude threaded a `num_classes`
parameter through both components (models default to 2 for backward compatibility).

- **Python:** dataloaders, augmentations, training metrics (per-class Dice), visualisation, and the
  lane pipelines (`quantitative_analysis_well_*.py`) support 3 classes.
- **Java — works:** the **DJL/TorchScript** inference path splits the output into separate
  **"Gel Band"** and **"Well"** annotation classes (distinct colours; `BandID` vs `WellID`).
- **Java — does NOT yet work:** the **OpenCV/ONNX** path is still hardcoded to 2 classes; and wells
  never reach the **data table, charts, or export** (all band-only). Treat wells as "created but
  downstream-dead" until the roadmap work lands.

## Conventions

- **Licence headers:** every new Python/Java source file starts with these two lines (in a `/* */` block for Java),
  whoever writes it. Names and rights holders go in `AUTHORS`, not in file headers:
  ```python
  # SPDX-FileCopyrightText: The GelGenie Authors
  # SPDX-License-Identifier: Apache-2.0
  ```
  Never remove existing `University of Edinburgh` lines. If code is moved or adapted from a file that has one, carry the
  line over. Third-party code keeps its own notice and is listed in `AUTHORS`; do not add GPL code to the package.
- **Python:** TOML configs for training.
- **Java:** package root `qupath.ext.gelgenie`; UI strings in `resources/.../ui/strings.properties`
  (i18n); FXML for layout; extension registered via
  `META-INF/services/qupath.lib.gui.extensions.QuPathExtension`.
- **Segmentation classes:** `GelGenieClasses` (enum `BACKGROUND`/`GEL_BAND`/`WELL` in class-index
  order, plus the standalone `GLOBAL_BACKGROUND` PathClass constant) is the **single source of truth**
  for the 3-class names, indices and colours. Use `GEL_BAND.getPathClass()` to create annotations,
  `GEL_BAND.matches(obj)` to test them, and `GelGenieClasses.classNames(n)` for translator class
  lists — **do not re-introduce raw `"Gel Band"`/`"Well"` literals or colour ints** (they were
  previously scattered across 7 files). Covered by `GelGenieClassesTest`.
- **AI assistance:** do not add AI co-author trailers or "Generated with" lines to commits or PRs. The human author is
  responsible for the code; AI assistance is disclosed once, in `README.md` (Development & Support).
- **Git / authorship:** this is a multi-author project (Matthew + Gertrude + others). When
  integrating cross-author branches upstream, **use a regular merge, not squash**, so per-commit
  authorship is preserved. See `ROADMAP.md`.

## Known issues (confirmed; don't rediscover)

**Python**
- `segmentation/evaluation/quantitative_analysis_well_*.py`: prompt with `input()` for the ladder lane and
  sizes unless `--non_interactive` is passed; the two scripts duplicate most of their code. The well-guided
  one clusters **one well per lane**; the well-independent one uses DBSCAN on band x-centroids.
- `segmentation/checkpoint_handling/*.py`: hardcoded Colab `sys.path`/paths.
- `segmentation/evaluation/core_functions.py` `segment_and_plot`: hardcodes band/well colours,
  ignoring the passed arguments.

**Java**
- `GelGenie.java:53`: leftover `System.err.println("GelGenie.installExtension HIT")` debug print.
- `models/ModelRunner.java` OpenCV path (~194-262): hardcoded 2-class; 3-class models only work via
  DJL.
- `ui/TableController.java:470`: band-only filter — wells excluded from quantitation/table.
- `tools/LaneBandCompare.java`: sorts on `BandID` only; doesn't understand `WellID`.
- `num_classes` relies on the registry JSON field with no validation/UI surface (silently 2).
- `settings.gradle.kts` 0.6.0→0.7.0 bump is currently **uncommitted**; `catalog.json` still declares
  `version_range.min: v0.6.0`.
