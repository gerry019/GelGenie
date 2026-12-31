GelGenie Python
==============================

This is the CLI and Python version of GelGenie, which allows for model training, analysis and quick inference.

## Installation

To install the GelGenie python package and its dependencies in development mode:

- Create a new python environment (Conda or otherwise, python 3.12+),
- Install PyTorch using the correct command for your OS and hardware (GPU or otherwise) from here: https://pytorch.org/get-started/locally/.  Use version 2.15 (`"torch>=2.15,<2.16"` in the pip command): PyTorch 2.16 removed the TorchScript functions that GelGenie and MONAI need.
- Clone this repository to your local machine (`git clone https://github.com/mattaq31/GelGenie.git`)
- Finally, run the following command from the `./python-gelgenie` directory:

`pip install -e .`

- This also installs all core dependencies, which are declared in `pyproject.toml`.  Optional extras are available for experiment tracking (`wandb`), ONNX export (`onnx`) and nnU-Net training plots (`plotting`), e.g. `pip install -e ".[wandb,onnx]"`, or `pip install -e ".[all]"` for everything.
- Install the dependencies with pip rather than conda, since mixing the two can load duplicate copies of libraries such as OpenMP.
- The above process will allow you to import the gelgenie functions anywhere, as well as access the CLI commands.  Any changes you make to the code will be immediately reflected in the package.

## Code Organization
The root directory for all python code is `python-gelgenie`.  Within this directory, the code is organized as follows:
- `gelgenie` contains the main package code, including the model architectures, training and evaluation scripts, and the CLI commands.
- `figures_and_plots` contains analysis code that is not part of the package:
    - `nat_comms_2025_figures` contains the entire analysis code (a mixture of Python scripts and Jupyter notebooks) used to generate the results and plots in the main GelGenie paper. This code is not intended for general use, but is provided for transparency and reproducibility.  The code here makes use of the functions within the `gelgenie` package.
    - `other_visualizations` contains scripts for additional figures and animations.

The `gelgenie` package is organized as follows:

- `classical_tools` contains watershed and multiotsu thresholding segmentation (`watershed_segmentation.py`), used as a classical baseline when evaluating models.
- `segmentation` contains the main deep learning architectures and training systems.   Functionality is split up into folders as follows:
    - `data_handling`: Contains functions for preparing and augmenting datasets, as well as the dataset classes themselves.
    - `networks`:  Contains the main U-Net architectures.  Most networks are imported from dependencies with minor tweaks, but the setup allows for the easy addition of new custom architectures. Also includes the DAUNet architecture (`networks/DAUNet`).
    - `training`: Contains functions for training models, including the main training loop, the losses (`losses.py`) and the training configuration class.  Runs on CPU, CUDA GPUs, Apple Silicon and TPUs (`devices.py`).  Also contains several example configuration files.
    - `evaluation`: Contains functions for model inference and evaluation, along with comparisons with classical methods.
    - `metrics`: Segmentation metrics for evaluation (Dice, precision, recall, Hausdorff distances) and the Dice scores logged during training.
    - `plotting`: Figures saved during evaluation (overlays, error maps, confidence maps) and training (metric curves, example segmentations).
    - `lane_analysis`: Organises segmented bands into lanes (from the wells or from the band positions) and estimates their sizes from a ladder (`run_lane_analysis.py`).
    - `helper_functions`: Shared helpers: what a model segments (`segments.py`), training logs and epoch selection (`training_logs.py`), converting a two-class checkpoint into a three-class model for transfer learning (`two_three_class_model_converter.py`) and general file utilities.
- `model_packaging` contains model exporters: TorchScript and ONNX conversion for the GelGenie QuPath extension (the `export_model` command) and BioImage.IO packaging for ImageJ/DeepImageJ (`bioimage_io`).
- `legacy` contains older code kept for reference only and not installed with the package: dataset preparation scripts, EDDIE cluster tools, nnU-Net scripts and early scratch notebooks.  Several of these scripts move or overwrite files as soon as they are run, so read them before using them (see `legacy/README.md`).

## Training a Model

Training a model involves several steps, including preparing the dataset, setting up the training configuration and running the training loop.  

### Preparing Data

Preparing data for training is simple - you simply need to create two folders, one with the original gel images and another with the corresponding ground-truth segmentation masks.  Each image and mask should have the same name, but the mask should always be a .tif file (the image can have any extension).  Segmentation masks can be generated using QuPath or using the GelGenie extension (see [here](../qupath-gelgenie/README.md)) or any other method you prefer.  For segmentation mask formatting details, check out our dataset on Zenodo: [10.5281/zenodo.13218469](https://doi.org/10.5281/zenodo.13218469).  Further settings are available for more complex dataset setups (see below).

Mask pixel values should be 0 for background, 1 for bands and 2 for wells (if labelled).  Our three-class dataset, which includes wells, is also on Zenodo: [10.5281/zenodo.23695284](https://doi.org/10.5281/zenodo.23695284).

Once the dataset is prepared, you will need to split it into a training, validation and test set partition.  You can do this manually, adapt our `legacy/data_scripts/data_split.py` script (read it first: it moves files) or generate the split on the fly using the `split_training_dataset` flag (only available for a single input folder currently).  If you use our Zenodo datasets, the data has already been split for training.

### Setting up Training Config

There are a large number of different configuration options available for training.  The easiest way to supply these options and keep track of your selections is to use .toml configuration files.  An example config file used for the GelGenie paper is available at `gelgenie/segmentation/training/config_files/specific_models/nat_comms_2025_configs/base_unet_training_only.toml`.

Some settings to be aware of:

- **What the model segments:** set `segments` in the `[model]` section to `["band"]`, `["well"]` or `["band", "well"]`.  Alternatively, set only `classes`: 2 means bands only and 3 means bands and wells.  The masks are converted to match automatically.
- **Class weighting:** `class_loss_weighting = true` weights the loss by how rare each class is in the training masks.  The weights are computed automatically, and `class_loss_weight_damper` can scale them (one multiplier per class, background included).
- **Validation:** besides the Dice scores, every validation logs the share of bands, faint bands and wells found, and the Dice on darkened copies of the validation gels (`darkened_validation`, `[]` turns it off).
- **Best epoch:** `selection_metric` is the validation score that picks the `best` epoch.  Set it to `"Macro Foreground Dice Score"` to use the same calculation as in evaluation (bands and wells are each averaged over the gels that have them).
- **Example segmentations:** saved every `sample_frequency` epochs (default 10; 0 turns them off).
- **Hardware:** set `device` in the `[processing]` section to `"cpu"`, `"gpu"` (CUDA, or Apple Silicon if there is no CUDA) or `"tpu"` (requires PyTorch/XLA).  If the requested device is not available, training falls back to another one.

For a full explanation of all the config options, run `gelseg_train --help`, or see the comments in `gelgenie/segmentation/training/config_files/defaults/global_defaults.toml`, which also lists the default values.  

### Running the Training Loop

The main class (`TrainingHandler`) that takes care of training is located at `gelgenie/segmentation/training/core_training.py`.  The training loop is effectively organised by instantiating the handler and then running the `full_training()` method.  The code itself contains a full description of how supplied options are used and the training system is setup.  In brief:
- The dataset is loaded in and tested for compatibility with the system.
- The model is instantiated and the optimizer and scheduler are setup.  If training is being resumed, the specified model checkpoint is loaded.
- The `wandb` tracking/visualization system is setup to allow for real-time tracking (if enabled).  You will need to install the `wandb` extra, create your own account and setup the API key to use this system.  Set `wandb_project` and `wandb_entity` in the `[training]` section to choose where runs are logged, or set `wandb_track = false` to turn tracking off.
- Once everything is ready, the training loop is started, which consists of iterating over the training and validation sets, calculating the loss and backpropagating the gradients.  Model checkpoints are saved throughout training, according to the settings supplied.  Automatic cleaning of old checkpoints is also possible (see the `model_cleanup_frequency` parameter for details).
  
Full usage of the training system can be seen in the `gelgenie/segmentation/routine_training.py` script.  The training loop can also be run from the CLI using the `gelseg_train` command (see below).

### Resuming Training, Fine-Tuning and Transfer Learning

**Resuming a run:** use the same config file with `load_checkpoint` in the `[training]` section set to the epoch number of a checkpoint in the run's `checkpoints` folder.  The experiment name and output directory must match the original run, and `epochs` should be the final epoch at which training stops.  The model, optimizer and scheduler states are restored.  Set `reset_optimizer = true` to skip loading the optimizer state (required when changing optimizer type).  If `lr` or the scheduler `restart_period` in the config differ from the checkpoint, the new values are applied.

**Fine-tuning:** also set `fine_tune = true` to start a new training stage from the checkpoint.  The training logs record the stage of each epoch, so fine-tuning epochs can be told apart from those of the starting model.

**Transfer learning from a two-class checkpoint:** a two-class model has two output channels, so its checkpoint must first be converted using `gelgenie/segmentation/helper_functions/two_three_class_model_converter.py`:

1. Download a two-class checkpoint (`.pth`) from Hugging Face: [GelGenie-Universal-Dec-2023](https://huggingface.co/mattaq/GelGenie-Universal-Dec-2023) (epoch 579) or [GelGenie-Universal-FineTune-May-2024](https://huggingface.co/mattaq/GelGenie-Universal-FineTune-May-2024) (epoch 590).
2. Run the conversion, naming the output `checkpoint_epoch_<epoch>.pth`:

    ```bash
    python two_three_class_model_converter.py --checkpoint path/to/checkpoint.pth --output path/to/checkpoint_epoch_579.pth
    ```

    All layers with matching names and shapes are transferred; the final segmentation layer is randomly initialised.  Training creates a new optimizer and scheduler from its config.  Leave out `--output` to only list which layers would be transferred.  The defaults match the GelGenie U-Nets (`smp_unet` with a `resnet18` encoder) and three output classes; run with `--help` for the other options.
3. Place the converted file in `<base_dir>/<experiment_name>/checkpoints`.
4. In the config, set `model_name` and `encoder_name` to those of the checkpoint (`smp_unet` and `resnet18` for the models above), `classes = 3`, `load_checkpoint` to the epoch number, `fine_tune = true` and `epochs` to the final epoch.  Then run `gelseg_train --parameter_config path/to/config.toml`.

## Evaluating a Model

### Quick start: one model, one gel

The simplest way to segment a gel is the `quick_seg` command:

```bash
quick_seg -me path/to/model_folder best -i path/to/gel.png -o path/to/output
```

- `path/to/model_folder` is a trained model's experiment folder (it holds `config.toml` and `checkpoints/`).
- `best` picks the checkpoint with the best validation Dice.  A checkpoint number such as `590` also works.
- `-i` takes a single image or a folder of images.

This writes one figure, `path/to/output/figures/<folder>/<gel>.png`, showing the gel with the model's bands (and wells, for a model that segments them).  Useful extra options:

- `--model_outputs`: also save the model's label map and confidence maps (see below).
- `--mask_folder path/to/masks`: score the model against ground-truth masks (same file names as the images).
- `--device mps` (Apple Silicon) or `--device cuda`: run on the GPU.
- `--invert all`: for gels with dark bands on a light background.

`quick_seg --help` lists every option.  The same command can compare several models (repeat `-me`) on whole test sets (`--data_root`, `--test_set`) in a named run folder (`--run_name`).

### Output folder

| Path | Contents |
|---|---|
| `figures/<dataset>/<gel>.png` | Every model's result on the gel, side by side.  With masks: the ground truth and an error map for each model |
| `per_model/<model>/<dataset>/<gel>/` | Only with `--model_outputs`: everything one model made for one gel (listed below) |
| `metrics/band/`, `metrics/well/`, `metrics/mean_band_well/`, `metrics/merged_foreground/` | With masks: per-gel metrics, mean ± SD and means per dataset, one folder per metric group |
| `metrics/objects_found/` | With masks: how many labelled bands and wells were found, how many faint bands, and how many false ones |
| `metrics/macro_dice/` | With masks: the mean Dice of each class over the gels that have it, and the mean of these class means |
| `comparison_table.md` | With masks: every metric group side by side |
| `run_info.toml` | With `--run_name`: the settings, models and gels of the run |

A model is only scored on the classes it segments (a band-only model gets `metrics/band/` only).  `mean_band_well` averages the band and well values, and `merged_foreground` treats bands and wells as one class.

Each `per_model/<model>/<dataset>/<gel>/` folder holds:
- `<gel>_raw_mask.tif`: the predicted label map (0 background, 1 band, 2 well), the input of the post-segmentation pipelines below
- `<gel>_map_only.png`: bands and wells in colour on a transparent background, to lay over the gel
- `<gel>_confidence_map.tif`: the per-pixel confidence (highest class probability)
- `<gel>_confidence_viridis.png` and `<gel>_confidence_overlay.png`: the confidence map on its own, and each band or well coloured by its mean confidence

### From a Python script

The same pipelines can be run from Python.  `evaluate` scores the models against ground-truth masks; `segment` only segments, for gels without masks:

```python
from gelgenie.segmentation.evaluation.core_functions import evaluate, segment
from gelgenie.segmentation.evaluation.models import load_model
from gelgenie.segmentation.evaluation.test_sets import gel_sets_from_folders

models = [load_model('path/to/model_folder', 'best', label='my_model')]  # an experiment folder and an epoch
gels = gel_sets_from_folders('path/to/test_images', 'path/to/test_masks')  # leave out the masks for segment()

evaluate(models, gels, 'path/to/output', device='mps', model_outputs=True)  # scores, figures and tables
# segment(models, gels, 'path/to/output', device='mps')                     # figures only
```

Both write the output folder described above (`model_outputs=True` is the `--model_outputs` flag) and support band-only, well-only and band + well models.  Several models can be compared by listing them, and `select_gel_sets` picks whole test sets from a data folder (as `quick_seg --data_root --test_set` does).  Other options include test-time augmentation (`tta`), `percentile_norm` and `minmax_norm` (by default, each model gets the normalisation it was trained with) and inverted images (`gel_sets_from_folders(..., invert=True)`).

`evaluate(..., darkening=[4, 16])` also scores the models on copies of the gels that are 4 and 16 times darker, which shows whether a model copes with other intensity ranges.  `evaluate_benchmarks` runs `evaluate` on several test sets and writes their main scores to `benchmark_summary.md`.  By default these are `main` (the test set to report), `most_difficult_gels` (10 gels, to see quickly whether a change helps) and `validation`; the results of the last two go into `additional_benchmarks/`.

Two complete examples are in `gelgenie/scripts/`: `gertrude_thesis_regen_results.py` compares several models on a test set, and `gertrude_thesis_with_lane_analysis.py` follows the same evaluation with a lane analysis of every gel.

The scripts that produced the paper's results use an older interface, `segment_and_quantitate` and `segment_and_plot` (in `evaluation/legacy_paper_functions.py`).  It is deprecated and kept only so those scripts still run.

## Post-Segmentation Analysis

`gelgenie/segmentation/lane_analysis/run_lane_analysis.py` organises the bands of segmented gels into lanes, measures how far each band migrated and estimates its size from a ladder lane.  Point it at a folder of label maps, such as the output of `quick_seg --model_outputs` (subfolders are searched too):

```bash
python run_lane_analysis.py --input_folder path/to/per_model --output_folder path/to/results
```

**Finding lanes:** by default (`--lanes auto`), gels with wells use the wells and all others use the band positions.

- `--lanes wells`: each well starts a lane running straight down to the next well below it, or to the bottom of the gel.  Migration is measured from the well.  Bands outside these lanes are not measured; the report gives their number.
- `--lanes bands`: bands at a similar horizontal position form a lane, with a fitted (possibly tilted) axis.  Wells are ignored and migration is measured from the top of the image.

**Ladder:** the script shows the numbered lanes, proposes the lane with the most bands as the ladder, and asks for its sizes.  Several ladder lanes can be used.  For runs without prompts, use `--non_interactive --ladder_sizes "1000,750,500,250"`.  Gels without a usable ladder still get migration distances, but no sizes.  Sizes are never extrapolated beyond the ladder's range.

**Filters:** very small bands and wells are removed, as are those with a mean confidence below 0.8 if there is a confidence map (`<gel>_confidence_map.tif` next to `<gel>_raw_mask.tif`).  Turn the filters off with `--no_area_filter` and `--no_confidence_filter`.  Label maps with other names can be selected with `--mask_pattern`.

Each gel gets a figure (`<gel>_lanes.png`), a table of its bands (`<gel>_distances.csv`) and a text report (`<gel>_report.txt`), in the same subfolders as the input.  `analysis_log.txt` lists how each gel went.

The same analysis can be run on one gel from Python:

```python
from gelgenie.segmentation.lane_analysis.run_lane_analysis import analyse_gel

lanes, table, notes = analyse_gel('path/to/gel_raw_mask.tif', 'path/to/results', ladder_sizes=[1000, 750, 500, 250])
```

`lanes` holds the lanes and their bands, `table` is the band table (a pandas DataFrame) and `notes` explains any missing sizes.  Without `interactive=True`, the lane with the most bands is used as the ladder.

## CLI Commands

These commands can be run from anywhere using a command line terminal.  They directly call the python functions in the `gelgenie` package and are automatically updated with the latest version of the code if installed using the instructions above.

- `gelseg_train`: Main function for training a segmentation model.  Full options and parameters available by running `gelseg_train --help`.
- `quick_seg`: Quick segmentation of a single image or a folder of images using pre-trained model(s), with optional scoring against ground-truth masks.  See [Quick start](#quick-start-one-model-one-gel) for the simplest use; full options are listed by `quick_seg --help`.
- `export_model`: Main function for converting a PyTorch model checkpoint into either an onnx or torchscript format model for use by the GelGenie QuPath extension.  Full options and parameters available by running `export_model --help`.
    - ONNX export requires additional packages, which can be installed using `pip install -e ".[onnx]"`.

## Running the Tests

The test suite lives in `tests/` and uses synthetic gels, so no data download is needed. Install the test extra and run pytest from the `python-gelgenie` directory:

```bash
pip install -e ".[dev]"
pytest
```

See [tests/README.md](tests/README.md) for what each file covers, the ground rules for writing tests and how to run the optional checks against a real model.

## Developing new Models and Features

New contributions to improve or add additional functionality is welcome!  Some ideas on things to improve could include:

- More tests to ensure new changes do not break any existing functionality
- New architectures or loss functions to improve segmentation performance
- New data augmentation techniques to improve model generalization
- New evaluation metrics or visualizations to better understand model performance
- Expanded documentation for new developers
- Some way to export models to onnx with dynamic input sizes for OpenCV
