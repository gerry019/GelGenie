GelGenie Python
==============================

This is the CLI and Python version of GelGenie, which allows for model training, analysis and quick inference.

## Installation

**Thesis development version:** clone the [project fork](https://github.com/gerry019/GelGenie) instead of the original repository (`git clone https://github.com/gerry019/GelGenie.git`). This version was tested with Python 3.12.

To install the GelGenie python package and its dependencies in development mode:

- Create a new python environment (Conda or otherwise, python 3.12+),
- Install PyTorch using the correct command for your OS and hardware (GPU or otherwise) from here: https://pytorch.org/get-started/locally/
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
- The original Electron prototype GUI has been removed; it is archived with the paper's code on Zenodo and remains in this repository's git history.

The `gelgenie` package is organized as follows:

- `classical_tools` contains watershed and multiotsu thresholding segmentation (`watershed_segmentation.py`), used as a classical baseline when evaluating models.
- `segmentation` contains the main deep learning architectures and training systems.   Functionality is split up into folders as follows:
    - `data_handling`: Contains functions for preparing and augmenting datasets, as well as the dataset classes themselves.
    - `networks`:  Contains the main U-Net architectures.  Most networks are imported from dependencies with minor tweaks, but the setup allows for the easy addition of new custom architectures. **Thesis development version:** adds the DAUNet architecture (`networks/DAUNet`).
    - `training`: Contains functions for training models, including the main training loop, the losses (`losses.py`) and the training configuration class.  Also contains several example configuration files.**Thesis development version:** adds three-class training support and TPU training via PyTorch/XLA (in `core_training.py`).
    - `evaluation`: Contains functions for model inference and evaluation, along with comparisons with classical methods.
    - `metrics`: Segmentation metrics for evaluation (Dice, precision, recall, Hausdorff distances) and the Dice scores logged during training.
    - `plotting`: Figures saved during evaluation (overlays, error maps, confidence maps) and training (metric curves, example segmentations).
    - `lane_analysis` *(thesis development version)*: The well-guided and well-independent post-segmentation lane analysis pipelines (`quantitative_analysis_well_guided.py` and `quantitative_analysis_well_independent.py`).
    - `helper_functions`: Shared helpers: what a model segments (`segments.py`), training logs and epoch selection (`training_logs.py`) and general file utilities.
    - `checkpoint_handling` *(thesis development version)*: Contains scripts for inspecting a two-class checkpoint and converting it into a three-class model for transfer learning.
- `model_packaging` contains model exporters: TorchScript and ONNX conversion for the GelGenie QuPath extension (the `export_model` command) and BioImage.IO packaging for ImageJ/DeepImageJ (`bioimage_io`).
- `legacy` contains older code kept for reference only and not installed with the package: dataset preparation scripts, EDDIE cluster tools, nnU-Net scripts and early scratch notebooks.  Several of these scripts move or overwrite files as soon as they are run, so read them before using them (see `legacy/README.md`).

## Training a Model

Training a model involves several steps, including preparing the dataset, setting up the training configuration and running the training loop.  

### Preparing Data

Preparing data for training is simple - you simply need to create two folders, one with the original gel images and another with the corresponding ground-truth segmentation masks.  Each image and mask should have the same name, but the mask should always be a .tif file (the image can have any extension).  Segmentation masks can be generated using QuPath or using the GelGenie extension (see [here](../qupath-gelgenie/README.md)) or any other method you prefer.  For segmentation mask formatting details, check out our dataset on Zenodo: [10.5281/zenodo.13218469](https://doi.org/10.5281/zenodo.13218469).  Further settings are available for more complex dataset setups (see below).

**Thesis development version:** for three-class segmentation, mask pixel values should represent background (0), bands (1) and wells (2).

Once the dataset is prepared, you will need to split it into a training, validation and test set partition.  You can do this manually, adapt our `legacy/data_scripts/data_split.py` script (read it first: it moves files) or generate the split on the fly using the `split_training_dataset` flag (only available for a single input folder currently).  If you use our Zenodo datasets, the data has already been split for training.

### Setting up Training Config

There are a large number of different configuration options available for training.  The easiest way to supply these options and keep track of your selections is to use .toml configuration files.  An example config file used for the GelGenie paper is available at `training/config_files/specific_models/nat_comms_2025_configs/base_unet_training_only.toml`.

**Thesis development version:** for three-class masks, set `classes` to 3 in the model settings; the number of classes used for data loading is then set automatically. Where class-specific loss weighting is used, a weight should be defined for each of the three classes. To train on TPU hardware, set `device` to `"tpu"` in the processing settings (requires PyTorch/XLA); if a TPU is not available, training falls back to GPU or CPU.

For a full explanation of all the config options, see the docstrings in `routine_training.py` or refer to the example above.  

### Running the Training Loop

The main class (`TrainingHandler`) that takes care of training is located at `training/core_training.py`.  The training loop is effectively organised by instantiating the handler and then running the `full_training()` method.  The code itself contains a full description of how supplied options are used and the training system is setup.  In brief:
- The dataset is loaded in and tested for compatibility with the system.
- The model in instantiated and the optimizer and scheduler are setup.  If training is being resumed, the specified model checkpoint is loaded.
- The `wandb` tracking/visualization system is setup to allow for real-time tracking (if enabled).  You will need to create your own account and setup the API key to use this system.  TODO: currently the settings are hard-coded for the Dunn group account.  Will need to make this user-adjustable.
- Once everything is ready, the training loop is started, which consists of iterating over the training and validation sets, calculating the loss and backpropagating the gradients.  Model checkpoints are saved throughout training, according to the settings supplied.  Automatic cleaning of old checkpoints is also possible (see the `model_cleanup_frequency` parameter for details).
- **Thesis development version:** the `wandb` project and entity are set to the account used for this work. Either set `wandb_track` to `false`, or update the project and entity names in `core_training.py`. Training was tested with `wandb` v0.26.1; if compatibility issues occur with a newer version, install the tested version using `pip install wandb==0.26.1`.
  
Full usage of the training system can be evaluated from the `routine_training.py` script.  The training loop can also be run from the CLI using the `gelseg_train` command (see below).

### Resuming Training and Transfer Learning (Thesis Development Version)

**Resuming a run:** use the same config file with `load_checkpoint` in the `[training]` section set to the epoch number of a checkpoint in the run's `checkpoints` folder. The experiment name and output directory must match the original run, and `epochs` should be the final epoch at which training stops. The model, optimizer and scheduler states are restored. Set `reset_optimizer = true` to skip loading the optimizer state (required when changing optimizer type). If `lr` or the scheduler `restart_period` in the config differ from the checkpoint, the new values are applied; this was used for the hyperparameter sweep.

**Transfer learning from a two-class GelGenie checkpoint:** the original checkpoints have two output classes, so they must first be converted using the scripts in `gelgenie/segmentation/checkpoint_handling` (SMP U-Net only):

1. Download a two-class checkpoint (`.pth`) from Hugging Face: [GelGenie-Universal-Dec-2023](https://huggingface.co/mattaq/GelGenie-Universal-Dec-2023) (epoch 579) or [GelGenie-Universal-FineTune-May-2024](https://huggingface.co/mattaq/GelGenie-Universal-FineTune-May-2024) (epoch 600).
2. Optionally, set `checkpoint_path` in `checkpoint_inspection.py` and run it to list which layers will be transferred and which will be randomly initialised. Nothing is saved.
3. In `checkpoint_conversion.py`, set `checkpoint_path`, `save_path` and `epoch`. Name the output `checkpoint_epoch_<epoch>.pth`, e.g. `checkpoint_epoch_579.pth`.
4. Run `python checkpoint_conversion.py`. All layers with matching names and shapes are transferred; the final segmentation layer is randomly initialised, and new optimizer and scheduler states are created.
5. Place the converted file in `<base_dir>/<experiment_name>/checkpoints`.
6. In the config, set `classes = 3`, `load_checkpoint` to the epoch number, `restart_wandb = true`, and `epochs` to the final epoch. Then run `gelseg_train --parameter_config path/to/config.toml`.

Training then proceeds as when resuming a run (see above), so a different `lr` or `restart_period` can be set in the config, as was done for the hyperparameter sweep.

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
| `comparison_table.md` | With masks: every metric group side by side |
| `run_info.toml` | With `--run_name`: the settings, models and gels of the run |

A model is only scored on the classes it segments (a band-only model gets `metrics/band/` only).  `mean_band_well` averages the band and well values, and `merged_foreground` treats bands and wells as one class.

Each `per_model/<model>/<dataset>/<gel>/` folder holds:
- `<gel>_raw_mask.tif`: the predicted label map (0 background, 1 band, 2 well), the input of the post-segmentation pipelines below
- `<gel>_map_only.png`: bands and wells in colour on a transparent background, to lay over the gel
- `<gel>_confidence_map.tif`: the per-pixel confidence (highest class probability)
- `<gel>_confidence_viridis.png` and `<gel>_confidence_overlay.png`: the confidence map on its own, and each band or well coloured by its mean confidence

### From a Python script

During training, the model will be tested on the validation set several times.  However, to run ad-hoc inference on a pre-trained model you can use the evaluation functions directly in a separate script (or the CLI function above).  An example of how to use these functions is as follows:

```python
from os.path import join
from gelgenie.segmentation.evaluation.core_functions import segment_and_plot, segment_and_quantitate
from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty
from gelgenie.segmentation.evaluation import model_eval_load

# replace all file paths with your own
output_folder = '/Users/matt/Desktop/scratch_test'
model_folder = 'Automatic_Gel_Analyzer/segmentation_models/December 2023'
input_folder = ['Automatic_Gel_Analyzer/data/processed_gels/maximal_set/matthew_gels/test_images']
mask_folder = ['Automatic_Gel_Analyzer/data/processed_gels/maximal_set/matthew_gels/test_masks'] # if no masks are available, use the segment_and_plot function instead of segment_and_quantitate

run_quant_analysis = True # runs a full quantitation analysis on the input if set to True
classical_analysis = False # set to true to also run watershed/multi-Otsu segmentation on the input
multi_augment = False  # set to true to perform test-time augmentation

model_and_epoch = [('unet_dec_21_finetune', '590')]

experiment_names, eval_epochs = zip(*model_and_epoch)

models = []

for experiment, eval_epoch in zip(experiment_names, eval_epochs):
    exp_folder = join(model_folder, experiment)
    model = model_eval_load(exp_folder, eval_epoch)
    models.append(model)

create_dir_if_empty(output_folder)

if run_quant_analysis: # runs evaluation and generates metrics
    segment_and_quantitate(models, list(experiment_names), input_folder, mask_folder, output_folder,
                           multi_augment=multi_augment, run_classical_techniques=classical_analysis,
                           model_outputs=True)
else: # just runs model inference
    segment_and_plot(models, list(experiment_names), input_folder, output_folder, multi_augment=multi_augment,
                     run_classical_techniques=classical_analysis, model_outputs=True)
```

The outputs are as described above (`model_outputs=True` is the `--model_outputs` flag).  Both functions support band-only, well-only and band + well models.  Additional preprocessing options are available through the `minmax_norm`, `percentile_norm` and `invert_images` arguments.  For new comparison scripts, the building blocks in `gelgenie/segmentation/evaluation/` (`models.py`, `test_sets.py`, `core_functions.evaluate`) are simpler to combine; `gelgenie/scripts/gertrude_thesis_regen_results.py` is an example.

## Post-Segmentation Analysis (Thesis Development Version)

Two post-segmentation analysis pipelines are provided in `gelgenie/segmentation/lane_analysis`:

- `quantitative_analysis_well_guided.py` uses predicted well and band positions to organise bands into lanes. It requires three-class masks (background = 0, bands = 1, wells = 2).
- `quantitative_analysis_well_independent.py` organises bands into lanes from band positions alone. It accepts both two-class and three-class masks (wells are ignored).

Both pipelines calculate migration distances and molecular size or mass estimates, and can be run from the `gelgenie/segmentation/lane_analysis` directory:

```
python quantitative_analysis_well_guided.py --masks_folder path/to/masks --output_folder path/to/results
python quantitative_analysis_well_independent.py --input_folder path/to/masks --output_folder path/to/results
```

`quick_seg --model_outputs` saves each gel's masks in its own folder, so point the pipelines at `per_model/<model>/<dataset>/` and add `--mask_pattern "*/*_raw_mask.tif"`.

Confidence maps are used automatically when available, provided their filenames match the masks with `_raw_mask.tif` replaced by `_confidence_map.tif`. Area and confidence filtering are applied by default and can be disabled with `--no_area_filter` and `--no_confidence_filter`. A different mask filename pattern can be supplied with `--mask_pattern`, although confidence maps are then not detected automatically.

By default, the lane with the most bands is proposed as the ladder and the user is prompted to confirm it and enter the ladder sizes. Prompts can be disabled with `--non_interactive`, in which case the ladder sizes must be supplied with `--ladder_sizes` (e.g. `--ladder_sizes "1000,750,500,250"`).

Each successfully analysed gel produces a visualisation, a text report and a migration-measurement CSV, together with run logs and a summary log.
## CLI Commands

These commands can be run from anywhere using a command line terminal.  They directly call the python functions in the `gelgenie` package and are automatically updated with the latest version of the code if installed using the instructions above.

- `gelseg_train`: Main function for training a segmentation model.  Full options and parameters available by running `gelseg_train --help`.
- `quick_seg`: Quick segmentation of a single image or a folder of images using pre-trained model(s), with optional scoring against ground-truth masks.  See [Quick start](#quick-start-one-model-one-gel) for the simplest use; full options are listed by `quick_seg --help`.
    - **Thesis development version:** the `--map_colour` option has been replaced by `--band_colour` and `--well_colour`, so bands and wells can be coloured separately.
- `export_model`: Main function for converting a PyTorch model checkpoint into either an onnx or torchscript format model for use by the GelGenie QuPath extension.  Full options and parameters available by running `export_model --help`.
    - **Thesis development version:** ONNX export requires additional packages, which can be installed using `pip install -e ".[onnx]"`.
- The former EDDIE cluster commands `pull_model` and `gen_eddie_qsub` are no longer installed.  They are kept in `gelgenie/legacy/eddie/eddie_tools.py`.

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
