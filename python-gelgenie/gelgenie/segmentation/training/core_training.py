# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Training loop for GelGenie segmentation models.

An experiment folder (<base_dir>/<experiment_name>/) holds:
  * config.toml (the first run) and config_from_epoch_<N>.toml (each later session started from checkpoint N);
  * checkpoints/checkpoint_epoch_<N>.pth: network, optimiser and scheduler weights, plus the epoch, training stage
    and wandb run id;
  * training_logs/: one training_stats*.csv per session (see helper_functions/training_logs.py) and their plots;
  * segmentation_samples/: example validation predictions, every sample_frequency epochs.

Besides the losses and Dice scores, each validation logs the bands and wells found (metrics/object_metrics.py) and the
Dice on darkened copies of the validation gels (darkened_validation).  Neither affects training or the 'best' epoch.

The 'best' epoch has the highest selection_metric.  The Macro Dice scores are calculated as in evaluation; the other Dice
scores keep the rules of older logs (see metrics/validation_dice.py).

Gels with a B_ mask only have band labels.  With ignore_unlabelled_wells = true, wells predicted in them are not penalised in
the losses, and they do not count towards the validation scores that involve wells.

Training stages: the first run is stage 0.  Starting from a checkpoint with fine_tune = true begins a new stage
(1, 2, ...); a plain resume (fine_tune = false) continues the checkpoint's stage.  Every logged epoch records its
stage, and 'best' picks the best epoch of the latest fine-tuning round ('best_all_stages' looks across all of them).

Seed: runs with the same seed and num_workers get the same starting weights, image order and augmentations, e.g. to compare
two sets of masks.  GPUs may still round differently, so the results need not be identical.  A resumed run draws new
random numbers, set by the seed and its checkpoint's epoch, so it does not repeat the image order of the first epochs.
"""

import copy
import importlib.util
import os
import random
import uuid
from collections import defaultdict
from os.path import join
from time import strftime

import numpy as np
import pandas as pd
import toml
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich import print as rprint
from tqdm import tqdm

from .devices import select_device
from .training_setup import core_setup
from ..data_handling import prep_train_val_dataloaders
from ..helper_functions.general_functions import create_dir_if_empty, create_summary_table
from ..helper_functions.training_logs import (MACRO_FOREGROUND_DICE, MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE,
                                              class_dice_name, current_metric_name, darkened_dice_name, load_training_logs,
                                              macro_dice_name)
from ..evaluation.predict import unpad_slices
from ..helper_functions.segments import IGNORE_LABEL, SHARED_LABELS, complete_model_config, scored_segments, to_shared_labels
from ..metrics.object_metrics import count_found_objects, false_objects_in_empty_gels, find_labelled_objects, percentage
from ..metrics.segmentation_metrics import class_dice_scores, macro_dice
from ..metrics.validation_dice import as_one_hot, validation_dice_scores
from ..plotting.training_figures import plot_stats, visualise_segmentation
from .losses import dice_loss, merge_wells_into_background, unet_weight_map
from ..networks import model_configure

wandb_available = importlib.util.find_spec('wandb') is not None


def new_wandb_id():
    """A new run id in wandb's own format (8 lowercase letters/digits), made locally so wandb is not needed."""
    return uuid.uuid4().hex[:8]


class TrainingHandler:
    """
    Sets up and runs the training of one segmentation model.

    Creating a TrainingHandler prepares everything (folders, device, network, optimiser, data, losses and wandb) and
    loads a checkpoint if one is given.  full_training() then runs the epochs.  The settings come from the merged
    config (see environment_setup.py), one dictionary per config section.

    Typical use (this is what the gelseg_train command does):
        params = apply_defaults(config)
        environment_checks(params)
        trainer = TrainingHandler(experiment_name=params['experiment_name'], base_dir=params['base_dir'],
                                  training_parameters=params['training'], processing_parameters=params['processing'],
                                  data_parameters=params['data'], model_parameters=params['model'])
        trainer.full_training()

    There are three kinds of session, chosen by the [training] settings:
      * a new run (load_checkpoint = false): a new experiment folder, starting at epoch 1, stage 0;
      * a resume (load_checkpoint = <epoch>): continues in the same folder from that checkpoint, keeping its epoch
        count, training stage and wandb run;
      * fine-tuning (load_checkpoint = <epoch> and fine_tune = true): like a resume, but starts the next training
        stage, so its epochs can be told apart from those of the model it started from.
    """

    def __init__(self, experiment_name, base_dir,
                 training_parameters, processing_parameters,
                 data_parameters, model_parameters):
        """
        Prepares a training session.  Nothing is trained until full_training() is called.

        :param experiment_name: Name of the experiment folder.  For a new run, a number is appended if the folder
                                already exists; when resuming or fine-tuning, the existing folder is used.
        :param base_dir: Folder that holds the experiment folders
        :param training_parameters: [training] config section: losses, optimiser and scheduler, epochs, checkpoint
                                    loading/saving/cleanup and wandb settings
        :param processing_parameters: [processing] config section: device and hardware label
        :param data_parameters: [data] config section: image and mask folders, batch size, padding, augmentations
        :param model_parameters: [model] config section: architecture name, number of classes and its options
        """
        # What the model segments ('segments') and its number of output channels ('classes') are filled in from each
        # other and checked, so both are saved with the run (see helper_functions.segments).
        model_parameters = complete_model_config(model_parameters)
        self.segments = model_parameters['segments']

        # Keep a copy of the settings exactly as given (later steps add to the dictionaries).  It is saved to the
        # experiment folder at the end, so every session can be traced back to its config.
        run_config = copy.deepcopy({'experiment_name': experiment_name, 'base_dir': base_dir,
                                    'processing': processing_parameters, 'data': data_parameters,
                                    'model': model_parameters, 'training': training_parameters})

        # 1. Which kind of session this is: new run, resume or fine-tuning (see the class docstring)
        self.start_checkpoint = training_parameters['load_checkpoint']  # epoch number to start from, or False
        self.resumed_model = bool(self.start_checkpoint)  # True for both resuming and fine-tuning
        self.fine_tune = training_parameters.get('fine_tune', False)
        if self.fine_tune and not self.resumed_model:
            raise RuntimeError('fine_tune needs a checkpoint to start from: set load_checkpoint as well.')

        # 2. Experiment folder (checkpoints/, training_logs/, segmentation_samples/) and the processor to train on.
        #    select_device falls back (with a warning) if the requested device is not available.
        self._set_up_folders(base_dir, experiment_name)
        self.device = select_device(processing_parameters['device'],
                                    mixed_precision=training_parameters['grad_scaler'])

        self.seed = training_parameters['seed']  # a number, or False
        session_seed = self._seed_session()  # before the network, whose starting weights are random

        # 3. Network, built on the chosen device.  Its structure and summary are written once, for new runs.
        self.net, model_structure, model_docstring = model_configure(device=self.device.torch_device,
                                                                     **model_parameters)
        if not self.resumed_model:
            with open(join(self.main_folder, 'model_structure.txt'), 'w', encoding='utf-8') as f:
                f.write(str(model_structure))
            with open(join(self.main_folder, 'model_summary.txt'), 'w', encoding='utf-8') as f:
                rprint(model_docstring, file=f)
        rprint(model_docstring)

        # 4. Optimiser, scheduler, run length and checkpoint settings
        self.optimizer, self.scheduler = core_setup(self.net, **training_parameters)  # scheduler may be None
        self.config_lr = training_parameters['lr']  # compared with a loaded checkpoint's learning rate
        self.reset_optimizer = training_parameters['reset_optimizer']  # ignore a checkpoint's optimiser state
        self.config_restart_period = (training_parameters.get('scheduler_specs') or {}).get('restart_period')
        self.current_epoch = 1  # the next epoch to train; overwritten when a checkpoint is loaded
        self.stage = 0  # training stage: 0 for the first run, +1 for each fine-tuning round
        self.max_epochs = training_parameters['epochs']  # the last epoch number (not the number of epochs to run)
        self.checkpoint_saving = training_parameters['save_checkpoint']
        self.checkpoint_save_frequency = training_parameters['checkpoint_frequency']  # save every N epochs
        self.model_cleanup_frequency = training_parameters['model_cleanup_frequency']  # 0: never delete checkpoints
        self.sample_frequency = training_parameters['sample_frequency']  # example figures every N epochs (0: never)
        # old configs may use an older metric name (e.g. 'Dice Score'): translate it to the current one
        self.model_cleanup_metric = current_metric_name(training_parameters['model_cleanup_metric'])
        self.selection_metric = current_metric_name(training_parameters['selection_metric'])

        # 5. Starting checkpoint: restores the weights (and optimiser/scheduler state), the epoch to continue from
        #    and the stage.  Fine-tuning then moves on to the next stage.  Must come after step 4, since it loads
        #    into the optimiser and scheduler created there.
        saved_wandb_id = None
        if self.resumed_model:
            saved_wandb_id = self.load_checkpoint(self.start_checkpoint)
            if self.fine_tune:
                self.stage += 1

        # 6. Data.  val_loader is None when no validation set is given (dir_val_img = []), so check that nothing
        #    configured above depends on validation scores.
        data_parameters['segments'] = self.segments  # masks are converted to the model's labels
        self.train_loader, self.val_loader, self.train_image_count, self.val_image_count = prep_train_val_dataloaders(
            **data_parameters, seed=session_seed)
        if self.val_loader is None and type(self.scheduler).__name__ == 'ReduceLROnPlateau':
            raise RuntimeError('The ReduceLROnPlateau scheduler follows the selection_metric, so it needs a validation set.')
        if self.val_loader is None and self.model_cleanup_frequency > 0 and \
                self.model_cleanup_metric not in ('Training Loss', 'Dice Loss', 'Cross-Entropy Loss'):
            raise RuntimeError(f'Checkpoint cleanup ranks epochs by {self.model_cleanup_metric}, which needs a '
                               f'validation set: add one, set model_cleanup_metric to a training loss, or set '
                               f'model_cleanup_frequency to 0.')

        # copies of the validation gels that are this many times darker, scored in every validation
        self.darkened_val_sets = {factor: self.val_loader.dataset.darkened(factor)
                                  for factor in training_parameters['darkened_validation']} if self.val_loader else {}
        self._validation_truth = {}  # mask and labelled objects of each validation gel, filled in by the first validation

        # whether gels with band-only (B_) masks need special treatment
        self.ignore_unlabelled_wells = training_parameters['ignore_unlabelled_wells'] and 'well' in self.segments

        # 7. Loss functions.  Comes after the data, since class weights are computed from the training masks.
        self._set_up_losses(training_parameters)

        # 8. wandb.  A resume keeps the checkpoint's run id, so the same wandb run continues.  A new run,
        #    restart_wandb = true, or an old checkpoint without an id gets a new one.  The id is stored in the
        #    config and in every checkpoint even when wandb is off.
        if training_parameters['restart_wandb'] or not saved_wandb_id:
            self.wandb_id = new_wandb_id()
        else:
            self.wandb_id = saved_wandb_id
        training_parameters['wandb_id'] = self.wandb_id
        run_config['training']['wandb_id'] = self.wandb_id
        self.wandb_run = self._start_wandb(training_parameters, run_config)  # None if tracking is off

        # 9. Save this session's config and print a summary of the run
        self._save_run_config(run_config)
        self._log_start(training_parameters, data_parameters, model_parameters)

    # ------------------------------------------------------------------ setup

    def _set_up_folders(self, base_dir, experiment_name):
        """Picks the experiment folder (a new run never reuses a folder: a number is appended instead)."""
        self.main_folder = join(base_dir, experiment_name)
        if os.path.exists(self.main_folder) and not self.resumed_model:
            next_id = 1
            while os.path.exists(self.main_folder):
                self.main_folder = join(base_dir, '%s_%d' % (experiment_name, next_id))
                next_id += 1
            rprint('[bold red]Original folder name was already taken, so the id %d'
                   ' was appended to the current experiment name.[/bold red]' % (next_id - 1))
        self.checkpoints_folder = join(self.main_folder, 'checkpoints')
        self.example_output_folder = join(self.main_folder, 'segmentation_samples')
        self.logs_folder = join(self.main_folder, 'training_logs')
        create_dir_if_empty(self.main_folder, self.checkpoints_folder, self.example_output_folder, self.logs_folder)

    def _seed_session(self):
        """
        Seeds Python, NumPy and PyTorch if the config has a seed.  Returns the seed of this session (None without one),
        which also depends on the starting checkpoint: a resumed run would otherwise repeat the first epochs' image order.
        """
        if self.seed is False:  # 0 is a valid seed
            return None
        session_seed = int(np.random.SeedSequence([self.seed, int(self.start_checkpoint)]).generate_state(1)[0])
        random.seed(session_seed)
        np.random.seed(session_seed)
        self.device.manual_seed(session_seed)
        return session_seed

    def _set_up_losses(self, training_parameters):
        """
        Prepares the loss components listed in the config's 'loss' setting (e.g. ['dice', 'crossentropy']), their
        weights in the total loss, and the optional per-class weights for the crossentropy loss.
        """
        self.loss_definition = training_parameters['loss']  # list of all losses to be used
        if not isinstance(self.loss_definition, list):
            self.loss_definition = [self.loss_definition]
        self.loss_function_weighting = training_parameters['loss_component_weighting']  # weight of each loss

        # class weights from the training set's class frequencies, damped by class_loss_weight_damper
        self.class_weighting_enabled = training_parameters['class_loss_weighting']
        damper = torch.tensor(training_parameters['class_loss_weight_damper'], dtype=torch.float32)
        self.class_weighting = (torch.tensor(self.train_loader.dataset.class_weighting.astype(np.float32)) *
                                damper).to(device=self.device.torch_device)

        # crossentropy reduction/weighting is switched off when the weighting is done separately (weighted losses)
        weighted_loss = 'weighted' in ' '.join(self.loss_definition)
        self.crossentropy_loss_fn = nn.CrossEntropyLoss(
            ignore_index=IGNORE_LABEL,
            reduction='none' if weighted_loss else 'mean',
            weight=self.class_weighting if (not weighted_loss and self.class_weighting_enabled) else None)

    def _start_wandb(self, training_parameters, run_config):
        """Starts (or resumes) wandb tracking if requested.  Returns the wandb run, or None."""
        if not training_parameters['wandb_track']:
            return None
        if not wandb_available:
            rprint('[bold yellow]wandb_track is on but wandb is not installed, so this run is not tracked. '
                   'Install it with: pip install "gelgenie[wandb]"[/bold yellow]')
            return None
        import wandb
        run = wandb.init(project=training_parameters['wandb_project'],
                         entity=training_parameters['wandb_entity'] or None,  # empty: the user's default entity
                         name=os.path.basename(self.main_folder), id=self.wandb_id, resume='allow',
                         config=run_config if not self.resumed_model else None)
        run.define_metric('epoch')
        run.define_metric('*', step_metric='epoch')  # so a run resumed from an earlier epoch still logs every epoch
        return run

    def _save_run_config(self, run_config):
        """Keeps the settings of each session: config.toml for the first run, config_from_epoch_<N>.toml after."""
        name = 'config_from_epoch_%s.toml' % self.start_checkpoint if self.resumed_model else 'config.toml'
        with open(join(self.main_folder, name), 'w') as f:
            toml.dump(run_config, f)

    def _log_start(self, training_parameters, data_parameters, model_parameters):
        """Prints a summary table of the session and adds its start time to time_log.txt."""
        time_started = strftime("%Y_%m_%d_%H;%M;%S")
        if self.fine_tune:
            session = f'Fine-tuning (stage {self.stage}) from epoch {self.start_checkpoint}'
        elif self.resumed_model:
            session = f'Resumed from epoch {self.start_checkpoint} (stage {self.stage})'
        else:
            session = 'New run'
        diagnostic_info = [['Session', session],
                           ['Starting epoch', self.current_epoch],
                           ['Epochs to run', self.max_epochs - self.current_epoch + 1],
                           ['Device', str(self.device)],
                           ['Seed', 'none' if self.seed is False else str(self.seed)],
                           ['Learning rate', str(self.optimizer.param_groups[0]['lr'])],
                           ['Training set images', str(self.train_image_count)],
                           ['Validation set images', str(self.val_image_count)],
                           ['Augmentations', str(data_parameters['apply_augmentations'])],
                           ['Signal-aware augmentations', str(data_parameters['signal_aware_augmentations'])],
                           ['Ignore unlabelled wells', str(self.ignore_unlabelled_wells)],
                           ['Checkpoints', str(self.checkpoint_saving)],
                           ['Optimizer', training_parameters['optimizer_type']],
                           ['Scheduler', training_parameters['scheduler_type']],
                           ['Best epoch picked by', self.selection_metric],
                           ['Network', model_parameters['model_name']],
                           ['wandb', f'run {self.wandb_id}' if self.wandb_run else 'off'],
                           ['Date/time started', time_started]]
        with open(join(self.main_folder, 'time_log.txt'), 'a') as f:
            f.write(f'{session}: {time_started}\n')
        rprint(create_summary_table("Training Summary", ['Parameter', 'Value'], ['cyan', 'green'], diagnostic_info))

    # ------------------------------------------------------------------ checkpoints

    def load_checkpoint(self, checkpoint):
        """
        Loads model, optimizer and scheduler weights, and the epoch and stage to continue from.
        :param checkpoint: Model checkpoint epoch number (must be stored in checkpoints folder)
        :return: The wandb run id saved with the checkpoint (None for older checkpoints)
        """
        filepath = join(self.checkpoints_folder, 'checkpoint_epoch_%s.pth' % checkpoint)
        saved_dict = torch.load(filepath, map_location='cpu')
        self.net.load_state_dict(saved_dict['network'])

        if self.reset_optimizer:
            rprint('Resetting the optimizer: its saved state is not loaded.')
        elif 'optimizer' not in saved_dict:  # e.g. from two_three_class_model_converter.py
            rprint('The checkpoint has no optimizer state: starting with a new optimizer.')
        else:
            try:
                self.optimizer.load_state_dict(saved_dict['optimizer'])
            except Exception as e:
                rprint(f'[bold yellow]Optimizer state not loaded: {e}[/bold yellow]')

        if self.scheduler:
            if saved_dict.get('scheduler'):
                self._load_scheduler(saved_dict['scheduler'])
            else:
                rprint('The checkpoint has no scheduler state: starting with a new scheduler.')
        else:  # without a scheduler the learning rate is constant: the config's value
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config_lr

        self.current_epoch = saved_dict['epoch'] + 1
        self.stage = saved_dict.get('stage', 0)
        rprint(f'[bold orange1]Model, optimizer and scheduler weights loaded from epoch {saved_dict["epoch"]}; '
               f'training continues from epoch {self.current_epoch}.[/bold orange1]')
        return saved_dict.get('wandb_id') or self._wandb_id_from_saved_config()

    def _wandb_id_from_saved_config(self):
        """Older checkpoints do not store the wandb run id: it is then taken from the first run's config.toml."""
        config_file = join(self.main_folder, 'config.toml')
        if os.path.isfile(config_file):
            return toml.load(config_file).get('training', {}).get('wandb_id')
        return None

    def _load_scheduler(self, scheduler_state):
        """Restores the scheduler from a checkpoint, then applies any learning rate or restart period changed in the config."""
        try:
            self.scheduler.load_state_dict(scheduler_state)
        except Exception as e:
            rprint(f'[bold yellow]Scheduler state not loaded (type mismatch), starting fresh: {e}[/bold yellow]')

        # The config's learning rate and restart period win over the checkpoint's only if they actually changed,
        # so a plain resume carries on exactly where it stopped.
        lr_changed = hasattr(self.scheduler, 'base_lrs') and self.scheduler.base_lrs[0] != self.config_lr
        restart_changed = (hasattr(self.scheduler, 'T_0') and self.config_restart_period
                           and self.scheduler.T_0 != self.config_restart_period)
        if lr_changed:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config_lr
            self.scheduler.base_lrs = [self.config_lr for _ in self.scheduler.base_lrs]
            if hasattr(self.scheduler, '_last_lr'):
                self.scheduler._last_lr = [self.config_lr for _ in self.scheduler._last_lr]
        if restart_changed:
            self.scheduler.T_0 = self.config_restart_period
            self.scheduler.T_i = self.config_restart_period
        if lr_changed or restart_changed:
            rprint(f'Config differs from the checkpoint (learning rate changed: {lr_changed}, restart period changed: '
                   f'{bool(restart_changed)}), so the config values are used.')

    def save_checkpoint(self, name):
        """
        Saves model, optimizer and scheduler weights, plus the epoch, stage, wandb run id and segments.
        :param name: Filename for checkpoint
        :return: None
        """
        full_state_dict = {'network': self.net.state_dict(), 'optimizer': self.optimizer.state_dict(),
                           'epoch': self.current_epoch, 'stage': self.stage, 'wandb_id': self.wandb_id,
                           'segments': self.segments}
        if self.scheduler:
            full_state_dict['scheduler'] = self.scheduler.state_dict()
        self.device.save(full_state_dict, join(self.checkpoints_folder, name))
        rprint(f'[bold orange1]Model, optimizer and scheduler weights saved to {name}.[/bold orange1]')

    def clean_up_checkpoints(self, session_metrics):
        """
        Deletes this session's checkpoints, except the two best by model_cleanup_metric, the best by selection_metric,
        every 100th epoch and the latest one.
        """
        def best_epochs(metric, count):
            scores = pd.Series(session_metrics[metric], index=session_metrics['Epoch'])
            return scores.sort_values(ascending='Loss' in metric, kind='stable').index[:count]  # NaN comes last

        keep = set(best_epochs(self.model_cleanup_metric, 2))
        if self.selection_metric in session_metrics:  # not without a validation set
            keep.update(best_epochs(self.selection_metric, 1))
        deleted_epochs = []
        for epoch_id in session_metrics['Epoch'][:-1]:
            model_file = join(self.checkpoints_folder, 'checkpoint_epoch_%s.pth' % epoch_id)
            if epoch_id not in keep and epoch_id % 100 != 0 and os.path.isfile(model_file):
                os.remove(model_file)
                deleted_epochs.append(epoch_id)
        rprint('[bold red]Deleted checkpoints for epochs: %s[/bold red]' % deleted_epochs)

    # ------------------------------------------------------------------ one epoch

    def loss_calculation(self, masks_pred, true_masks, epoch_metrics, band_only=None):
        """
        Computes the training loss (a weighted sum of the configured loss components) and adds each component to
        epoch_metrics.  Values are added as tensors, which stay on the device until the end of the epoch.
        :param band_only: Which gels of the batch have no well labels, boolean [N] (None: all wells are labelled)
        """
        if self.ignore_unlabelled_wells and band_only is not None:
            masks_pred = merge_wells_into_background(masks_pred, band_only.to(masks_pred.device),
                                                     self.segments.index('well') + 1)
        full_losses = []
        counted = true_masks != IGNORE_LABEL
        class_masks = true_masks * counted  # ignored pixels need a valid class, but do not count
        for lossfn, loss_weight in zip(self.loss_definition, self.loss_function_weighting):
            if lossfn == 'dice':
                loss = dice_loss(F.softmax(masks_pred, dim=1).float(), as_one_hot(class_masks, self.net.n_classes),
                                 counted)
                epoch_metrics['Dice Loss'] += loss.detach()
            elif lossfn == 'crossentropy':
                loss = self.crossentropy_loss_fn(masks_pred, true_masks)
                epoch_metrics['Cross-Entropy Loss'] += loss.detach()
            elif lossfn == 'unet_weighted_crossentropy':
                loss = self.crossentropy_loss_fn(masks_pred, true_masks)
                class_weights = self.class_weighting.cpu().numpy() if self.class_weighting_enabled else None
                weighting = np.stack([unet_weight_map(mask.cpu().numpy(), wc=class_weights) for mask in class_masks])
                weighting = torch.from_numpy(weighting).to(device=loss.device, dtype=loss.dtype)
                weighting = weighting * counted
                loss = (loss * weighting).sum() / weighting.sum()
                epoch_metrics['Cross-Entropy Loss'] += loss.detach()
            elif lossfn == 'simple_weighted_crossentropy':
                raise NotImplementedError('Simple weighted crossentropy loss not implemented yet')
            else:
                raise RuntimeError(f'Loss definition {lossfn} not recognised')
            full_losses.append(loss * loss_weight)

        final_loss = sum(full_losses)
        epoch_metrics['Training Loss'] += final_loss.detach()
        return final_loss

    def _to_device(self, batch):
        """Moves a batch's images (as float) and masks (as class indices) to the training device."""
        self.device.free_unused_memory(batch['image'].shape)
        images = batch['image'].to(device=self.device.torch_device, dtype=torch.float32)
        masks = batch['mask'].to(device=self.device.torch_device, dtype=torch.long)
        return images, masks

    def train_epoch(self, epoch):
        """
        Runs one training epoch.
        :param epoch: Epoch number (for display)
        :return: Average loss values and the learning rate for this epoch
        """
        epoch_metrics = defaultdict(float)
        self.net.train()
        for batch in tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.max_epochs} training', unit='batch'):
            images, true_masks = self._to_device(batch)
            with self.device.autocast():
                loss = self.loss_calculation(self.net(images), true_masks, epoch_metrics, batch['band_only'])
            self.device.backward_and_step(loss, self.optimizer)

        averages = {name: float(total) / len(self.train_loader) for name, total in epoch_metrics.items()}
        averages['Learning Rate'] = self.optimizer.param_groups[0]['lr']
        return averages

    def eval_epoch(self, epoch):
        """
        Runs one validation epoch.  Every sample_frequency epochs, and in the last one, it also saves example predictions
        for the first three batches.
        :param epoch: Current epoch number (for display and sample file names)
        :return: Validation loss and scores of the epoch, and the first sample if there is one (for wandb)
        """
        epoch_scores, object_counts = defaultdict(list), []  # the scores stay on the device until the end of the epoch
        # Dice of every gel per class, for the original gels (1) and each darkening factor
        gel_dice = {factor: {name: [] for name in self.segments} for factor in (1, *self.darkened_val_sets)}
        save_samples = self.sample_frequency > 0 and (epoch % self.sample_frequency == 0 or epoch == self.max_epochs)
        seg_sample_package = {}
        self.net.eval()
        with torch.no_grad():
            for b_index, batch in enumerate(tqdm(self.val_loader, desc=f'Epoch {epoch}/{self.max_epochs} validation',
                                                 unit='batch', leave=False)):
                images, true_masks = self._to_device(batch)
                masks_pred = self.net(images)
                self.device.sync()

                epoch_scores['Validation Loss'].append(
                    self.loss_calculation(masks_pred, true_masks, defaultdict(float), batch['band_only']))
                scored = scored_segments(self.segments, self.ignore_unlabelled_wells and bool(batch['band_only'][0]))
                scores = validation_dice_scores(masks_pred, true_masks, self.segments)
                if scored != self.segments:  # keep the band score only
                    scores = {class_dice_name(name): scores[class_dice_name(name)] for name in scored}
                for name, value in scores.items():
                    epoch_scores[name].append(value)

                # calculated as in evaluation: on the gel without its padding, in the shared labels
                truth, labelled_objects = self._truth_without_padding(batch, b_index)
                predicted = self._labels_without_padding(masks_pred, batch)
                for name, value in class_dice_scores(predicted, truth, scored).items():
                    gel_dice[1][name].append(value)
                object_counts += count_found_objects(predicted, labelled_objects, scored)
                for factor, dataset in self.darkened_val_sets.items():
                    dark_image = dataset[b_index]['image'][None].to(self.device.torch_device, dtype=torch.float32)
                    dark_logits = self.net(dark_image)
                    self.device.sync()
                    dark_predicted = self._labels_without_padding(dark_logits, batch)
                    for name, value in class_dice_scores(dark_predicted, truth, scored).items():
                        gel_dice[factor][name].append(value)

                if save_samples and b_index < 3:  # example outputs
                    sample = self._save_validation_sample(images, masks_pred, true_masks, scores, epoch,
                                                          batch['image_name'][0])
                    if b_index == 0:
                        seg_sample_package = sample

        # every score gets a column in the log, even if no gel has well labels (NaN)
        names = [class_dice_name(name) for name in self.segments] + [MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE]
        averages = dict.fromkeys(names, float('nan'))
        averages.update({name: float(sum(values)) / len(values) for name, values in epoch_scores.items()})
        # the mean of the class averages (without NaN), since the classes may be scored on different numbers of gels
        averages[MEAN_BAND_WELL_DICE] = float(pd.Series([averages[class_dice_name(name)] for name in self.segments]).mean())
        macro = {macro_dice_name(name): value for name, value in macro_dice(gel_dice[1]).items()}
        for factor in self.darkened_val_sets:
            means = macro_dice(gel_dice[factor])
            macro.update({darkened_dice_name(name, factor): means[name] for name in self.segments})
        return {**averages, **macro, **self._object_scores(object_counts)}, seg_sample_package

    def _labels_without_padding(self, logits, batch):
        """The label map (in the shared labels) predicted for one validation gel, from the network output [1, C, H, W]."""
        labels = logits[0].argmax(dim=0).cpu().numpy()
        return to_shared_labels(labels[unpad_slices(batch)], self.segments)

    def _truth_without_padding(self, batch, index):
        """
        The mask (in the shared labels) and labelled objects of one validation gel.  Validation uses one gel per batch, in a
        fixed order, so they are only prepared once.
        """
        if index not in self._validation_truth:
            dataset = self.val_loader.dataset
            truth = to_shared_labels(batch['mask'][0].numpy()[unpad_slices(batch)], self.segments)
            truth = truth.astype(np.uint8)  # a small copy, so the batch is not kept in memory
            self._validation_truth[index] = truth, find_labelled_objects(truth, dataset.raw_grey(dataset.image_names[index]))
        return self._validation_truth[index]

    def _object_scores(self, object_counts):
        """Log entries for the bands and wells found, over all validation gels together (% found, number of false ones)."""
        scores, counts = {}, ['labelled', 'found', 'faint', 'faint_found', 'false', 'gt_pct', 'pred_pct']
        for name in self.segments:  # all totals are 0 if no gel has labels of the class
            table = pd.DataFrame([row for row in object_counts if row['class'] == name], columns=counts)
            totals = table.sum()
            title = f'{name.capitalize()}s'
            scores[f'{title} Found (%)'] = percentage(totals['found'], totals['labelled'])
            if name == 'band':
                scores['Faint Bands Found (%)'] = percentage(totals['faint_found'], totals['faint'])
            scores[f'False {title}'] = int(totals['false'])
            if name == 'well':  # gels known to have no wells, where false wells do not affect the Macro Dice
                empty = false_objects_in_empty_gels(table)
                scores['False Wells per Gel without Wells'] = empty['false_per_empty_gel']
                scores['Gels without Wells with False Wells (%)'] = percentage(empty['empty_gels_with_false'], empty['empty_gels'])
                scores['False Well Area in Gels without Wells (%)'] = empty['false_area_pct']
        return scores

    def _save_validation_sample(self, images, masks_pred, true_masks, scores, epoch, image_name):
        """Saves a figure of the first image of a validation batch and returns its arrays (for wandb)."""
        shown = {name.replace(' Score', ''): float(value) for name, value in scores.items()
                 if name != MERGED_FOREGROUND_DICE or len(self.segments) > 1}
        # shown in the shared labels (band = 1, well = 2), so a well-only model's wells get the well colour
        shown_classes = max(SHARED_LABELS[name] for name in self.segments) + 1
        pred_labels = to_shared_labels(masks_pred[:1].argmax(dim=1).cpu().numpy(), self.segments)
        true_labels = to_shared_labels(true_masks[:1].cpu().numpy(), self.segments)
        try:
            image_array, threshold_mask_array, combi_mask_array, mask_true_array = visualise_segmentation(
                images[0].squeeze(), as_one_hot(torch.from_numpy(pred_labels).long(), shown_classes)[0],
                as_one_hot(torch.from_numpy(true_labels).long(), shown_classes)[0],
                epoch, dice_score=shown, optional_name=image_name, segmentation_path=self.example_output_folder)
        except Exception as error:  # a failed figure should never stop training
            rprint(f'[red]Validation sample figure for {image_name} failed: {error}[/red]')
            return {}
        return {'image': image_array, 'threshold_mask': threshold_mask_array, 'combi_mask': combi_mask_array,
                'mask_true': mask_true_array}

    # ------------------------------------------------------------------ full run

    def _stats_filename(self):
        """One log file per session: training_stats.csv for the first run, a named, timestamped file after."""
        timestamp = strftime('%Y%m%d_%H%M%S')
        if self.fine_tune:
            return f'training_stats_fine_tune_{self.stage}_from_{self.start_checkpoint}_{timestamp}.csv'
        if self.resumed_model:
            return f'training_stats_resumed_from_{self.start_checkpoint}_{timestamp}.csv'
        return 'training_stats.csv'

    def _metrics_to_plot(self):
        """Groups of metrics drawn together in the training plots (one panel per group)."""
        if self.val_loader is None:
            plots = [['Training Loss'], ['Learning Rate']]
        else:
            dice = [MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE] + \
                   [class_dice_name(name) for name in self.segments]
            found = [f'{name.capitalize()}s Found (%)' for name in self.segments]
            if 'band' in self.segments:
                found.append('Faint Bands Found (%)')
            macro = [MACRO_FOREGROUND_DICE] + [macro_dice_name(name) for name in self.segments]
            plots = [['Training Loss', 'Validation Loss'], macro, dice, found, ['Learning Rate']]
            if self.darkened_val_sets:
                plots.insert(4, [darkened_dice_name(name, f) for name in self.segments for f in self.darkened_val_sets])
        return plots + [['Dice Loss', 'Cross-Entropy Loss']]  # skipped if a loss is not used

    def _step_scheduler(self, epoch_metrics):
        """Advances the scheduler once per epoch.  ReduceLROnPlateau follows the selection_metric."""
        if type(self.scheduler).__name__ == 'ReduceLROnPlateau':
            self.scheduler.step(epoch_metrics[self.selection_metric])
        elif self.scheduler is not None:
            self.scheduler.step()

    def _log_epoch(self, stats_filename, epoch_metrics):
        """Appends this epoch to the session's log file and redraws the plots with the experiment's full history."""
        stats_path = join(self.logs_folder, stats_filename)
        pd.DataFrame([epoch_metrics]).to_csv(stats_path, mode='a', header=not os.path.isfile(stats_path), index=False)
        history = load_training_logs(self.main_folder).to_dict(orient='list')
        plot_filename = stats_filename.replace('training_stats', 'metric_plots').replace('.csv', '.pdf')
        plot_stats(history, self._metrics_to_plot(), self.logs_folder, plot_filename)

    def _log_to_wandb(self, epoch_metrics, seg_sample_package):
        """Sends this epoch's metrics, and the first validation sample if there is one, to wandb."""
        import wandb
        log_dict = {key: val for key, val in epoch_metrics.items() if key != 'Epoch'}
        log_dict['epoch'] = epoch_metrics['Epoch']
        if seg_sample_package:
            scale = 255 // (self.net.n_classes - 1)  # class indices to visible grey levels
            log_dict['Validation Sample'] = {
                'Input': wandb.Image(seg_sample_package['image']),
                'Segmentation': {
                    'True': wandb.Image((seg_sample_package['mask_true'] * scale).astype(np.uint8)),
                    'Predicted': wandb.Image((seg_sample_package['threshold_mask'] * scale).astype(np.uint8)),
                    'Predicted-superimposed': wandb.Image(seg_sample_package['combi_mask']),
                },
            }
        self.wandb_run.log(log_dict)

    def full_training(self):
        """
        Runs the session's epochs, from current_epoch to max_epochs.  Each epoch trains, validates (if there is a
        validation set), steps the scheduler, logs the metrics (CSV, plots and wandb), then saves and cleans up
        checkpoints.
        :return: None
        """
        stats_filename = self._stats_filename()  # this session's log file in training_logs/
        session_metrics = defaultdict(list)  # this session's epochs, for checkpoint cleanup

        for epoch in range(self.current_epoch, self.max_epochs + 1):
            # train, then validate
            train_metrics = self.train_epoch(epoch)
            val_metrics, seg_sample_package = self.eval_epoch(epoch) if self.val_loader is not None else ({}, {})
            epoch_metrics = {**train_metrics, **val_metrics, 'Stage': self.stage, 'Epoch': epoch}  # one log row
            for key, val in epoch_metrics.items():
                session_metrics[key].append(val)

            # learning rate schedule and logging
            self._step_scheduler(epoch_metrics)
            self._log_epoch(stats_filename, epoch_metrics)
            if self.wandb_run:
                self._log_to_wandb(epoch_metrics, seg_sample_package)

            # checkpoints: the last epoch is always saved; see clean_up_checkpoints for the ones it keeps
            if self.checkpoint_saving and (epoch == self.max_epochs or epoch % self.checkpoint_save_frequency == 0):
                self.save_checkpoint('checkpoint_epoch_%s.pth' % epoch)
            if self.model_cleanup_frequency > 0 and epoch % self.model_cleanup_frequency == 0:
                self.clean_up_checkpoints(session_metrics)

            self.current_epoch += 1  # stored in the next checkpoint
            print('--------------------------')

        if self.wandb_run:
            self.wandb_run.finish()
