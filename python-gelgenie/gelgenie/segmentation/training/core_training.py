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
  * segmentation_samples/: example validation predictions.

Training stages: the first run is stage 0.  Starting from a checkpoint with fine_tune = true begins a new stage
(1, 2, ...); a plain resume (fine_tune = false) continues the checkpoint's stage.  Every logged epoch records its
stage, so the best epoch can be chosen from the latest fine-tuning round only ('best_last_stage').
"""

import copy
import importlib.util
import os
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
from ..helper_functions.depth_based_loss import unet_weight_map
from ..helper_functions.dice_score import dice_loss
from ..helper_functions.display_functions import plot_stats, visualise_segmentation
from ..helper_functions.general_functions import create_dir_if_empty, create_summary_table
from ..helper_functions.training_logs import (MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE, class_dice_name,
                                              current_metric_name, load_training_logs)
from ..helper_functions.validation_dice import as_one_hot, validation_dice_scores
from ..networks import model_configure

wandb_available = importlib.util.find_spec('wandb') is not None


def new_wandb_id():
    """A new run id in wandb's own format (8 lowercase letters/digits), made locally so wandb is not needed."""
    return uuid.uuid4().hex[:8]


class TrainingHandler:
    def __init__(self, experiment_name, base_dir,
                 training_parameters, processing_parameters,
                 data_parameters, model_parameters):
        # a copy of the settings exactly as given, saved to the experiment folder below
        run_config = copy.deepcopy({'experiment_name': experiment_name, 'base_dir': base_dir,
                                    'processing': processing_parameters, 'data': data_parameters,
                                    'model': model_parameters, 'training': training_parameters})

        self.start_checkpoint = training_parameters['load_checkpoint']
        self.resumed_model = bool(self.start_checkpoint)
        self.fine_tune = training_parameters.get('fine_tune', False)
        if self.fine_tune and not self.resumed_model:
            raise RuntimeError('fine_tune needs a checkpoint to start from: set load_checkpoint as well.')

        self._set_up_folders(base_dir, experiment_name)
        self.device = select_device(processing_parameters['device'],
                                    mixed_precision=training_parameters['grad_scaler'])

        # model setup
        self.net, model_structure, model_docstring = model_configure(device=self.device.torch_device,
                                                                     **model_parameters)
        if not self.resumed_model:
            with open(join(self.main_folder, 'model_structure.txt'), 'w', encoding='utf-8') as f:
                f.write(str(model_structure))
            with open(join(self.main_folder, 'model_summary.txt'), 'w', encoding='utf-8') as f:
                rprint(model_docstring, file=f)
        rprint(model_docstring)

        # optimiser, scheduler and run length
        self.optimizer, self.scheduler = core_setup(self.net, **training_parameters)
        self.config_lr = training_parameters['lr']
        self.reset_optimizer = training_parameters['reset_optimizer']
        self.config_restart_period = (training_parameters.get('scheduler_specs') or {}).get('restart_period')
        self.current_epoch = 1
        self.stage = 0
        self.max_epochs = training_parameters['epochs']
        self.checkpoint_saving = training_parameters['save_checkpoint']
        self.checkpoint_save_frequency = training_parameters['checkpoint_frequency']
        self.model_cleanup_frequency = training_parameters['model_cleanup_frequency']
        self.model_cleanup_metric = current_metric_name(training_parameters['model_cleanup_metric'])

        saved_wandb_id = None
        if self.resumed_model:
            saved_wandb_id = self.load_checkpoint(self.start_checkpoint)
            if self.fine_tune:
                self.stage += 1

        # data setup
        data_parameters['num_classes'] = model_parameters['classes']
        self.train_loader, self.val_loader, self.train_image_count, self.val_image_count = prep_train_val_dataloaders(
            **data_parameters)
        if self.val_loader is None and type(self.scheduler).__name__ == 'ReduceLROnPlateau':
            raise RuntimeError('The ReduceLROnPlateau scheduler follows the validation Dice, so it needs a validation set.')
        if self.val_loader is None and self.model_cleanup_frequency > 0 and \
                self.model_cleanup_metric not in ('Training Loss', 'Dice Loss', 'Cross-Entropy Loss'):
            raise RuntimeError(f'Checkpoint cleanup ranks epochs by {self.model_cleanup_metric}, which needs a '
                               f'validation set: add one, set model_cleanup_metric to a training loss, or set '
                               f'model_cleanup_frequency to 0.')

        self._set_up_losses(training_parameters)

        # wandb: keep the run id across resumes so the same wandb run continues, unless a restart is requested
        if training_parameters['restart_wandb'] or not saved_wandb_id:
            self.wandb_id = new_wandb_id()
        else:
            self.wandb_id = saved_wandb_id
        training_parameters['wandb_id'] = self.wandb_id
        run_config['training']['wandb_id'] = self.wandb_id
        self.wandb_run = self._start_wandb(training_parameters, run_config)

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

    def _set_up_losses(self, training_parameters):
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
                           ['Learning rate', str(self.optimizer.param_groups[0]['lr'])],
                           ['Training set images', str(self.train_image_count)],
                           ['Validation set images', str(self.val_image_count)],
                           ['Augmentations', str(data_parameters['apply_augmentations'])],
                           ['Checkpoints', str(self.checkpoint_saving)],
                           ['Optimizer', training_parameters['optimizer_type']],
                           ['Scheduler', training_parameters['scheduler_type']],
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
        else:
            try:
                self.optimizer.load_state_dict(saved_dict['optimizer'])
            except Exception as e:
                rprint(f'[bold yellow]Optimizer state not loaded: {e}[/bold yellow]')

        if self.scheduler:
            self._load_scheduler(saved_dict.get('scheduler'))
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
        Saves model, optimizer and scheduler weights, plus the epoch, stage and wandb run id.
        :param name: Filename for checkpoint
        :return: None
        """
        full_state_dict = {'network': self.net.state_dict(), 'optimizer': self.optimizer.state_dict(),
                           'epoch': self.current_epoch, 'stage': self.stage, 'wandb_id': self.wandb_id}
        if self.scheduler:
            full_state_dict['scheduler'] = self.scheduler.state_dict()
        self.device.save(full_state_dict, join(self.checkpoints_folder, name))
        rprint(f'[bold orange1]Model, optimizer and scheduler weights saved to {name}.[/bold orange1]')

    def clean_up_checkpoints(self, session_metrics):
        """
        Deletes this session's checkpoints, except the two best by model_cleanup_metric, every 100th epoch and the
        latest one.
        """
        metric = session_metrics[self.model_cleanup_metric]
        lower_is_better = 'Loss' in self.model_cleanup_metric
        ranked = sorted(range(len(metric)), key=lambda i: metric[i], reverse=not lower_is_better)
        keep = {session_metrics['Epoch'][i] for i in ranked[:2]}
        deleted_epochs = []
        for epoch_id in session_metrics['Epoch'][:-1]:
            model_file = join(self.checkpoints_folder, 'checkpoint_epoch_%s.pth' % epoch_id)
            if epoch_id not in keep and epoch_id % 100 != 0 and os.path.isfile(model_file):
                os.remove(model_file)
                deleted_epochs.append(epoch_id)
        rprint('[bold red]Deleted checkpoints for epochs: %s[/bold red]' % deleted_epochs)

    # ------------------------------------------------------------------ one epoch

    def loss_calculation(self, masks_pred, true_masks, epoch_metrics):
        """
        Computes the training loss (a weighted sum of the configured loss components) and adds each component to
        epoch_metrics.  Values are added as tensors, which stay on the device until the end of the epoch.
        """
        full_losses = []
        for lossfn, loss_weight in zip(self.loss_definition, self.loss_function_weighting):
            if lossfn == 'dice':
                loss = dice_loss(F.softmax(masks_pred, dim=1).float(),
                                 as_one_hot(true_masks, self.net.n_classes), multiclass=True)
                epoch_metrics['Dice Loss'] += loss.detach()
            elif lossfn == 'crossentropy':
                loss = self.crossentropy_loss_fn(masks_pred, true_masks)
                epoch_metrics['Cross-Entropy Loss'] += loss.detach()
            elif lossfn == 'unet_weighted_crossentropy':
                loss = self.crossentropy_loss_fn(masks_pred, true_masks)
                class_weights = self.class_weighting.cpu().numpy() if self.class_weighting_enabled else None
                weighting = np.stack([unet_weight_map(mask.cpu().numpy(), wc=class_weights) for mask in true_masks])
                weighting = torch.from_numpy(weighting).to(device=loss.device, dtype=loss.dtype)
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
        images = batch['image'].to(device=self.device.torch_device, dtype=torch.float32)
        masks = batch['mask'].to(device=self.device.torch_device, dtype=torch.long)
        return images, masks

    @staticmethod
    def _epoch_averages(epoch_metrics, batch_count):
        """Turns the summed per-batch tensors into plain numbers (the only point where values leave the device)."""
        return {key: float(val) / batch_count for key, val in epoch_metrics.items()}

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
                loss = self.loss_calculation(self.net(images), true_masks, epoch_metrics)
            self.device.backward_and_step(loss, self.optimizer)

        averages = self._epoch_averages(epoch_metrics, len(self.train_loader))
        averages['Learning Rate'] = self.optimizer.param_groups[0]['lr']
        return averages

    def eval_epoch(self, epoch):
        """
        Runs one validation epoch, and saves example predictions for the first three batches.
        :param epoch: Current epoch number (for display and sample file names)
        :return: Validation loss and Dice scores averaged over the epoch, and the first sample (for wandb)
        """
        epoch_metrics = defaultdict(float)
        seg_sample_package = {}
        self.net.eval()
        with torch.no_grad():
            for b_index, batch in enumerate(tqdm(self.val_loader, desc=f'Epoch {epoch}/{self.max_epochs} validation',
                                                 unit='batch', leave=False)):
                images, true_masks = self._to_device(batch)
                masks_pred = self.net(images)
                self.device.sync()

                epoch_metrics['Validation Loss'] += self.loss_calculation(masks_pred, true_masks, defaultdict(float))
                scores = validation_dice_scores(masks_pred, true_masks)
                for name, value in scores.items():
                    epoch_metrics[name] += value

                if b_index < 3:  # example outputs
                    sample = self._save_validation_sample(images, masks_pred, true_masks, scores, epoch,
                                                          batch['image_name'][0])
                    if b_index == 0:
                        seg_sample_package = sample

        return self._epoch_averages(epoch_metrics, len(self.val_loader)), seg_sample_package

    def _save_validation_sample(self, images, masks_pred, true_masks, scores, epoch, image_name):
        """Saves a figure of the first image of a validation batch and returns its arrays (for wandb)."""
        n_classes = self.net.n_classes
        shown = {name.replace(' Score', ''): float(value) for name, value in scores.items()
                 if name != MERGED_FOREGROUND_DICE or n_classes > 2}
        try:
            image_array, threshold_mask_array, combi_mask_array, mask_true_array = visualise_segmentation(
                images[0].squeeze(), as_one_hot(masks_pred[:1], n_classes)[0], as_one_hot(true_masks[:1], n_classes)[0],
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
        if self.val_loader is None:
            plots = [['Training Loss'], ['Learning Rate']]
        else:
            dice = [MEAN_BAND_WELL_DICE, MERGED_FOREGROUND_DICE] + \
                   [class_dice_name(c) for c in range(1, self.net.n_classes)]
            plots = [['Training Loss', 'Validation Loss'], dice, ['Learning Rate']]
        return plots + [['Dice Loss', 'Cross-Entropy Loss']]  # skipped if a loss is not used

    def _step_scheduler(self, epoch_metrics):
        if type(self.scheduler).__name__ == 'ReduceLROnPlateau':
            self.scheduler.step(epoch_metrics[MEAN_BAND_WELL_DICE])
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
        Runs the full training process, including training, validation, log saving and model checkpointing.
        :return: None
        """
        stats_filename = self._stats_filename()
        session_metrics = defaultdict(list)  # this session's epochs, for checkpoint cleanup

        for epoch in range(self.current_epoch, self.max_epochs + 1):
            train_metrics = self.train_epoch(epoch)
            val_metrics, seg_sample_package = self.eval_epoch(epoch) if self.val_loader is not None else ({}, {})
            epoch_metrics = {**train_metrics, **val_metrics, 'Stage': self.stage, 'Epoch': epoch}
            for key, val in epoch_metrics.items():
                session_metrics[key].append(val)

            self._step_scheduler(epoch_metrics)
            self._log_epoch(stats_filename, epoch_metrics)
            if self.wandb_run:
                self._log_to_wandb(epoch_metrics, seg_sample_package)

            if self.checkpoint_saving and (epoch == self.max_epochs or epoch % self.checkpoint_save_frequency == 0):
                self.save_checkpoint('checkpoint_epoch_%s.pth' % epoch)
            if self.model_cleanup_frequency > 0 and epoch % self.model_cleanup_frequency == 0:
                self.clean_up_checkpoints(session_metrics)

            self.current_epoch += 1
            print('--------------------------')

        if self.wandb_run:
            self.wandb_run.finish()
