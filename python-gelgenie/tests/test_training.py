# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Training: losses, one-epoch smoke runs on CPU, resuming, and Apple Silicon (MPS) support."""

import numpy as np
import pytest
import tifffile
import toml
import torch
import torch.nn.functional as F

from conftest import ThresholdModel, synthetic_mask
from gelgenie.segmentation.evaluation.predict import unpad_slices
from gelgenie.segmentation.helper_functions.segments import IGNORE_LABEL
from gelgenie.segmentation.training.devices import TrainingDevice
from gelgenie.segmentation.training.losses import dice_loss
from gelgenie.segmentation.training import environment_setup as es


def test_dice_loss_is_zero_for_a_perfect_prediction():
    mask = torch.from_numpy(synthetic_mask().astype(np.int64))[None]
    one_hot = F.one_hot(mask, 3).permute(0, 3, 1, 2).float()
    assert dice_loss(one_hot, one_hot).item() == pytest.approx(0.0, abs=1e-5)


def test_dice_loss_hand_calculated_value():
    # one 2x2 image, 2 classes.  Class 0: prediction 1 pixel, truth 2 pixels, overlap 1 -> Dice 2/3.
    # Class 1: prediction 3 pixels, truth 2 pixels, overlap 2 -> Dice 4/5.  Loss = 1 - mean = 1 - 11/15.
    true = torch.tensor([[[[1., 1.], [0., 0.]], [[0., 0.], [1., 1.]]]])
    pred = torch.tensor([[[[1., 0.], [0., 0.]], [[0., 1.], [1., 1.]]]])
    assert dice_loss(pred, true).item() == pytest.approx(1 - 11 / 15, abs=1e-5)


def make_trainer(image_dir, mask_dir, num_classes, base_dir, device='cpu', segments=None, model=None, data=None,
                 **training):
    from gelgenie.segmentation.training.core_training import TrainingHandler
    config = {'experiment_name': 'run', 'base_dir': str(base_dir),
              'processing': {'base_hardware': 'PC', 'device': device},
              'data': {'dir_train_img': str(image_dir), 'dir_train_mask': str(mask_dir),
                       'dir_val_img': str(image_dir), 'dir_val_mask': str(mask_dir), 'num_workers': 0, **(data or {})},
              'model': {'model_name': 'dummy', 'classes': num_classes, **(model or {})},
              'training': {'epochs': 1, 'wandb_track': False, **training}}
    if segments:
        config['model'] = {'model_name': 'dummy', 'segments': segments}
    params = es.apply_defaults(config)
    es.environment_checks(params)
    return TrainingHandler(experiment_name=params['experiment_name'], base_dir=params['base_dir'],
                           training_parameters=params['training'], processing_parameters=params['processing'],
                           data_parameters=params['data'], model_parameters=params['model'])


@pytest.mark.slow
@pytest.mark.parametrize('num_classes', [2, 3])
def test_one_epoch_on_cpu_with_default_settings(make_gel_set, tmp_path, num_classes):
    image_dir, mask_dir, _ = make_gel_set(num_classes=num_classes)
    trainer = make_trainer(image_dir, mask_dir, num_classes, tmp_path / 'runs')
    trainer.full_training()
    run = tmp_path / 'runs' / 'run'
    assert (run / 'checkpoints' / 'checkpoint_epoch_1.pth').exists()
    assert (run / 'training_logs' / 'training_stats.csv').exists()


@pytest.mark.slow
def test_training_runs_without_wandb_installed(make_gel_set, tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'wandb', None)  # makes 'import wandb' fail, as if it were not installed
    monkeypatch.delitem(sys.modules, 'gelgenie.segmentation.training.core_training', raising=False)
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs').full_training()


@pytest.mark.slow
def test_resume_continues_from_the_checkpoint(make_gel_set, tmp_path):
    import pandas as pd
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs').full_training()
    resumed = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=1, epochs=2)
    assert resumed.current_epoch == 2
    resumed.full_training()
    logs = list((tmp_path / 'runs' / 'run' / 'training_logs').glob('training_stats_resumed_from_1_*.csv'))
    assert len(logs) == 1 and pd.read_csv(logs[0])['Epoch'].tolist() == [2]


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs Apple Silicon (MPS)')


@pytest.mark.mps
@mps
def test_gpu_request_uses_mps_on_apple_silicon(tmp_path):
    config = {'experiment_name': 'run', 'base_dir': 'runs', 'processing': {'base_hardware': 'PC', 'device': 'GPU'},
              'data': {'dir_train_img': 'i', 'dir_train_mask': 'm', 'dir_val_img': 'vi', 'dir_val_mask': 'vm'},
              'model': {'model_name': 'smp_unet', 'classes': 3}, 'training': {}}
    params = es.apply_defaults(config)
    es.environment_checks(params)
    assert params['processing']['device'].lower() in ('gpu', 'mps')


@pytest.mark.mps
@mps
@pytest.mark.parametrize('loss', ['crossentropy', 'unet_weighted_crossentropy'])
def test_training_step_on_mps(make_gel_set, tmp_path, loss):
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', device='mps', loss=['dice', loss],
                           class_loss_weight_damper=[1.0, 1.0, 1.0])
    assert trainer.device.torch_device.type == 'mps'
    metrics = trainer.train_epoch(1)
    assert np.isfinite(metrics['Training Loss'])


@pytest.mark.slow
def test_training_records_new_metric_names_and_stage(make_gel_set, tmp_path):
    import pandas as pd
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs').full_training()
    log = pd.read_csv(tmp_path / 'runs' / 'run' / 'training_logs' / 'training_stats.csv')
    for column in ('Mean Band-Well Dice Score', 'Merged Foreground Dice Score', 'Band Dice Score', 'Well Dice Score',
                   'Validation Loss', 'Training Loss', 'Stage', 'Epoch', 'Bands Found (%)', 'Faint Bands Found (%)',
                   'Wells Found (%)', 'False Bands', 'False Wells', 'Macro Band Dice Score (4x darker)',
                   'Macro Well Dice Score (16x darker)', 'Macro Band Dice Score', 'Macro Well Dice Score',
                   'Macro Foreground Dice Score', 'False Wells per Gel without Wells'):
        assert column in log, column
    assert log['Stage'].tolist() == [0]
    assert (tmp_path / 'runs' / 'run' / 'config.toml').exists()


@pytest.mark.slow
def test_validation_extras_and_sample_frequency(make_gel_set, tmp_path):
    from conftest import ThresholdModel
    image_dir, mask_dir, names = make_gel_set(num_classes=3, shapes=[(96, 128), (95, 130)])
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', epochs=5, sample_frequency=2,
                           darkened_validation=[16])
    trainer.net = ThresholdModel(3)  # finds everything in the original gels, and nothing in the darkened ones
    samples = tmp_path / 'runs' / 'run' / 'segmentation_samples'
    for epoch, expected in ((1, []), (2, [2]), (3, [2]), (4, [2, 4]), (5, [2, 4, 5])):  # 5 is the last epoch
        scores, sample = trainer.eval_epoch(epoch)
        assert sorted(p.name for p in samples.iterdir()) == sorted(f'sample_epoch_{e}_{n}.pdf' for e in expected
                                                                    for n in names)
        assert bool(sample) == (epoch in expected)
    assert scores['Bands Found (%)'] == scores['Wells Found (%)'] == 100
    assert scores['False Bands'] == scores['False Wells'] == 0
    assert scores['Band Dice Score'] == pytest.approx(1)
    assert scores['Macro Band Dice Score (16x darker)'] == 0

    off = make_trainer(image_dir, mask_dir, 3, tmp_path / 'other', sample_frequency=0, darkened_validation=[])
    scores, sample = off.eval_epoch(1)
    assert not sample and not any('darker' in name for name in scores)


@pytest.mark.slow
def test_well_only_model_trains_on_band_and_well_masks(make_gel_set, tmp_path):
    import pandas as pd
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    trainer = make_trainer(image_dir, mask_dir, None, tmp_path / 'runs', segments=['well'])
    assert trainer.net.n_classes == 2
    sample = trainer.train_loader.dataset[0]
    on_disk = tifffile.imread(sorted(mask_dir.glob('*.tif'))[0])
    assert (sample['mask'].numpy()[unpad_slices(sample)] == (on_disk == 2)).all()  # wells are 1, bands background
    trainer.full_training()
    run = tmp_path / 'runs' / 'run'
    log = pd.read_csv(run / 'training_logs' / 'training_stats.csv')
    assert 'Well Dice Score' in log and 'Band Dice Score' not in log
    assert toml.load(run / 'config.toml')['model']['segments'] == ['well']
    assert torch.load(run / 'checkpoints' / 'checkpoint_epoch_1.pth')['segments'] == ['well']


@pytest.mark.parametrize('loss', ['dice', 'crossentropy', 'unet_weighted_crossentropy'])
def test_losses_skip_ignored_pixels(make_gel_set, tmp_path, loss):
    from collections import defaultdict
    image_dir, mask_dir, _ = make_gel_set(n=1)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path, loss=[loss], loss_component_weighting=[1])
    masks = torch.from_numpy(synthetic_mask().astype(np.int64))[None]
    ignored = torch.zeros_like(masks, dtype=torch.bool)
    ignored[:, :20] = True
    logits = torch.rand(1, 3, *masks.shape[1:])
    changed = torch.where(ignored[:, None], torch.rand_like(logits) * 10, logits)
    masks[ignored] = IGNORE_LABEL
    values = [trainer.loss_calculation(x, masks, defaultdict(float)) for x in (logits, changed)]
    assert torch.isfinite(values[0]) and values[0] == pytest.approx(values[1].item())


@pytest.mark.slow
def test_resume_keeps_the_wandb_id(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    first = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs')
    first.full_training()
    resumed = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=1, epochs=2)
    assert resumed.wandb_id == first.wandb_id
    restarted = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=1, epochs=2,
                             restart_wandb=True)
    assert restarted.wandb_id != first.wandb_id


@pytest.mark.slow
def test_fine_tuning_starts_a_new_stage(make_gel_set, tmp_path):
    import pandas as pd
    from gelgenie.segmentation.helper_functions.training_logs import load_training_logs, select_epoch
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    run = tmp_path / 'runs' / 'run'
    make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs').full_training()

    fine_tuned = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=1, epochs=3, fine_tune=True,
                              lr=3e-4)
    assert (fine_tuned.stage, fine_tuned.current_epoch) == (1, 2)
    assert fine_tuned.optimizer.param_groups[0]['lr'] == 3e-4  # the config's rate, not the checkpoint's
    fine_tuned.full_training()
    logs = list((run / 'training_logs').glob('training_stats_fine_tune_1_from_1_*.csv'))
    assert len(logs) == 1 and pd.read_csv(logs[0])['Stage'].tolist() == [1, 1]
    assert torch.load(run / 'checkpoints' / 'checkpoint_epoch_3.pth', map_location='cpu')['stage'] == 1
    assert (run / 'config_from_epoch_1.toml').exists()

    # a plain resume of a fine-tuned checkpoint stays in its stage
    resumed = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=3, epochs=4)
    assert resumed.stage == 1
    resumed.full_training()
    assert load_training_logs(str(run))['Stage'].tolist() == [0, 1, 1, 1]
    assert select_epoch(str(run), 'best') in (2, 3, 4)


def test_fine_tune_without_a_checkpoint_raises(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(num_classes=2)
    with pytest.raises(RuntimeError, match='load_checkpoint'):
        make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', fine_tune=True)


# ---------------------------------------------------------------- devices

def test_gpu_request_falls_back_to_cpu(monkeypatch):
    from gelgenie.segmentation.training import devices
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    monkeypatch.setattr(devices, '_import_xla', lambda: None)
    for requested in ('GPU', 'tpu', 'mps'):
        assert devices.select_device(requested).kind == 'cpu'
    with pytest.raises(RuntimeError):
        devices.select_device('quantum')


@mps
def test_gpu_request_picks_mps_without_cuda(monkeypatch):
    from gelgenie.segmentation.training import devices
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert devices.select_device('gpu').torch_device.type == 'mps'


@pytest.fixture
def fake_tpu(monkeypatch):
    """A stand-in torch_xla that runs on the CPU and records what the training code asks of it."""
    import contextlib
    import sys
    import types
    calls = {'sync': 0, 'autocast': 0, 'save': 0}

    @contextlib.contextmanager
    def autocast(device):
        calls['autocast'] += 1
        yield

    def save(state, path):
        calls['save'] += 1
        torch.save(state, path)

    torch_xla = types.ModuleType('torch_xla')
    torch_xla.device = lambda: torch.device('cpu')
    torch_xla.sync = lambda: calls.__setitem__('sync', calls['sync'] + 1)
    torch_xla.amp = types.ModuleType('torch_xla.amp')
    torch_xla.amp.autocast = autocast
    torch_xla.core = types.ModuleType('torch_xla.core')
    torch_xla.core.xla_model = types.ModuleType('torch_xla.core.xla_model')
    torch_xla.core.xla_model.save = save
    for name, module in {'torch_xla': torch_xla, 'torch_xla.amp': torch_xla.amp, 'torch_xla.core': torch_xla.core,
                         'torch_xla.core.xla_model': torch_xla.core.xla_model}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_tpu_request_uses_torch_xla(fake_tpu):
    from gelgenie.segmentation.training.devices import select_device
    device = select_device('TPU')
    assert device.kind == 'xla' and device.mixed_precision and device.grad_scaler is None
    assert 'bfloat16' in str(device)


@pytest.mark.slow
def test_one_epoch_on_a_stand_in_tpu(make_gel_set, tmp_path, fake_tpu):
    image_dir, mask_dir, _ = make_gel_set(num_classes=3)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', device='tpu')
    trainer.full_training()
    batches = len(trainer.train_loader) + len(trainer.val_loader) * (1 + len(trainer.darkened_val_sets))
    assert fake_tpu['autocast'] == len(trainer.train_loader)
    assert fake_tpu['sync'] == batches  # once per training step and per validation batch, darkened ones included
    assert fake_tpu['save'] == 1
    assert (tmp_path / 'runs' / 'run' / 'checkpoints' / 'checkpoint_epoch_1.pth').exists()


def test_mps_memory_is_only_released_for_a_new_batch_shape_when_much_is_in_use(monkeypatch):
    device, released, in_use = TrainingDevice('cpu'), [], [90]
    device.kind = 'mps'
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: in_use[0])
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 120)
    monkeypatch.setattr(torch.mps, 'empty_cache', lambda: released.append(True))
    device.free_unused_memory((2, 1, 64, 64))
    device.free_unused_memory((2, 1, 64, 64))  # same shape: its memory is reused
    assert len(released) == 1
    in_use[0] = 10
    device.free_unused_memory((2, 1, 32, 32))
    assert len(released) == 1


@pytest.mark.parametrize('loss', ['dice', 'crossentropy', 'unet_weighted_crossentropy'])
def test_wells_are_not_penalised_in_band_only_gels(make_gel_set, tmp_path, loss):
    from collections import defaultdict
    image_dir, mask_dir, _ = make_gel_set(n=1)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path, loss=[loss], loss_component_weighting=[1],
                           class_loss_weighting=True)  # without it, the U-Net weights leave out the bands themselves
    full = torch.from_numpy(synthetic_mask().astype(np.int64))[None]
    bands = full * (full == 1)  # the same gel, without its well labels
    with_wells, without_wells, no_bands = (F.one_hot(labels, 3).permute(0, 3, 1, 2).float() * 20  # confident predictions
                                           for labels in (full, bands, full * (full == 2)))

    def value(logits, masks, band_only):
        return trainer.loss_calculation(logits, masks, defaultdict(float), torch.tensor([band_only])).item()

    assert value(with_wells, bands, True) == pytest.approx(0, abs=1e-4)
    assert value(without_wells, bands, True) == pytest.approx(0, abs=1e-4)
    assert value(no_bands, bands, True) > 0.1  # bands still count
    assert value(with_wells, bands, False) > 0.1
    logits = torch.rand(1, 3, *full.shape[1:])
    assert value(logits, full, False) == trainer.loss_calculation(logits, full, defaultdict(float)).item()

    logits.requires_grad_()
    trainer.loss_calculation(logits, bands, defaultdict(float), torch.tensor([True])).backward()
    assert torch.isfinite(logits.grad).all()
    trainer.ignore_unlabelled_wells = False
    assert value(with_wells, bands, True) > 0.1


@pytest.mark.slow
@pytest.mark.parametrize('ignore', [True, False])
@pytest.mark.parametrize('band_only', [1, 2])
def test_band_only_gels_do_not_count_in_well_scores(make_gel_set, tmp_path, ignore, band_only):
    image_dir, mask_dir, _ = make_gel_set(n=2, band_only=band_only)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', ignore_unlabelled_wells=ignore, sample_frequency=0,
                           darkened_validation=[])
    trainer.full_training()  # the whole loop runs, also without any well labels
    trainer.net = ThresholdModel(3)  # finds every band and well
    scores, _ = trainer.eval_epoch(1)
    assert scores['Band Dice Score'] == pytest.approx(1)
    if ignore:
        assert scores['Mean Band-Well Dice Score'] == pytest.approx(1) and scores['False Wells'] == 0
        assert scores['Well Dice Score'] == pytest.approx(1 if band_only == 1 else float('nan'), nan_ok=True)
    else:
        assert scores['Well Dice Score'] == pytest.approx(1 - band_only / 2, abs=1e-6) and scores['False Wells'] == 3 * band_only


# ---------------------------------------------------------------- seed

def start_and_batches(trainer, epochs=2):
    """The network's starting weights, and the image names and pixels of the training batches of a few epochs."""
    weights = torch.cat([p.detach().flatten() for p in trainer.net.parameters()])
    batches = []
    for _ in range(epochs):
        torch.rand(1)  # other code that draws random numbers should not change the batches
        batches += [(batch['image_name'], batch['image']) for batch in trainer.train_loader]
    return weights, [names for names, _ in batches], [image for _, image in batches]


def same_images(first, second):
    return all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(first, second, strict=True))


@pytest.mark.slow
@pytest.mark.parametrize('data', [{'num_workers': 0}, {'num_workers': 0, 'signal_aware_augmentations': True},
                                  {'num_workers': 2, 'smart_batching': True}], ids=str)
def test_seed_fixes_the_weights_image_order_and_augmentations(make_gel_set, tmp_path, data):
    image_dir, mask_dir, _ = make_gel_set(n=8)
    data = {'batch_size': 2, 'apply_augmentations': True, **data}

    def start(seed):
        trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', model={'model_name': 'smp_unet'}, data=data, seed=seed)
        return start_and_batches(trainer)

    weights, names, images = start(0)  # 0 is a seed, not 'no seed'
    torch.rand(5)
    same_weights, same_names, repeated = start(0)
    assert torch.equal(weights, same_weights) and names == same_names and same_images(images, repeated)
    assert names[:4] != names[4:]  # each epoch has its own order
    for seed in (1, False) if data['num_workers'] == 0 else ():  # starting workers is slow
        other_weights, other_names, other_images = start(seed)
        assert not torch.equal(weights, other_weights) and names != other_names and not same_images(images, other_images)


@pytest.mark.slow
def test_resumed_run_with_a_seed_does_not_repeat_the_first_epochs(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(n=8, num_classes=2)
    first = make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', seed=42)
    _, first_names, _ = start_and_batches(first)
    first.full_training()
    resumed = [start_and_batches(make_trainer(image_dir, mask_dir, 2, tmp_path / 'runs', load_checkpoint=1, epochs=2, seed=42))
               for _ in range(2)]
    assert resumed[0][1] == resumed[1][1] != first_names
    assert toml.load(tmp_path / 'runs' / 'run' / 'config.toml')['training']['seed'] == 42


@pytest.mark.slow
def test_runs_with_the_same_seed_train_alike(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(n=4)
    runs = [make_trainer(image_dir, mask_dir, 3, tmp_path / name, data={'apply_augmentations': True}, seed=42)
            for name in ('a', 'b')]
    for run in runs:
        run.full_training()
    for a, b in zip(*(run.net.state_dict().values() for run in runs), strict=True):
        assert torch.allclose(a, b)


# ---------------------------------------------------------------- choosing the best epoch

MACRO = 'Macro Foreground Dice Score'


class FillsPadding(ThresholdModel):
    def forward(self, x):
        out = super().forward(x)
        out[:, 2][x[:, 0] == 0] = 20  # wells in the padding
        return out


@pytest.mark.slow
def test_validation_and_evaluation_give_the_same_macro_dice(make_gel_set, tmp_path):
    import pandas as pd
    from gelgenie.segmentation.evaluation.core_functions import evaluate
    from gelgenie.segmentation.evaluation.models import model_method
    from gelgenie.segmentation.evaluation.test_sets import GelSet

    class Imperfect(FillsPadding):
        def forward(self, x):
            out = super().forward(x)
            out[..., :40] = torch.tensor([10., 0, 0])[:, None, None]  # misses the left of the gel
            return out

    image_dir, mask_dir, names = make_gel_set(shapes=[(96, 128), (90, 120), (70, 130)], band_only=1)
    tifffile.imwrite(mask_dir / f'{names[1]}.tif', synthetic_mask((90, 120), wells=False))  # a gel without wells
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', darkened_validation=[1.5, 16], sample_frequency=0)
    trainer.net = Imperfect(3)
    logged, _ = trainer.eval_epoch(1)
    evaluate([model_method(Imperfect(3), 'm')], [GelSet('set', str(image_dir), str(mask_dir))],
             str(tmp_path / 'out'), figures=False, darkening=(1.5, 16))
    evaluated = pd.read_csv(tmp_path / 'out/metrics/macro_dice/summary.csv').set_index('class')['dice']
    for name in ('band', 'well', 'foreground'):
        assert 0 < logged[f'Macro {name.capitalize()} Dice Score'] == pytest.approx(evaluated[name], abs=1e-12) and evaluated[name] < 1
    darkened = pd.read_csv(tmp_path / 'out/metrics/darkened/summary.csv').set_index('darkened')
    for factor in (1.5, 16):  # 1.5x darker: bands are still found, but wells are taken for bands
        for name in ('band', 'well'):
            assert logged[f'Macro {name.capitalize()} Dice Score ({factor:g}x darker)'] == pytest.approx(
                darkened.loc[factor, f'{name}_dice'], abs=1e-12)
    assert 0 < darkened.loc[1.5, 'band_dice'] < 1
    assert logged['Gels without Wells with False Wells (%)'] == 100
    assert logged['False Wells per Gel without Wells'] == 2  # the third well is in the part that the model misses


@pytest.mark.slow
def test_predictions_in_the_padding_do_not_change_the_macro_dice(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(shapes=[(90, 120)])
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', darkened_validation=[], sample_frequency=0)
    trainer.net = FillsPadding(3)
    scores, _ = trainer.eval_epoch(1)
    assert scores[MACRO] == 1 and scores['Mean Band-Well Dice Score'] < 0.9


@pytest.mark.slow
@pytest.mark.parametrize('cleanup_metric, kept', [(MACRO, {3, 4, 6}), ('Mean Band-Well Dice Score', {1, 2, 3, 6})])
def test_cleanup_keeps_the_best_epoch(make_gel_set, tmp_path, monkeypatch, cleanup_metric, kept):
    from gelgenie.segmentation.helper_functions.training_logs import select_epoch
    image_dir, mask_dir, _ = make_gel_set(n=1)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', epochs=6, model_cleanup_frequency=6,
                           selection_metric=MACRO, model_cleanup_metric=cleanup_metric)
    macro, historical = [np.nan, 0.5, 0.9, 0.7, 0.2, 0.1], [0.9, 0.8, 0.1, 0.2, 0.3, 0.4]
    monkeypatch.setattr(trainer, 'eval_epoch', lambda epoch: (
        {MACRO: macro[epoch - 1], 'Mean Band-Well Dice Score': historical[epoch - 1]}, {}))
    trainer.full_training()
    run = tmp_path / 'runs' / 'run'
    assert {p.stem for p in (run / 'checkpoints').iterdir()} == {f'checkpoint_epoch_{e}' for e in kept}  # 6 is the latest
    assert select_epoch(str(run), 'best') == 3


@pytest.mark.slow
def test_plateau_scheduler_follows_the_selection_metric(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(n=1)
    trainer = make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', scheduler_type='ReduceLROnPlateau', selection_metric=MACRO)
    trainer._step_scheduler({MACRO: 0.7, 'Mean Band-Well Dice Score': 0.1})
    assert trainer.scheduler.best == 0.7


def test_unknown_selection_metric_raises(make_gel_set, tmp_path):
    image_dir, mask_dir, _ = make_gel_set(n=1)
    with pytest.raises(RuntimeError, match='selection_metric'):
        make_trainer(image_dir, mask_dir, 3, tmp_path / 'runs', selection_metric='Macro Dice')
