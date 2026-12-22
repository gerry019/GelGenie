# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Model construction, checkpoint loading and export (TorchScript / ONNX, as used by the QuPath extension)."""

import pytest
import torch

from gelgenie.segmentation.evaluation import model_eval_load
from gelgenie.segmentation.networks import available_models, model_configure


@pytest.mark.parametrize('classes', [2, 3])
@pytest.mark.parametrize('model_name', sorted(available_models))
def test_registered_model_builds_and_runs(model_name, classes):
    net, _, _ = model_configure(model_name=model_name, classes=classes, in_channels=1)
    net.eval()
    with torch.no_grad():
        out = net(torch.rand(1, 1, 64, 96))
    assert out.shape == (1, classes, 64, 96)
    assert net.n_classes == classes  # read by the training and evaluation code


def test_model_eval_load_specific_epoch(make_experiment):
    folder, nets = make_experiment({'model_name': 'dummy', 'classes': 3}, epochs=(5, 10), fill=lambda e: e / 100)
    model = model_eval_load(str(folder), '5')
    assert not model.training
    for loaded, saved in zip(model.state_dict().values(), nets[5].state_dict().values()):
        assert torch.equal(loaded, saved)


def test_model_eval_load_best_epoch_across_resumed_runs(make_experiment):
    folder, _ = make_experiment(
        {'model_name': 'dummy', 'classes': 3}, epochs=(2, 3, 4), fill=lambda e: e / 100,
        dice_scores={1: 0.1, 2: 0.2, 3: 0.9, 4: 0.5},
        log_files={'training_stats.csv': [1, 2], 'training_stats_resumed_from_2_20260101.csv': [3, 4]})
    model = model_eval_load(str(folder), 'best')
    assert torch.allclose(next(model.parameters()), torch.tensor(0.03))


def norm_layers(net, kind):
    return [layer for layer in net.modules() if isinstance(layer, kind)]


def test_group_norm_replaces_every_batch_norm():
    settings = dict(model_name='smp_unet', classes=3, in_channels=1, encoder_name='resnet18')
    batch, _, _ = model_configure(**settings)
    group, _, _ = model_configure(**settings, norm='group')
    assert norm_layers(batch, torch.nn.BatchNorm2d) and not norm_layers(batch, torch.nn.GroupNorm)
    assert not norm_layers(group, torch.nn.BatchNorm2d)
    assert ([layer.num_channels for layer in norm_layers(group, torch.nn.GroupNorm)]
            == [layer.num_features for layer in norm_layers(batch, torch.nn.BatchNorm2d)])


def test_group_norm_model_gives_the_same_output_in_training_and_inference():
    net, _, _ = model_configure(model_name='smp_unet', classes=3, in_channels=1, encoder_name='resnet18', norm='group')
    x = torch.rand(2, 1, 64, 96)
    with torch.no_grad():
        training = net.train()(x)
        assert torch.allclose(training, net.eval()(x), atol=1e-5)
        assert torch.allclose(training[:1], net(x[:1]), atol=1e-5)  # nor does it depend on the rest of the batch


def test_impossible_norm_settings_are_rejected():
    with pytest.raises(ValueError, match='Unknown norm'):
        model_configure(model_name='smp_unet', norm='layer')
    with pytest.raises(ValueError, match='has none'):
        model_configure(model_name='dummy', norm='group')


ALL_VIEWS = ['linear', 'asinh', 'local_contrast']


def test_input_transform_values():
    from gelgenie.segmentation.networks.input_transforms import asinh, linear, local_contrast
    x = torch.zeros(1, 1, 160, 160)
    x[..., 16:144, 16:144] = 0.5  # a flat gel in its padding
    assert torch.equal(linear(x), x)
    assert asinh(torch.tensor([0., 1.])).tolist() == pytest.approx([0, 1])
    assert asinh(torch.tensor(0.05)) > 0.3  # faint bands are lifted
    assert local_contrast(x).abs().max() < 1e-3  # no edge at the padding
    x[..., 78:82, 60:100] += 0.1
    contrast = local_contrast(x)[0, 0]
    assert 0.2 < contrast[80, 80] <= 1
    assert contrast[100, 80] < 0 and contrast[20, 20].abs() < 1e-3 and contrast[0, 0] == 0


def test_model_with_input_transforms_takes_single_channel_images():
    settings = dict(model_name='smp_unet', classes=3, in_channels=1, encoder_name='resnet18')
    net, _, _ = model_configure(**settings, norm='group', input_transforms=ALL_VIEWS)
    assert (net.n_channels, net.n_classes, net.segments) == (1, 3, ['band', 'well'])
    x = torch.rand(2, 1, 64, 96)
    assert net.views(x).shape == (2, 3, 64, 96) and net(x).shape == (2, 3, 64, 96)
    without, _, _ = model_configure(**settings, input_transforms=[])
    assert without.state_dict().keys() == model_configure(**settings)[0].state_dict().keys()  # old checkpoints fit


@pytest.mark.parametrize('settings, message', [(dict(input_transforms=['sqrt']), 'choose from'),
                                               (dict(input_transforms=['asinh', 'asinh']), 'at most once'),
                                               (dict(input_transforms=['asinh'], in_channels=3), 'single-channel')])
def test_impossible_input_transforms_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        model_configure(model_name='smp_unet', **settings)


def test_model_with_input_transforms_is_reloaded_from_its_checkpoint(make_experiment):
    folder, net = _smp_experiment(make_experiment, norm='group', input_transforms=ALL_VIEWS)
    x = torch.rand(1, 1, 64, 96)
    with torch.no_grad():
        assert torch.equal(model_eval_load(str(folder), 7)(x), net(x))


def _smp_experiment(make_experiment, classes=3, norm='batch', input_transforms=()):
    folder, nets = make_experiment({'model_name': 'smp_unet', 'classes': classes, 'in_channels': 1,
                                    'encoder_name': 'resnet18', 'norm': norm,
                                    'input_transforms': list(input_transforms)}, epochs=(7,))
    return folder, nets[7].eval()


EXPORTED = pytest.mark.parametrize('norm, input_transforms', [('batch', ()), ('group', ()), ('group', ALL_VIEWS)])


@EXPORTED
@pytest.mark.parametrize('size', [(128, 128), (96, 160)])
def test_torchscript_export_matches_pytorch(make_experiment, size, norm, input_transforms):
    from gelgenie.model_packaging.torchscript_converter import torchscript_export
    folder, net = _smp_experiment(make_experiment, norm=norm, input_transforms=input_transforms)
    torchscript_export(str(folder), 7)
    scripted = torch.jit.load(folder / 'torchscript_checkpoints' / f'{folder.name}_epoch_7.pt')
    x = torch.rand(1, 1, *size)
    with torch.no_grad():
        assert torch.allclose(scripted(x), net(x), atol=1e-5)


@pytest.mark.onnx
@EXPORTED
@pytest.mark.parametrize('size', [(128, 128), (96, 160)])
def test_onnx_export_matches_pytorch(make_experiment, size, norm, input_transforms):
    for module in ('onnx', 'onnxruntime', 'onnxsim', 'onnxscript'):
        pytest.importorskip(module, reason='install the onnx extra: pip install -e ".[onnx]"')
    import onnxruntime
    from gelgenie.model_packaging.onnx_converter import simple_onnx_export
    folder, net = _smp_experiment(make_experiment, norm=norm, input_transforms=input_transforms)
    _, onnx_file = simple_onnx_export(str(folder), 7, dummy_image_dimensions=128)
    session = onnxruntime.InferenceSession(onnx_file, providers=['CPUExecutionProvider'])
    x = torch.rand(1, 1, *size)
    with torch.no_grad():
        expected = net(x).numpy()
    out = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
    assert out.shape == expected.shape
    assert abs(out - expected).max() < 1e-4
