# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
The segmentation methods compared in an evaluation: trained models, the classical baselines (watershed and
multi-Otsu) and segmentation maps computed elsewhere (e.g. nnU-Net).  Each is a Method with a label and the classes it
segments (its `segments`, see helper_functions.segments), so every method is scored on the right classes.
"""

from dataclasses import dataclass, field
from os.path import join

import toml
import torch

from gelgenie.segmentation.helper_functions.segments import resolve_segments

CLASSICAL_METHODS = ('watershed', 'multiotsu')


@dataclass
class Method:
    """
    One segmentation method.
    :param label: Name in tables, figures and output folders
    :param segments: Classes it segments, e.g. ['band', 'well']
    :param kind: 'model' (a PyTorch network), 'watershed', 'multiotsu' or 'precomputed' (label maps in a folder)
    :param net: The network (kind 'model')
    :param folder: Experiment folder (kind 'model', if loaded from one) or folder of label maps (kind 'precomputed')
    :param epoch: Checkpoint epoch (kind 'model', if loaded from a folder)
    :param preprocessing: Image settings the model was trained with: n_channels and minmax_norm
    """
    label: str
    segments: list
    kind: str = 'model'
    net: torch.nn.Module = None
    folder: str = None
    epoch: int = None
    preprocessing: dict = field(default_factory=dict)

    @property
    def is_model(self):
        return self.kind == 'model'


def pick_device(requested='auto'):
    """'auto' picks CUDA, then MPS (Apple Silicon), then the CPU; anything else is passed to torch.device."""
    from gelgenie.segmentation.training.devices import _available
    if requested != 'auto':
        return torch.device(requested)
    return torch.device(next(kind for kind in ('cuda', 'mps', 'cpu') if _available(kind)))


def load_model(model_dir, epoch='best', label=None):
    """
    Loads a trained model from its experiment folder (the evaluation pipelines move it to their device).
    :param model_dir: Experiment folder with config.toml, checkpoints/ and training_logs/
    :param epoch: Epoch number or a 'best' option (see helper_functions.training_logs.EPOCH_SPEC_HELP)
    :param label: Name for tables and figures (default: the folder name)
    :return: Method
    """
    from os.path import basename, normpath
    from gelgenie.segmentation.evaluation import model_eval_load
    from gelgenie.segmentation.helper_functions.training_logs import select_epoch

    epoch = select_epoch(model_dir, epoch)  # resolved here so run_info records the number
    net = model_eval_load(model_dir, epoch)
    config = toml.load(join(model_dir, 'config.toml'))
    preprocessing = {'n_channels': config['model'].get('in_channels', 1),
                     'minmax_norm': config.get('data', {}).get('minmax_norm', False)}
    return Method(label or basename(normpath(model_dir)), list(net.segments), 'model', net=net,
                  folder=str(model_dir), epoch=epoch, preprocessing=preprocessing)


def model_method(net, label, segments=None):
    """
    A Method for a network that is already loaded.  Its segments come from the argument, else from the network
    (net.segments, set by model_configure), else from its number of output channels (net.n_classes).
    """
    if segments is None:
        segments = getattr(net, 'segments', None)
    segments = resolve_segments(segments, None if segments else getattr(net, 'n_classes', 2))
    return Method(label, segments, 'model', net=net)


def classical_methods():
    """Watershed and multi-Otsu: they only separate bands from the background."""
    return [Method(name, ['band'], name) for name in CLASSICAL_METHODS]


def precomputed_method(label, folder, segments=('band',)):
    """Label maps made elsewhere (e.g. nnU-Net), one <image name>.tif per gel in folder, in the shared labels."""
    return Method(label, resolve_segments(list(segments)), 'precomputed', folder=str(folder))


def shared_preprocessing(methods):
    """
    The image settings all models need (n_channels, minmax_norm).  Raises ValueError if they differ, since every
    method sees the same loaded images.
    """
    settings = {(m.preprocessing.get('n_channels', 1), m.preprocessing.get('minmax_norm', False))
                for m in methods if m.is_model}
    if len(settings) > 1:
        raise ValueError(f'The models need different image preprocessing (n_channels, minmax_norm): {settings}. '
                         f'Evaluate them in separate runs.')
    n_channels, minmax_norm = settings.pop() if settings else (1, False)
    return {'n_channels': n_channels, 'minmax_norm': minmax_norm}


def describe(method):
    """Plain dictionary describing a method, for run_info.toml."""
    info = {'label': method.label, 'kind': method.kind, 'segments': list(method.segments)}
    if method.folder:
        info['folder'] = method.folder
    if method.epoch is not None:
        info['epoch'] = method.epoch
    return info
