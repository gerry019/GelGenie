# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Everything that differs between processors during training lives here, so the training loop has no device branches.

Supported: CPU, CUDA GPUs, Apple Silicon GPUs (MPS) and TPUs (through torch_xla, e.g. on Colab or a Google Cloud
TPU VM).  Mixed precision: float16 with gradient scaling on CUDA when requested; TPUs always use bfloat16;
CPU and MPS run in float32.
"""

import contextlib

import torch
from rich import print as rprint

# Which processors to try, in order, for each device name a config can give.  The first one available is used.
_PREFERENCES = {
    'cpu': ['cpu'],
    'gpu': ['cuda', 'mps', 'xla', 'cpu'],
    'cuda': ['cuda', 'mps', 'xla', 'cpu'],
    'mps': ['mps', 'cuda', 'xla', 'cpu'],
    'tpu': ['xla', 'cuda', 'mps', 'cpu'],
    'xla': ['xla', 'cuda', 'mps', 'cpu'],
}


def _import_xla():
    """Returns the torch_xla module, or None if it is not installed (it only comes with TPU environments)."""
    try:
        import torch_xla
        import torch_xla.core.xla_model  # noqa: F401  (needed for xm.save)
        import torch_xla.amp  # noqa: F401  (needed for autocast)
        return torch_xla
    except ImportError:
        return None


def _available(kind):
    if kind == 'cpu':
        return True
    if kind == 'cuda':
        return torch.cuda.is_available()
    if kind == 'mps':
        return torch.backends.mps.is_available()
    if kind == 'xla':
        return _import_xla() is not None
    return False


class TrainingDevice:
    """The processor used for training, with the handful of operations that need to know which one it is."""

    def __init__(self, kind, mixed_precision=False):
        """
        :param kind: One of 'cpu', 'cuda', 'mps' or 'xla'
        :param mixed_precision: Use float16 with gradient scaling (CUDA only; TPUs always use bfloat16)
        """
        self.kind = kind
        self.xla = _import_xla() if kind == 'xla' else None
        self.torch_device = self.xla.device() if kind == 'xla' else torch.device(kind)
        self.mixed_precision = (kind == 'cuda' and mixed_precision) or kind == 'xla'
        self._last_shape = None  # of the previous batch, see free_unused_memory
        self.grad_scaler = torch.amp.GradScaler('cuda') if (kind == 'cuda' and mixed_precision) else None

    def __str__(self):
        precision = {'xla': 'bfloat16', 'cuda': 'float16'}.get(self.kind) if self.mixed_precision else 'float32'
        return f'{self.torch_device} ({precision})'

    def manual_seed(self, seed):
        """Seeds PyTorch's random numbers on the CPU and on this device."""
        torch.manual_seed(seed)  # includes CUDA and MPS
        if self.kind == 'xla':
            self.xla.core.xla_model.set_rng_state(seed)

    def autocast(self):
        """Context manager for the forward pass and loss: mixed precision where enabled, otherwise does nothing."""
        if self.kind == 'xla':
            return self.xla.amp.autocast(self.torch_device)
        if self.mixed_precision:
            return torch.autocast(device_type='cuda', dtype=torch.float16)
        return contextlib.nullcontext()

    def backward_and_step(self, loss, optimizer):
        """Back-propagates the loss and takes one optimiser step (scaling the gradients if needed)."""
        optimizer.zero_grad()
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.step(optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            optimizer.step()
        self.sync()

    def free_unused_memory(self, batch_shape):
        """
        MPS keeps the memory it used for each batch shape.  With many shapes (e.g. smart batching) this fills the Mac's
        memory and training stalls, so it is released when the shape changes and a third of the memory is in use.
        Call before each batch.  Does nothing on other devices.
        """
        if self.kind == 'mps' and batch_shape != self._last_shape:
            if torch.mps.driver_allocated_memory() > torch.mps.recommended_max_memory() / 3:
                torch.mps.empty_cache()
            self._last_shape = batch_shape

    def sync(self):
        """TPUs build up a graph lazily: this runs it.  Does nothing on other devices."""
        if self.kind == 'xla':
            self.xla.sync()

    def save(self, state_dict, path):
        """Saves a checkpoint (on a TPU, tensors are moved to the CPU first)."""
        if self.kind == 'xla':
            self.xla.core.xla_model.save(state_dict, path)
        else:
            torch.save(state_dict, path)


def select_device(requested, mixed_precision=False):
    """
    Picks the processor to train on.  If the requested one is not available, the next best one is used, with a warning.
    'gpu' means CUDA if available, otherwise Apple Silicon (MPS).
    :param requested: Device name from the config: cpu, gpu, cuda, mps or tpu (any case)
    :param mixed_precision: Use float16 with gradient scaling on CUDA
    :return: TrainingDevice
    """
    name = str(requested).lower()
    if name not in _PREFERENCES:
        raise RuntimeError(f'Device {requested} not recognised, choose one of: {", ".join(_PREFERENCES)}')
    kind = next(k for k in _PREFERENCES[name] if _available(k))
    expected = ('cuda', 'mps') if name == 'gpu' else (_PREFERENCES[name][0],)  # either is a GPU
    if kind not in expected:
        rprint(f'[bold yellow]{requested} requested but not available, training on {kind} instead.[/bold yellow]')
    return TrainingDevice(kind, mixed_precision=mixed_precision)
