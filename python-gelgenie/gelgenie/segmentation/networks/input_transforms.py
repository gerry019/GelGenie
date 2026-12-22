# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Fixed transformations of the input image, set with `input_transforms` in a [model] config section:

    input_transforms = ["linear", "asinh", "local_contrast"]   # the network sees these three views of each gel
    input_transforms = []                                      # the network sees the image itself (default)

They are the first layer of the network, so exported models contain them and still take a single-channel image.  They are
made for images stretched to 0-1 (percentile_norm = true).  There is nothing to train in them, and their settings below are
not saved in checkpoints: changing one changes the results of every model trained with it.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ASINH_SCALE = 0.02  # grey level at which asinh turns from linear to logarithmic
CONTRAST_WINDOW = 65  # side of the local contrast window, in pixels (odd)
CONTRAST_FLOOR = 0.02  # added to the local SD, so that the noise of empty background is not amplified
CONTRAST_LIMIT = 5  # local contrast is clipped at this many SDs, and divided by it


def linear(x):
    """The image as it is."""
    return x


def asinh(x):
    """Lifts faint bands and compresses bright ones (0 stays 0, and 1 stays 1)."""
    return torch.asinh(x / ASINH_SCALE) / math.asinh(1 / ASINH_SCALE)


def _window_mean(x):
    """Mean over a window around each pixel, with zeros outside the image (rows, then columns: much faster)."""
    size, margin = CONTRAST_WINDOW, CONTRAST_WINDOW // 2
    return F.avg_pool2d(F.avg_pool2d(x, (size, 1), 1, (margin, 0)), (1, size), 1, (0, margin))


def local_contrast(x):
    """
    Difference of each pixel from the mean of its surroundings, in local SDs (-1 to 1 after clipping and scaling).
    Pixels that are exactly 0 are left out and stay 0: they are mostly padding, which would look like an edge of the gel.
    """
    used = (x > 0).to(x.dtype)
    share = _window_mean(used).clamp(min=1e-4)  # of the window that is used
    mean = _window_mean(x) / share
    sd = (_window_mean(x * x) / share - mean * mean).clamp(min=0).sqrt()
    contrast = (x - mean) / (sd + CONTRAST_FLOOR) * used
    return contrast.clamp(-CONTRAST_LIMIT, CONTRAST_LIMIT) / CONTRAST_LIMIT


INPUT_TRANSFORMS = {'linear': linear, 'asinh': asinh, 'local_contrast': local_contrast}


def check_input_transforms(names, in_channels=1):
    """Raises an error if the `input_transforms` setting is not possible."""
    unknown = [name for name in names if name not in INPUT_TRANSFORMS]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f'input_transforms = {list(names)} in the model config: choose from {list(INPUT_TRANSFORMS)}, '
                         f'each at most once.')
    if names and in_channels != 1:
        raise ValueError(f'input_transforms needs single-channel images (in_channels = 1), not {in_channels} channels.')


class InputTransforms(nn.Module):
    """A network that sees several transformations of a single-channel image, one per input channel."""

    def __init__(self, net, names):
        """
        :param net: Network with one input channel per transformation
        :param names: Transformations, in the order of the channels (see INPUT_TRANSFORMS)
        """
        super().__init__()
        self.net = net
        self.names = list(names)
        self.n_channels = 1
        self.n_classes = net.n_classes

    def views(self, x):
        """The transformed images, as the network sees them."""
        return torch.cat([INPUT_TRANSFORMS[name](x) for name in self.names], dim=1)

    def forward(self, x):
        return self.net(self.views(x))
