# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Normalisation layers of the networks, set with `norm` in a [model] config section:

    norm = "batch"   # BatchNorm, as the architectures come (default)
    norm = "group"   # GroupNorm instead of every BatchNorm layer

BatchNorm uses the statistics of the batch in training and running averages at inference, which can differ a lot for
unusual gels when batches are small.  GroupNorm uses the statistics of the image itself in both cases.
"""

import torch.nn as nn

NORMS = ('batch', 'group')
CHANNEL_GROUPS = 8


def set_norm(net, norm):
    """
    Applies the `norm` setting to a newly built network (in place).  GroupNorm layers take over the scale and offset of
    the BatchNorm layers they replace.
    :param net: Network with BatchNorm layers
    :param norm: 'batch' or 'group'
    :return: None
    """
    if norm not in NORMS:
        raise ValueError(f'Unknown norm {norm!r} in the model config: choose from {list(NORMS)}.')
    if norm == 'batch':
        return
    layers = [(parent, name, layer) for parent in net.modules() for name, layer in parent.named_children()
              if isinstance(layer, nn.BatchNorm2d)]
    if not layers:
        raise ValueError(f'norm = "group" replaces BatchNorm layers, but {type(net).__name__} has none.')
    for parent, name, layer in layers:
        if layer.num_features % CHANNEL_GROUPS:
            raise ValueError(f'norm = "group" needs channel counts that divide by {CHANNEL_GROUPS}, but a layer of '
                             f'{type(net).__name__} has {layer.num_features} channels.')
        group_norm = nn.GroupNorm(CHANNEL_GROUPS, layer.num_features, eps=layer.eps, affine=layer.affine)
        if layer.affine:
            group_norm.load_state_dict({'weight': layer.weight, 'bias': layer.bias})
        setattr(parent, name, group_norm)
