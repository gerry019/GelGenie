# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Smart batching: puts images of similar size in the same batch, and only pads them to the largest image of their batch.
With common padding, one large image makes every batch of the dataset as large as itself.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Sampler, default_collate


class SimilarSizeBatchSampler(Sampler):
    """
    Batches images of similar size.  Every epoch uses each image once, draws new batches among images of the same size
    and visits the batches in a random order.
    """

    def __init__(self, sizes, batch_size, generator=None):
        """
        :param sizes: (height, width) of each image.  Orientation is ignored, since augmentations rotate by 90 degrees
        :param batch_size: (int) Number of images per batch
        :param generator: torch.Generator that decides the batches and their order (None: PyTorch's global one)
        """
        super().__init__()
        self.sizes = [(max(size), min(size)) for size in sizes]
        self.batch_size = batch_size
        self.generator = generator

    def __len__(self):
        return -(-len(self.sizes) // self.batch_size)

    def __iter__(self):
        order = torch.randperm(len(self.sizes), generator=self.generator).tolist()
        order.sort(key=lambda i: self.sizes[i])  # stays random among equals
        lengths = [self.batch_size] * (len(self.sizes) // self.batch_size)
        leftover = len(self.sizes) % self.batch_size
        if leftover:  # the smaller batch goes anywhere, or it would always hold the largest images
            lengths.insert(int(torch.randint(len(lengths) + 1, (1,), generator=self.generator)), leftover)
        batches = [batch.tolist() for batch in torch.tensor(order).split(lengths)]
        yield from (batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist())


def pad_and_collate(samples):
    """Builds a batch from samples of different sizes: each is centred on a canvas of zeros that fits them all."""
    height, width = (max(sample['image'].shape[dim] for sample in samples) for dim in (-2, -1))

    def pad(tensor):
        extra_height, extra_width = height - tensor.shape[-2], width - tensor.shape[-1]
        top, left = extra_height // 2, extra_width // 2
        return F.pad(tensor, (left, extra_width - left, top, extra_height - top))

    return default_collate([{key: pad(value) if key in ('image', 'mask') else value for key, value in sample.items()}
                            for sample in samples])
