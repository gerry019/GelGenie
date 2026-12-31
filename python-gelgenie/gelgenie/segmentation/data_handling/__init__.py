# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info

from gelgenie.segmentation.data_handling.dataloaders import ImageMaskDataset, find_images
from gelgenie.segmentation.helper_functions.general_functions import image_stem
from .augmentations import get_training_augmentation, get_nondestructive_training_augmentation
from .signal_augmentations import SignalAwareAugmentation
from .smart_batching import SimilarSizeBatchSampler, pad_and_collate


def _seed_augmentations(worker_id):
    """
    Gives each dataloader worker its own random augmentations.  Workers receive a copy of the dataset, including the
    state of its random generator, so without this they would all draw the same augmentations.
    :param worker_id: Required by PyTorch but not needed here: torch.initial_seed() already includes it
    """
    augmentations = get_worker_info().dataset.augmentations
    if augmentations:
        augmentations.set_random_seed(torch.initial_seed() % 2 ** 32)  # differs per worker and per session


def _make_loader(dataset, batch_size, num_workers, shuffle, smart_batching=False, seed=None):
    generator = None  # PyTorch's global one
    if seed is not None:  # a separate generator, so nothing else that draws random numbers can change the batches
        generator = torch.Generator().manual_seed(seed)
        if dataset.augmentations:  # used without workers; each worker gets its own seed, drawn from the generator
            dataset.augmentations.set_random_seed(seed % 2 ** 32)
    if smart_batching:  # the sampler shuffles
        batching = dict(batch_sampler=SimilarSizeBatchSampler(dataset.sizes, batch_size, generator),
                        collate_fn=pad_and_collate)
    else:
        batching = dict(batch_size=batch_size, shuffle=shuffle)
    return DataLoader(dataset, **batching, num_workers=num_workers, generator=generator,
                      pin_memory=torch.cuda.is_available(),  # only speeds up transfers to CUDA GPUs
                      persistent_workers=num_workers > 0,  # starting workers takes seconds: do it once, not every epoch
                      worker_init_fn=_seed_augmentations)


def split_images(images_dir, val_percent, seed=0, exclude_images=()):
    """
    Randomly splits the images of a folder (or list of folders) into training and validation images.  The split only
    depends on the images and the seed, so a resumed run keeps the validation set of the original run.
    :param images_dir: Image folder, or a list of folders (their images are pooled before splitting)
    :param val_percent: % of the images used for validation (0-100, exclusive; at least one image)
    :param exclude_images: Image names (without extension) to leave out
    :return: Training image paths, validation image paths
    """
    if not 0 < val_percent < 100:
        raise RuntimeError(f'val_percent must be between 0 and 100 (exclusive), got {val_percent}.')
    image_names = find_images(images_dir, exclude_images)
    if len(image_names) < 2:
        raise RuntimeError(f'Splitting needs at least two images, found {len(image_names)} in {images_dir}.')
    n_val = max(1, int(len(image_names) * val_percent / 100))
    order = np.random.default_rng(seed).permutation(len(image_names))
    return [image_names[i] for i in order[n_val:]], [image_names[i] for i in order[:n_val]]


def prep_train_val_dataloaders(dir_train_img, dir_train_mask, split_training_dataset, dir_val_img, dir_val_mask,
                               n_channels, val_percent, batch_size, num_workers, apply_augmentations,
                               weak_augmentations, padding, individual_padding, minmax_norm, num_classes: int = None,
                               invert_images: bool = False, segments=None, smart_batching: bool = False,
                               percentile_norm: bool = False, signal_aware_augmentations: bool = False,
                               exclude_images=(), seed: int = None):
    """
    Prepares a matched training and validation dataloader for training a segmentation model.
    :param dir_train_img: Path of directory of training set images, or a list of directories
    :param dir_train_mask: Path of directory of training set masks, or a list in the same order as dir_train_img
    :param split_training_dataset: (Bool) Whether to split training dataset into training/ validation datasets
    :param dir_val_img: Path(s) of directory of validation set images ([]: no validation set)
    :param dir_val_mask: Path(s) of directory of validation set masks
    :param n_channels: (int) Number of colour channels for model input
    :param val_percent: (float) % of the data that is used as validation (0-100)
    :param batch_size: (int) Number of images loaded per batch
    :param num_workers: (int) Number of workers for dataloader (parallel dataloader threads speed up data processing)
    :param apply_augmentations: (Bool) Whether to apply augmentations when loading training images
    :param weak_augmentations: (Bool) Set to true to only allow non-destructive augmentations
    :param padding: (Bool) Whether to apply padding to images and masks when loading training images
    :param individual_padding (Bool) Whether to apply padding to images and masks individually (only batch size of 1 possible)
    :param minmax_norm: (Bool) Whether to apply minmax normalization to images (unique normalisation for each image)
    :param num_classes: (int) Number of segmentation classes (e.g. 2 for background/bands, 3 for background/bands/wells);
                        not needed when segments is given
    :param invert_images: (Bool) Whether to invert pixel values at load time, for images with dark bands on a light background
    :param segments: What the model segments, e.g. ['well'] (see helper_functions.segments).  Masks are converted to
                     the model's labels.  Defaults from num_classes (3 if neither is given).
    :param smart_batching: (Bool) Batch training images of similar size, and pad them to the largest image of their
                           batch instead of the largest image of the dataset (needs padding)
    :param percentile_norm: (Bool) Whether to stretch the 0.1-99.9% percentile range of each image to 0-1 (not together
                            with minmax_norm)
    :param signal_aware_augmentations: (Bool) With apply_augmentations, scale the intensity changes to each gel's own bands
                                       and simulate hard cases (see signal_augmentations; not with weak_augmentations)
    :param exclude_images: Image names (without extension) to leave out of the training and validation sets
    :param seed: (int) Makes the order of the training images and their augmentations repeatable, for the same num_workers
                 (None: different every time).  The split of split_training_dataset is always the same
    :return: Training dataloader, Validation dataloader, number of training images, number of validation images
    """
    if smart_batching and not padding:
        raise RuntimeError('smart_batching pads the images of each batch to the same size, so it needs padding = true.')

    if exclude_images:
        unknown = set(exclude_images) - {image_stem(path) for path in find_images(dir_train_img) + find_images(dir_val_img)}
        if unknown:
            raise RuntimeError(f'exclude_images lists {sorted(unknown)}, which are not in the image folders '
                               f'(give the names without their extensions).')

    train_image_names = val_image_names = None  # all images in the folders
    if split_training_dataset:
        if dir_val_img:
            raise RuntimeError('Did not expect to have a validation set directory when splitting training set.')
        train_image_names, val_image_names = split_images(dir_train_img, val_percent, exclude_images=exclude_images)
        dir_val_img, dir_val_mask = dir_train_img, dir_train_mask
    elif exclude_images:
        train_image_names, val_image_names = (find_images(folders, exclude_images) for folders in (dir_train_img, dir_val_img))

    augmentations = None
    if signal_aware_augmentations and (weak_augmentations or not apply_augmentations or n_channels != 1):
        raise RuntimeError('signal_aware_augmentations needs apply_augmentations = true, weak_augmentations = false and '
                           'single-channel images (n_channels = 1).')
    if apply_augmentations and signal_aware_augmentations:
        augmentations = SignalAwareAugmentation(percentile_norm=percentile_norm)
    elif apply_augmentations:
        augmentations = get_nondestructive_training_augmentation() if weak_augmentations else get_training_augmentation()

    shared = dict(n_channels=n_channels, minmax_norm=minmax_norm, percentile_norm=percentile_norm, num_classes=num_classes,
                  invert_images=invert_images, segments=segments)
    train_set = ImageMaskDataset(dir_train_img, dir_train_mask, augmentations=augmentations,
                                 padding=padding and not smart_batching,
                                 individual_padding=individual_padding or smart_batching, image_names=train_image_names, **shared)
    train_loader = _make_loader(train_set, batch_size, num_workers, shuffle=True, smart_batching=smart_batching,
                                seed=seed)
    if not dir_val_img:
        return train_loader, None, len(train_set), 0

    # validation images are never augmented and only padded to a multiple of 32, as at test time
    val_set = ImageMaskDataset(dir_val_img, dir_val_mask, individual_padding=True, image_names=val_image_names, **shared)
    val_loader = _make_loader(val_set, batch_size=1, num_workers=min(num_workers, 1), shuffle=False)
    return train_loader, val_loader, len(train_set), len(val_set)
