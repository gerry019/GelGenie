# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import copy
import os

import cv2
import imageio
import numpy as np
import torch
from rich import print as rprint
from torch.utils.data import Dataset

from gelgenie.segmentation.helper_functions.general_functions import extract_image_names_from_folder, image_stem
from gelgenie.segmentation.helper_functions.segments import SHARED_LABELS, resolve_segments, to_model_labels


def _as_list(folders):
    return list(folders) if isinstance(folders, (list, tuple)) else [folders]


def find_images(images_dir, exclude_images=()):
    """
    Paths of all images in a folder or list of folders, in natural sort order within each folder.
    :param exclude_images: Image names (without extension) to leave out
    """
    return [path for folder in _as_list(images_dir) for path in extract_image_names_from_folder(folder)
            if image_stem(path) not in exclude_images]


def find_masks(images_dir, masks_dir, image_names, warn_unused=False):
    """
    Finds the mask of each image in the matching mask folder.  The mask of gel.tif is, in order of priority, BW_gel (bands
    and wells labelled), B_gel (only bands labelled, see is_band_only) or gel (the extensions may differ).
    :param images_dir: Image folder, or a list of folders
    :param masks_dir: Mask folder, or a list of folders in the same order as images_dir
    :param image_names: Paths of the images
    :param warn_unused: Warn about masks without an image (for when image_names are all the images in the folders)
    :return: List of mask paths, in the order of image_names
    """
    image_folders, mask_folders = _as_list(images_dir), _as_list(masks_dir)
    if len(image_folders) != len(mask_folders):
        raise RuntimeError(f'Every image folder needs a mask folder: got {len(image_folders)} image folder(s) and '
                           f'{len(mask_folders)} mask folder(s).')
    masks = [{image_stem(path): path for path in extract_image_names_from_folder(folder)} for folder in mask_folders]
    folder_index = {os.path.abspath(folder): i for i, folder in enumerate(image_folders)}

    mask_names = []
    for image in image_names:
        # with a single folder pair, the images may also come from elsewhere
        index = 0 if len(masks) == 1 else folder_index.get(os.path.dirname(os.path.abspath(image)))
        if index is None:
            raise RuntimeError(f'{image} is not in any of the image folders {image_folders}.')
        candidates = [prefix + image_stem(image) for prefix in ('BW_', 'B_', '')]
        mask = next((masks[index][name] for name in candidates if name in masks[index]), None)
        if mask is None:
            raise RuntimeError(f'Could not find the mask of {image} in {mask_folders[index]} '
                               f'(image and mask folders must be listed in the same order).')
        mask_names.append(mask)

    unused = sum(len(m) for m in masks) - len(set(mask_names))
    if unused and warn_unused:
        rprint(f'[bold yellow]{unused} mask(s) in {masks_dir} are not used: they have no matching image, or '
               f'their image has another mask with a higher priority.[/bold yellow]')
    return mask_names


def is_band_only(image, mask):
    """Whether a mask only has band labels (B_<image name>), so that wells may be visible in the gel but are not labelled."""
    return image_stem(mask) == 'B_' + image_stem(image)


def padded_length(length):
    """
    Next multiple of 32 (as required by the smp U-Nets).  A length that already is a multiple of 32 also grows by 32:
    all released models were trained and evaluated this way, so changing it would slightly change their results.
    """
    return 32 * (length // 32 + 1)


def _rescale(image, low, high):
    """Maps low-high to 0-1.  An image with a single grey level becomes all zeros."""
    if high == low:
        return np.zeros(image.shape, dtype=np.float32)
    return (image.astype(np.float32) - low) / (high - low)


def percentile_rescale(image):
    """Stretches the 0.1-99.9% percentile range of an image to 0-1, and clips the pixels outside it."""
    low, high = np.percentile(image, (0.1, 99.9)).astype(np.float32)
    return _rescale(np.clip(image, low, high), low, high)


class ImageDataset(Dataset):
    def __init__(self, images_dir, n_channels: int, padding: bool = False,
                 individual_padding=False, image_names=None, augmentations=None,
                 minmax_norm=False, percentile_norm=False, invert_images=False):
        """
        Dataset of images without masks.
        :param images_dir: Path of image directory, or a list of directories
        :param n_channels: (int) Number of colour channels for model input
        :param padding: (Bool) Pad every image to the same square, which fits the largest image of the dataset (needed
        for batches of more than one image).  It is square because augmentations rotate images by 90 degrees.
        :param individual_padding: (Bool) Pad each image to the next multiple of 32 (for UNet)
        :param image_names: ([String]) Paths of the images to use (default: all images in images_dir)
        :param augmentations: Albumentations transform pipeline
        :param minmax_norm: (Bool) Whether to apply minmax normalization to images (unique normalisation for each image)
        :param percentile_norm: (Bool) Whether to apply percentile normalization to images (unique normalisation for each image)
        :param invert_images: (Bool) Whether to invert pixel values
        """
        self._set_preprocessing(n_channels, minmax_norm, percentile_norm)
        self.invert_images = invert_images
        self.augmentations = augmentations
        self.padding = padding
        self.individual_padding = individual_padding
        self.darken_by = None  # see darkened()

        self.image_names = find_images(images_dir) if image_names is None else list(image_names)
        if not self.image_names:
            raise RuntimeError(f'No images found in {images_dir}, make sure you put your images there.')

        self.max_dimension = None  # side of the common square, only needed for padding
        if padding:
            self.max_dimension = padded_length(self.largest_side())
            rprint(f'[bold blue]Padding images to {self.max_dimension}x{self.max_dimension}[/bold blue]')

        rprint(f'[bold blue]Created dataset with {len(self.image_names)} '
               f'image{"" if len(self.image_names) == 1 else "s"}.[/bold blue]')

    def _set_preprocessing(self, n_channels, minmax_norm, percentile_norm):
        if percentile_norm and minmax_norm:
            raise RuntimeError('Cannot have both percentile and minmax normalization.')
        self.n_channels = n_channels
        self.minmax_norm = minmax_norm
        self.percentile_norm = percentile_norm

    def with_preprocessing(self, n_channels, minmax_norm=False, percentile_norm=False):
        """A copy of this dataset that prepares the same images for another model (parameters as for the class)."""
        dataset = copy.copy(self)
        dataset._set_preprocessing(n_channels, minmax_norm, percentile_norm)
        return dataset

    def largest_side(self):
        """Longest image side in the dataset, in pixels."""
        return max(max(imageio.v2.imread(file).shape[:2]) for file in self.image_names)

    def __len__(self):  # Gets length of dataset
        return len(self.image_names)

    @staticmethod
    def channel_converter(image, n_channels):
        """Converts a greyscale, RGB or RGBA image to the number of channels of the model (1 or 3)."""
        channels = 1 if image.ndim == 2 else image.shape[-1]
        conversions = {(3, 1): cv2.COLOR_RGB2GRAY, (4, 1): cv2.COLOR_RGBA2GRAY,
                       (4, 3): cv2.COLOR_RGBA2RGB, (1, 3): cv2.COLOR_GRAY2RGB}
        if (channels, n_channels) in conversions:
            image = cv2.cvtColor(image, conversions[channels, n_channels])
        return image

    def darkened(self, factor):
        """
        A copy of this dataset with every image `factor` times darker, to test how well a model copes with other intensity
        ranges.  Images are darkened before any normalisation, and stored with 16-bit precision: a factor of 16 gives
        what a 12-bit camera image looks like in a 16-bit file.
        """
        if factor < 1:
            raise ValueError(f'The darkening factor must be at least 1, got {factor}.')
        dataset = copy.copy(self)
        dataset.darken_by = factor
        return dataset

    def raw_grey(self, filename):
        """Grey levels of an image as a fraction of its file type's range: inverted if requested, but not normalised."""
        image = self.channel_converter(imageio.v2.imread(filename), 1)
        full_range = np.iinfo(image.dtype).max
        return (full_range - image if self.invert_images else image).astype(np.float32) / full_range

    def load_image(self, filename):
        """Reads an image, converts its channels, inverts it if requested and normalises it to 0-1 (float32)."""
        image = self.channel_converter(imageio.v2.imread(filename), self.n_channels)

        if self.invert_images:  # for dark bands on a light background
            image = np.iinfo(image.dtype).max - image
        if self.darken_by:
            image = np.round(image / np.iinfo(image.dtype).max * 65535 / self.darken_by).astype(np.uint16)

        if self.minmax_norm:
            return _rescale(image, image.min(), image.max())
        if self.percentile_norm:
            return percentile_rescale(image)
        if image.dtype not in (np.uint8, np.uint16):
            raise RuntimeError(f'Image type {image.dtype} not recognized, only accepts uint8 or uint16 for now.')
        return image.astype(np.float32) / np.iinfo(image.dtype).max

    def pad(self, array):
        """Centres an image or mask on a larger canvas of zeros, following the padding settings."""
        height, width = array.shape[:2]
        if self.padding:
            new_height = new_width = self.max_dimension
        elif self.individual_padding:
            new_height, new_width = padded_length(height), padded_length(width)
        else:
            return array
        top, left = (new_height - height) // 2, (new_width - width) // 2
        pad_width = [(top, new_height - height - top), (left, new_width - width - left)]
        return np.pad(array, pad_width + [(0, 0)] * (array.ndim - 2), mode='constant')  # colour channels: no padding

    def _make_sample(self, img_file, image, mask=None):
        """Augments and pads an image (and its mask), and returns them as tensors with the image's name and size."""
        sample = {'image_name': image_stem(img_file), 'image_height': image.shape[0], 'image_width': image.shape[1]}
        arrays = {'image': image} if mask is None else {'image': image, 'mask': mask}
        if self.augmentations:
            arrays = self.augmentations(**arrays)

        image = self.pad(arrays['image'])
        image = image[None] if image.ndim == 2 else image.transpose(2, 0, 1)  # channels first
        sample['image'] = torch.from_numpy(np.ascontiguousarray(image))
        if mask is not None:
            sample['mask'] = torch.from_numpy(self.pad(arrays['mask']).astype(np.int32))
        return sample

    def __getitem__(self, idx):
        img_file = self.image_names[idx]
        return self._make_sample(img_file, self.load_image(img_file))


class ImageMaskDataset(ImageDataset):
    def __init__(self, images_dir, masks_dir, n_channels: int, augmentations=None, padding: bool = False,
                 individual_padding=False, image_names=None, minmax_norm=False, percentile_norm=False,
                 num_classes: int = None, invert_images=False, segments=None):
        """
        Dataset of images with ground-truth masks.  Masks are paired with their images by file name (see find_masks).

        Masks on disk use the shared labels (0 background, 1 band, 2 well).  They are returned in the labels of the
        model given by segments: e.g. for segments = ['well'], wells become 1 and bands become background.
        The 'band_only' entry of a sample tells whether its wells are unlabelled (see is_band_only).
        :param masks_dir: Path of mask directory, or a list of directories in the same order as images_dir
        :param num_classes: Number of model output channels (default 3; checked against segments if both are given)
        :param segments: What the model segments, e.g. ['band', 'well'] (see helper_functions.segments)
        The other parameters are those of ImageDataset.
        """
        if segments is None and num_classes is None:
            num_classes = 3  # bands and wells
        self.segments = resolve_segments(segments, num_classes)
        self.num_classes = len(self.segments) + 1  # model labels: background + one per segment

        all_images = image_names is None
        image_names = find_images(images_dir) if all_images else list(image_names)
        self.mask_names = find_masks(images_dir, masks_dir, image_names, warn_unused=all_images)
        self.band_only = list(map(is_band_only, image_names, self.mask_names))
        self.sizes, label_counts = self._scan_masks()
        super().__init__(images_dir, n_channels=n_channels, padding=padding, individual_padding=individual_padding,
                         image_names=image_names, augmentations=augmentations, minmax_norm=minmax_norm,
                         percentile_norm=percentile_norm, invert_images=invert_images)
        self.class_weighting = self._class_weights(label_counts)
        if any(self.band_only):
            rprint(f'[bold blue]{sum(self.band_only)} of them only have band labels (B_ masks).[/bold blue]')

    def largest_side(self):
        return max(max(size) for size in self.sizes)  # masks have the size of their images

    def _scan_masks(self):
        """Checks every mask; returns their (height, width) and the number of pixels per shared label over all masks."""
        sizes, counts = [], np.zeros(len(SHARED_LABELS), dtype=np.int64)
        for file, band_only in zip(self.mask_names, self.band_only):
            mask = self.read_mask(file)
            if band_only and (mask == SHARED_LABELS['well']).any():
                raise RuntimeError(f'{file} has well labels, so its name should start with BW_ instead of B_.')
            sizes.append(mask.shape)
            counts += np.bincount(mask.ravel(), minlength=len(SHARED_LABELS))
        return sizes, counts

    def _class_weights(self, label_counts):
        """
        Loss weight of each model label: total pixels / (classes * pixels of the class), as an array of shape
        (1, classes).  A class without any pixels gets 0 instead of infinity: it never appears in a target mask, so its
        weight has nothing to scale.
        """
        counts = np.array([0] + [label_counts[SHARED_LABELS[name]] for name in self.segments], dtype=np.int64)
        counts[0] = label_counts.sum() - counts.sum()  # classes the model does not segment count as background
        weights = np.divide(counts.sum(), counts.size * counts, out=np.zeros(counts.size), where=counts > 0)

        names = ['background'] + self.segments
        missing = [name for name, count in zip(names, counts) if count == 0]
        if missing:
            rprint(f'[bold yellow]No pixels of class(es) {missing} found in the masks: '
                   f'their loss weight is set to 0.[/bold yellow]')
        print('Class weighting is ' + ', '.join(f'{weight:.8f} for {name}' for name, weight in zip(names, weights)))
        return weights[None]

    @staticmethod
    def read_mask(filename):
        """Reads a mask, which may only hold the shared labels: 0 background, 1 band, 2 well."""
        mask = imageio.v2.imread(filename)
        if mask.ndim != 2 or mask.min() < 0 or mask.max() > max(SHARED_LABELS.values()):
            raise RuntimeError(f'Mask data does not match expected format. Found values {np.unique(mask).tolist()} '
                               f'and shape {mask.shape} in {filename}, but only single-channel masks with 0 '
                               f'(background), 1 (band) and 2 (well) are allowed.')
        return mask

    def load_mask(self, filename):
        """Reads a mask and converts it to the model's labels (e.g. for a band-only model, wells become background)."""
        return to_model_labels(self.read_mask(filename), self.segments)

    def __getitem__(self, idx):
        img_file, mask_file = self.image_names[idx], self.mask_names[idx]
        image, mask = self.load_image(img_file), self.load_mask(mask_file)
        if image.shape[:2] != mask.shape:
            raise RuntimeError(f'Image and mask should be the same size, but {img_file} is {image.shape[:2]} '
                               f'and its mask is {mask.shape}.')
        return {**self._make_sample(img_file, image, mask), 'band_only': self.band_only[idx]}
