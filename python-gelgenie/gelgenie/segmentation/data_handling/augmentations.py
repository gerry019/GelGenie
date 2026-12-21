# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import albumentations as albu


def _flips_and_rotations():
    """Spatial transforms (image and mask are transformed together).  90-degree rotations swap height and width."""
    return [
        albu.OneOf([
            albu.HorizontalFlip(p=1),
            albu.VerticalFlip(p=1),
            albu.Compose([albu.HorizontalFlip(p=1), albu.VerticalFlip(p=1)]),
        ], p=0.5),  # Flip (horizontally, vertically or both)
        albu.RandomRotate90(p=0.5),
        albu.SafeRotate(limit=30, border_mode=0, p=0.5),  # Rotate by up to 30 degrees without cropping
    ]


def get_nondestructive_training_augmentation():
    """
    Returns a set of augmentations to be applied to training images which only feature non-destructive operations like
    flips and rotations.
    :return: Albumentations transform pipeline.
    """
    return albu.Compose(_flips_and_rotations())


def get_training_augmentation():
    """
    Returns a set of augmentations to be applied to training images which feature everything from semi-destructive
    operations like compression and weaker augmentations like flips/rotations.
    :return: Albumentations transform pipeline.
    """
    return albu.Compose(_flips_and_rotations() + [
        # Pixel-level transforms (only the image is changed)
        albu.OneOf([  # Brightness
            albu.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.0, p=1),
            albu.RandomGamma(p=1),
        ], p=0.5),
        albu.OneOf([  # Blur
            albu.AdvancedBlur(p=1),
            albu.MotionBlur(p=1),
        ], p=0.5),
        albu.GaussNoise(std_range=(0.0, 0.032), p=0.5),
        albu.OneOf([  # Image quality
            albu.Downscale(scale_range=(0.6, 0.9), p=1),
            albu.ImageCompression(quality_range=(70, 100), p=1),
        ], p=0.5),
    ])
