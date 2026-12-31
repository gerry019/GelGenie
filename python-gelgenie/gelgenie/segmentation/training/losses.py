# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Training losses: the soft Dice loss, the U-Net pixel weight map (for weighted cross-entropy) and the handling of gels
whose wells are not labelled.
"""

from scipy import ndimage as ndi
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from gelgenie.segmentation.metrics.validation_dice import EPSILON


def unet_weight_map(mask, wc=None, w0=10, sigma=5):
    """
    Obtained from: https://stackoverflow.com/questions/50255438/pixel-wise-loss-weight-for-image-segmentation-in-keras
    """
    labels, _ = ndi.label(mask)
    no_labels = labels == 0
    label_ids = sorted(np.unique(labels))[1:]

    if len(label_ids) > 1:
        distances = np.zeros((mask.shape[0], mask.shape[1], len(label_ids)))

        for i, label_id in enumerate(label_ids):
            # finds distance between all pixels that are not part of the selected object and the
            # closest pixel of the selected object
            distances[:, :, i] = distance_transform_edt(labels != label_id)

        distances = np.sort(distances, axis=2) # sorts to get the two smallest distances at the top
        d1 = distances[:, :, 0]
        d2 = distances[:, :, 1]
        w = w0 * np.exp(-1 / 2 * ((d1 + d2) / sigma) ** 2) * no_labels  # applies unet loss function (equation 2)
    else:
        w = np.zeros_like(mask)
    if wc is not None:
        class_weights = np.zeros_like(w)
        for ind, v in enumerate(wc[0, :]): # applies the class weighting (to balance out backgrounds and non-backgrounds) to each mask pixel
            class_weights[mask == ind] = v
        w = w + class_weights
    return w


def merge_wells_into_background(logits, band_only, well_channel):
    """
    Prepares the network output of gels whose wells are not labelled for the losses.  Their background label means
    'background or well', so the probabilities of the two are added up and the well channel is left empty.  The model is
    then free to predict wells there, but still learns to tell bands from everything else.
    :param logits: Network output, [N, C, H, W]
    :param band_only: Which gels of the batch have no well labels, boolean [N]
    :param well_channel: (int) Output channel of the wells
    :return: Logits of the same shape; the other gels keep theirs
    """
    logits = logits.float()
    merged = logits.clone()
    merged[:, 0] = torch.logaddexp(logits[:, 0], logits[:, well_channel])
    merged[:, well_channel] = -1e4  # a probability of 0
    return torch.where(band_only[:, None, None, None], merged, logits)


def dice_loss(probabilities, true_one_hot, counted=None):
    """
    Soft Dice loss for training: 1 - the mean over classes (background included) of the Dice of each class, with the
    pixels of the whole batch pooled together.
    :param probabilities: Softmax output, [N, C, H, W]
    :param true_one_hot: One-hot ground truth, [N, C, H, W]
    :param counted: Which pixels count, [N, H, W] (None: all of them)
    :return: 0-d tensor between 0 (perfect) and 1
    """
    if probabilities.shape != true_one_hot.shape:
        raise ValueError(f'Dice loss inputs differ in shape: {tuple(probabilities.shape)} and '
                         f'{tuple(true_one_hot.shape)}')
    if counted is not None:
        probabilities, true_one_hot = probabilities * counted[:, None], true_one_hot * counted[:, None]
    dims = (0, 2, 3)  # pool the batch and the pixels, keep the classes
    intersection = (probabilities * true_one_hot).sum(dim=dims)
    total = probabilities.sum(dim=dims) + true_one_hot.sum(dim=dims)
    return 1 - ((2 * intersection + EPSILON) / (total + EPSILON)).mean()
