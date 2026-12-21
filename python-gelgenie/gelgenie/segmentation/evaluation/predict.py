# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Running a segmentation method on one gel.  Every kind of method returns the same thing: a Prediction holding a label
map in the shared labels (0 background, 1 band, 2 well) at the gel's original size, plus a confidence map for models.
"""

import itertools
import os
import time
from dataclasses import dataclass

import imageio
import numpy as np
import torch
import torch.nn.functional as F

from gelgenie.segmentation.helper_functions.segments import to_shared_labels


@dataclass
class Prediction:
    labels: np.ndarray  # H x W label map in the shared labels
    confidence: np.ndarray = None  # H x W max softmax probability (models only)
    runtime_s: float = float('nan')


def unpad_slices(sample):
    """Row and column slices that crop a padded dataset sample back to the original gel."""
    height, width = int(sample['image_height']), int(sample['image_width'])
    padded_h, padded_w = sample['image'].shape[-2:]
    top, left = (padded_h - height) // 2, (padded_w - width) // 2
    return slice(top, top + height), slice(left, left + width)


def model_logits(net, image, device, tta=False):
    """
    Runs a network on one padded image tensor [C, H, W].  With tta (test-time augmentation), the outputs for the
    image and its horizontal, vertical and double flips are averaged.
    :return: logits [1, classes, H, W] on the CPU
    """
    batch = image.unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = net(batch).float()
        if tta:
            flips = [axes for n in (1, 2) for axes in itertools.combinations((2, 3), n)]
            for axes in flips:
                logits += torch.flip(net(torch.flip(batch, axes)).float(), axes)
            logits /= len(flips) + 1
    if device.type == 'mps':
        torch.mps.synchronize()
    return logits.cpu()


def predict_model(method, sample, device, tta=False):
    """Prediction of a trained network on a dataset sample (padded image tensor plus its original size)."""
    rows, cols = unpad_slices(sample)
    start = time.perf_counter()
    logits = model_logits(method.net, sample['image'], device, tta)
    runtime = time.perf_counter() - start
    logits = logits[0, :, rows, cols]
    confidence, model_labels = F.softmax(logits, dim=0).max(dim=0)  # top class and its probability, in one pass
    return Prediction(to_shared_labels(model_labels.numpy(), method.segments).astype(np.uint8),
                      confidence.numpy(), runtime)


def predict_classical(method, gray, image_name, work_folder=None):
    """Watershed or multi-Otsu band segmentation of a 2D gel image (any pixel they label is a band)."""
    from gelgenie.classical_tools.watershed_segmentation import multiotsu_analysis, watershed_analysis
    start = time.perf_counter()
    if method.kind == 'watershed':
        _, labels = watershed_analysis(gray, image_name, intermediate_plot_folder=work_folder, repetitions=1,
                                       background_jump=0.08, use_multiotsu=True)
    else:
        labels = multiotsu_analysis(gray, image_name, intermediate_plot_folder=work_folder)
    return Prediction((np.asarray(labels) > 0).astype(np.uint8), None, time.perf_counter() - start)


def predict_precomputed(method, image_name):
    """Reads <image name>.tif from the method's folder (labels: 0 background, then one per entry of segments)."""
    labels = imageio.v2.imread(os.path.join(method.folder, image_name + '.tif'))
    return Prediction(to_shared_labels(labels, method.segments).astype(np.uint8))


def predict(method, sample, gray, device, tta=False, work_folder=None):
    """
    Runs any method on one gel.
    :param method: evaluation.models.Method
    :param sample: Dataset sample (padded image tensor, image name and original size)
    :param gray: The unpadded, normalised gel as a 2D numpy array (for the classical methods)
    :param device: torch.device for models
    :param tta: Test-time augmentation for models
    :param work_folder: Folder for the classical methods' diagnostic images (None: not saved)
    :return: Prediction
    """
    if method.is_model:
        return predict_model(method, sample, device, tta)
    if method.kind in ('watershed', 'multiotsu'):
        return predict_classical(method, gray, sample['image_name'], work_folder)
    if method.kind == 'precomputed':
        return predict_precomputed(method, sample['image_name'])
    raise ValueError(f'Unknown method kind {method.kind}')
