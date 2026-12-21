# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Figures and image files written during evaluation (evaluation.core_functions).  All label maps are in the shared labels (0 background, 1 band,
2 well).

  * save_comparison_figure: the gel, its ground truth, then each method's prediction and (with a ground truth) its
    error map: missed pixels, extra pixels and band/well mix-ups.
  * save_label_maps: per method and gel, the raw label map (.tif), a transparent colour map (_map_only.png) and, for
    models, the confidence map (.tif plus two figures).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.patches import Patch
from PIL import Image
from skimage.measure import label, regionprops_table

from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty

MASK_SUFFIX = '_raw_mask.tif'  # file names of a method's label map and confidence map (read by lane_analysis)
CONFIDENCE_SUFFIX = '_confidence_map.tif'
DEFAULT_BAND_COLOUR = (163, 106, 13)
DEFAULT_WELL_COLOUR = (0, 255, 0)
ERROR_COLOURS = {
    'missed': (230, 25, 75),     # ground-truth foreground predicted as background (false negative)
    'extra': (0, 130, 200),      # background predicted as foreground (false positive)
    'confused': (255, 225, 25),  # band <-> well mix-up
}


def class_colours(band_colour=DEFAULT_BAND_COLOUR, well_colour=DEFAULT_WELL_COLOUR):
    return {1: tuple(band_colour), 2: tuple(well_colour)}


def display_stretch(image):
    """Percentile contrast stretch for display only (does not change what the models see)."""
    lo, hi = np.percentile(image, [0.5, 99.5])
    return np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)


def overlay(gray, labels, colours, alpha=0.55):
    """RGB image of the gel with each class painted on top in its colour."""
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(float)
    for cls, colour in colours.items():
        selected = labels == cls
        rgb[selected] = (1 - alpha) * rgb[selected] + alpha * np.array(colour) / 255.0
    return rgb


def error_map(gray, pred, gt, colours):
    """
    RGB error map on a dimmed gel: correct pixels in their class colour, then missed, extra and band/well-confused
    pixels in the ERROR_COLOURS.
    """
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(float) * 0.35
    regions = {1: (pred == 1) & (gt == 1), 2: (pred == 2) & (gt == 2),
               'missed': (pred == 0) & (gt > 0), 'extra': (pred > 0) & (gt == 0),
               'confused': (pred > 0) & (gt > 0) & (pred != gt)}
    for key, selected in regions.items():
        colour = colours[key] if key in colours else ERROR_COLOURS[key]
        rgb[selected] = np.array(colour) / 255.0
    return rgb


def save_comparison_figure(path, title, gray, panels, gt=None, colours=None):
    """
    Saves one figure comparing methods on a gel.
    :param path: Output file
    :param title: Figure title
    :param gray: Gel image for display (2D, 0-1)
    :param panels: list of (panel title, predicted labels, ground truth the method is scored against or None)
    :param gt: Full ground-truth labels (None: segmentation only, no ground-truth or error panels)
    :param colours: {label: RGB} for bands and wells
    """
    colours = colours or class_colours()
    images = [('Image', np.repeat(gray[..., None], 3, axis=2))]
    if gt is not None:
        images.append(('Ground truth', overlay(gray, gt, colours)))
    for name, pred, method_gt in panels:
        images.append((f'{name}: prediction', overlay(gray, pred, colours)))
        if method_gt is not None:
            images.append((f'{name}: errors', error_map(gray, pred, method_gt, colours)))

    h, w = gray.shape
    aspect = w / h
    columns = 2 if len(images) > 1 else 1
    rows = -(-len(images) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(7 * columns, rows * 7 / aspect + 1.2),
                             layout='constrained', squeeze=False)
    for ax in np.ravel(axes):
        ax.axis('off')
    for ax, (name, img) in zip(np.ravel(axes), images):
        ax.imshow(img, interpolation='nearest')
        ax.set_title(name, fontsize=11)
    legend = [Patch(color=np.array(colours[1]) / 255, label='band'),
              Patch(color=np.array(colours[2]) / 255, label='well')]
    if gt is not None:
        legend += [Patch(color=np.array(ERROR_COLOURS[k]) / 255, label=l) for k, l in
                   [('missed', 'missed (FN)'), ('extra', 'extra (FP)'), ('confused', 'band/well confused')]]
    fig.legend(handles=legend, loc='outside lower center', ncol=len(legend), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_label_maps(folder, image_name, labels, confidence=None, colours=None, confidence_figures=True):
    """
    Saves a method's output for one gel:
      * <image>_raw_mask.tif: the label map;
      * <image>_map_only.png: bands and wells in colour on a transparent background (e.g. to lay over the gel);
      * for models, <image>_confidence_map.tif (max softmax probability per pixel) and, with confidence_figures,
        <image>_confidence_viridis.png and <image>_confidence_overlay.png (each band/well coloured by its mean
        confidence: green > 0.8, yellow > 0.5, red otherwise).
    """
    colours = colours or class_colours()
    create_dir_if_empty(folder)
    tifffile.imwrite(os.path.join(folder, image_name + MASK_SUFFIX), labels.astype(np.uint8))

    rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
    for cls, colour in colours.items():
        rgba[labels == cls, :3] = colour
    rgba[:, :, 3] = np.where(labels > 0, 255, 0)
    Image.fromarray(rgba, 'RGBA').save(os.path.join(folder, f'{image_name}_map_only.png'))

    if confidence is None:
        return
    tifffile.imwrite(os.path.join(folder, image_name + CONFIDENCE_SUFFIX), confidence.astype(np.float32))
    if not confidence_figures:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    shown = ax.imshow(confidence, cmap='viridis', vmin=0, vmax=1)
    fig.colorbar(shown, label='Confidence')
    ax.set_title(f'Confidence Map: {image_name}', fontsize=14)
    ax.axis('off')
    fig.savefig(os.path.join(folder, f'{image_name}_confidence_viridis.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # each band and well coloured by its mean confidence
    conf_rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for cls in (1, 2):
        objects = label(labels == cls)
        if objects.max() == 0:
            continue
        props = regionprops_table(objects, intensity_image=confidence, properties=('label', 'mean_intensity'))
        colour_of = np.zeros((objects.max() + 1, 3), dtype=np.uint8)  # colour per object, looked up in one pass
        colour_of[props['label']] = [(0, 255, 0) if mean > 0.8 else (255, 255, 0) if mean > 0.5 else (255, 0, 0)
                                     for mean in props['mean_intensity']]
        conf_rgb[objects > 0] = colour_of[objects[objects > 0]]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(conf_rgb)
    ax.axis('off')
    ax.set_title(f'Confidence Map: {image_name}', fontsize=14, pad=10)
    ax.legend(handles=[Patch(facecolor='green', label='High confidence (>80%)'),
                       Patch(facecolor='yellow', label='Medium confidence (50-80%)'),
                       Patch(facecolor='red', label='Low confidence (<50%)')],
              loc='upper right', framealpha=0.9, fontsize=10)
    fig.savefig(os.path.join(folder, f'{image_name}_confidence_overlay.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
