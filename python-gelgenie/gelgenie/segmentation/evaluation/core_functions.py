# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

from gelgenie.classical_tools.watershed_segmentation import watershed_analysis, multiotsu_analysis
from gelgenie.segmentation.data_handling.dataloaders import ImageDataset, ImageMaskDataset
from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty, index_converter
from gelgenie.segmentation.helper_functions.dice_score import dice_coeff, multiclass_dice_coeff

import os
from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import tifffile as tiff
from scipy import ndimage as ndi
from skimage.color import label2rgb
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries
from skimage.measure import label, regionprops_table
from matplotlib.patches import Patch
from tqdm import tqdm
import math
import imageio
import numpy as np
import itertools
from collections import defaultdict
import pandas as pd
from rich import print as rprint
from sklearn.metrics import confusion_matrix
from PIL import Image



# location of reference data, to be imported if required in other files
ref_data_folder = os.path.join(os.path.abspath(os.path.join(__file__, os.path.pardir, os.path.pardir, os.path.pardir)),
                               'data_analysis', 'ref_data')


def model_predict_and_process(model, image):
    """
    Runs the provided segmentation model and pre-processes it into an ordered mask for subsequent labelling.
    Computes a per-pixel confidence map (max softmax probability)
    :param model: Pytorch segmentation model
    :param image: Input image (torch tensor)
    :return:
    """
    with torch.no_grad():
        mask = model(image)
        num_classes = mask.shape[1] # Updated to fit multiclass segmentation 
        probs = F.softmax(mask, dim=1) # Get softmax probability across the classes dimension
        # Get the maximum value per pixel
        conf_map = probs.max(dim=1)[0].squeeze().cpu().numpy() # Numpy conversion for saving
        one_hot = F.one_hot(mask.argmax(dim=1), num_classes).permute(0, 3, 1, 2).float()
        ordered_mask = one_hot.numpy().squeeze()
    return mask, ordered_mask, conf_map


def model_multi_augment_predict_and_process(model, image):
    """
    This function runs the provided model multiple times on augmented versions of the input, then combines the
    outputs into one averaged estimate.
    :param model: Pytorch segmentation model
    :param image: gel image in N,C,H,W format
    :return: direct pytorch mask and ordered numpy mask for easy use
    """
    mirror_axes = [0, 1]

    with torch.no_grad():
        mask = model(image)
        axes_combinations = [c for i in range(len(mirror_axes)) for c in
                             itertools.combinations([m + 2 for m in mirror_axes], i + 1)]
        for axes in axes_combinations:
            mask += torch.flip(model(torch.flip(image, axes)), axes)
        mask /= (len(axes_combinations) + 1)

    num_classes = mask.shape[1]  # For different models
    probs = F.softmax(mask, dim=1) # softmax with normalization for classes
    conf_map = probs.max(dim=1)[0].squeeze().cpu().numpy() 
    one_hot = F.one_hot(mask.argmax(dim=1), num_classes).permute(0, 3, 1, 2).float()
    ordered_mask = one_hot.numpy().squeeze()

    return mask, ordered_mask, conf_map


def classical_methods_allowed(models, num_classes=2):
    """
    Watershed and multi-Otsu only separate bands from background, so they are only compared on 2-class (band)
    evaluations.  Returns False, with a warning, if the masks or any model have more than 2 classes.
    """
    model_classes = [getattr(m, 'n_classes', 2) for m in models]
    if num_classes > 2 or any(c > 2 for c in model_classes):
        rprint('[bold yellow]Classical methods (watershed, multi-Otsu) only segment bands, so they are switched off '
               'for multi-class evaluations.[/bold yellow]')
        return False
    return True


def boundary_points(mask):
    """Pixel coordinates of the outer boundary of a 2D binary mask."""
    return np.argwhere(find_boundaries(np.asarray(mask).astype(int), mode="outer"))


def hausdorff_distances(gt_mask, pred_mask, empty_gt_is_undefined=False):
    """
    Symmetric Hausdorff distance and HD95 (95th percentile instead of the maximum, as in MedPy) between the outer
    boundaries of two 2D binary masks, in pixels.

    Empty masks: both empty gives 0.  If only one is empty, the image diagonal (the largest possible distance) is
    returned, unless the ground truth is empty and empty_gt_is_undefined is set, which returns NaN (used for per-class
    scores, so images without that class drop out of the class mean).
    :return: (hausdorff distance, hd95)
    """
    gt_points, pred_points = boundary_points(gt_mask), boundary_points(pred_mask)
    if len(gt_points) == 0 and empty_gt_is_undefined:
        return float('nan'), float('nan')
    if len(gt_points) == 0 and len(pred_points) == 0:
        return 0.0, 0.0
    if len(gt_points) == 0 or len(pred_points) == 0:
        diagonal = float(np.hypot(*np.asarray(gt_mask).shape[:2]))
        return diagonal, diagonal
    gt_to_pred = cKDTree(pred_points).query(gt_points)[0]  # distance from each gt point to its nearest prediction
    pred_to_gt = cKDTree(gt_points).query(pred_points)[0]
    hd = max(gt_to_pred.max(), pred_to_gt.max())
    hd95 = max(np.percentile(gt_to_pred, 95), np.percentile(pred_to_gt, 95))
    return float(hd), float(hd95)


def save_model_output(output_folder, model_name, image_name, labelled_image):
    """
    Saves labelled model output to file.
    :param output_folder: Output folder location
    :param model_name: Name of model
    :param image_name: Image name
    :param labelled_image: Image with RGB segmentation labels painted on top
    :return: N/A
    """
    imageio.v2.imwrite(os.path.join(output_folder, model_name, '%s.png' % image_name), (labelled_image * 255).astype(np.uint8))


def save_segmentation_map(output_folder, model_name, image_name, segmentation_map, confidence_map=None, band_colour=(163, 106, 13), well_colour= (0, 255,0)):

    if len(segmentation_map.shape) == 3:
        segmentation_map = segmentation_map.argmax(axis=0)

    # Saving the mask produced with classes (argmax)
    raw_mask_path = os.path.join(output_folder, model_name, f'{image_name}_raw_mask.tif')
    tiff.imwrite(raw_mask_path, segmentation_map.astype(np.uint8))

    # Save confidence map if provided
    if confidence_map is not None: # Only  populated for ML methods
        conf_path = os.path.join(output_folder, model_name, f'{image_name}_confidence_map.tif')
        tiff.imwrite(conf_path, confidence_map.astype(np.float32)) # For continous numbers
    
        # Updated version per pixel 
        plt.figure(figsize=(8, 6))
        plt.imshow(confidence_map, cmap='viridis', vmin=0, vmax=1)
        plt.colorbar(label='Confidence')
        plt.title(f'Confidence Map: {image_name}', fontsize=14)
        plt.axis('off')
        conf_viridis_path = os.path.join(output_folder, model_name, f'{image_name}_confidence_viridis.png')
        plt.savefig(conf_viridis_path, dpi=300, bbox_inches='tight')
        plt.close()
    
        # To visualise the confidence map ( per well/band)
        conf_rgb = np.zeros((segmentation_map.shape[0], segmentation_map.shape[1], 3), dtype=np.uint8) 

        # Loop through bands and wells
        for cls_val in [1, 2]:  # 1=bands, 2=wells
            mask_cls = (segmentation_map == cls_val)
            if not np.any(mask_cls): # safety check
                continue
            # Label connected components within this class
            labeled = label(mask_cls)

            # The mean confidence for each labelled region (well/band)
            props = regionprops_table(
                labeled,
                intensity_image=confidence_map,
                properties=("label", "mean_intensity")
            )

            # Colors based on mean confidence
            for region_label, mean_val in zip(props["label"], props["mean_intensity"]):
                if mean_val > 0.8:
                    color = (0, 255, 0)      # green = high confidence
                elif mean_val > 0.5:
                    color = (255, 255, 0)    # yellow = medium confidence
                else:
                    color = (255, 0, 0)      # red = low confidence
                conf_rgb[labeled == region_label] = color

        # Create figure with confidence overlay and legend
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(conf_rgb)
        ax.axis('off')
        ax.set_title(f'Confidence Map: {image_name}', fontsize=14, pad=10)

        # Create legend patches
        legend_elements = [
            Patch(facecolor='green', label='High confidence (>80%)'),
            Patch(facecolor='yellow', label='Medium confidence (50-80%)'),
            Patch(facecolor='red', label='Low confidence (<50%)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9, fontsize=10)
        
        plt.tight_layout() # spacing adjustment

        # Saving the figure
        conf_overlay_path = os.path.join(output_folder, model_name, f'{image_name}_confidence_overlay.png')
        plt.savefig(conf_overlay_path, dpi=300, bbox_inches='tight')
        plt.close(fig)        

    rgba_array = np.ones((segmentation_map.shape[0], segmentation_map.shape[1], 4), dtype=np.uint8)*255

    # negative pixels should have no alpha and no colour
    alpha_channel = np.where(segmentation_map > 0, 255, 0)
    rgba_array[:, :, 3] = alpha_channel

    # Set RGB channels - updated to use different colour for bands and well 
    rgba_array[:, :, :3] = np.where(
        (segmentation_map == 1)[..., None],  # Bands
        band_colour,
        np.where(
            (segmentation_map == 2)[..., None],  # Wells
            well_colour,
            0  # Background
        )
    )


    # Create PIL Image from RGBA array
    image = Image.fromarray(rgba_array, 'RGBA')

    image.save(os.path.join(output_folder, model_name, '%s_map_only.png' % image_name))

    return image

def save_annotated_output(output_folder, model_name, image_name, rgb_labels, metrics_dict, num_classes: int = 3):
    """
    Saves  every segmentation output (image) with a small text box showing the primary performance metrics.
    Only outputted for ML models (not classical methods).
    """
    # Pull this model's metric values for this image (metrics_dict[metric][image][model])
    def metric(name):
        return metrics_dict[name][image_name].get(model_name, float('nan'))

    band_dice      = metric("Band Dice Score")
    well_dice      = metric("Well Dice Score")
    fg_f1          = metric("Foreground F1")
    precision_fg   = metric("Precision")
    recall_fg      = metric("Recall")
    
    # Prepare tiny text block
    textstr = (
        f"Model: {model_name}\n"
        f"Band Dice: {band_dice:.2f}\n"
        + (f"Well Dice: {well_dice:.2f}\n" if num_classes >= 3 else "")
        + f"FG F1: {fg_f1:.2f}\n"
        f"Prec: {precision_fg:.2f}\n"
        f"Rec: {recall_fg:.2f}"
    )
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rgb_labels) # Same image used afterwards
    ax.axis("off")
    
    # Style box is rounded rectangle, white, semi-transparent.
    props = dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75, edgecolor="black")
    
    # Bottom-right corner 
    ax.text(
        0.98, 0.02, textstr,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=props
    )
    
    save_path = os.path.join(output_folder, model_name, f"{image_name}_annotated.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    
def plot_model_comparison(model_outputs, model_names, image_name, raw_image, output_folder, images_per_row,
                          double_indexing, comments=None, title_length_cutoff=20):
    """
    Plots a comparison of input images and their segmentation results.
    :param model_outputs: Segmentation images for each input model
    :param model_names: Name of each model (in order)
    :param image_name: Name of test image
    :param raw_image: Raw un-segmented numpy image (for plotting)
    :param output_folder: Output folder to save results
    :param images_per_row: Number of images to plot per row in the output figure
    :param double_indexing: Whether or not double indexing is required for the plot axes
    :param comments: A string to add to the title of each model (if required)
    :return: N/A
    """
    # results preview

    rows = math.ceil((len(model_outputs) + 1) / images_per_row)
    fig, ax = plt.subplots(rows, images_per_row, figsize=(15, 15))

    for i in range(len(model_outputs) + 1, rows * images_per_row):
        ax[index_converter(i, images_per_row, double_indexing)].axis('off')  # turns off borders for unused panels

    zero_ax_index = index_converter(0, images_per_row, double_indexing)

    ax[zero_ax_index].imshow(raw_image, cmap='gray')
    ax[zero_ax_index].set_title('Reference Image')

    for index, (mask, name) in enumerate(zip(model_outputs, model_names)):
        plot_index = index_converter(index + 1, images_per_row, double_indexing)

        ax[plot_index].imshow(mask)
        title = name
        if comments:
            title += ' ' + comments[index]
        if len(title) > title_length_cutoff:
            title = title[:int(len(title) / 3)] + '\n' + title[int(len(title) / 3):int((2 * len(title)) / 3)] + '\n' + title[int((2 * len(title)) / 3):]
        elif len(name) > title_length_cutoff * 2:
            title = title[:int(len(title) / 2)] + '\n' + title[int(len(title) / 2):]
        else:
            title = title

        ax[plot_index].set_title(title, fontsize=13)

    plt.setp(plt.gcf().get_axes(), xticks=[], yticks=[])
    plt.suptitle('Segmentation result for image %s' % image_name)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'method_comparison', '%s method comparison.png' % image_name), dpi=300)
    plt.close(fig)


def run_watershed(image, image_name, output_watershed):
    """
    Runs the multiotsu thresholding system on the input image and converts to torch format for loss computation
    :param image: Input image (numpy array)
    :param image_name: Image name (string)
    :param output_watershed: Watershed folder for saving intermediates directly
    :return: Torch mask for dice computation and numpy array of watershed labels
    """
    _, watershed_labels = watershed_analysis(image, image_name,
                                             intermediate_plot_folder=output_watershed,
                                             repetitions=1, background_jump=0.08,
                                             use_multiotsu=True)

    temp_array = watershed_labels.copy()
    temp_array[temp_array > 0] = 1
    # converts back to required format for dice score calculation
    torch_mask = F.one_hot(torch.tensor(temp_array).long().unsqueeze(0), 2).permute(0, 3, 1, 2).float()

    return torch_mask, watershed_labels


def run_multiotsu(image, image_name, output_otsu):
    """
    Runs the multiotsu thresholding system on the input image and converts to torch format for loss computation
    :param image: Input image (numpy array)
    :param image_name: Image name (string)
    :param output_otsu: Otsu folder for saving intermediates directly
    :return: Torch mask for dice computation and numpy array of otsu labels
    """
    otsu_labels = multiotsu_analysis(image, image_name, intermediate_plot_folder=output_otsu)

    otsu_labels[otsu_labels > 0] = 1

    # converts back to required format for dice score calculation
    torch_mask = F.one_hot(torch.tensor(otsu_labels).long().unsqueeze(0), 2).permute(0, 3, 1, 2).float()

    return torch_mask, otsu_labels


def read_nnunet_inference_from_file(nfile):
    # get image name, then convert into nnunet-compatible name
    # read image from file, convert to 1 channel segmentation format
    # pass on for dice score calculation and RGB labelling
    n_im = imageio.v2.imread(nfile)
    torch_mask = F.one_hot(torch.tensor(n_im).long().unsqueeze(0), 2).permute(0, 3, 1, 2).float()

    return torch_mask, n_im


def segment_and_quantitate(models, model_names, input_folder, mask_folder, output_folder,
                           minmax_norm=False, percentile_norm=False, multi_augment=False, images_per_row=3,
                           run_classical_techniques=False, nnunet_models_and_folders=None,
                           band_colour=(163, 106, 13), well_colour=(0, 255, 0), num_classes: int = 3,  invert_images=False,
                           image_names=None):
    """

    Segments images in input_folder using the selected models and computes their Dice score versus the ground truth labels.
    :param models: Pre-loaded pytorch segmentation models
    :param model_names: Name for each model (list)
    :param input_folder: Input folder containing gel images
    :param mask_folder: Corresponding folder containing ground truth mask labels for loss computation
    :param output_folder: Output folder to save results
    :param minmax_norm: Set to true to min-max normalise images before segmentation
    :param percentile_norm: Set to true to percentile normalise images before segmentation
    :param multi_augment: Set to true to perform test-time augmentation
    :param images_per_row: Number of images to plot per row in the output comparison figure
    :param run_classical_techniques: Set to true to also run watershed and multiotsu segmentation apart from selected models
     (band-only: ignored for multi-class masks or models)
    :param nnunet_models_and_folders: List of tuples containing (model name, folder location) for pre-computed nnunet results on the same dataset
    :param map_pixel_colour: Colour to use for positive pixels in the output segmentation map (tuple, RGB)
    :param image_names: List of image paths to process (default None processes every image in input_folder)
    :return: N/A (all outputs saved to file)
    """
    dataset = ImageMaskDataset(input_folder, mask_folder, 1, padding=False, individual_padding=True,
                               minmax_norm=minmax_norm, percentile_norm=percentile_norm, num_classes=num_classes, invert_images=invert_images,
                               image_names=image_names)
    dataloader = DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0, pin_memory=True)

    models, model_names = list(models), list(model_names)  # extended below; leave the caller's lists untouched
    if run_classical_techniques and classical_methods_allowed(models, num_classes):
        models.extend(['watershed', 'multiotsu'])
        model_names.extend(['watershed', 'multiotsu'])

    if nnunet_models_and_folders:
        nnunet_model_names, nnunet_eval_outputs = zip(*nnunet_models_and_folders)
        models.extend(nnunet_eval_outputs)
        model_names.extend(nnunet_model_names)
    else:
        nnunet_model_names = []

    for mname in model_names:
        create_dir_if_empty(os.path.join(output_folder, mname))

    create_dir_if_empty(os.path.join(output_folder, 'method_comparison'))
    create_dir_if_empty(os.path.join(output_folder, 'metrics'))
  


    double_indexing = True  # axes will have two indices rather than one
    if math.ceil((len(model_names) + 2) / images_per_row) == 1:  # axes will only have one index rather than 2
        double_indexing = False

    metrics_dict = {}
    # Metrics that go through the zip loop (10 items, applies to ALL models, including classical methods)
    # Merged Foreground Dice: bands and wells merged into one foreground class vs background.
    # Mean Band-Well Dice (3-class outputs only): average of Band and Well Dice, the 'Dice' of the training logs and the
    # 'Foreground' Dice of the 3-class thesis results.  For 2-class outputs both reduce to the band Dice.
    metrics_for_zip = ['Merged Foreground Dice Score', 'MultiClass Dice Score',
                      'True Negatives', 'False Positives', 'False Negatives', 'True Positives', 
                      'Precision', 'Recall', 'Foreground F1', 'Hausdorff Distance', 'HD95']

    # ALL metrics (for initialization and CSV output)
    all_metrics = metrics_for_zip + [
          'Band Dice Score', 'Well Dice Score', 'Mean Band-Well Dice Score',
          'Band TP', 'Band FP', 'Band FN', 'Band TN',
          'Band Precision', 'Band Recall', 'Band F1',
          'Well TP', 'Well FP', 'Well FN', 'Well TN',
          'Well Precision', 'Well Recall', 'Well F1',
          'Band Hausdorff Distance', 'Band HD95', 'Well Hausdorff Distance', 'Well HD95',
          'Mean Band-Well Hausdorff Distance', 'Mean Band-Well HD95']


    for metric in all_metrics:
        metrics_dict[metric] = defaultdict(dict)  # metrics_dict[metric][image_name][model_name] = value

    def record(metric, image_name, model_name, value):
        metrics_dict[metric][image_name][model_name] = value.item() if hasattr(value, 'item') else value

    # preparing model outputs, including separation of different bands and labelling
    for im_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):

        orig_image_height, orig_image_width = int(batch['image_height'][0]), int(batch['image_width'][0])
        np_image = batch['image'].detach().squeeze().cpu().numpy()

        pad_h1 = (np_image.shape[0] - orig_image_height) // 2
        pad_w1 = (np_image.shape[1] - orig_image_width) // 2
        pad_h2 = (np_image.shape[0] - orig_image_height) - pad_h1
        pad_w2 = (np_image.shape[1] - orig_image_width) - pad_w1

        np_image = np_image[pad_h1:-pad_h2, pad_w1:-pad_w2]  # unpads the image for loss computation and display

        gt_mask = batch['mask'][:, pad_h1:-pad_h2, pad_w1:-pad_w2]
        image_name = batch['image_name'][0]

        all_model_outputs = []
        display_dice_scores = []


        for model, mname in zip(models, model_names):
            confidence_map = None # Initialise

            # classical methods
            if mname == 'watershed':
                torch_one_hot, mask = run_watershed(np_image, image_name, os.path.join(output_folder, mname))
            elif mname == 'multiotsu':
                torch_one_hot, mask = run_multiotsu(np_image, image_name, os.path.join(output_folder, mname))
            elif mname in nnunet_model_names:  # nnunet results are pre-computed
                torch_one_hot, mask = read_nnunet_inference_from_file(os.path.join(model, image_name + '.tif'))
            else:  # standard ML models
                if multi_augment:
                    torch_mask, mask, confidence_map = model_multi_augment_predict_and_process(model, batch['image'])
                else:
                    torch_mask, mask, confidence_map = model_predict_and_process(model, batch['image'])
                torch_one_hot = F.one_hot(torch_mask.argmax(dim=1), torch_mask.shape[1]).permute(0, 3, 1, 2).float()

                torch_one_hot = torch_one_hot[:, :, pad_h1:-pad_h2, pad_w1:-pad_w2]  # unpads model outputs
                mask = mask[:, pad_h1:-pad_h2, pad_w1:-pad_w2]
                # Unpad confidence map
                if confidence_map is not None:
                    confidence_map = confidence_map[pad_h1:-pad_h2, pad_w1:-pad_w2]

            # classes this method outputs: 2-class outputs (e.g. a 2-class model or nnU-Net run on 3-class masks) are
            # scored against the foreground (bands and wells merged) rather than the full ground truth
            method_classes = torch_one_hot.shape[1]
            method_gt = gt_mask.long() if method_classes > 2 else (gt_mask > 0).long()
            gt_one_hot = F.one_hot(method_gt, method_classes).permute(0, 3, 1, 2).float()

            # dice score calculation: foreground = anything not background, so bands and wells merge
            dice_score = dice_coeff(1 - torch_one_hot[:, 0, ...], 1 - gt_one_hot[:, 0, ...],
                                    reduce_batch_first=False).cpu().numpy()

            dice_score_multi = multiclass_dice_coeff(torch_one_hot,
                                                     gt_one_hot,
                                                     reduce_batch_first=False).cpu().numpy()
            
            # Per-class dice scores (only for 3-class ML models)
            if mname not in ['watershed', 'multiotsu'] and mname not in nnunet_model_names:
                if method_classes >= 2:
                    dice_band = multiclass_dice_coeff(torch_one_hot[:, 1:2, ...], # Batch , channel, height and width, only change is the channel
                                                      gt_one_hot[:, 1:2, ...],
                                                      reduce_batch_first=False).cpu().numpy()
                                                    
                    record('Band Dice Score', image_name, mname, dice_band)
                if method_classes >= 3:
                    dice_well = multiclass_dice_coeff(torch_one_hot[:, 2:3, ...],
                                                      gt_one_hot[:, 2:3, ...],
                                                      reduce_batch_first=False).cpu().numpy()
                    record('Well Dice Score', image_name, mname, dice_well)
                    mean_band_well = multiclass_dice_coeff(torch_one_hot[:, 1:, ...], gt_one_hot[:, 1:, ...],
                                                           reduce_batch_first=False).cpu().numpy()
                    record('Mean Band-Well Dice Score', image_name, mname, mean_band_well)
                
            display_dice_scores.append('Foreground Dice: %.3f' % dice_score)

            # confusion matrix calculation
            if mname == 'watershed':
                c_mask = mask.flatten()
                c_mask[c_mask > 0] = 1
            elif mname == 'multiotsu' or mname in nnunet_model_names:
                c_mask = mask.flatten()
            else:
                c_mask = mask.argmax(axis=0).flatten()

            # Standard metrics to complement Dice score
            # Convert multi-class to binary (foreground vs background)
            c_mask_binary = (c_mask > 0).astype(int)
            gt_mask_binary = (gt_mask.numpy().squeeze().flatten() > 0).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                gt_mask_binary, c_mask_binary, labels=[0, 1]
            ).ravel()

            # Recall: Of all GT positives, how many did we find?
            if tp + fn == 0:                 # no GT positives exist
                recall = 1.0 if fp == 0 else 0.0   # false positive present so penalise
            else:
                recall = tp / (tp + fn)

            # Precision: Of all predictions, how many were correct?
            if tp + fp == 0:                 # no predictions made
                precision = 1.0 if fn == 0 else 0.0   # missed everything so penalise
            else:
                precision = tp / (tp + fp)

            
            # Foreground F1 score
            if (precision + recall) == 0:
                f1 = 0.0
            else:
                f1 = 2 * precision * recall / (precision + recall)

            # Additional metrics output for multiclass prediction
            if mname not in ['watershed', 'multiotsu'] and mname not in nnunet_model_names:
                gt_labels = gt_mask.numpy().squeeze().astype(int).flatten()
                pred_labels = mask.argmax(axis=0).flatten()
    
                classes_to_eval = [(1, "Band")]
                if method_classes >= 3:
                    classes_to_eval.append((2, "Well"))

                for cls_id, cls_name in classes_to_eval:
                    gt_binary   = (gt_labels == cls_id).astype(int)
                    pred_binary = (pred_labels == cls_id).astype(int)
                    tn_cls, fp_cls, fn_cls, tp_cls = confusion_matrix(
                        gt_binary, pred_binary, labels=[0, 1]
                    ).ravel()

                    # Recall
                    if tp_cls + fn_cls == 0:          # no GT positives for this class
                        recall_cls = 1.0 if fp_cls == 0 else 0.0
                    else:
                        recall_cls = tp_cls / (tp_cls + fn_cls)
        
                    # Precision
                    if tp_cls + fp_cls == 0:          # no predicted positives
                        precision_cls = 1.0 if fn_cls == 0 else 0.0
                    else:
                        precision_cls = tp_cls / (tp_cls + fp_cls)
        
                    # F1 score
                    if (precision_cls + recall_cls) == 0:
                        f1_cls = 0.0
                    else:
                        f1_cls = 2 * precision_cls * recall_cls / (precision_cls + recall_cls)
        
                    # Store metrics
                    record(f"{cls_name} TP", image_name, mname, tp_cls)
                    record(f"{cls_name} FP", image_name, mname, fp_cls)
                    record(f"{cls_name} FN", image_name, mname, fn_cls)
                    record(f"{cls_name} TN", image_name, mname, tn_cls)
                    record(f"{cls_name} Precision", image_name, mname, precision_cls)
                    record(f"{cls_name} Recall", image_name, mname, recall_cls)
                    record(f"{cls_name} F1", image_name, mname, f1_cls)


            # Hausdorff distance between the merged foreground (bands + wells) boundaries, in pixels.  Built from 2D
            # masks: stacking the band and well channels would make the class axis a third spatial dimension.
            gt_foreground = (1 - gt_one_hot[0, 0, ...]).cpu().numpy()
            pred_foreground = (1 - torch_one_hot[0, 0, ...]).cpu().numpy()
            hausdorff_distance, hd95 = hausdorff_distances(gt_foreground, pred_foreground)

            # per-class Hausdorff distances (ML models only, like the per-class Dice).  NaN when the ground truth has
            # no pixels of the class; the band-well mean only exists when both classes are defined.
            if mname not in ['watershed', 'multiotsu'] and mname not in nnunet_model_names:
                gt_classes = gt_mask.numpy().squeeze().astype(int)
                pred_classes = mask.argmax(axis=0)
                class_hd = {}
                for cls_id, cls_name in [(1, 'Band'), (2, 'Well')][:method_classes - 1]:
                    class_hd[cls_name] = hausdorff_distances(gt_classes == cls_id, pred_classes == cls_id,
                                                             empty_gt_is_undefined=True)
                    record(f'{cls_name} Hausdorff Distance', image_name, mname, class_hd[cls_name][0])
                    record(f'{cls_name} HD95', image_name, mname, class_hd[cls_name][1])
                if len(class_hd) == 2:
                    for i, metric in enumerate(['Mean Band-Well Hausdorff Distance', 'Mean Band-Well HD95']):
                        # NaN propagates, so images without wells (or bands) are left out of the mean
                        record(metric, image_name, mname, (class_hd['Band'][i] + class_hd['Well'][i]) / 2)

            for metric, value in zip(metrics_for_zip, [dice_score, dice_score_multi, tn, fp, fn, tp, precision, recall, f1, hausdorff_distance, hd95]):
                record(metric, image_name, mname, value)

            # direct model plotting
            if mname == 'watershed':
                labels = mask
            elif mname == 'multiotsu' or mname in nnunet_model_names:
                labels, _ = ndi.label(mask)
            else:
                labels, _ = ndi.label(mask.argmax(axis=0))

            rgb_labels = label2rgb(labels, image=np_image)

            all_model_outputs.append(rgb_labels)
            save_model_output(output_folder, mname, image_name, rgb_labels)
            save_segmentation_map(output_folder, mname, image_name, mask, confidence_map=confidence_map, band_colour=band_colour, well_colour=well_colour)

            if mname not in ['watershed', 'multiotsu'] and mname not in nnunet_model_names:
                save_annotated_output(output_folder, mname, image_name, rgb_labels, metrics_dict, num_classes=method_classes)
       
        gt_labels, _ = ndi.label(gt_mask.numpy().squeeze() > 0)
        gt_rgb_labels = label2rgb(gt_labels, image=np_image)

        # comparison plotting
        plot_model_comparison([gt_rgb_labels] + all_model_outputs, ['Ground Truth'] + model_names,
                              image_name, np_image, output_folder,
                              images_per_row, double_indexing, comments=[''] + display_dice_scores)

    # combines and saves final dice score data into a table
    for key in all_metrics:
        value = metrics_dict[key]
        if not value or all(len(v) == 0 for v in value.values()):
            continue # For metrics that are not included in the classical methods, skip that CSV
        pd_data = pd.DataFrame.from_dict(value, orient='index').astype(float)
        pd_data = pd_data[[m for m in model_names if m in pd_data.columns]]  # keeps the requested model order
        pd_data.loc['mean'] = pd_data.mean()
        pd_data.to_csv(os.path.join(output_folder, 'metrics', '%s.csv' % key), mode='w', header=True, index=True, index_label='Image')


def segment_and_plot(models, model_names, input_folder, output_folder, minmax_norm=False, percentile_norm=False,
                     multi_augment=False, images_per_row=2, run_classical_techniques=False, nnunet_models_and_folders=None,
                     band_colour=(163, 106, 13), well_colour=(0, 255, 0), invert_images=False, image_names=None):
    """
    Segments images in input_folder using models and saves the output image and a quick comparison to the output folder.
    :param models: Pre-loaded pytorch segmentation models
    :param model_names: Name for each model (list)
    :param input_folder: Input folder containing gel images
    :param output_folder: Output folder to save results
    :param minmax_norm: Set to true to min-max normalise images before segmentation
    :param percentile_norm: Set to true to percentile normalise images before segmentation
    :param multi_augment: Set to true to perform test-time augmentation
    :param images_per_row: Number of images to plot per row in the output comparison figure
    :param run_classical_techniques: Set to true to also run watershed and multiotsu segmentation apart from selected models
     (band-only: ignored for multi-class masks or models)
    :param nnunet_models_and_folders: List of tuples containing (model name, folder location) for pre-computed nnunet results on the same dataset
    :param map_pixel_colour: Colour to use for positive pixels in the output segmentation map (tuple, RGB)
    :param image_names: List of image paths to process (default None processes every image in input_folder)
    :return: N/A (all outputs saved to file)
    """

    dataset = ImageDataset(input_folder, 1, padding=False, individual_padding=True, minmax_norm=minmax_norm,
                           percentile_norm=percentile_norm, invert_images=invert_images, image_names=image_names)
    dataloader = DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0, pin_memory=True)

    models, model_names = list(models), list(model_names)  # extended below; leave the caller's lists untouched
    if run_classical_techniques and classical_methods_allowed(models):
        models.extend(['watershed', 'multiotsu'])
        model_names.extend(['watershed', 'multiotsu'])

    if nnunet_models_and_folders:
        nnunet_model_names, nnunet_eval_outputs = zip(*nnunet_models_and_folders)
        models.extend(nnunet_eval_outputs)
        model_names.extend(nnunet_model_names)
    else:
        nnunet_model_names = []

    double_indexing = True  # axes will have two indices rather than one
    if math.ceil((len(model_names) + 1) / images_per_row) == 1:  # axes will only have one index rather than 2
        double_indexing = False

    for mname in model_names:
        create_dir_if_empty(os.path.join(output_folder, mname))

    create_dir_if_empty(os.path.join(output_folder, 'method_comparison'))

    # preparing model outputs, including separation of different bands and labelling
    for im_index, batch in tqdm(enumerate(dataloader), total=len(dataloader)):

        orig_image_height, orig_image_width = int(batch['image_height'][0]), int(batch['image_width'][0])
        np_image = batch['image'].detach().squeeze().cpu().numpy()

        pad_h1 = (np_image.shape[0] - orig_image_height) // 2
        pad_w1 = (np_image.shape[1] - orig_image_width) // 2
        pad_h2 = (np_image.shape[0] - orig_image_height) - pad_h1
        pad_w2 = (np_image.shape[1] - orig_image_width) - pad_w1

        np_image = np_image[pad_h1:-pad_h2, pad_w1:-pad_w2] # unpads the image for loss computation and display

        image_name = batch['image_name'][0]
        all_model_outputs = []

        for model, mname in zip(models, model_names):
            confidence_map = None # Initialise 
            # classical methods
            if mname == 'watershed':
                _, mask = run_watershed(np_image, image_name, None)
            elif mname == 'multiotsu':
                _, mask = run_multiotsu(np_image, image_name, None)
            elif mname in nnunet_model_names:  # nnunet results are pre-computed
                _, mask = read_nnunet_inference_from_file(os.path.join(model, image_name + '.tif'))
            else:
                if multi_augment:
                    _, mask, confidence_map = model_multi_augment_predict_and_process(model, batch['image'])
                else:
                    _, mask, confidence_map = model_predict_and_process(model, batch['image'])
                mask = mask[:, pad_h1:-pad_h2, pad_w1:-pad_w2]
                if confidence_map is not None: 
                    #Same unpadding logic but for 1 channel
                    confidence_map = confidence_map[pad_h1:-pad_h2, pad_w1:-pad_w2]


            # direct model plotting
            if mname == 'watershed':
                labels = mask
            elif mname == 'multiotsu' or mname in nnunet_model_names:
                labels, _ = ndi.label(mask)
            else:
                labels, _ = ndi.label(mask.argmax(axis=0))

            rgb_labels = label2rgb(labels, image=np_image)
            all_model_outputs.append(rgb_labels)
            save_model_output(output_folder, mname, image_name, rgb_labels)
            save_segmentation_map(output_folder, mname, image_name, mask, confidence_map=confidence_map, band_colour=band_colour, well_colour=well_colour)

        plot_model_comparison(all_model_outputs, model_names, image_name, np_image, output_folder,
                              images_per_row, double_indexing)
