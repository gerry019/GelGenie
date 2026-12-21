# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

# DISCLAIMER:  In pytorch this model appeared to work well but in deepimagej it warped all input images.  Not sure why this would happen.
import os

import rich_click as click
import torch
import torch.nn as nn

from gelgenie.segmentation.evaluation import model_eval_load
from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty


def symmetric_pad(image):
    _, _, h, w = image.shape

    new_h = 32 * ((h // 32) + 1)  # new target dimensions
    new_w = 32 * ((w // 32) + 1)

    # Calculate symmetric padding values
    pad_top = (new_h - h) // 2
    pad_bottom = new_h - h - pad_top
    pad_left = (new_w - w) // 2
    pad_right = new_w - w - pad_left

    # Apply padding using pytorch function
    padded_image = nn.functional.pad(image, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)

    return padded_image, (h, w, pad_top, pad_bottom, pad_left, pad_right)

def symmetric_unpad(image, original_dimensions):

    h, w, pad_top, pad_bottom, pad_left, pad_right = original_dimensions

    # Removes symmetric padding as normal
    return image[:, :, pad_top:h + pad_top, pad_left:w + pad_left]

# Model with pre/post-padding processing for easy use in deepimagej
class ModelWithSymmetricPadding(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        padded_image, original_dimensions = symmetric_pad(image)
        model_output = self.model(padded_image)
        formatted_mask = symmetric_unpad(model_output, original_dimensions)

        return formatted_mask

@click.command()
@click.option('--experiment_dir', '-d', required=True, multiple=True, type=click.Path(exists=True, file_okay=False),
              help='Model experiment folder (repeat for several models).')
@click.option('--epoch', '-e', required=True, multiple=True, type=int,
              help='Checkpoint epoch, one per --experiment_dir, in the same order.')
def main(experiment_dir, epoch):
    """Traces each model with built-in padding into <experiment_dir>/torchscript_checkpoints."""
    if len(experiment_dir) != len(epoch):
        raise click.BadParameter('Give one --epoch for each --experiment_dir.')

    for model_path, model_epoch in zip(experiment_dir, epoch):
        output_folder = os.path.join(model_path, 'torchscript_checkpoints')
        create_dir_if_empty(output_folder)
        output_file_name = (os.path.basename(os.path.normpath(model_path)) + '_epoch_' + str(model_epoch)
                            + '_inbuilt_padding')
        net = model_eval_load(model_path, model_epoch)

        dummy_input = torch.zeros((1, 1, 126, 124), dtype=torch.float32)
        model_with_padding = ModelWithSymmetricPadding(net)

        traced_script_module = torch.jit.trace(model_with_padding, dummy_input)
        traced_script_module.save(os.path.join(output_folder, output_file_name + '.pt'))


if __name__ == '__main__':
    main()
