# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Converts a trained two-class checkpoint (background, bands) into a starting checkpoint for a three-class model
(background, bands, wells), for transfer learning.  Every layer whose name and shape match is copied over; the rest
(the segmentation head) keeps its random initialisation.

Without --output nothing is saved: the script only reports which layers would be copied.

python two_three_class_model_converter.py --checkpoint old/checkpoint_epoch_579.pth --output new/checkpoint_epoch_579.pth
"""

import os

import rich_click as click
import torch

from gelgenie.segmentation.networks import model_configure


def convert_checkpoint(checkpoint, output=None, model_name='smp_unet', encoder_name='resnet18', classes=3):
    """
    Copies the matching layers of a checkpoint into a new model and, if output is given, saves it as a checkpoint.
    The optimiser and scheduler are left out: the old ones do not fit the new head, and training creates new ones from
    its config.
    :param checkpoint: Checkpoint (.pth) to convert
    :param output: Where to save the new checkpoint (None: only report the layers)
    :param model_name: Registered architecture name
    :param encoder_name: Encoder used by the checkpoint
    :param classes: Number of output channels of the new model
    :return: Names of the copied layers, names of the new model's layers left randomly initialised
    """
    if output and os.path.realpath(output) == os.path.realpath(checkpoint):
        raise ValueError('The output would overwrite the original checkpoint: choose another path.')

    saved = torch.load(checkpoint, map_location='cpu')
    model, _, _ = model_configure(model_name=model_name, encoder_name=encoder_name, classes=classes, in_channels=1)
    old, new = saved['network'], model.state_dict()

    copied = [name for name in old if name in new and old[name].shape == new[name].shape]
    initialised = [name for name in new if name not in copied]
    if not copied:
        raise ValueError(f'No layer of {checkpoint} fits a {model_name} model: check model_name and encoder_name.')

    print(f'{len(copied)} of {len(new)} layers copied. Randomly initialised:')
    for name in initialised:
        old_shape = tuple(old[name].shape) if name in old else 'not in the checkpoint'
        print(f'  {name}: {tuple(new[name].shape)} (checkpoint: {old_shape})')
    unused = [name for name in old if name not in new]
    if unused:
        print(f'In the checkpoint but not in the new model: {", ".join(unused)}')

    if output:
        new.update({name: old[name] for name in copied})
        torch.save({'network': new, 'epoch': saved['epoch'], 'segments': model.segments}, output)
        print(f'New checkpoint saved at: {output}')
    return copied, initialised


@click.command()
@click.option('--checkpoint', required=True, type=click.Path(exists=True, dir_okay=False),
              help='Checkpoint (.pth) to convert.')
@click.option('--output', type=click.Path(dir_okay=False),
              help='Where to save the new checkpoint. Leave out to only list which layers would be copied.')
@click.option('--model_name', default='smp_unet', show_default=True, help='Registered architecture name.')
@click.option('--encoder_name', default='resnet18', show_default=True, help='Encoder used by the checkpoint.')
@click.option('--classes', default=3, show_default=True, help='Number of classes of the new model.')
def main(**options):
    """Convert a two-class checkpoint into a starting point for training a three-class model."""
    try:
        convert_checkpoint(**options)
    except ValueError as e:
        raise click.ClickException(str(e))


if __name__ == '__main__':
    main()
