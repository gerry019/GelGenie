# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Converts a trained checkpoint (e.g. a 2-class model) into a starting checkpoint for a model with a different number of
classes (e.g. 3: background, bands and wells), for transfer learning.  Every layer whose shape still matches is copied
over; the rest (the segmentation head) keeps its random initialisation.  A fresh optimiser and scheduler are saved
alongside, since the old ones do not fit the new head.

python checkpoint_conversion.py --checkpoint old/checkpoint_epoch_600.pth --output new/checkpoint_epoch_600.pth
"""

import rich_click as click


@click.command()
@click.option('--checkpoint', required=True, type=click.Path(exists=True, dir_okay=False),
              help='Checkpoint (.pth) to convert.')
@click.option('--output', required=True, type=click.Path(dir_okay=False), help='Where to save the new checkpoint.')
@click.option('--model_name', default='smp_unet', show_default=True, help='Registered architecture name.')
@click.option('--encoder_name', default='resnet18', show_default=True, help='Encoder used by the checkpoint.')
@click.option('--classes', default=3, show_default=True, help='Number of classes of the new model.')
@click.option('--lr', default=1e-4, show_default=True, help='Learning rate for the new optimiser.')
@click.option('--restart_period', default=100, show_default=True,
              help='CosineAnnealingWarmRestarts restart period for the new scheduler.')
@click.option('--epoch', type=int, default=None,
              help='Epoch number to store in the new checkpoint (default: the one in the old checkpoint).')
def main(checkpoint, output, model_name, encoder_name, classes, lr, restart_period, epoch):
    import torch
    from gelgenie.segmentation.networks import model_configure
    from gelgenie.segmentation.training.training_setup import core_setup

    saved_dict = torch.load(checkpoint, map_location='cpu')
    saved_state_dict = saved_dict['network']
    print('Loaded checkpoint keys:', saved_dict.keys())

    model, _, _ = model_configure(model_name=model_name, encoder_name=encoder_name, classes=classes, in_channels=1)
    current_state_dict = model.state_dict()

    # only matching layers are passed in: smp models skip mismatched shapes themselves, but plain PyTorch modules
    # (e.g. the MONAI and DAUNet models) raise on them even with strict=False
    matching = {k: v for k, v in saved_state_dict.items()
                if k in current_state_dict and v.shape == current_state_dict[k].shape}
    msg = model.load_state_dict(matching, strict=False)

    print('\nMatching layers loaded:')
    for k, v in matching.items():
        print(f'{k} {v.shape}')

    print('\nLayers not loaded (randomly initialised):')
    for m in msg.missing_keys:
        print(f'{m} expected shape {current_state_dict[m].shape}')

    print('\nLayers in the checkpoint but not used:')
    for u in sorted(set(saved_state_dict) - set(matching)):
        print(f'{u} {saved_state_dict[u].shape}')

    # fresh optimiser and scheduler, built as in GelGenie training
    optimizer, scheduler = core_setup(network=model, lr=lr, optimizer_type='adam',
                                      scheduler_type='CosineAnnealingWarmRestarts',
                                      scheduler_specs={'restart_period': restart_period})

    new_checkpoint = {
        'network': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler else None,
        'epoch': epoch if epoch is not None else saved_dict.get('epoch'),
    }
    torch.save(new_checkpoint, output)
    print(f'\nNew checkpoint saved at: {output}')


if __name__ == '__main__':
    main()
