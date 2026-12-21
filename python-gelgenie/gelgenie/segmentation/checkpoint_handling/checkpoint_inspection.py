# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Reports which layers of a checkpoint would load into a model with a different number of classes, without saving
anything (checkpoint_conversion.py does the conversion itself).

python checkpoint_inspection.py --checkpoint old/checkpoint_epoch_600.pth
"""

import rich_click as click


@click.command()
@click.option('--checkpoint', required=True, type=click.Path(exists=True, dir_okay=False),
              help='Checkpoint (.pth) to inspect.')
@click.option('--model_name', default='smp_unet', show_default=True, help='Registered architecture name.')
@click.option('--encoder_name', default='resnet18', show_default=True, help='Encoder used by the checkpoint.')
@click.option('--classes', default=3, show_default=True, help='Number of classes of the new model.')
def main(checkpoint, model_name, encoder_name, classes):
    import torch
    from gelgenie.segmentation.networks import model_configure

    saved_dict = torch.load(checkpoint, map_location='cpu')
    saved_state_dict = saved_dict['network']
    print('Loaded checkpoint keys:', saved_dict.keys())

    model, _, _ = model_configure(device='cpu', model_name=model_name, encoder_name=encoder_name,
                                  classes=classes, in_channels=1)
    current_state_dict = model.state_dict()

    # keeps only the layers whose name and shape match the new model
    filtered_state_dict = {k: v for k, v in saved_state_dict.items()
                           if k in current_state_dict and v.shape == current_state_dict[k].shape}
    missing, _ = model.load_state_dict(filtered_state_dict, strict=False)

    print('\nMatching layers loaded')
    for k, v in filtered_state_dict.items():
        print(f'{k} {v.shape}')

    print('\nMissing layers (not loaded, randomly initialised)')
    for m in missing:
        print(f'{m} expected shape {current_state_dict[m].shape}')

    print('\nUnexpected layers (in checkpoint but not loaded)')
    for u in sorted(set(saved_state_dict) - set(filtered_state_dict)):
        print(f'{u} {saved_state_dict[u].shape}')


if __name__ == '__main__':
    main()
