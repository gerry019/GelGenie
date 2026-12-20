# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import rich_click as click
import sys


@click.command()
@click.option('--model_folder', required=True, help='model directory for conversion.')
@click.option('--epoch', '-e', required=True, help='Epoch checkpoint to convert.')
@click.option('--export_type', '-et', required=True, multiple=True,
              help='Request either torchscript, onnx or both exports.')
@click.option('--visual_onnx', is_flag=True,
              help='Set this flag to generate a sample image using onnx and opencv for comparison purposes.'
                   '  Also requires an input image directory')
@click.option('--static_onnx', is_flag=True,
              help='Set this flag to force the onnx model output to accept only one image size.')
@click.option('--onnx_static_dimension', '-od', required=False,
              help='Onnx static dimension for input image.', default=1024)
@click.option('--image_directory',
              help='Image directory with samples images that can be tested using exported model.')
def export_model(model_folder, epoch, export_type, visual_onnx, static_onnx, onnx_static_dimension, image_directory):
    if 'onnx' in export_type:
        # imported here as the onnx packages are an optional extra, not needed for torchscript exports
        from gelgenie.segmentation.helper_functions.onnx_converter import simple_onnx_export, visual_onnx_export
        print('Converting to onnx format...')
        if visual_onnx and static_onnx:
            raise RuntimeError('Visual onnx and static onnx cannot be used together.  Please choose one or the other.')
        if visual_onnx:
            visual_onnx_export(model_folder, epoch, image_directory)
        else:
            simple_onnx_export(model_folder, epoch, static_onnx, onnx_static_dimension)

    if 'torchscript' in export_type:
        from gelgenie.segmentation.helper_functions.torchscript_converter import torchscript_export
        print('Converting to torchscript format...')
        torchscript_export(model_folder, epoch)


if __name__ == '__main__':
    export_model(sys.argv[1:])  # for use when debugging with pycharm
