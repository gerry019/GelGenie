# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Packages a GelGenie model in bioimage.io format (also compatible with deepimagej).

Run prepare_sample_data.py first to create the test tensors, and export the model to torchscript (export_model CLI).
The bioimage.io folder must contain test_data/ (test_input.npy, test_output.npy and the sample input/output images),
cover_images/cover_1-3.png and README.md.

python export_model.py --variant universal --bioimage_dir .../universal_model --experiment_dir .../unet_dec_21 --epoch 579
"""

import os

import rich_click as click

# per-variant metadata of the published V1 models
VARIANTS = {
    'universal': dict(
        model_name='GelGenie-Universal-V1',
        description='U-Net trained to segment and extract gel bands from gel electrophoresis images. '
                    'This is the universal version (V1) of the model.',
        sample_output='output_134.png',
        output_filename='gelgenie_universal_model_bioimageio.zip'),
    'finetuned': dict(
        model_name='GelGenie-Finetuned-V1',
        description='U-Net trained to segment and extract gel bands from gel electrophoresis images. '
                    'This is the finetuned version (V1) of the model.',
        sample_output='output_134.tif',
        output_filename='gelgenie_finetuned_model_bioimageio.zip'),
}


@click.command()
@click.option('--variant', type=click.Choice(sorted(VARIANTS)), required=True, help='Which published model to package.')
@click.option('--bioimage_dir', required=True, type=click.Path(exists=True, file_okay=False),
              help='bioimage.io folder with test_data/, cover_images/ and README.md.  The package is saved here.')
@click.option('--experiment_dir', required=True, type=click.Path(exists=True, file_okay=False),
              help='Model experiment folder (with config.toml and torchscript_checkpoints/).')
@click.option('--epoch', required=True, type=int, help='Epoch of the torchscript checkpoint to package.')
def main(variant, bioimage_dir, experiment_dir, epoch):
    import torch
    from bioimageio.spec.model.v0_5 import (
        Author, AxisId, BatchAxis, ChannelAxis, CiteEntry, Doi, FileDescr, HttpUrl, Identifier, InputTensorDescr,
        IntervalOrRatioDataDescr, LicenseId, ModelDescr, OrcidId, ParameterizedSize, SpaceInputAxis, TensorId,
        TorchscriptWeightsDescr, WeightsDescr, OutputTensorDescr, SizeReference, SpaceOutputAxis,
        ArchitectureFromFileDescr, Version,
    )
    from bioimageio.core import test_model
    from bioimageio.spec import save_bioimageio_package
    from gelgenie.segmentation.networks.UNets import model_gateway

    spec = VARIANTS[variant]
    test_data = os.path.join(bioimage_dir, 'test_data')
    weights = os.path.join(experiment_dir, 'torchscript_checkpoints',
                           f'{os.path.basename(os.path.normpath(experiment_dir))}_epoch_{epoch}.pt')

    pytorch_version = Version(torch.__version__)

    # this reads in the model directly from the file and prepares the architecture - you also need to provide any
    # keyword arguments here for it to work.  This is not actually required to export the model - can just use the
    # torchscript weights instead.
    pytorch_architecture = ArchitectureFromFileDescr(
        source=model_gateway.__file__,
        callable=Identifier("smp_UNet"),
        kwargs=dict(in_channels=1, classes=2, encoder_name='resnet18'),
    )

    # prepares expected input formatting here - not sure of the syntax for this, mainly copied from tutorials
    # it seems that the ParameterizedSize class helps deepimagej automatically pad/unpad input images, which is great.
    input_descr = InputTensorDescr(
        id=TensorId("input"),
        axes=[BatchAxis(),
              ChannelAxis(channel_names=[Identifier("input")]),
              SpaceInputAxis(id=AxisId('y'), size=ParameterizedSize(min=32, step=32), scale=1, concatenable=False),
              SpaceInputAxis(id=AxisId('x'), size=ParameterizedSize(min=32, step=32), scale=1, concatenable=False),
              ],
        test_tensor=FileDescr(source=os.path.join(test_data, 'test_input.npy')),
        sample_tensor=FileDescr(source=os.path.join(test_data, 'input_134.tif')),
        data=IntervalOrRatioDataDescr(type="float32"),
    )

    # prepares expected output formatting here - not sure of the syntax for this, mainly copied from tutorials
    output_descr = OutputTensorDescr(
        id=TensorId("prediction"),
        axes=[BatchAxis(),
              ChannelAxis(channel_names=[Identifier("prediction_1"), Identifier("prediction_2")]),
              SpaceOutputAxis(id=AxisId('y'), scale=1,
                              size=SizeReference(tensor_id=TensorId("input"), axis_id=AxisId("y"))),
              SpaceOutputAxis(id=AxisId('x'), scale=1,
                              size=SizeReference(tensor_id=TensorId("input"), axis_id=AxisId("x"))),
              ],
        test_tensor=FileDescr(source=os.path.join(test_data, 'test_output.npy')),
        sample_tensor=FileDescr(source=os.path.join(test_data, spec['sample_output'])),
        data=IntervalOrRatioDataDescr(type="float32"),
    )

    # puts all metadata together and generates model here
    my_model_descr = ModelDescr(
        name=spec['model_name'],
        description=spec['description'],
        covers=[os.path.join(bioimage_dir, 'cover_images', f'cover_{i}.png') for i in (1, 2, 3)],
        authors=[
            Author(
                name="Matthew Aquilina",
                affiliation="Dana-Farber Cancer Institute & Wyss Institute",
                github_user="mattaq31",
                orcid=OrcidId("0000-0002-4039-1398"))
        ],
        cite=[
            CiteEntry(text=("Aquilina M, Wu NJW, Kwan K, Busic F, Dodd J, Nicolas-Saenz L, et al. "
                            "GelGenie: an AI-powered framework for gel electrophoresis image analysis. "
                            "bioRxiv. 2024 Sep 6;2024.09.06.611479."),
                      doi=Doi("10.1101/2024.09.06.611479"))
        ],
        license=LicenseId("Apache-2.0"),
        documentation=os.path.join(bioimage_dir, 'README.md'),
        git_repo=HttpUrl("https://github.com/mattaq31/GelGenie"),
        tags=['Gel Electrophoresis', 'Gel Quantitation', 'Machine Learning',
              'Image Segmentation', 'Pytorch', 'QuPath', 'DeepImageJ'],
        inputs=[input_descr],
        outputs=[output_descr],
        weights=WeightsDescr(
            torchscript=TorchscriptWeightsDescr(source=weights, pytorch_version=pytorch_version),
        ),
        attachments=[FileDescr(source=os.path.join(experiment_dir, 'config.toml'))],
    )

    # tests model (output cannot be visualized in pycharm - use a notebook)
    validation_summary = test_model(my_model_descr)
    validation_summary.display()

    # saves to file, ready for use or upload to bioimage.io
    save_bioimageio_package(my_model_descr, output_path=os.path.join(bioimage_dir, spec['output_filename']))


if __name__ == '__main__':
    main()
