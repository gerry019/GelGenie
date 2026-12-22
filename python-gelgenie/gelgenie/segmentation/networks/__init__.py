# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

from torchinfo import summary
from gelgenie.segmentation.helper_functions.general_functions import create_summary_table
import torch.nn as nn
import os
import ast
from pydoc import locate
import torch


available_models = {}
all_models_folder = os.path.abspath(os.path.join(__file__, os.path.pardir))

# quick logic searching for all folders in models directory
model_categories = [f.name for f in os.scandir(all_models_folder) if (f.is_dir() and '__' not in f.name)]
# Main logic for searching for handler files and registering model architectures in system.
for category in model_categories:
    handler_file = os.path.join(all_models_folder, category, 'model_gateway.py')
    if not os.path.isfile(handler_file):
        continue
    p = ast.parse(open(handler_file, 'r').read())
    classes = [node.name for node in ast.walk(p) if isinstance(node, ast.ClassDef)]
    for _class in classes:
        available_models[_class.lower()] = ('gelgenie.segmentation.networks.'+category+'.model_gateway.'+_class)


def model_configure(model_name='dummy', device='cpu', pytorch_2_compile=False, segments=None, norm='batch',
                    input_transforms=(), **kwargs):
    """
    Builds a network from a [model] config section.
    :param segments: What the model segments, e.g. ['band', 'well'] (see helper_functions.segments).  Sets the
                     number of output channels ('classes') if that is not given; both are checked against each other.
    :param norm: Normalisation layers: 'batch' or 'group' (see networks.normalisation)
    :param input_transforms: Transformations of the image that the network sees, e.g. ['linear', 'asinh'] (see
                             networks.input_transforms).  The model still takes single-channel images.
    :return: network (with a .segments attribute), torchinfo summary, rich summary table
    """
    from gelgenie.segmentation.helper_functions.segments import resolve_segments
    from gelgenie.segmentation.networks.input_transforms import InputTransforms, check_input_transforms
    from gelgenie.segmentation.networks.normalisation import set_norm
    segments = resolve_segments(segments, kwargs.get('classes'))
    kwargs['classes'] = len(segments) + 1
    check_input_transforms(input_transforms, kwargs.get('in_channels', 1))
    if input_transforms:
        kwargs['in_channels'] = len(input_transforms)

    if model_name == 'dummy':
        net = DummyModel(len(input_transforms) or 1, kwargs['classes'])
    else:
        if model_name not in available_models:
            raise RuntimeError(f'Model {model_name} unidentified, available models include: {available_models}')
        else:
            net = locate(available_models[model_name])(**kwargs)
    set_norm(net, norm)
    if input_transforms:
        net = InputTransforms(net, input_transforms)

    if int(torch.__version__[0]) > 1 and pytorch_2_compile:  # TODO: can this be tested at some point?
        print('Compiling model using PyTorch 2.0 compile')
        net = torch.compile(net)

    net.to(device=device)
    net.segments = segments

    # prints out model summary to output directory
    model_structure = summary(net, mode='train', depth=5, device=device, verbose=0)
    model_info = [['Network', model_name],
                  ['Trainable Parameters', model_structure.trainable_params],
                  ['Output channels', kwargs['classes']],
                  ['Segments', ', '.join(['background'] + segments)],
                  ['Normalisation layers', norm],
                  ['Input transforms', ', '.join(input_transforms) or 'none'],
                  ]  # TODO: anything else to add here?
    model_docstring = create_summary_table("Model Summary", ['Parameter', 'Value'], ['cyan', 'green'], model_info)

    return net, model_structure, model_docstring


class DummyModel(nn.Module):
    def __init__(self, in_channels, n_classes):
        super(DummyModel, self).__init__()
        self.n_channels = in_channels
        self.n_classes = n_classes
        self.main_module = nn.Conv2d(in_channels, n_classes, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        return self.main_module(x)

