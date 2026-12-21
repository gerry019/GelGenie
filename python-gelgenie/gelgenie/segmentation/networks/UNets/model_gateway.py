# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

from segmentation_models_pytorch import UnetPlusPlus, Unet


class smp_UNetPlusPlus(UnetPlusPlus):
    def __init__(self, in_channels=1, classes=2, encoder_weights=None, **kwargs):
        super().__init__(in_channels=in_channels, classes=classes, encoder_weights=encoder_weights, **kwargs)
        self.n_channels = in_channels
        self.n_classes = classes


class smp_UNet(Unet):
    def __init__(self, in_channels=1, classes=2, encoder_weights=None, **kwargs):
        super().__init__(in_channels=in_channels, classes=classes, encoder_weights=encoder_weights, **kwargs)
        self.n_channels = in_channels
        self.n_classes = classes

