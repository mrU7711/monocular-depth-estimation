"""Encoder backbone for depth estimation."""

import torch
import torch.nn as nn
import torchvision.models as models


class DepthEncoder(nn.Module):
    """EfficientNet-based encoder for feature extraction."""

    def __init__(self, pretrained=True):
        super().__init__()
        backbone = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        self.features = backbone.features
        self.channels = [16, 24, 40, 112, 1280]

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in [1, 2, 3, 5, 8]:
                features.append(x)
        return features
