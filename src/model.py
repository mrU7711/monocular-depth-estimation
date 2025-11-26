"""Complete depth estimation model."""

import torch
import torch.nn as nn
from src.encoder import DepthEncoder
from src.decoder import DepthDecoder


class DepthEstimationModel(nn.Module):
    def __init__(self, decoder_channels=None, pretrained=True):
        super().__init__()
        self.encoder = DepthEncoder(pretrained)
        if decoder_channels is None:
            decoder_channels = [256, 128, 64, 32]
        self.decoder = DepthDecoder(self.encoder.channels, decoder_channels)

    def forward(self, x):
        features = self.encoder(x)
        depth = self.decoder(features)
        return depth
