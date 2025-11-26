"""Multi-scale decoder for depth estimation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_c + skip_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DepthDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, output_channels=1):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_c = encoder_channels[-1]
        for i, out_c in enumerate(decoder_channels):
            skip_c = encoder_channels[-(i+2)] if i < len(encoder_channels)-1 else 0
            self.blocks.append(UpBlock(in_c, skip_c, out_c))
            in_c = out_c
        self.output = nn.Conv2d(decoder_channels[-1], output_channels, 1)

    def forward(self, features):
        x = features[-1]
        for i, block in enumerate(self.blocks):
            skip = features[-(i+2)] if i < len(features)-1 else x
            x = block(x, skip)
        return torch.sigmoid(self.output(x))
