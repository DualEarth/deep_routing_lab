# src/drl/deep_router.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderResidualBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(skip_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        x = F.relu(self.conv1(x))
        skip = self.conv2(skip)
        x = F.relu(x + skip)
        return x

class DeepRoutingUNet(nn.Module):
    """Compact U-Net mapping terrain and rainfall history to water depth."""

    def __init__(self, in_channels=6, out_channels=1, base_channels=16):
        super().__init__()
        c = int(base_channels)
        if c < 4:
            raise ValueError("base_channels must be at least 4")

        # Encoder blocks
        self.enc1 = ConvBlock(in_channels, c)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(c, 2 * c)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(2 * c, 4 * c)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(4 * c, 8 * c)
        self.pool4 = nn.MaxPool2d(2)
        self.enc5 = ConvBlock(8 * c, 16 * c)

        # Center conv to simulate bottleneck projection
        self.center = nn.Conv2d(16 * c, 16 * c, kernel_size=3, padding=1)

        # Decoder
        self.decoder4 = DecoderResidualBlock(16 * c, 8 * c, 8 * c)
        self.decoder3 = DecoderResidualBlock(8 * c, 4 * c, 4 * c)
        self.decoder2 = DecoderResidualBlock(4 * c, 2 * c, 2 * c)
        self.decoder1 = DecoderResidualBlock(2 * c, c, c)

        self.final_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))

        x = self.center(e5)
        x = self.decoder4(x, e4)
        x = self.decoder3(x, e3)
        x = self.decoder2(x, e2)
        x = self.decoder1(x, e1)

        # Water depth is non-negative. ReLU keeps that physical constraint
        # visible in the architecture rather than hiding it in post-processing.
        return F.relu(self.final_conv(x))
