"""
Domain-Generalized Breast Ultrasound Lesion Segmentation via Dual Adaptive Feature Fusion Modules.

Architecture overview (Section 3 of the paper):
  - `inconv`       : Feature Distribution Fusion (FDF) module (Section 3.2, Fig. 3)
  - `Channelblock` : Multi-Scale Channel Adaptive Fusion (MCAF) module (Section 3.3, Fig. 4)
  - `UNet`         : U-shaped segmentation network integrating FDF at the input stage and
                     MCAF blocks across the encoder (down_c) and decoder (up_c, up_c1) stages.

Layer and attribute names are preserved for full compatibility with trained checkpoints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .EFDmix import EFDMix

__all__ = ["UNet", "inconv", "Channelblock"]


class Channelblock(nn.Module):
    """Multi-Scale Channel Adaptive Fusion (MCAF) module (Section 3.3)."""

    def __init__(self, in_channels, out_channels):
        super(Channelblock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, dilation=3)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2)

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(2 * out_channels, out_channels, kernel_size=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.global_avgpool1 = nn.AdaptiveAvgPool2d(1)
        self.global_avgpool2 = nn.AdaptiveMaxPool2d(1)
        self.fc1_input_size = out_channels
        self.fc1 = nn.Linear(self.fc1_input_size, out_channels)
        self.fc2 = nn.Linear(out_channels, out_channels)
        self.alpha = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        conv1_out = self.relu(self.bn1(self.conv1(x)))
        conv2_out = self.relu(self.bn2(self.conv2(x)))

        # Align spatial dimensions before element-wise fusion
        conv2_out = F.interpolate(
            conv2_out,
            size=(conv1_out.size(2), conv1_out.size(3)),
            mode='bilinear',
            align_corners=False,
        )

        combined_features = torch.add(conv1_out, conv2_out)

        # Adaptive pooling fusion: alpha * GAP + (1 - alpha) * GMP
        channel_attention1 = self.global_avgpool1(combined_features)
        channel_attention2 = self.global_avgpool2(combined_features)
        channel_attention = self.alpha * channel_attention1 + (1 - self.alpha) * channel_attention2

        # Channel attention weights via FC -> ReLU -> FC -> Sigmoid
        channel_attention = channel_attention.view(channel_attention.size(0), -1)
        channel_attention = self.fc1(channel_attention)
        channel_attention = self.relu(channel_attention)
        channel_attention = self.fc2(channel_attention)
        channel_attention = self.sigmoid(channel_attention)

        a = channel_attention.view(channel_attention.size(0), channel_attention.size(1), 1, 1)
        a1 = 1 - a

        y = conv1_out * a
        y1 = conv2_out * a1

        concatenated_features = torch.cat([y, y1], dim=1)
        conv3_out = self.relu(self.bn3(self.conv3(concatenated_features)))
        return conv3_out


class double_conv(nn.Module):
    """(Conv3x3 => BN => ReLU) * 2."""

    def __init__(self, in_ch, out_ch):
        super(double_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class inconv(nn.Module):
    """Feature Distribution Fusion (FDF) input module (Section 3.2)."""

    def __init__(self, in_ch, out_ch):
        super(inconv, self).__init__()
        self.conv = double_conv(in_ch, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, dilation=3)
        self.mix = EFDMix(p=0.5, alpha=0.1)
        self.conv2 = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        x1 = self.conv(x)
        x1 = self.mix(x1)
        x2 = self.conv1(x)
        x = self.conv2(x)
        x2 = F.interpolate(x2, size=(x1.size(2), x1.size(3)), mode='bilinear', align_corners=False)
        return x1 + x2 + x


class down_c(nn.Module):
    """Encoder downsampling stage with MaxPool -> double_conv -> MCAF."""

    def __init__(self, in_ch, out_ch):
        super(down_c, self).__init__()
        self.mpconv = nn.Sequential(
            nn.MaxPool2d(2),
            double_conv(in_ch, out_ch),
        )
        self.c = Channelblock(out_ch, out_ch)

    def forward(self, x):
        x = self.mpconv(x)
        x = self.c(x)
        return x


class up_c(nn.Module):
    """Decoder upsampling stage with MCAF feature refinement."""

    def __init__(self, in_ch, out_ch, bilinear=True):
        super(up_c, self).__init__()
        self.bilinear = bilinear
        self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)
        self.conv = double_conv(in_ch, out_ch)
        self.c = Channelblock(out_ch * 2, out_ch)

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = F.interpolate(x1, scale_factor=2, mode='bilinear', align_corners=True)
        else:
            x1 = self.up(x1)

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        x1 = self.c(x1)
        x1 = F.interpolate(x1, size=(x2.size(2), x2.size(3)), mode='bilinear', align_corners=False)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class up_c1(nn.Module):
    """Final decoder upsampling stage with equal-width MCAF feature refinement."""

    def __init__(self, in_ch, out_ch, bilinear=True):
        super(up_c1, self).__init__()
        self.bilinear = bilinear
        self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)
        self.conv = double_conv(in_ch, out_ch)
        self.c = Channelblock(out_ch, out_ch)

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = F.interpolate(x1, scale_factor=2, mode='bilinear', align_corners=True)
        else:
            x1 = self.up(x1)

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        x1 = self.c(x1)
        x1 = F.interpolate(x1, size=(x2.size(2), x2.size(3)), mode='bilinear', align_corners=False)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class outconv(nn.Module):
    """1x1 output projection head."""

    def __init__(self, in_ch, out_ch):
        super(outconv, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """Single-Source Domain Generalization Feature Fusion Network (FDF + MCAF)."""

    def __init__(self, classes=2):
        super(UNet, self).__init__()
        self.inc = inconv(3, 64)
        self.down1 = down_c(64, 128)
        self.down2 = down_c(128, 256)
        self.down3 = down_c(256, 512)
        self.down4 = down_c(512, 512)
        self.up1 = up_c(768, 256)
        self.up2 = up_c(384, 128)
        self.up3 = up_c(192, 64)
        self.up4 = up_c1(128, 64)
        self.outc = outconv(64, classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(classes=2).to(device)
    dummy = torch.randn(1, 3, 512, 512, device=device)
    out = model(dummy)
    print(f"Output shape: {tuple(out.shape)}, Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
