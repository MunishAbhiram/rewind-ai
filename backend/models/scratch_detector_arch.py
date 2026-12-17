"""Scratch-detection U-Net from Microsoft "Bringing Old Photos Back to Life" (CVPR 2020).

Source: https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life
        Global/detection_models/networks.py and antialiasing.py
Copyright (c) Microsoft Corporation. Licensed under the MIT License.

Vendored unchanged except:
  * the SyncBatchNorm / DataParallel wrapper (multi-GPU training only) is removed,
  * unused generator classes are dropped.
The pretrained weights (checkpoints/detection/FT_Epoch_latest.pt) load into this
exact module layout, which is verified by a strict load_state_dict in feasibility tests.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Downsample(nn.Module):
    """Anti-aliased downsampling (https://github.com/adobe/antialiased-cnns)."""

    def __init__(self, channels, filt_size=3, stride=2):
        super().__init__()
        self.stride = stride
        a = {1: [1.0], 2: [1.0, 1.0], 3: [1.0, 2.0, 1.0], 4: [1.0, 3.0, 3.0, 1.0],
             5: [1.0, 4.0, 6.0, 4.0, 1.0]}[filt_size]
        a = np.array(a)
        filt = torch.Tensor(a[:, None] * a[None, :])
        filt = filt / filt.sum()
        self.register_buffer("filt", filt[None, None].repeat((channels, 1, 1, 1)))
        p0, p1 = int((filt_size - 1) / 2), int(np.ceil((filt_size - 1) / 2))
        self.pad = nn.ReflectionPad2d([p0, p1, p0, p1])

    def forward(self, x):
        return F.conv2d(self.pad(x), self.filt, stride=self.stride, groups=x.shape[1])


class UNetConvBlock(nn.Module):
    def __init__(self, conv_num, in_size, out_size, padding, batch_norm):
        super().__init__()
        block = []
        for _ in range(conv_num):
            block.append(nn.ReflectionPad2d(padding=int(padding)))
            block.append(nn.Conv2d(in_size, out_size, kernel_size=3, padding=0))
            if batch_norm:
                block.append(nn.BatchNorm2d(out_size))
            block.append(nn.LeakyReLU(0.2, True))
            in_size = out_size
        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


class UNetUpBlock(nn.Module):
    def __init__(self, conv_num, in_size, out_size, padding, batch_norm):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(mode="bilinear", scale_factor=2, align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_size, out_size, kernel_size=3, padding=0),
        )
        self.conv_block = UNetConvBlock(conv_num, in_size, out_size, padding, batch_norm)

    @staticmethod
    def center_crop(layer, target_size):
        _, _, h, w = layer.size()
        dy, dx = (h - target_size[0]) // 2, (w - target_size[1]) // 2
        return layer[:, :, dy:dy + target_size[0], dx:dx + target_size[1]]

    def forward(self, x, bridge):
        up = self.up(x)
        return self.conv_block(torch.cat([up, self.center_crop(bridge, up.shape[2:])], 1))


class ScratchUNet(nn.Module):
    """Configured exactly as in Global/detection.py: 1-channel in, 1-channel logit out."""

    def __init__(self, in_channels=1, out_channels=1, depth=4, conv_num=2, wf=6):
        super().__init__()
        self.first = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(in_channels, 2 ** wf, kernel_size=7),
                                   nn.LeakyReLU(0.2, True))
        prev = 2 ** wf
        self.down_path, self.down_sample = nn.ModuleList(), nn.ModuleList()
        for i in range(depth):
            self.down_sample.append(nn.Sequential(
                nn.ReflectionPad2d(1), nn.Conv2d(prev, prev, kernel_size=3, stride=1, padding=0),
                nn.BatchNorm2d(prev), nn.LeakyReLU(0.2, True), Downsample(channels=prev, stride=2)))
            self.down_path.append(UNetConvBlock(conv_num, prev, 2 ** (wf + i + 1), True, True))
            prev = 2 ** (wf + i + 1)
        self.up_path = nn.ModuleList()
        for i in reversed(range(depth)):
            self.up_path.append(UNetUpBlock(conv_num, prev, 2 ** (wf + i), True, True))
            prev = 2 ** (wf + i)
        self.last = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(prev, out_channels, kernel_size=3))

    def forward(self, x):
        x = self.first(x)
        blocks = []
        for i, down in enumerate(self.down_path):
            blocks.append(x)
            x = down(self.down_sample[i](x))
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])
        return self.last(x)
