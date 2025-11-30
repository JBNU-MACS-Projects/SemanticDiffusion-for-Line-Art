import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightVAE(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, base_channels=64, num_upsamples=4):
        super().__init__()

        # Initial projection
        self.conv_in = nn.Conv2d(in_channels, base_channels * (2 ** (num_upsamples - 1)), kernel_size=3, padding=1)

        self.upsamples = nn.ModuleList()
        curr_ch = base_channels * (2 ** (num_upsamples - 1))

        for i in range(num_upsamples):
            out_ch = curr_ch // 2 if i < num_upsamples - 1 else base_channels

            block = nn.Sequential(
                nn.Upsample(scale_factor=2.0, mode='nearest'),
                nn.Conv2d(curr_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU()
            )
            self.upsamples.append(block)
            curr_ch = out_ch

        self.conv_out = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, z):
        # z: (B, 4, H/8, W/8)
        h = self.conv_in(z)

        for up in self.upsamples:
            h = up(h)

        # h: (B, 64, H, W) -> (B, 1, H, W)
        out = self.conv_out(h)
        return out