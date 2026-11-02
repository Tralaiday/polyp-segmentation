import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.modules.rfb import BasicConv2d


class ParallelPartialDecoder(nn.Module):
    """PraNet's dense aggregation decoder for high-level RFB features."""

    def __init__(self, channel: int = 32) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2 * channel, 2 * channel, 3, padding=1)
        self.conv_concat2 = BasicConv2d(2 * channel, 2 * channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3 * channel, 3 * channel, 3, padding=1)
        self.conv4 = BasicConv2d(3 * channel, 3 * channel, 3, padding=1)
        self.conv5 = nn.Conv2d(3 * channel, 1, 1)

    def forward(self, x4: torch.Tensor, x3: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x4_1 = x4
        x3_1 = self.conv_upsample1(self.upsample(x4)) * x3
        x2_1 = (
            self.conv_upsample2(self.upsample(self.upsample(x4)))
            * self.conv_upsample3(self.upsample(x3))
            * x2
        )

        x3_2 = torch.cat((x3_1, self.conv_upsample4(self.upsample(x4_1))), dim=1)
        x3_2 = self.conv_concat2(x3_2)
        x2_2 = torch.cat((x2_1, self.conv_upsample5(self.upsample(x3_2))), dim=1)
        x2_2 = self.conv_concat3(x2_2)

        return self.conv5(self.conv4(x2_2))


Aggregation = ParallelPartialDecoder
aggregation = ParallelPartialDecoder
