import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.modules.rfb import BasicConv2d


class ParallelPartialDecoder(nn.Module):
    """Aggregate high-level RFB features into a coarse global prediction."""

    def __init__(self, channel: int = 32) -> None:
        super().__init__()
        self.conv_1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_4 = BasicConv2d(channel, channel, 1)
        self.conv_5 = BasicConv2d(channel * 3, channel * 3, 3, padding=1)
        self.conv_6 = BasicConv2d(channel * 3, channel, 3, padding=1)
        self.conv_7 = BasicConv2d(channel * 3, channel * 3, 3, padding=1)
        self.conv_8 = BasicConv2d(channel * 3, channel, 3, padding=1)
        self.conv_9 = BasicConv2d(channel * 3, channel * 3, 3, padding=1)
        self.conv_10 = BasicConv2d(channel * 3, channel, 3, padding=1)
        self.conv_out = nn.Conv2d(channel, 1, 1)

    def forward(self, x4, x3, x2):
        target_size = x2.shape[-2:]
        x4_1 = self.conv_1(x4)
        x3_1 = self.conv_2(x3)
        x2_1 = self.conv_3(x2)

        x3_2 = F.interpolate(
            x4_1, size=x3.shape[-2:], mode="bilinear", align_corners=True
        )
        x3_2 = self.conv_4(x3_2 * x3_1)
        x2_2 = F.interpolate(
            x3_2, size=target_size, mode="bilinear", align_corners=True
        )
        x2_2 = x2_2 * x2_1

        x3_1 = F.interpolate(
            x3_1, size=target_size, mode="bilinear", align_corners=True
        )
        x3_2 = F.interpolate(
            x3_2, size=target_size, mode="bilinear", align_corners=True
        )
        fused = torch.cat((x2_1, x2_2, x3_2), dim=1)
        fused = self.conv_6(self.conv_5(fused))
        fused = self.conv_8(
            self.conv_7(torch.cat((fused, x2_2, x3_2), dim=1))
        )
        fused = self.conv_10(
            self.conv_9(torch.cat((fused, x2_2, x3_2), dim=1))
        )
        return self.conv_out(fused)


Aggregation = ParallelPartialDecoder