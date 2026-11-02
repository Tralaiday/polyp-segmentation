import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.modules.Res2Net_v1b import res2net50_v1b_26w_4s
from src.models.modules.ppd import ParallelPartialDecoder
from src.models.modules.rfb import RFBModified
from src.models.modules.reverse_attention import ReverseAttention


class PraNet(nn.Module):
    """PraNet with a Res2Net-50 v1b encoder and reverse-attention decoder."""

    def __init__(
        self,
        channel: int = 32,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = res2net50_v1b_26w_4s(
            pretrained=pretrained_backbone
        )

        self.rfb2 = RFBModified(512, channel)
        self.rfb3 = RFBModified(1024, channel)
        self.rfb4 = RFBModified(2048, channel)
        self.aggregation = ParallelPartialDecoder(channel)

        self.ra4 = ReverseAttention(
            in_channels=2048,
            hidden_channels=256,
            kernel_size=5,
            extra_conv=True,
        )
        self.ra3 = ReverseAttention(
            in_channels=1024,
            hidden_channels=64,
            kernel_size=3,
        )
        self.ra2 = ReverseAttention(
            in_channels=512,
            hidden_channels=64,
            kernel_size=3,
        )

    def _encode(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.backbone.conv1(inputs)
        features = self.backbone.bn1(features)
        features = self.backbone.relu(features)
        features = self.backbone.maxpool(features)

        x1 = self.backbone.layer1(features)
        x2 = self.backbone.layer2(x1)
        x3 = self.backbone.layer3(x2)
        x4 = self.backbone.layer4(x3)
        return x1, x2, x3, x4

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        input_size = inputs.shape[-2:]
        _, x2, x3, x4 = self._encode(inputs)

        x2_rfb = self.rfb2(x2)
        x3_rfb = self.rfb3(x3)
        x4_rfb = self.rfb4(x4)

        global_logits = self.aggregation(x4_rfb, x3_rfb, x2_rfb)
        ra4_logits = self.ra4(x4, global_logits)
        ra3_logits = self.ra3(x3, ra4_logits)
        ra2_logits = self.ra2(x2, ra3_logits)

        return tuple(
            F.interpolate(
                logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
            for logits in (global_logits, ra4_logits, ra3_logits, ra2_logits)
        )


__all__ = ["PraNet"]