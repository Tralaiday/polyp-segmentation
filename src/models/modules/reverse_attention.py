import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.modules.rfb import BasicConv2d


class ReverseAttention(nn.Module):
    """Refine a prediction by focusing on its reverse foreground attention."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.reduce = BasicConv2d(in_channels, hidden_channels, 1)
        self.conv1 = BasicConv2d(
            hidden_channels, hidden_channels, kernel_size, padding=padding
        )
        self.conv2 = BasicConv2d(
            hidden_channels, hidden_channels, kernel_size, padding=padding
        )
        self.output = nn.Conv2d(
            hidden_channels, 1, kernel_size, padding=padding
        )

    def forward(
        self,
        features: torch.Tensor,
        previous_logits: torch.Tensor,
    ) -> torch.Tensor:
        previous_logits = F.interpolate(
            previous_logits,
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        reverse_attention = 1.0 - torch.sigmoid(previous_logits)
        refined = features * reverse_attention.expand_as(features)
        refined = self.reduce(refined)
        refined = self.conv1(refined)
        refined = self.conv2(refined)
        return self.output(refined) + previous_logits


RA = ReverseAttention