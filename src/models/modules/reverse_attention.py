import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.modules.rfb import BasicConv2d


class ReverseAttention(nn.Module):
    """One PraNet reverse-attention refinement branch."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = BasicConv2d(in_channels, hidden_channels, 1)
        self.conv2 = BasicConv2d(hidden_channels, hidden_channels, kernel_size, padding=padding)
        self.conv3 = BasicConv2d(hidden_channels, hidden_channels, kernel_size, padding=padding)
        self.conv4 = BasicConv2d(hidden_channels, 1, kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)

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
        attended = features * reverse_attention.expand_as(features)
        refined = self.conv1(attended)
        refined = self.relu(self.conv2(refined))
        refined = self.relu(self.conv3(refined))
        return self.conv4(refined) + previous_logits


RA = ReverseAttention
