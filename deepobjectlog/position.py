"""The soft position embedding of Slot Attention's encoder and decoder."""

from __future__ import annotations

import torch
from torch import nn


class SoftPositionEmbedding(nn.Module):
    """Adds to a feature map a learned projection of each position's coordinates.

    The coordinates of a position are its row and column, each scaled from 0 to 1,
    and one minus each, as in Slot Attention (Locatello et al., 2020). They are
    computed from the feature map it is given, so one embedding serves any
    resolution.
    """

    def __init__(self, channels: int):
        """Embed the coordinates in ``channels`` channels."""
        super().__init__()
        self.projection = nn.Linear(4, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``features`` with the embedding of each position added.

        Args:
            features: A feature map, shaped ``(batch, channels, height, width)``.

        Returns:
            A feature map shaped as ``features``.
        """
        height, width = features.shape[-2:]
        options = {"device": features.device, "dtype": features.dtype}
        rows = torch.linspace(0, 1, height, **options)
        columns = torch.linspace(0, 1, width, **options)
        grid = torch.stack(torch.meshgrid(rows, columns, indexing="ij"), dim=-1)
        coordinates = torch.cat([grid, 1 - grid], dim=-1)
        return features + self.projection(coordinates).permute(2, 0, 1)
