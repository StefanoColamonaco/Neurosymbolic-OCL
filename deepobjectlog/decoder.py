"""The mixture decoder of DeepObjectLog, reconstructing an image from its slots.

DeepObjectLog reads a reconstruction from any decoder: a module mapping the slots
of a batch of images, shaped ``(batch, slots, features)``, to the images,
shaped ``(batch, channels, height, width)``. :class:`SpatialBroadcastDecoder` is
the paper's (§3.5), Slot Attention's spatial broadcast decoder.
"""

from __future__ import annotations

import torch
from torch import nn

from .position import SoftPositionEmbedding


class SpatialBroadcastDecoder(nn.Module):
    """Decodes every slot into an image and a mask, and mixes the images by the masks.

    Each slot is broadcast over a ``broadcast`` grid, given the embedding of its
    positions (:class:`~deepobjectlog.SoftPositionEmbedding`) and
    upsampled by transposed convolutions, each doubling the resolution, into
    ``channels`` image channels and one mask logit per pixel. A softmax across the
    slots turns the mask logits into mixture weights, and the reconstruction is
    the mixture's mean: the image the paper models as a mixture of Gaussians, one
    per slot, with unit covariance (§3.5).
    """

    def __init__(
        self,
        dim: int,
        channels: int,
        resolution: tuple[int, int],
        *,
        broadcast: tuple[int, int] = (8, 8),
        hidden_channels: int = 64,
    ):
        """Decode slots of ``dim`` features into images of ``channels`` channels.

        Args:
            dim: The number of features of a slot.
            channels: The number of channels of an image: 1 for grayscale, 3 for
                color.
            resolution: The height and width of an image.
            broadcast: The height and width of the grid a slot is broadcast over,
                which the decoder doubles until it is ``resolution``.
            hidden_channels: The number of channels of the hidden layers.

        Raises:
            ValueError: If ``resolution`` is not ``broadcast`` doubled a whole
                number of times.
        """
        super().__init__()
        height, width = resolution
        rows, remainder_rows = divmod(height, broadcast[0])
        columns, remainder_columns = divmod(width, broadcast[1])
        if (
            remainder_rows
            or remainder_columns
            or rows != columns
            or rows & (rows - 1) != 0
        ):
            raise ValueError(
                f"A {height}×{width} image is not the {broadcast[0]}×{broadcast[1]} "
                "grid a slot is broadcast over doubled a whole number of times."
            )
        layers: list[nn.Module] = []
        in_channels = dim
        for _ in range(rows.bit_length() - 1):
            layers += [
                nn.ConvTranspose2d(
                    in_channels,
                    hidden_channels,
                    5,
                    stride=2,
                    padding=2,
                    output_padding=1,
                ),
                nn.ReLU(),
            ]
            in_channels = hidden_channels
        layers += [
            nn.ConvTranspose2d(in_channels, hidden_channels, 5, padding=2),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels, channels + 1, 3, padding=1),
        ]
        self.channels = channels
        self.broadcast = broadcast
        self.position = SoftPositionEmbedding(dim)
        self.cnn = nn.Sequential(*layers)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """The images ``slots`` reconstruct.

        Args:
            slots: The slots of a batch of images, shaped ``(batch, slots, dim)``.

        Returns:
            The images, shaped ``(batch, channels, height, width)``.
        """
        images, masks = self.decompose(slots)
        return (images * masks).sum(dim=1)

    def decompose(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The image each slot decodes into, and its mask.

        Args:
            slots: The slots of a batch of images, shaped ``(batch, slots, dim)``.

        Returns:
            The image of each slot, shaped ``(batch, slots, channels, height,
            width)``, and its mask, shaped ``(batch, slots, 1, height, width)``,
            the masks summing to one over the slots at each pixel.
        """
        batch, n_slots, dim = slots.shape
        grid = slots.reshape(batch * n_slots, dim, 1, 1).expand(-1, -1, *self.broadcast)
        decoded = self.cnn(self.position(grid)).unflatten(0, (batch, n_slots))
        images, logits = decoded.split([self.channels, 1], dim=2)
        return images, logits.softmax(dim=1)
