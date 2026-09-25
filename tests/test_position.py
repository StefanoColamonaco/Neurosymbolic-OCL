"""Tests for the soft position embedding."""

import torch

from deepobjectlog import SoftPositionEmbedding


def test_each_position_adds_the_projection_of_its_coordinates():
    """A 2×3 map's positions have rows 0, 1 and columns 0, 0.5, 1, and one minus each."""
    torch.manual_seed(0)
    embedding = SoftPositionEmbedding(5)
    features = torch.randn(2, 5, 2, 3)
    embedded = embedding(features)
    assert embedded.shape == features.shape
    for row, y in enumerate([0.0, 1.0]):
        for column, x in enumerate([0.0, 0.5, 1.0]):
            coordinates = torch.tensor([y, x, 1 - y, 1 - x])
            torch.testing.assert_close(
                embedded[:, :, row, column] - features[:, :, row, column],
                embedding.projection(coordinates).expand(2, 5),
            )
