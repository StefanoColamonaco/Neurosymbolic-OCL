"""Tests for the spatial broadcast decoder."""

import pytest
import torch

from deepobjectlog import SpatialBroadcastDecoder


@pytest.mark.parametrize(
    "channels, resolution, broadcast",
    [
        (1, (32, 32), (8, 8)),
        (3, (64, 64), (8, 8)),
        (3, (24, 32), (3, 4)),
        (1, (8, 8), (8, 8)),
    ],
    ids=["grayscale", "color", "rectangular", "no doubling"],
)
def test_the_decoder_reconstructs_images_of_its_resolution(
    channels, resolution, broadcast
):
    torch.manual_seed(0)
    decoder = SpatialBroadcastDecoder(
        16, channels, resolution, broadcast=broadcast, hidden_channels=8
    )
    assert decoder(torch.randn(2, 3, 16)).shape == (2, channels, *resolution)


def test_the_masks_mix_the_images_of_the_slots():
    torch.manual_seed(0)
    decoder = SpatialBroadcastDecoder(16, 3, (16, 16), broadcast=(4, 4))
    slots = torch.randn(2, 5, 16)
    images, masks = decoder.decompose(slots)
    assert images.shape == (2, 5, 3, 16, 16)
    assert masks.shape == (2, 5, 1, 16, 16)
    torch.testing.assert_close(masks.sum(dim=1), torch.ones(2, 1, 16, 16))
    torch.testing.assert_close(decoder(slots), (images * masks).sum(dim=1))


@pytest.mark.parametrize(
    "resolution",
    [(30, 32), (32, 64), (24, 24)],
    ids=["not a multiple", "doubled unequally", "tripled"],
)
def test_a_resolution_that_does_not_double_the_grid_is_refused(resolution):
    with pytest.raises(ValueError, match="doubled a whole number of times"):
        SpatialBroadcastDecoder(16, 1, resolution, broadcast=(8, 8))
