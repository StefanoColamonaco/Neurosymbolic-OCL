"""Tests for Slot Attention and its image encoder."""

import pytest
import torch

from deepobjectlog import SlotAttention
from deepobjectlog import SlotAttentionEncoder


def test_slot_attention_binds_inputs_to_slots():
    """Each input is shared among the slots, so its attention sums to one over them."""
    torch.manual_seed(0)
    slots, attention = SlotAttention(4, 8, input_dim=5)(torch.randn(2, 10, 5))
    assert slots.shape == (2, 4, 8)
    assert attention.shape == (2, 4, 10)
    torch.testing.assert_close(attention.sum(dim=1), torch.ones(2, 10))


def test_a_call_can_bind_to_another_number_of_slots():
    torch.manual_seed(0)
    slot_attention = SlotAttention(4, 8)
    slots, attention = slot_attention(torch.randn(2, 10, 8), n_slots=6)
    assert slots.shape == (2, 6, 8)
    assert attention.shape == (2, 6, 10)


def test_the_order_of_the_inputs_does_not_matter():
    """Slot attention reads a set: permuting the inputs permutes only their attention."""
    torch.manual_seed(0)
    slot_attention = SlotAttention(3, 8)
    inputs = torch.randn(2, 10, 8)
    permutation = torch.randperm(10)
    torch.manual_seed(1)
    slots, attention = slot_attention(inputs)
    torch.manual_seed(1)
    permuted_slots, permuted_attention = slot_attention(inputs[:, permutation])
    torch.testing.assert_close(permuted_slots, slots)
    torch.testing.assert_close(permuted_attention, attention[:, :, permutation])


def test_slot_attention_learns_its_initial_slots():
    torch.manual_seed(0)
    slot_attention = SlotAttention(3, 8)
    slots, _ = slot_attention(torch.randn(2, 10, 8))
    slots.sum().backward()
    for name, parameter in slot_attention.named_parameters():
        assert parameter.grad is not None, name


@pytest.mark.parametrize(
    "n_slots, iterations", [(0, 3), (3, 0)], ids=["no slot", "no iteration"]
)
def test_slot_attention_needs_a_slot_and_an_iteration(n_slots, iterations):
    with pytest.raises(ValueError, match="at least one slot and one iteration"):
        SlotAttention(n_slots, 8, iterations=iterations)


@pytest.mark.parametrize(
    "channels, stride, feature_map", [(1, 2, (8, 12)), (3, 1, (16, 24))]
)
def test_the_encoder_attends_over_its_feature_map(channels, stride, feature_map):
    """The first convolution's stride shrinks the feature map the slots attend over."""
    torch.manual_seed(0)
    encoder = SlotAttentionEncoder(channels, 3, 16, hidden_channels=8, stride=stride)
    images = torch.randn(2, channels, 16, 24)
    slots, attention = encoder.attend(images)
    assert slots.shape == (2, 3, 16)
    assert attention.shape == (2, 3, *feature_map)
    torch.testing.assert_close(attention.sum(dim=1), torch.ones(2, *feature_map))
    assert encoder(images).shape == (2, 3, 16)


def test_the_encoder_reads_images_of_any_resolution():
    torch.manual_seed(0)
    encoder = SlotAttentionEncoder(1, 2, 8, hidden_channels=8)
    assert encoder(torch.randn(1, 1, 16, 16)).shape == (1, 2, 8)
    assert encoder(torch.randn(1, 1, 20, 12)).shape == (1, 2, 8)


def test_the_encoder_s_number_of_slots_can_change():
    torch.manual_seed(0)
    encoder = SlotAttentionEncoder(1, 3, 8, hidden_channels=8)
    encoder.n_slots = 5
    assert encoder.n_slots == 5
    assert encoder.slot_attention.n_slots == 5
    assert encoder(torch.randn(2, 1, 16, 16)).shape == (2, 5, 8)
