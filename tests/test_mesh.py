"""Tests for MESH, and for the encoder binding with it."""

import pytest
import torch

from deepobjectlog import MESH
from deepobjectlog import SlotAttention
from deepobjectlog import SlotAttentionEncoder
from deepobjectlog.mesh import sinkhorn


def entropy(plan):
    return torch.special.entr(plan.clamp(1e-20, 1)).sum(dim=(1, 2))


def marginals(batch, n_inputs, n_slots):
    a = n_slots * torch.softmax(torch.randn(batch, n_inputs), dim=1)
    b = n_slots * torch.softmax(torch.randn(batch, n_slots), dim=1)
    return a, b


def test_the_transport_plan_has_the_marginals():
    torch.manual_seed(0)
    a, b = marginals(2, 10, 3)
    plan, _, _ = sinkhorn(torch.rand(2, 10, 3), a, b, iterations=200)
    torch.testing.assert_close(plan.sum(dim=2), a, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(plan.sum(dim=1), b, atol=1e-4, rtol=1e-4)


def test_mesh_lowers_the_entropy_of_the_transport():
    torch.manual_seed(0)
    mesh = MESH(3, 8)
    a, b = marginals(2, 10, 3)
    costs = torch.rand(2, 10, 3)
    before, _, _ = sinkhorn(costs, a, b, mesh.sinkhorn_iterations)
    sharpened, u, v = mesh._sharpen(costs, a, b)
    after, _, _ = sinkhorn(sharpened, a, b, mesh.sinkhorn_iterations, 1.0, u, v)
    assert bool((entropy(after) < entropy(before)).all())


def test_mesh_binds_inputs_to_slots():
    """Each input is shared among the slots, so its attention sums to one over them."""
    torch.manual_seed(0)
    slots, attention = MESH(4, 8, input_dim=5)(torch.randn(2, 10, 5))
    assert slots.shape == (2, 4, 8)
    assert attention.shape == (2, 4, 10)
    torch.testing.assert_close(attention.sum(dim=1), torch.ones(2, 10))


def test_a_call_can_bind_to_another_number_of_slots():
    torch.manual_seed(0)
    slots, attention = MESH(4, 8)(torch.randn(2, 10, 8), n_slots=6)
    assert slots.shape == (2, 6, 8)
    assert attention.shape == (2, 6, 10)


def test_mesh_binds_without_gradients_too():
    """Evaluation runs without gradients, which MESH's steps on the costs need."""
    torch.manual_seed(0)
    mesh = MESH(3, 8)
    with torch.no_grad():
        slots, _ = mesh(torch.randn(2, 10, 8))
    assert slots.shape == (2, 3, 8) and not slots.requires_grad


def test_mesh_learns_its_marginals_and_initial_slots():
    torch.manual_seed(0)
    mesh = MESH(3, 8)
    slots, _ = mesh(torch.randn(2, 10, 8))
    slots.sum().backward()
    for name, parameter in mesh.named_parameters():
        assert parameter.grad is not None, name


@pytest.mark.parametrize(
    "n_slots, iterations", [(0, 2), (3, 0)], ids=["no slot", "no iteration"]
)
def test_mesh_needs_a_slot_and_an_iteration(n_slots, iterations):
    with pytest.raises(ValueError, match="at least one slot and one iteration"):
        MESH(n_slots, 8, iterations=iterations)


@pytest.mark.parametrize(
    "attention, binding", [("mesh", MESH), ("slot_attention", SlotAttention)]
)
def test_the_encoder_binds_with_either(attention, binding):
    """Either binds with the paper's 2 slot iterations."""
    torch.manual_seed(0)
    encoder = SlotAttentionEncoder(1, 3, 16, attention=attention, hidden_channels=8)
    assert isinstance(encoder.slot_attention, binding)
    assert encoder.slot_attention.iterations == 2
    slots, attention_map = encoder.attend(torch.randn(2, 1, 16, 16))
    assert slots.shape == (2, 3, 16)
    assert attention_map.shape == (2, 3, 8, 8)
    torch.testing.assert_close(attention_map.sum(dim=1), torch.ones(2, 8, 8))


def test_an_unknown_binding_is_refused():
    with pytest.raises(ValueError, match="slot_attention or mesh"):
        SlotAttentionEncoder(1, 3, attention="transformer")  # type: ignore[arg-type]
