"""MESH: slot attention as an optimal transport, sharpened by minimizing its entropy.

Y. Zhang, D. W. Zhang, S. Lacoste-Julien, G. J. Burghouts and C. G. M. Snoek,
"Unlocking Slot Attention by Changing Optimal Transport Costs", ICML 2023,
https://github.com/davzha/MESH.

MESH binds inputs to slots as :class:`~deepobjectlog.SlotAttention` does, but
shares the inputs among the slots by an entropy-regularized optimal transport
between learned marginals of the inputs and of the slots, computed by Sinkhorn's
algorithm on the distances between their keys and queries. Before each
transport, a few steps of gradient descent on the costs lower the entropy of the
transport plan, which breaks the ties between slots. The paper's experiments use
MESH, with 2 slot iterations and 5 MESH iterations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MESH(nn.Module):
    """Binds a set of features to slots by iterated, entropy-minimized optimal transport.

    The slots start as samples of one learned Gaussian, so their number can differ
    from call to call. At each iteration, the inputs are transported to the slots,
    with marginals an MLP of each gives, over the Euclidean distance between their
    keys and queries, sharpened by MESH; each slot is then updated, by a GRU and a
    residual MLP, from the inputs weighted by what it receives of them.
    """

    def __init__(
        self,
        n_slots: int,
        dim: int,
        *,
        input_dim: int | None = None,
        iterations: int = 2,
        hidden_dim: int = 128,
        mesh_iterations: int = 5,
        mesh_lr: float = 8.0,
        mesh_sinkhorn_iterations: int = 5,
        sinkhorn_iterations: int = 3,
        temperature: float = 1.0,
        noise: float = 0.005,
    ):
        """Bind inputs to ``n_slots`` slots of ``dim`` features.

        Args:
            n_slots: The number of slots a call binds to unless it says otherwise.
            dim: The number of features of a slot.
            input_dim: The number of features of an input; ``dim`` by default.
            iterations: The number of slot iterations.
            hidden_dim: The width of the hidden layers of the MLPs.
            mesh_iterations: The number of gradient steps on the costs, per
                transport.
            mesh_lr: The size of a gradient step on the costs.
            mesh_sinkhorn_iterations: The number of Sinkhorn iterations of the
                transports those steps minimize the entropy of.
            sinkhorn_iterations: The number of Sinkhorn iterations of the
                transport that updates the slots.
            temperature: The temperature of that transport.
            noise: The scale of the Gaussian noise added to the costs, which
                breaks exact ties.

        Raises:
            ValueError: If ``n_slots`` or ``iterations`` is not positive.
        """
        super().__init__()
        if n_slots < 1 or iterations < 1:
            raise ValueError(
                f"MESH needs at least one slot and one iteration, not {n_slots} slots "
                f"and {iterations} iterations."
            )
        input_dim = dim if input_dim is None else input_dim
        self.n_slots = n_slots
        self.dim = dim
        self.iterations = iterations
        self.mesh_iterations = mesh_iterations
        self.mesh_lr = mesh_lr
        self.mesh_sinkhorn_iterations = mesh_sinkhorn_iterations
        self.sinkhorn_iterations = sinkhorn_iterations
        self.temperature = temperature
        self.noise = noise
        self.slots_mu = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, 1, dim)))
        self.slots_log_sigma = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(1, 1, dim))
        )
        self.norm_inputs = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.project_q = nn.Linear(dim, dim, bias=False)
        self.project_k = nn.Linear(input_dim, dim, bias=False)
        self.project_v = nn.Linear(input_dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, dim)
        )
        self.input_marginals = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.slot_marginals = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(
        self, inputs: torch.Tensor, n_slots: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bind ``inputs`` to slots.

        Args:
            inputs: The features to bind, shaped ``(batch, inputs, input_dim)``.
            n_slots: The number of slots to bind them to; :attr:`n_slots` by
                default.

        Returns:
            The slots, shaped ``(batch, slots, dim)``, and the attention of the last
            iteration, shaped ``(batch, slots, inputs)``: the share of each input
            each slot receives, summing to one over the slots.
        """
        batch, n_inputs, _ = inputs.shape
        n_slots = self.n_slots if n_slots is None else n_slots
        options = {"device": inputs.device, "dtype": inputs.dtype}
        inputs = self.norm_inputs(inputs)
        keys, values = self.project_k(inputs), self.project_v(inputs)
        noise = self.noise * torch.randn(batch, n_inputs, n_slots, **options)
        slots = self.slots_mu + self.slots_log_sigma.exp() * torch.randn(
            batch, n_slots, self.dim, **options
        )
        input_marginals = n_slots * self.input_marginals(inputs).squeeze(-1).softmax(1)
        plan = inputs.new_zeros(batch, n_inputs, n_slots)
        for _ in range(self.iterations):
            previous = slots
            slots = self.norm_slots(slots)
            costs = torch.cdist(keys, self.project_q(slots))
            slot_marginals = n_slots * self.slot_marginals(slots).squeeze(-1).softmax(1)
            costs, u, v = self._sharpen(costs + noise, input_marginals, slot_marginals)
            plan, _, _ = sinkhorn(
                costs,
                input_marginals,
                slot_marginals,
                self.sinkhorn_iterations,
                self.temperature,
                u,
                v,
            )
            updates = torch.einsum("bin,bid->bnd", plan, values)
            slots = self.gru(
                updates.reshape(-1, self.dim), previous.reshape(-1, self.dim)
            ).reshape(batch, n_slots, self.dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        shares = plan / plan.sum(dim=-1, keepdim=True)
        return slots, shares.transpose(1, 2)

    @torch.enable_grad()
    def _sharpen(
        self, costs: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Costs lowering the entropy of the transport, and its dual variables.

        Each step moves the costs against the normalized gradient of the plan's
        entropy, the gradient itself taken as a constant.
        """
        if not costs.requires_grad:
            costs = costs.requires_grad_()
        u = v = None
        for _ in range(self.mesh_iterations):
            plan, u, v = sinkhorn(costs, a, b, self.mesh_sinkhorn_iterations, 1.0, u, v)
            entropy = torch.special.entr(plan.clamp(1e-20, 1)).mean(dim=(1, 2)).sum()
            (gradient,) = torch.autograd.grad(entropy, costs, retain_graph=True)
            costs = costs - self.mesh_lr * F.normalize(gradient + 1e-20, dim=(1, 2))
        return costs, u, v


def sinkhorn(
    costs: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    iterations: int,
    temperature: float = 1.0,
    u: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The entropy-regularized transport between marginals ``a`` and ``b``, in log space.

    Args:
        costs: The cost of moving each input to each slot, shaped ``(batch,
            inputs, slots)``.
        a: The marginal of the inputs, shaped ``(batch, inputs)``.
        b: The marginal of the slots, shaped ``(batch, slots)``.
        iterations: The number of Sinkhorn iterations.
        temperature: The weight of the entropy regularization.
        u: The dual variables of the inputs to start from, zeros by default.
        v: The dual variables of the slots to start from, zeros by default.

    Returns:
        The transport plan, shaped as ``costs``, and the dual variables ``u`` and
        ``v`` it ends with.
    """
    logits = -costs / temperature
    log_a, log_b = a.clamp(min=1e-30).log(), b.clamp(min=1e-30).log()
    u = torch.zeros_like(a) if u is None else u
    v = torch.zeros_like(b) if v is None else v
    for _ in range(iterations):
        u = log_a - torch.logsumexp(logits + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(logits + u.unsqueeze(2), dim=1)
    return (logits + u.unsqueeze(2) + v.unsqueeze(1)).exp(), u, v
