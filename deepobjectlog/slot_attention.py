"""Slot Attention, and the object-centric encoder of the paper's experiments.

F. Locatello, D. Weissenborn, T. Unterthiner, A. Mahendran, G. Heigold,
J. Uszkoreit, A. Dosovitskiy and T. Kipf, "Object-Centric Learning with Slot
Attention", NeurIPS 2020.

DeepObjectLog reads its slots from any encoder: a module mapping a batch of images
to their slots, shaped ``(batch, slots, features)``. :class:`SlotAttentionEncoder`
is the paper's: a CNN whose feature map :class:`SlotAttention` or
:class:`~deepobjectlog.MESH` binds to slots.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .mesh import MESH
from .position import SoftPositionEmbedding


class SlotAttention(nn.Module):
    """Binds a set of features to slots by iterated competitive attention.

    The slots start as samples of one learned Gaussian, so their number can differ
    from call to call. At each iteration, every input is shared among the slots by
    a softmax over the slots of its similarity to each, and each slot is updated,
    by a GRU and a residual MLP, from the mean of the inputs weighted by its share.
    """

    def __init__(
        self,
        n_slots: int,
        dim: int,
        *,
        input_dim: int | None = None,
        iterations: int = 3,
        hidden_dim: int = 128,
        epsilon: float = 1e-8,
    ):
        """Bind inputs to ``n_slots`` slots of ``dim`` features.

        Args:
            n_slots: The number of slots a call binds to unless it says otherwise.
            dim: The number of features of a slot.
            input_dim: The number of features of an input; ``dim`` by default.
            iterations: The number of attention iterations.
            hidden_dim: The width of the hidden layer of the update MLP.
            epsilon: Added to every share of an input before a slot's weighted
                mean, so a slot that claims no input still has one.

        Raises:
            ValueError: If ``n_slots`` or ``iterations`` is not positive.
        """
        super().__init__()
        if n_slots < 1 or iterations < 1:
            raise ValueError(
                f"Slot attention needs at least one slot and one iteration, "
                f"not {n_slots} slots and {iterations} iterations."
            )
        input_dim = dim if input_dim is None else input_dim
        self.n_slots = n_slots
        self.dim = dim
        self.iterations = iterations
        self.epsilon = epsilon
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
            each slot claims, summing to one over the slots.
        """
        batch = inputs.shape[0]
        n_slots = self.n_slots if n_slots is None else n_slots
        inputs = self.norm_inputs(inputs)
        keys, values = self.project_k(inputs), self.project_v(inputs)
        noise = torch.randn(
            batch, n_slots, self.dim, device=inputs.device, dtype=inputs.dtype
        )
        slots = self.slots_mu + self.slots_log_sigma.exp() * noise
        scale = self.dim**-0.5
        attention = inputs.new_zeros(batch, n_slots, inputs.shape[1])
        for _ in range(self.iterations):
            queries = self.project_q(self.norm_slots(slots))
            logits = torch.einsum("bsd,bid->bsi", queries, keys) * scale
            attention = logits.softmax(dim=1)
            weights = attention + self.epsilon
            weights = weights / weights.sum(dim=-1, keepdim=True)
            updates = torch.einsum("bsi,bid->bsd", weights, values)
            slots = self.gru(
                updates.reshape(-1, self.dim), slots.reshape(-1, self.dim)
            ).reshape(batch, n_slots, self.dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, attention


class SlotAttentionEncoder(nn.Module):
    """An image encoder: a CNN, a soft position embedding, and slot attention or MESH.

    Four 5×5 convolutions with ReLUs map an image to a feature map, the first with
    stride ``stride``, and :class:`~deepobjectlog.SoftPositionEmbedding`
    adds each position's coordinates to it. An MLP over its layer-normalized
    features gives the inputs that :class:`SlotAttention` or
    :class:`~deepobjectlog.MESH` binds to :attr:`n_slots` slots.
    """

    def __init__(
        self,
        in_channels: int,
        n_slots: int,
        dim: int = 64,
        *,
        attention: Literal["slot_attention", "mesh"] = "slot_attention",
        hidden_channels: int = 64,
        iterations: int = 2,
        hidden_dim: int = 128,
        stride: int = 2,
    ):
        """Encode images of ``in_channels`` channels into ``n_slots`` slots of ``dim`` features.

        Args:
            in_channels: The number of channels of an image: 1 for grayscale, 3 for
                color.
            n_slots: The number of slots of an image.
            dim: The number of features of a slot.
            attention: What binds the features to slots: ``slot_attention``, a
                :class:`SlotAttention`, or ``mesh``, a :class:`~deepobjectlog.MESH`.
            hidden_channels: The number of channels of the CNN's feature map.
            iterations: The number of slot iterations, 2 as in the paper's
                experiments.
            hidden_dim: The width of the hidden layers of the binding's MLPs.
            stride: The stride of the first convolution, by which the feature map
                is smaller than the image.

        Raises:
            ValueError: If ``attention`` is neither, or ``n_slots`` or
                ``iterations`` is not positive.
        """
        super().__init__()
        channels = [in_channels] + [hidden_channels] * 4
        strides = [stride, 1, 1, 1]
        layers: list[nn.Module] = []
        for c_in, c_out, s in zip(channels[:-1], channels[1:], strides, strict=True):
            layers += [nn.Conv2d(c_in, c_out, 5, stride=s, padding=2), nn.ReLU()]
        self.cnn = nn.Sequential(*layers)
        self.position = SoftPositionEmbedding(hidden_channels)
        self.norm = nn.LayerNorm(hidden_channels)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        bindings = {"slot_attention": SlotAttention, "mesh": MESH}
        if attention not in bindings:
            raise ValueError(
                f"The attention is slot_attention or mesh, not {attention}."
            )
        self.slot_attention = bindings[attention](
            n_slots,
            dim,
            input_dim=hidden_channels,
            iterations=iterations,
            hidden_dim=hidden_dim,
        )

    @property
    def n_slots(self) -> int:
        """The number of slots of an image, which can change between calls."""
        return self.slot_attention.n_slots

    @n_slots.setter
    def n_slots(self, n_slots: int) -> None:
        self.slot_attention.n_slots = n_slots

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """The slots of ``images``.

        Args:
            images: A batch of images, shaped ``(batch, in_channels, height, width)``.

        Returns:
            Their slots, shaped ``(batch, n_slots, dim)``.
        """
        slots, _ = self.attend(images)
        return slots

    def attend(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The slots of ``images``, and where on the feature map each slot attends.

        Args:
            images: A batch of images, shaped ``(batch, in_channels, height, width)``.

        Returns:
            Their slots, shaped ``(batch, n_slots, dim)``, and the attention of
            the binding's last iteration over the feature map, shaped ``(batch,
            n_slots, height / stride, width / stride)``, summing to one over the
            slots at each position.
        """
        features = self.position(self.cnn(images))
        height, width = features.shape[-2:]
        inputs = self.mlp(self.norm(features.flatten(2).transpose(1, 2)))
        slots, attention = self.slot_attention(inputs)
        return slots, attention.unflatten(-1, (height, width))
