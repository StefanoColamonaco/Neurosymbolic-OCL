"""DeepObjectLog: object-centric perception, and a program reasoning over its objects."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from deeplog import to_symbol
from deeplog.grounding import str_to_rules
from torch import nn

from .program import compile_program
from .program import slot_networks


if TYPE_CHECKING:
    from deeplog import Symbol
    from deeplog.grounding import PrologGrounder


#: Added to the probability of an example's label before taking its logarithm, so
#: that a label the program rules out has a finite loss.
EPSILON = 1e-9


@dataclass
class Prediction:
    """What :class:`DeepObjectLog` makes of a batch of examples.

    An example is a tuple of images, and every image has the same number of slots.
    """

    #: The probability of each output, shaped ``(batch, outputs)``.
    probabilities: torch.Tensor
    #: The slots of each image, shaped ``(batch, images, slots, features)``.
    slots: torch.Tensor
    #: The probability that each slot is an object, shaped ``(batch, images,
    #: slots)``.
    objectness: torch.Tensor
    #: The probability each network gives each value of each slot, by the
    #: network's name, shaped ``(batch, images, slots, values)``.
    attributes: dict[str, torch.Tensor]
    #: The images the decoder reconstructs, shaped ``(batch, images, channels,
    #: height, width)``, or ``None`` without a decoder.
    reconstruction: torch.Tensor | None = None
    #: The mean squared error of each example's reconstruction, shaped
    #: ``(batch,)``, or ``None`` without a decoder.
    reconstruction_error: torch.Tensor | None = None


class DeepObjectLog(nn.Module):
    """DeepObjectLog: neurosymbolic object-centric learning with distant supervision.

    The encoder proposes ``n_slots`` slots in every image, candidate objects. For
    each slot, the objectness network gives the probability ``β`` that it is an
    object, and every network the program's neural annotations name gives a
    distribution over the values of an attribute of it, reading the slot scaled by
    ``β``. These are the probabilistic facts of the program, whose compiled
    circuit (:func:`~deepobjectlog.compile_program`) gives the
    probability of each output: it sums over which slots are objects and what
    their attributes are, so every slot's objectness and attributes learn from the
    label of the whole example. The decoder, if there is one, reconstructs every
    image from its slots, each scaled by its ``β``.

    The trained parameters are all in the encoder, the networks and the decoder:
    the compiled program holds none, and is left out of the model's state dict, so
    that it loads into a model with another program, other outputs or another
    number of slots, such as the one :meth:`with_program` makes.
    """

    def __init__(
        self,
        encoder: nn.Module,
        objectness: nn.Module,
        networks: Mapping[str, nn.Module],
        program: str,
        outputs: Sequence[Symbol | str],
        n_slots: int,
        *,
        decoder: nn.Module | None = None,
        images: Sequence[str] = ("image",),
        mask_attributes: bool = True,
        mask_decoder: bool = True,
        grounder: PrologGrounder | None = None,
    ):
        """Reason with ``program`` over the objects ``encoder`` proposes.

        Args:
            encoder: Maps a batch of images, shaped ``(batch, channels, height,
                width)``, to their slots, shaped ``(batch, n_slots, features)``.
            objectness: Maps slots, shaped ``(slots, features)``, to the
                probability that each is an object, shaped ``(slots, 1)`` or
                ``(slots,)``.
            networks: The module of each network the program's neural annotations
                name, by name, mapping slots, shaped ``(slots, features)``, to the
                probability of each value of the annotation, shaped ``(slots,
                values)``, in the order the annotation lists them. It may hold
                networks the program does not name.
            program: A DeepObjectLog program: a DeepProbLog program over the slots,
                see :mod:`deepobjectlog.program`.
            outputs: The ground atoms whose probability the model gives, such as
                ``addition(image, 7)``.
            n_slots: The number of slots the encoder proposes in an image.
            decoder: Maps the slots of a batch of images, shaped ``(batch, n_slots,
                features)``, to the images they reconstruct, shaped as the images.
            images: The terms naming the images of an example, which ``outputs``
                name them by; the model takes one tensor per image, in this order.
            mask_attributes: Whether the networks read each slot scaled by its
                objectness, rather than the slot itself.
            mask_decoder: Whether the decoder reads each slot scaled by its
                objectness, rather than the slot itself.
            grounder: The grounder that proves ``outputs``;
                a :class:`~deeplog.grounding.SimpleGrounder` by default.

        Raises:
            TypeError: If ``images`` is one name rather than a sequence of them.
            ValueError: If ``networks`` misses a network the program names, or the
                program does not compile, see
                :func:`~deepobjectlog.compile_program`.
        """
        super().__init__()
        values = slot_networks(str_to_rules(program))
        missing = sorted(set(values) - set(networks))
        if missing:
            raise ValueError(
                f"The program names the networks {sorted(values)}, where networks "
                f"gives {sorted(networks)}: it misses {missing}."
            )
        reasoner = compile_program(program, outputs, n_slots, images, grounder)
        for module in reasoner.modules():
            for name, buffer in module.named_buffers(recurse=False):
                module.register_buffer(name, buffer, persistent=False)
        self.encoder = encoder
        self.objectness = objectness
        self.networks = nn.ModuleDict(networks)
        self.decoder = decoder
        self.reasoner = reasoner
        self.program = program
        self.outputs = tuple(to_symbol(output) for output in outputs)
        self.n_slots = n_slots
        self.images = tuple(images)
        self.mask_attributes = mask_attributes
        self.mask_decoder = mask_decoder
        self.grounder = grounder
        self._values = values

    def forward(self, *images: torch.Tensor) -> Prediction:
        """What the model makes of a batch of examples.

        Args:
            images: One batch per image of an example, in the order of
                :attr:`images`, each shaped ``(batch, channels, height, width)``.

        Returns:
            The probability of each output, and the slots, objects and attributes
            that explain it.

        Raises:
            ValueError: If there is not one batch per image, the encoder does not
                give :attr:`n_slots` slots an image, the objectness not one
                probability a slot, a network the program names not one
                probability per value of its annotation, or the decoder not images
                shaped as the images.
        """
        if len(images) != len(self.images):
            raise ValueError(
                f"The model reasons over the images {list(self.images)} of an "
                f"example, so it takes {len(self.images)} batches, not {len(images)}."
            )
        pixels = torch.stack(images, dim=1)
        batch = pixels.shape[0]
        slots = self._encode(pixels.flatten(0, 1)).unflatten(0, (batch, len(images)))
        objectness = self._objectness(slots)
        masked = slots * objectness.unsqueeze(-1)
        read = masked if self.mask_attributes else slots
        attributes = {
            name: self._attribute(name, network, read)
            for name, network in self.networks.items()
        }
        prediction = Prediction(
            self.reasoner(objectness, *(attributes[name] for name in self._values)),
            slots,
            objectness,
            attributes,
        )
        if self.decoder is not None:
            decoded = masked if self.mask_decoder else slots
            reconstruction = self.decoder(decoded.flatten(0, 1))
            if reconstruction.shape != pixels.flatten(0, 1).shape:
                raise ValueError(
                    f"The decoder reconstructs images shaped "
                    f"{tuple(reconstruction.shape[1:])}, where the images are shaped "
                    f"{tuple(pixels.shape[2:])}."
                )
            reconstruction = reconstruction.unflatten(0, (batch, len(images)))
            prediction.reconstruction = reconstruction
            prediction.reconstruction_error = (
                (reconstruction - pixels).pow(2).flatten(1).mean(dim=1)
            )
        return prediction

    def loss(
        self,
        prediction: Prediction,
        targets: torch.Tensor,
        *,
        reconstruction_weight: float = 1.0,
        prior_weight: float = 0.0,
    ) -> torch.Tensor:
        """The negative of the paper's amortized MAP objective (§4), averaged over the batch.

        The loss of an example is the negative log-likelihood of its label, plus
        ``reconstruction_weight`` times the mean squared error of its
        reconstruction, the negative log-likelihood of its images under a Gaussian
        of unit variance around the reconstruction, up to a constant and a scale,
        as Slot Attention trains its decoder; plus ``prior_weight`` times half the
        mean square of its slots' features, the negative log-density of a standard
        Gaussian prior on the encoder's output, up to a constant and a scale.

        Args:
            prediction: The model's prediction for the batch.
            targets: The label of each example, as the position in :attr:`outputs`
                of the output that holds, shaped ``(batch,)``.
            reconstruction_weight: The weight of the reconstruction, which counts
                only when the model has a decoder.
            prior_weight: The weight of the prior.

        Returns:
            The loss, a scalar.
        """
        likelihood = prediction.probabilities.gather(1, targets.long().unsqueeze(1))
        loss = -torch.log(likelihood.squeeze(1) + EPSILON)
        if prediction.reconstruction_error is not None:
            loss = loss + reconstruction_weight * prediction.reconstruction_error
        if prior_weight:
            prior = prediction.slots.pow(2).flatten(1).mean(dim=1) / 2
            loss = loss + prior_weight * prior
        return loss.mean()

    def with_program(
        self,
        program: str | None = None,
        outputs: Sequence[Symbol | str] | None = None,
        n_slots: int | None = None,
    ) -> DeepObjectLog:
        """A model sharing this one's modules, with another program, outputs or number of slots.

        The new model reasons over the objects this one's modules propose, so what
        they learned answers a new program, or outputs this one does not give, and
        an encoder giving more slots extrapolates to images with more objects.

        Args:
            program: The new model's program; this one's by default.
            outputs: The new model's outputs; this one's by default.
            n_slots: The number of slots the encoder proposes in an image; this
                one's by default. An encoder with a number of slots of its own,
                such as :class:`~deepobjectlog.SlotAttentionEncoder`,
                must propose as many.

        Raises:
            ValueError: If the new program does not compile, see
                :class:`DeepObjectLog`.
        """
        return DeepObjectLog(
            self.encoder,
            self.objectness,
            dict(self.networks.items()),
            self.program if program is None else program,
            self.outputs if outputs is None else outputs,
            self.n_slots if n_slots is None else n_slots,
            decoder=self.decoder,
            images=self.images,
            mask_attributes=self.mask_attributes,
            mask_decoder=self.mask_decoder,
            grounder=self.grounder,
        )

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        """The slots the encoder proposes in ``images``, shaped ``(images, n_slots, features)``.

        Raises:
            ValueError: If the encoder does not give :attr:`n_slots` slots an image.
        """
        slots = self.encoder(images)
        if (
            not isinstance(slots, torch.Tensor)
            or slots.dim() != 3
            or tuple(slots.shape[:2]) != (images.shape[0], self.n_slots)
        ):
            given = (
                f"a tensor shaped {tuple(slots.shape)}"
                if isinstance(slots, torch.Tensor)
                else f"a {type(slots).__name__}"
            )
            raise ValueError(
                f"The encoder gives {given} for {images.shape[0]} images, where the "
                f"program is compiled for {self.n_slots} slots an image, shaped "
                f"({images.shape[0]}, {self.n_slots}, features)."
            )
        return slots

    def _objectness(self, slots: torch.Tensor) -> torch.Tensor:
        """The probability that each of ``slots`` is an object, shaped as its first three dimensions.

        Raises:
            ValueError: If the objectness gives other than one probability a slot.
        """
        objectness = self.objectness(slots.flatten(0, 2))
        if objectness.numel() != slots.shape[:3].numel():
            raise ValueError(
                f"The objectness gives {tuple(objectness.shape)} for "
                f"{slots.shape[:3].numel()} slots, where it gives one probability a "
                "slot."
            )
        return objectness.reshape(slots.shape[:3])

    def _attribute(
        self, name: str, network: nn.Module, slots: torch.Tensor
    ) -> torch.Tensor:
        """The probability ``network`` gives each value of each of ``slots``.

        Raises:
            ValueError: If the program names the network and it gives other than
                one probability per value of its annotation.
        """
        probabilities = network(slots.flatten(0, 2))
        values = self._values.get(name)
        if values is not None and tuple(probabilities.shape[1:]) != (len(values),):
            raise ValueError(
                f"The network {name} gives {tuple(probabilities.shape[1:])} a slot, "
                f"where its annotation declares {len(values)} values."
            )
        return probabilities.reshape(*slots.shape[:3], *probabilities.shape[1:])
