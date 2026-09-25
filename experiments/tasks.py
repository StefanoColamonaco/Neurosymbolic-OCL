"""The tasks of the paper's experiments: their programs, outputs and models.

Each program is a DeepObjectLog program (see :mod:`deepobjectlog.program`): a
DeepProbLog program over the slots of an image, which reads whether a slot is an
object through ``object(S)`` and an attribute of it through a neural annotation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from torch import nn

from deepobjectlog import DeepObjectLog
from deepobjectlog import SlotAttentionEncoder
from deepobjectlog import SpatialBroadcastDecoder


#: MultiMNIST addition: ``addition(I, T)`` holds when the digits of the objects of
#: the image ``I`` sum to ``T``, a slot that is no object counting as 0.
ADDITION = """
nn(digit, [S], D, [0..9]) :: digit(S, D).

value(S, D) :- object(S), digit(S, D).
value(S, 0) :- not(object(S)).

total([], 0).
total([S|Ss], T) :- total(Ss, T0), value(S, D), is(T, +(T0, D)).

addition(I, T) :- slots(I, Ss), total(Ss, T).
"""

#: PokerRules: ``hand(I, H)`` holds when the cards of the image ``I`` make the
#: hand ``H``. A card's rank is 10 to 14, ten to ace, and ``counts(I, Cs)`` gives
#: how many cards of each rank ``I`` holds, from which each hand is a rule:
#: ``times(K, Cs, N)`` says that ``N`` ranks have ``K`` cards.
POKER = """
nn(rank, [S], R, [10..14]) :: rank(S, R).

tally([], [0, 0, 0, 0, 0]).
tally([S|Ss], Counts) :- tally(Ss, Counts), not(object(S)).
tally([S|Ss], Counts) :- tally(Ss, Before), object(S), rank(S, R), add(R, Before, Counts).
add(10, [A, B, C, D, E], [A1, B, C, D, E]) :- is(A1, +(A, 1)).
add(11, [A, B, C, D, E], [A, B1, C, D, E]) :- is(B1, +(B, 1)).
add(12, [A, B, C, D, E], [A, B, C1, D, E]) :- is(C1, +(C, 1)).
add(13, [A, B, C, D, E], [A, B, C, D1, E]) :- is(D1, +(D, 1)).
add(14, [A, B, C, D, E], [A, B, C, D, E1]) :- is(E1, +(E, 1)).
counts(I, Counts) :- slots(I, Ss), tally(Ss, Counts).

times(_, [], 0).
times(K, [K|Cs], N) :- times(K, Cs, M), is(N, +(M, 1)).
times(K, [C|Cs], N) :- times(K, Cs, N), \\==(C, K).

single(0).
single(1).
distinct([]).
distinct([C|Cs]) :- single(C), distinct(Cs).
consecutive([1, 1, 1, 1, 0]).
consecutive([0, 1, 1, 1, 1]).
consecutive([1, 1, 1, 1, 1]).

hand(I, nothing) :- counts(I, Cs), distinct(Cs), not(consecutive(Cs)), not(times(0, Cs, 5)).
hand(I, pair) :- counts(I, Cs), times(2, Cs, 1), times(3, Cs, 0).
hand(I, two_pair) :- counts(I, Cs), times(2, Cs, 2).
hand(I, three_of_a_kind) :- counts(I, Cs), times(3, Cs, 1), times(2, Cs, 0).
hand(I, straight) :- counts(I, Cs), consecutive(Cs).
hand(I, full_house) :- counts(I, Cs), times(3, Cs, 1), times(2, Cs, 1).
hand(I, poker) :- counts(I, Cs), times(4, Cs, 1).
"""

#: CLEVR-Addition: ``total(I, J, T)`` holds when the images ``I`` and ``J`` show
#: ``T`` objects together.
COUNT = """
count([], 0).
count([S|Ss], C) :- count(Ss, C0), object(S), is(C, +(C0, 1)).
count([S|Ss], C) :- count(Ss, C), not(object(S)).

objects(I, C) :- slots(I, Ss), count(Ss, C).
total(I, J, T) :- objects(I, CI), objects(J, CJ), is(T, +(CI, CJ)).
"""

#: The hands of PokerRules, in the order of the model's outputs.
HANDS = (
    "nothing",
    "pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "full_house",
    "poker",
)


def sums(n_slots: int) -> list[str]:
    """The sums ``n_slots`` digits can make, from 0: ``addition(image, T)``."""
    return [f"addition(image,{total})" for total in range(9 * n_slots + 1)]


def hands(n_slots: int) -> list[str]:
    """The hands of :data:`HANDS`, whatever the number of slots: ``hand(image, H)``."""
    return [f"hand(image,{hand})" for hand in HANDS]


@dataclass(frozen=True)
class Task:
    """A task: images of objects, a program over them, and the network of an attribute."""

    #: The program.
    program: str
    #: The outputs of a model with a number of slots, in the order of the labels.
    outputs: Callable[[int], list[str]]
    #: The name of the network the program's neural annotation names.
    network: str
    #: The number of values of the attribute.
    values: int
    #: The number of channels of an image.
    channels: int
    #: The number of slots of an image in training.
    n_slots: int

    def model(
        self,
        n_slots: int | None = None,
        attention: Literal["mesh", "slot_attention"] = "mesh",
        dim: int = 64,
        resolution: int = 128,
    ) -> DeepObjectLog:
        """The model of the paper's experiments, with ``n_slots`` slots.

        Args:
            n_slots: The number of slots of an image; the training one's by
                default.
            attention: What binds the encoder's features to slots, ``mesh`` or
                ``slot_attention``.
            dim: The number of features of a slot, and of the encoder's feature
                map.
            resolution: The height and width of an image.
        """
        n_slots = self.n_slots if n_slots is None else n_slots
        return DeepObjectLog(
            SlotAttentionEncoder(
                self.channels, n_slots, dim, attention=attention, hidden_channels=dim
            ),
            nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid()),
            {
                self.network: nn.Sequential(
                    nn.Linear(dim, self.values), nn.Softmax(dim=-1)
                )
            },
            self.program,
            self.outputs(n_slots),
            n_slots,
            decoder=SpatialBroadcastDecoder(
                dim, self.channels, (resolution, resolution), hidden_channels=dim
            ),
        )


#: The tasks, by the name of their dataset.
TASKS = {
    "multimnist": Task(ADDITION, sums, "digit", values=10, channels=1, n_slots=3),
    "poker_rules": Task(POKER, hands, "rank", values=5, channels=3, n_slots=4),
}
