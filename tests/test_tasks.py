"""Tests for the programs and models of the paper's tasks.

A slot that is surely an object of a known value makes a program's outputs
certain, so their expected values are the ones poker, addition and counting
give.
"""

import numpy as np
import pytest
import torch

from data import poker_rules
from deepobjectlog import compile_program
from experiments.tasks import ADDITION
from experiments.tasks import COUNT
from experiments.tasks import HANDS
from experiments.tasks import POKER
from experiments.tasks import TASKS
from experiments.tasks import hands
from experiments.tasks import sums


#: Hands of up to five cards, as ranks from 10 (ten) to 14 (ace), and what they make.
HAND_OF = {
    (11,): "nothing",
    (10, 14): "nothing",
    (13, 13): "pair",
    (12, 13, 14): "nothing",
    (10, 10, 11, 12): "pair",
    (10, 10, 11, 11): "two_pair",
    (10, 10, 10, 12): "three_of_a_kind",
    (10, 11, 12, 13): "straight",
    (11, 12, 13, 14): "straight",
    (10, 12, 13, 14): "nothing",
    (10, 11, 12, 14): "nothing",
    (10, 10, 10, 10): "poker",
    (10, 10, 10, 11, 11): "full_house",
    (10, 10, 10, 10, 12): "poker",
    (10, 11, 12, 13, 14): "straight",
}


@pytest.fixture(scope="module")
def poker():
    """The PokerRules program, compiled for five slots."""
    return compile_program(POKER, hands(5), n_slots=5)


def certain(ranks, n_slots=5):
    """The objectness and ranks of slots surely holding the cards of ``ranks``."""
    objectness = torch.tensor([[[1.0] * len(ranks) + [0.0] * (n_slots - len(ranks))]])
    positions = [rank - 10 for rank in ranks] + [0] * (n_slots - len(ranks))
    return objectness, torch.eye(5)[positions].view(1, 1, n_slots, 5)


@pytest.mark.parametrize("ranks, hand", HAND_OF.items(), ids=lambda v: str(v))
def test_the_cards_of_a_hand_make_it(poker, ranks, hand):
    probabilities = poker(*certain(ranks))[0].tolist()
    assert probabilities == pytest.approx([float(h == hand) for h in HANDS])


def test_the_hands_of_the_generator_are_the_program_s(poker):
    """Every hand ``data.poker_rules`` draws for a split is the hand the program names."""
    rng = np.random.default_rng(0)
    for split in poker_rules.SPLITS.values():
        for hand, sizes in split.items():
            for n in sizes:
                for _ in range(5):
                    ranks = [10 + r for r in poker_rules.hand(hand, n, rng)]
                    probabilities = poker(*certain(ranks))[0]
                    assert HANDS[int(probabilities.argmax())] == hand
                    assert float(probabilities.max()) == pytest.approx(1.0)


def test_exactly_one_hand_holds_when_there_is_a_card(poker):
    """The hands are exclusive and cover every hand of cards: they sum to P(any card)."""
    torch.manual_seed(0)
    objectness = torch.rand(4, 1, 5)
    ranks = torch.softmax(torch.randn(4, 1, 5, 5), dim=-1)
    total = poker(objectness, ranks).sum(dim=1)
    expected = 1 - (1 - objectness[:, 0]).prod(dim=1)
    torch.testing.assert_close(total, expected, atol=1e-4, rtol=1e-4)


def test_four_slots_make_no_full_house():
    module = compile_program(POKER, hands(4), n_slots=4)
    torch.manual_seed(0)
    probabilities = module(
        torch.rand(3, 1, 4), torch.softmax(torch.randn(3, 1, 4, 5), -1)
    )
    assert probabilities[:, HANDS.index("full_house")].tolist() == [0.0, 0.0, 0.0]


def test_three_digits_add_up():
    """Surely three objects showing 9, 0 and 7: the sum is 16."""
    module = compile_program(ADDITION, sums(3), n_slots=3)
    digits = torch.eye(10)[[9, 0, 7]].view(1, 1, 3, 10)
    probabilities = module(torch.ones(1, 1, 3), digits)[0]
    assert int(probabilities.argmax()) == 16
    assert float(probabilities.max()) == pytest.approx(1.0)


def test_two_images_add_up_their_objects():
    """Surely two objects left and one of three right: the total is 3."""
    outputs = [f"total(left,right,{total})" for total in range(7)]
    module = compile_program(COUNT, outputs, n_slots=3, images=("left", "right"))
    objectness = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])
    assert module(objectness).flatten().tolist() == pytest.approx(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    )


@pytest.mark.parametrize("name", sorted(TASKS))
def test_the_model_of_each_task_learns_from_its_labels(name):
    task = TASKS[name]
    torch.manual_seed(0)
    model = task.model(dim=16, resolution=32)
    images = torch.rand(2, task.channels, 32, 32) * 2 - 1
    prediction = model(images)
    outputs = len(task.outputs(task.n_slots))
    assert prediction.probabilities.shape == (2, outputs)
    assert prediction.attributes[task.network].shape == (
        2,
        1,
        task.n_slots,
        task.values,
    )
    assert prediction.reconstruction is not None
    assert prediction.reconstruction.shape == (2, 1, task.channels, 32, 32)
    model.loss(prediction, torch.tensor([0, 1])).backward()
    assert all(p.grad is not None for p in model.parameters())
