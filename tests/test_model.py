"""Tests for the DeepObjectLog model, on fake data.

Where a test checks values, the images are the slots themselves, which an
identity encoder passes on, and the networks read probabilities off the slots'
features, so the expected values are the ones ``test_program.py`` derives.
"""

import pytest
import torch
from torch import nn

from deepobjectlog import DeepObjectLog
from deepobjectlog import SlotAttentionEncoder
from deepobjectlog import SpatialBroadcastDecoder

from .test_program import ADDITION
from .test_program import COUNT
from .test_program import sums


class Feature(nn.Module):
    """The feature ``index`` of each slot, as the probability that it is an object."""

    def __init__(self, index: int):
        super().__init__()
        self.index = index

    def forward(self, slots):
        return slots[:, self.index : self.index + 1]


class Normalized(nn.Module):
    """Features ``start`` to ``stop`` of each slot, normalized, as a distribution.

    Scaling a slot leaves it unchanged, so it reads the same from a slot scaled by
    its objectness.
    """

    def __init__(self, start: int, stop: int):
        super().__init__()
        self.start, self.stop = start, stop

    def forward(self, slots):
        values = slots[:, self.start : self.stop]
        return values / values.sum(dim=-1, keepdim=True)


class Recording(nn.Module):
    """Runs ``module``, recording what it reads."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.read: list[torch.Tensor] = []

    def forward(self, x):
        self.read.append(x.detach().clone())
        return self.module(x)


#: Two slots, each its objectness and the probabilities of the digits 0, 1 and 2.
SLOTS = torch.tensor([[[0.9, 0.1, 0.3, 0.6], [0.2, 0.5, 0.25, 0.25]]])


def given_slots(**options) -> DeepObjectLog:
    """A model whose images are their slots, as :data:`SLOTS`."""
    options = {"outputs": sums(5), "n_slots": 2} | options
    return DeepObjectLog(
        nn.Identity(),
        Feature(0),
        {"digit": Normalized(1, 4)},
        ADDITION,
        **options,
    )


def slot_attention(**options) -> DeepObjectLog:
    """A small model of Slot Attention, on 16×16 grayscale images."""
    options = {"outputs": sums(7), "n_slots": 3} | options
    return DeepObjectLog(
        SlotAttentionEncoder(1, options["n_slots"], 16, hidden_channels=16),
        nn.Sequential(nn.Linear(16, 1), nn.Sigmoid()),
        {"digit": nn.Sequential(nn.Linear(16, 3), nn.Softmax(dim=-1))},
        ADDITION,
        decoder=SpatialBroadcastDecoder(16, 1, (16, 16), broadcast=(4, 4)),
        **options,
    )


def test_the_prediction_of_a_batch():
    torch.manual_seed(0)
    model = slot_attention()
    images = torch.randn(4, 1, 16, 16)
    prediction = model(images)

    assert prediction.probabilities.shape == (4, 7)
    assert prediction.probabilities.sum(dim=1).tolist() == pytest.approx([1.0] * 4)
    assert prediction.slots.shape == (4, 1, 3, 16)
    assert prediction.objectness.shape == (4, 1, 3)
    assert bool(((prediction.objectness > 0) & (prediction.objectness < 1)).all())
    assert set(prediction.attributes) == {"digit"}
    assert prediction.attributes["digit"].shape == (4, 1, 3, 3)
    assert prediction.reconstruction is not None
    assert prediction.reconstruction.shape == (4, 1, 1, 16, 16)
    assert prediction.reconstruction_error is not None
    torch.testing.assert_close(
        prediction.reconstruction_error,
        (prediction.reconstruction[:, 0] - images).pow(2).mean(dim=(1, 2, 3)),
    )


def test_the_program_reasons_over_the_slots_facts():
    """The first example of ``test_an_output_sums_over_which_slots_are_objects_and_their_digits``."""
    prediction = given_slots()(SLOTS)
    assert prediction.objectness.flatten().tolist() == pytest.approx([0.9, 0.2])
    assert prediction.attributes["digit"].flatten().tolist() == pytest.approx(
        [0.1, 0.3, 0.6, 0.5, 0.25, 0.25]
    )
    assert prediction.probabilities.flatten().tolist() == pytest.approx(
        [0.171, 0.2525, 0.509, 0.0405, 0.027]
    )


def test_each_image_has_slots_of_its_own():
    """The example of ``test_each_image_has_slots_of_its_own`` in ``test_program.py``."""
    outputs = [f"total(left,right,{total})" for total in range(5)]
    model = DeepObjectLog(
        nn.Identity(), Feature(0), {}, COUNT, outputs, 2, images=("left", "right")
    )
    left, right = torch.tensor([[[0.5], [0.4]]]), torch.tensor([[[0.9], [0.0]]])
    prediction = model(left, right)
    torch.testing.assert_close(
        prediction.objectness, torch.tensor([[[0.5, 0.4], [0.9, 0.0]]])
    )
    assert prediction.probabilities.flatten().tolist() == pytest.approx(
        [0.03, 0.32, 0.47, 0.18, 0.0]
    )


@pytest.mark.parametrize("masked", [True, False])
def test_the_networks_read_each_slot_scaled_by_its_objectness(masked):
    digit = Recording(Normalized(1, 4))
    model = DeepObjectLog(
        nn.Identity(),
        Feature(0),
        {"digit": digit},
        ADDITION,
        sums(5),
        2,
        mask_attributes=masked,
    )
    model(SLOTS)
    scale = SLOTS[0, :, :1] if masked else torch.ones(2, 1)
    torch.testing.assert_close(digit.read[0], SLOTS[0] * scale)


@pytest.mark.parametrize("masked", [True, False])
def test_the_decoder_reads_each_slot_scaled_by_its_objectness(masked):
    decoder = Recording(nn.Identity())
    model = given_slots(decoder=decoder, mask_decoder=masked)
    prediction = model(SLOTS)
    scale = SLOTS[0, :, :1] if masked else torch.ones(2, 1)
    torch.testing.assert_close(decoder.read[0], (SLOTS[0] * scale).unsqueeze(0))
    assert prediction.reconstruction_error is not None
    torch.testing.assert_close(
        prediction.reconstruction_error,
        (SLOTS[0] * scale - SLOTS[0]).pow(2).mean().unsqueeze(0),
    )


def test_the_loss_adds_the_weighted_reconstruction_and_prior_to_the_task():
    torch.manual_seed(0)
    model = slot_attention()
    prediction = model(torch.randn(2, 1, 16, 16))
    targets = torch.tensor([3, 0])
    assert prediction.reconstruction_error is not None

    task = -torch.log(prediction.probabilities[[0, 1], targets] + 1e-9)
    prior = prediction.slots.pow(2).mean(dim=(1, 2, 3)) / 2
    expected = task + 0.5 * prediction.reconstruction_error + 0.1 * prior
    loss = model.loss(prediction, targets, reconstruction_weight=0.5, prior_weight=0.1)
    torch.testing.assert_close(loss, expected.mean())
    torch.testing.assert_close(
        model.loss(prediction, targets, reconstruction_weight=0.0), task.mean()
    )


def test_every_module_learns_from_the_loss():
    torch.manual_seed(0)
    model = slot_attention()
    prediction = model(torch.randn(4, 1, 16, 16))
    model.loss(prediction, torch.tensor([0, 1, 2, 6]), prior_weight=0.1).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert bool(parameter.grad.abs().sum() > 0), name


def test_objects_and_digits_are_learned_from_sums_alone():
    """Distant supervision: the objectness and the digits learn from the sum of each example.

    Each of three slots is an object at 0.6, showing a digit of 1, 2 or 3 in its
    first three features and a 1 in its fourth; a slot that is no object has noise
    in its last four. No slot's objectness or digit is a label, yet the sums tell
    them apart: the digits sum to more than 0 only through the objects.
    """
    generator = torch.Generator().manual_seed(0)

    def examples(batch):
        objects = torch.rand(batch, 3, generator=generator) < 0.6
        digits = torch.randint(1, 4, (batch, 3), generator=generator)
        features = torch.randn(batch, 3, 8, generator=generator) * 0.1
        features[..., :3] += nn.functional.one_hot(digits - 1, 3) * objects[..., None]
        features[..., 3] += objects
        features[..., 4:] += torch.randn(batch, 3, 4, generator=generator) * (
            ~objects[..., None]
        )
        return features, objects, digits, (digits * objects).sum(dim=1)

    torch.manual_seed(0)
    model = DeepObjectLog(
        nn.Identity(),
        nn.Sequential(nn.Linear(8, 1), nn.Sigmoid()),
        {"digit": nn.Sequential(nn.Linear(8, 3), nn.Softmax(dim=-1))},
        ADDITION.replace("[0..2]", "[1..3]"),
        sums(10),
        3,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        features, _, _, totals = examples(64)
        loss = model.loss(model(features), totals)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    features, objects, digits, totals = examples(500)
    with torch.no_grad():
        prediction = model(features)
    found = prediction.objectness[:, 0] > 0.5
    read = prediction.attributes["digit"][:, 0].argmax(dim=-1) + 1
    assert (prediction.probabilities.argmax(dim=1) == totals).float().mean() > 0.95
    assert (found == objects).float().mean() > 0.95
    assert (read == digits)[objects].float().mean() > 0.95


def test_slot_attention_learns_to_count_objects_from_their_count_alone():
    """Distant supervision end to end: an image holds up to two squares, labeled by their count.

    Slot attention, the objectness and the decoder learn together from the count
    of each image alone, which they then give far better than the third of
    guessing.
    """
    generator = torch.Generator().manual_seed(0)

    def examples(batch):
        counts = torch.randint(0, 3, (batch,), generator=generator)
        images = -torch.ones(batch, 1, 12, 12)
        for image, count in zip(images, counts.tolist(), strict=True):
            for cell in torch.randperm(4, generator=generator)[:count].tolist():
                top, left = 6 * (cell // 2) + 1, 6 * (cell % 2) + 1
                image[0, top : top + 4, left : left + 4] = 1.0
        return images, counts

    torch.manual_seed(0)
    model = DeepObjectLog(
        SlotAttentionEncoder(1, 3, 16, hidden_channels=16, stride=1),
        nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid()),
        {},
        COUNT,
        [f"objects(image,{count})" for count in range(4)],
        3,
        decoder=SpatialBroadcastDecoder(
            16, 1, (12, 12), broadcast=(3, 3), hidden_channels=16
        ),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(300):
        images, counts = examples(32)
        loss = model.loss(model(images), counts)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    images, counts = examples(300)
    with torch.no_grad():
        prediction = model(images)
    assert (prediction.probabilities.argmax(dim=1) == counts).float().mean() > 0.8


def test_the_state_dict_loads_into_a_model_with_another_number_of_slots():
    """The state dict holds the modules' parameters, and not the compiled program."""
    torch.manual_seed(0)
    model = slot_attention()
    state = model.state_dict()
    assert state
    assert not any(key.startswith("reasoner.") for key in state)

    torch.manual_seed(1)
    other = slot_attention(outputs=sums(9), n_slots=4)
    other.load_state_dict(state)
    for (name, parameter), loaded in zip(
        model.named_parameters(), other.parameters(), strict=True
    ):
        torch.testing.assert_close(parameter, loaded, msg=name)


def test_another_program_shares_the_modules():
    model = slot_attention()
    other = model.with_program(outputs=["addition(image,0)"])
    assert other.encoder is model.encoder
    assert other.objectness is model.objectness
    assert other.networks["digit"] is model.networks["digit"]
    assert other.decoder is model.decoder
    assert other.outputs == (("addition", ("image",), ("0",)),)
    assert other.program == model.program
    assert other.n_slots == model.n_slots


def test_more_slots_extrapolate_to_more_objects():
    """Five slots sum up to 10, where three sum up to 6."""
    torch.manual_seed(0)
    model = slot_attention()
    wider = model.with_program(outputs=sums(11), n_slots=5)
    images = torch.randn(2, 1, 16, 16)
    with pytest.raises(ValueError, match="compiled for 5 slots"):
        wider(images)

    model.encoder.n_slots = 5
    probabilities = wider(images).probabilities
    assert probabilities.shape == (2, 11)
    assert probabilities.sum(dim=1).tolist() == pytest.approx([1.0, 1.0])


def test_a_network_the_program_names_must_be_given():
    with pytest.raises(ValueError, match=r"misses \['digit'\]"):
        DeepObjectLog(nn.Identity(), Feature(0), {}, ADDITION, sums(5), 2)


class Pairs(nn.Module):
    """Two probabilities a slot."""

    def forward(self, slots):
        return slots[:, :2]


@pytest.mark.parametrize(
    "model, images, match",
    [
        pytest.param(
            given_slots, (SLOTS, SLOTS), "takes 1 batches, not 2", id="images"
        ),
        pytest.param(
            lambda: given_slots(n_slots=3), (SLOTS,), "compiled for 3 slots", id="slots"
        ),
        pytest.param(
            lambda: DeepObjectLog(
                nn.Identity(),
                Pairs(),
                {"digit": Normalized(1, 4)},
                ADDITION,
                sums(5),
                2,
            ),
            (SLOTS,),
            "one probability a slot",
            id="objectness",
        ),
        pytest.param(
            lambda: DeepObjectLog(
                nn.Identity(), Feature(0), {"digit": Pairs()}, ADDITION, sums(5), 2
            ),
            (SLOTS,),
            "declares 3 values",
            id="values",
        ),
        pytest.param(
            lambda: given_slots(decoder=nn.Flatten()),
            (SLOTS,),
            "reconstructs images shaped",
            id="reconstruction",
        ),
    ],
)
def test_modules_giving_the_wrong_shapes_are_refused(model, images, match):
    with pytest.raises(ValueError, match=match):
        model()(*images)
