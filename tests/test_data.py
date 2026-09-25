"""Tests for the dataset generators and readers, on fake MNIST digits and cards."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from data import multimnist
from data import poker_rules
from experiments.datasets import MAX_OBJECTS
from experiments.datasets import Scenes
from experiments.tasks import HANDS


def fake_mnist(n, seed):
    """``n`` fake MNIST images and their digits, each image a block of its digit's brightness."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 10
    images = rng.integers(0, 30, size=(n, 28, 28), dtype=np.uint8)
    images[:, 4:24, 8:20] = (50 + 20 * labels)[:, None, None]
    return images, labels


def fake_cards(path):
    """A directory like the Cards Image Dataset's, with one picture per card of hearts."""
    rng = np.random.default_rng(0)
    for rank in poker_rules.RANKS:
        folder = path / f"{rank.title()} of Hearts"
        folder.mkdir(parents=True)
        pixels = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / "001.jpg")
    return path


def metadata(path):
    return json.loads((path / "metadata.json").read_text())


def test_a_quarter_of_the_longer_compositions_are_held_out():
    seen, held = multimnist.hold_out(np.random.default_rng(0))
    everything = set(multimnist.compositions({0, 1, 2, 3}))
    assert seen.isdisjoint(held) and seen | held == everything
    assert all(len(composition) >= 2 for composition in held)
    assert 60 <= len(held) <= round(multimnist.HELD_OUT * 275)
    assert {sum(c) for c in held} <= {sum(c) for c in seen}


def test_the_compositional_setting(tmp_path):
    multimnist.generate(
        "compositional",
        tmp_path,
        fake_mnist(600, 0),
        fake_mnist(100, 1),
        train_size=60,
        test_size=12,
        seed=0,
    )
    info = json.loads((tmp_path / "info.json").read_text())
    held = {tuple(c) for c in info["held_out"]}
    counts = {
        "train": {0, 1, 2, 3},
        "val": {0, 1, 2, 3},
        "test": {0, 1, 2, 3},
        "test_ood": {2, 3},
        "test_4": {4},
        "test_5": {5},
    }
    for split, allowed in counts.items():
        items = metadata(tmp_path / split)
        assert len(items) == (60 if split == "train" else 12)
        for item in items:
            composition = tuple(sorted(item["digits"]))
            assert len(composition) in allowed
            if split in {"train", "val", "test"}:
                assert composition not in held
            if split == "test_ood":
                assert composition in held
            image = Image.open(tmp_path / split / item["file"])
            assert image.size == (128, 128) and image.mode == "L"
            for i, (top, left, _, _) in enumerate(item["boxes"]):
                for other_top, other_left, _, _ in item["boxes"][:i]:
                    assert abs(top - other_top) >= 28 or abs(left - other_left) >= 28


def test_the_interpolation_setting(tmp_path):
    multimnist.generate(
        "interpolation", tmp_path, fake_mnist(600, 0), fake_mnist(100, 1), 30, 10
    )
    assert {len(item["digits"]) for item in metadata(tmp_path / "train")} <= {0, 1, 3}
    assert {len(item["digits"]) for item in metadata(tmp_path / "test_2")} == {2}


def test_a_multimnist_example_is_its_image_sum_and_digits(tmp_path):
    multimnist.generate(
        "interpolation", tmp_path, fake_mnist(600, 0), fake_mnist(100, 1), 20, 5
    )
    item = metadata(tmp_path / "train")[0]
    image, label, objects = Scenes(tmp_path / "train", "multimnist")[0]
    assert image.shape == (1, 128, 128)
    assert -1 <= float(image.min()) and float(image.max()) <= 1
    assert label == sum(item["digits"])
    assert objects.tolist() == item["digits"] + [-1] * (
        MAX_OBJECTS - len(item["digits"])
    )


def test_poker_rules(tmp_path):
    faces = poker_rules.load_faces(fake_cards(tmp_path / "cards"))
    assert [face.shape for face in faces] == [(48, 45, 3)] * 5
    poker_rules.generate(
        tmp_path / "poker", faces, poker_rules.felt(), train_size=10, test_size=6
    )
    for split, hands in poker_rules.SPLITS.items():
        items = metadata(tmp_path / "poker" / split)
        assert len(items) == (10 if split == "train" else 6)
        assert {item["hand"] for item in items} == set(hands)
        for item in items:
            assert len(item["cards"]) in hands[item["hand"]]
            assert len(item["boxes"]) == len(item["cards"])
            image = Image.open(tmp_path / "poker" / split / item["file"])
            assert image.size == (256, 256) and image.mode == "RGB"

    item = metadata(tmp_path / "poker" / "train")[0]
    image, label, objects = Scenes(tmp_path / "poker" / "train", "poker_rules")[0]
    assert image.shape == (3, 128, 128)
    assert label == HANDS.index(item["hand"])
    ranks = [poker_rules.RANKS.index(card) for card in item["cards"]]
    assert objects.tolist() == ranks + [-1] * (MAX_OBJECTS - len(ranks))


def test_a_poker_hand_needs_enough_cards():
    with pytest.raises(ValueError, match="no hand full_house of 4 cards"):
        poker_rules.hand("full_house", 4, np.random.default_rng(0))


def test_missing_cards_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="ten of hearts"):
        poker_rules.load_faces(tmp_path)


def test_scenes_of_an_unknown_task_are_refused(tmp_path):
    with pytest.raises(ValueError, match="multimnist or poker_rules"):
        Scenes(tmp_path, "clevr")


def test_the_felt_is_a_table():
    background = poker_rules.felt()
    assert background.shape == (256, 256, 3) and background.dtype == np.uint8
    assert torch.tensor(background[..., 1].mean()) > torch.tensor(
        background[..., 0].mean()
    )
