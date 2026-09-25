"""PokerRules: images of one to five playing cards, labeled by their poker hand.

The paper's PokerRules (Section 5.1, Appendix B.3) lays cards of hearts, ten to
ace, along a horizontal line of a 256×256 table, with slight random offsets,
and labels each image with its hand only; the cards are kept for evaluating
concepts. Training shows five hands, and three test splits show others:

========================  ===============  ===============
split                     hands            cards
========================  ===============  ===============
``train``, ``val``,       nothing          1, 2, 3 or 4
``test``                  pair             2, 3 or 4
                          two pair         4
                          straight         4
                          poker            4
``test_three_of_a_kind``  three of a kind  3 or 4
``test_poker5``           poker            5
``test_full_house``       full house       5
========================  ===============  ===============

The hands of a split are equally frequent. The card images are taken from the
Cards Image Dataset (CC0), https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification/data: one per card, the first, in file order, of
its folder ``<rank> of hearts``. Every split is a directory of PNG images and a
``metadata.json`` listing, for each image, its hand, its cards from left to
right and their boxes.

Usage::

    python -m data.poker_rules --cards path/to/cards/train --output datasets/poker_rules
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from .metadata import write_info
from .metadata import write_items


#: The ranks of the cards, in order.
RANKS = ("ten", "jack", "queen", "king", "ace")
#: The side of an image, in pixels.
SIZE = 256
#: The width and height of a card, in pixels.
CARD = (45, 48)
#: The left edges of the cards of a hand of each size, before their offsets.
LEFT = {
    1: (128,),
    2: (64, 128),
    3: (36, 106, 178),
    4: (32, 85, 144, 192),
    5: (0, 51, 106, 153, 200),
}
#: The hands of each split, each with the numbers of cards it may have.
SPLITS: dict[str, dict[str, tuple[int, ...]]] = {
    **{
        split: {
            "nothing": (1, 2, 3, 4),
            "pair": (2, 3, 4),
            "two_pair": (4,),
            "straight": (4,),
            "poker": (4,),
        }
        for split in ("train", "val", "test")
    },
    "test_three_of_a_kind": {"three_of_a_kind": (3, 4)},
    "test_poker5": {"poker": (5,)},
    "test_full_house": {"full_house": (5,)},
}


def hand(name: str, n: int, rng: np.random.Generator) -> list[int]:
    """The ranks, as positions in :data:`RANKS`, of a random hand ``name`` of ``n`` cards.

    Raises:
        ValueError: If there is no such hand of ``n`` cards.
    """
    if name == "nothing" and 1 <= n <= 4:
        while True:
            ranks = sorted(
                int(r) for r in rng.choice(len(RANKS), size=n, replace=False)
            )
            if n < 4 or ranks[-1] - ranks[0] != 3:
                return _shuffled(ranks, rng)
    if name == "straight" and n == 4:
        start = int(rng.integers(0, 2))
        return _shuffled(list(range(start, start + 4)), rng)
    groups = {
        "pair": (2,),
        "two_pair": (2, 2),
        "three_of_a_kind": (3,),
        "full_house": (3, 2),
        "poker": (4,),
    }.get(name)
    singles = n - sum(groups or ())
    if groups is None or singles < 0 or len(groups) + singles > len(RANKS):
        raise ValueError(f"There is no hand {name} of {n} cards.")
    ranks = [
        int(r)
        for r in rng.choice(len(RANKS), size=len(groups) + singles, replace=False)
    ]
    multiples, others = ranks[: len(groups)], ranks[len(groups) :]
    cards = [
        rank for rank, size in zip(multiples, groups, strict=True) for _ in range(size)
    ]
    return _shuffled(cards + others, rng)


def _shuffled(cards: list[int], rng: np.random.Generator) -> list[int]:
    """``cards`` in a random order."""
    return [cards[i] for i in rng.permutation(len(cards))]


def table(
    cards: Sequence[int],
    faces: Sequence[np.ndarray],
    background: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[list[int]]]:
    """An image of ``cards`` laid on ``background`` from left to right.

    Args:
        cards: The ranks of the cards, as positions in :data:`RANKS`.
        faces: The picture of each rank, shaped ``(48, 45, 3)``.
        background: The table, shaped ``(256, 256, 3)``.
        rng: The random generator.

    Returns:
        The image, and the box of each card, ``[top, left, height, width]``.
    """
    image = background.copy()
    top = SIZE // 2 - 50 + int(rng.integers(-10, 6))
    width, height = CARD
    boxes = []
    for rank, left in zip(cards, LEFT[len(cards)], strict=True):
        left += int(rng.integers(0, 11)) if len(cards) > 1 else 0
        image[top : top + height, left : left + width] = faces[rank]
        boxes.append([top, left, height, width])
    return image, boxes


def write_split(
    path: Path,
    size: int,
    hands: Mapping[str, Sequence[int]],
    faces: Sequence[np.ndarray],
    background: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Write ``size`` images of a split to ``path``, with their ``metadata.json``."""
    path.mkdir(parents=True, exist_ok=True)
    metadata = []
    names = list(hands)
    for index in range(size):
        name = names[index % len(names)]
        cards = hand(name, int(rng.choice(hands[name])), rng)
        image, boxes = table(cards, faces, background, rng)
        file = f"{index:05d}.png"
        Image.fromarray(image).save(path / file)
        metadata.append(
            {
                "file": file,
                "hand": name,
                "cards": [RANKS[r] for r in cards],
                "boxes": boxes,
            }
        )
    write_items(path / "metadata.json", metadata)


def load_faces(cards: Path, suit: str = "hearts") -> list[np.ndarray]:
    """The picture of each rank of ``suit``, resized to a card, from the Cards Image Dataset.

    Args:
        cards: A directory holding a folder ``<rank> of <suit>`` for each rank,
            such as the dataset's ``train`` directory; its case does not matter.

    Raises:
        FileNotFoundError: If a rank has no folder, or its folder no picture.
    """
    folders = {
        folder.name.lower(): folder for folder in cards.iterdir() if folder.is_dir()
    }
    faces = []
    for rank in RANKS:
        folder = folders.get(f"{rank} of {suit}")
        pictures = sorted(
            p
            for p in (folder.iterdir() if folder else ())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not pictures:
            raise FileNotFoundError(
                f"{cards} has no folder '{rank} of {suit}' with a picture; point --cards at a "
                "directory of the Cards Image Dataset, such as its train directory."
            )
        face = (
            Image.open(pictures[0])
            .convert("RGB")
            .resize(CARD, Image.Resampling.BILINEAR)
        )
        faces.append(np.asarray(face))
    return faces


def felt(seed: int = 0) -> np.ndarray:
    """A green table, the background when no picture of one is given."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 6, size=(SIZE, SIZE, 1))
    return np.clip(np.array([39, 119, 74]) + noise, 0, 255).astype(np.uint8)


def generate(
    output: Path,
    faces: Sequence[np.ndarray],
    background: np.ndarray,
    train_size: int = 20_000,
    test_size: int = 2_000,
    seed: int = 42,
) -> None:
    """Write the splits of PokerRules to ``output``.

    Args:
        output: The directory of the dataset.
        faces: The picture of each rank, shaped ``(48, 45, 3)``.
        background: The table, shaped ``(256, 256, 3)``.
        train_size: The number of training images.
        test_size: The number of images of the validation split and of each test
            split.
        seed: The seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    for name, hands in SPLITS.items():
        size = train_size if name == "train" else test_size
        write_split(output / name, size, hands, faces, background, rng)
    info = {
        "seed": seed,
        "splits": {
            name: {
                "images": train_size if name == "train" else test_size,
                "hands": hands,
            }
            for name, hands in SPLITS.items()
        },
    }
    write_info(output / "info.json", info)


def main() -> None:
    """Generate PokerRules from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cards",
        type=Path,
        required=True,
        help="a directory of the Cards Image Dataset, such as its train directory",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="the dataset's directory"
    )
    parser.add_argument(
        "--background", type=Path, help="a picture of a table; a green felt by default"
    )
    parser.add_argument("--train-size", type=int, default=20_000)
    parser.add_argument(
        "--test-size",
        type=int,
        default=2_000,
        help="images of validation and each test split",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    background = (
        np.asarray(Image.open(args.background).convert("RGB").resize((SIZE, SIZE)))
        if args.background
        else felt()
    )
    generate(
        args.output,
        load_faces(args.cards),
        background,
        args.train_size,
        args.test_size,
        args.seed,
    )


if __name__ == "__main__":
    main()
