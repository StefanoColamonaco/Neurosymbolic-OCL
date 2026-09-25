"""MultiMNIST addition: images of up to three MNIST digits, labeled by their sum.

The paper's MultiMNIST-Addition (Section 5.1, Appendix B.3) places MNIST digits at
random, non-overlapping positions on a 128×128 canvas, and labels each image
with their sum only; the digits are kept for evaluating concepts. Each image
holds a number of digits drawn uniformly from its split's, each digit drawn
uniformly from 0-9, so that every digit appears as often.

Two settings, each a directory of splits:

- ``compositional``: images of 0 to 3 digits, for compositional generalization.
  A quarter of the compositions of two or three digits (their multisets) appear
  only in ``test_ood``, and every sum of theirs appears in training. ``test_4``
  and ``test_5`` hold images of 4 and 5 digits, for extrapolation.
- ``interpolation``: images of 0, 1 or 3 digits, and ``test_2``, of 2 digits.

Training and validation images use MNIST's training digits, the test splits its
test digits. Every split is a directory of PNG images and a ``metadata.json``
listing, for each image, its digits and their boxes.

Usage::

    python -m data.multimnist --setting compositional --output datasets/multimnist/compositional
"""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Collection
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from .metadata import write_info
from .metadata import write_items


#: The side of a canvas, in pixels.
SIZE = 128
#: The side of an MNIST digit, in pixels.
DIGIT = 28
#: How far apart two digits are, in a direction, in digit sides.
SEPARATION = 1.5
#: The fraction of the compositions of two or three digits held out for ``test_ood``.
HELD_OUT = 0.25


def compositions(sizes: Collection[int]) -> list[tuple[int, ...]]:
    """Every multiset of digits of one of ``sizes``, as a sorted tuple."""
    return [
        combination
        for size in sorted(sizes)
        for combination in itertools.combinations_with_replacement(range(10), size)
    ]


def hold_out(
    rng: np.random.Generator, fraction: float = HELD_OUT
) -> tuple[set[tuple[int, ...]], set[tuple[int, ...]]]:
    """Split the compositions of 0 to 3 digits into seen and held-out ones.

    ``fraction`` of the compositions of two or three digits are held out, except
    those whose sum no seen composition reaches, which stay seen; every
    composition of fewer digits is seen.

    Returns:
        The seen compositions, and the held-out ones.
    """
    candidates = compositions({2, 3})
    order = rng.permutation(len(candidates))
    held = {candidates[i] for i in order[: round(fraction * len(candidates))]}
    seen = set(compositions({0, 1, 2, 3})) - held
    for composition in sorted(held):
        if not any(sum(other) == sum(composition) for other in seen):
            held.discard(composition)
            seen.add(composition)
    return seen, held


def scene(
    digits: Sequence[int],
    images: np.ndarray,
    pools: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[list[int]]]:
    """A canvas showing an MNIST image of each of ``digits``.

    Args:
        digits: The digits to draw.
        images: MNIST images, shaped ``(n, 28, 28)``.
        pools: For each digit, the indices of its images in ``images``.
        rng: The random generator.

    Returns:
        The canvas, shaped ``(128, 128)``, and the box of each digit, ``[top,
        left, height, width]``, in the order of ``digits``.
    """
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    corners = _corners(len(digits), rng)
    for digit, (top, left) in zip(digits, corners, strict=True):
        image = images[rng.choice(pools[digit])]
        region = canvas[top : top + DIGIT, left : left + DIGIT]
        np.maximum(region, image, out=region)
    return canvas, [[top, left, DIGIT, DIGIT] for top, left in corners]


def _corners(n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """``n`` top-left corners of digits far enough apart that no two overlap."""
    gap = SEPARATION * DIGIT
    while True:
        corners: list[tuple[int, int]] = []
        for _ in range(100 * n):
            top, left = (int(v) for v in rng.integers(0, SIZE - DIGIT + 1, size=2))
            if all(abs(top - t) >= gap or abs(left - u) >= gap for t, u in corners):
                corners.append((top, left))
                if len(corners) == n:
                    return corners
        if n == 0:
            return corners


def write_split(
    path: Path,
    size: int,
    counts: Sequence[int],
    images: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    compositions_allowed: Collection[tuple[int, ...]] | None = None,
) -> None:
    """Write ``size`` images of a split to ``path``, with their ``metadata.json``.

    Args:
        path: The directory of the split.
        size: The number of images.
        counts: The numbers of digits an image may have, each as likely.
        images: MNIST images, shaped ``(n, 28, 28)``.
        labels: Their digits, shaped ``(n,)``.
        rng: The random generator.
        compositions_allowed: If given, the compositions an image may show;
            digits are drawn again until they form one.
    """
    path.mkdir(parents=True, exist_ok=True)
    pools = [np.flatnonzero(labels == digit) for digit in range(10)]
    metadata = []
    for index in range(size):
        count = int(rng.choice(counts))
        digits = [int(d) for d in rng.integers(0, 10, size=count)]
        while (
            compositions_allowed is not None
            and tuple(sorted(digits)) not in compositions_allowed
        ):
            digits = [int(d) for d in rng.integers(0, 10, size=count)]
        canvas, boxes = scene(digits, images, pools, rng)
        name = f"{index:05d}.png"
        Image.fromarray(canvas).save(path / name)
        metadata.append({"file": name, "digits": digits, "boxes": boxes})
    write_items(path / "metadata.json", metadata)


def generate(
    setting: str,
    output: Path,
    train: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
    train_size: int = 30_000,
    test_size: int = 3_000,
    seed: int = 0,
) -> None:
    """Write the splits of ``setting`` to ``output``.

    Args:
        setting: ``compositional`` or ``interpolation``.
        output: The directory of the dataset.
        train: MNIST's training images and digits; the last sixth of them are
            the validation images'.
        test: MNIST's test images and digits.
        train_size: The number of training images.
        test_size: The number of images of the validation split and of each test
            split.
        seed: The seed of the random generator.

    Raises:
        ValueError: If ``setting`` is neither.
    """
    rng = np.random.default_rng(seed)
    images, labels = train
    validation = len(images) - len(images) // 6
    sources = {
        "train": (images[:validation], labels[:validation]),
        "val": (images[validation:], labels[validation:]),
    }
    info: dict = {"setting": setting, "seed": seed}
    if setting == "compositional":
        seen, held = hold_out(rng)
        splits = {
            "train": ((0, 1, 2, 3), seen),
            "val": ((0, 1, 2, 3), seen),
            "test": ((0, 1, 2, 3), seen),
            "test_ood": (tuple(sorted({len(c) for c in held})), held),
            "test_4": ((4,), None),
            "test_5": ((5,), None),
        }
        info["held_out"] = sorted(held)
    elif setting == "interpolation":
        splits = {
            "train": ((0, 1, 3), None),
            "val": ((0, 1, 3), None),
            "test": ((0, 1, 3), None),
            "test_2": ((2,), None),
        }
    else:
        raise ValueError(
            f"The setting is compositional or interpolation, not {setting}."
        )
    for name, (counts, allowed) in splits.items():
        size = train_size if name == "train" else test_size
        write_split(output / name, size, counts, *sources.get(name, test), rng, allowed)
        info[name] = {"images": size, "digits": list(counts)}
    write_info(output / "info.json", info)


def load_mnist(root: Path, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """MNIST's training or test images and digits, downloaded to ``root`` if needed."""
    from torchvision.datasets import MNIST

    mnist = MNIST(str(root), train=train, download=True)
    return mnist.data.numpy(), mnist.targets.numpy()


def main() -> None:
    """Generate a setting of MultiMNIST addition from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--setting", choices=("compositional", "interpolation"), required=True
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="the dataset's directory"
    )
    parser.add_argument(
        "--mnist",
        type=Path,
        default=Path("datasets/mnist"),
        help="where MNIST is, or goes",
    )
    parser.add_argument("--train-size", type=int, default=30_000)
    parser.add_argument(
        "--test-size",
        type=int,
        default=3_000,
        help="images of validation and each test split",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        args.setting,
        args.output,
        load_mnist(args.mnist, train=True),
        load_mnist(args.mnist, train=False),
        args.train_size,
        args.test_size,
        args.seed,
    )


if __name__ == "__main__":
    main()
