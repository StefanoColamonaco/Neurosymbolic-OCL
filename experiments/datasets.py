"""The splits of the generated datasets, as PyTorch datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.poker_rules import RANKS

from .tasks import HANDS


#: The most objects an image of a generated dataset shows.
MAX_OBJECTS = 5


class Scenes(Dataset):
    """A split of a generated dataset: images, their labels and their objects.

    An example is the image, resized and scaled to ``[-1, 1]``, shaped
    ``(channels, resolution, resolution)``; its label, the position of its output
    among the task's outputs; and its objects, the digits or the ranks (0 for
    ten to 4 for ace) of what it shows, padded with -1 to :data:`MAX_OBJECTS`.
    The objects are for evaluation only: the model learns from the labels.
    """

    def __init__(self, split: Path, task: str, resolution: int = 128):
        """Read the split in the directory ``split`` of the dataset of ``task``.

        Args:
            split: The directory of the split, holding its ``metadata.json``.
            task: ``multimnist`` or ``poker_rules``.
            resolution: The height and width of an image.

        Raises:
            ValueError: If ``task`` is neither.
        """
        if task not in {"multimnist", "poker_rules"}:
            raise ValueError(f"The task is multimnist or poker_rules, not {task}.")
        self.split = Path(split)
        self.task = task
        self.resolution = resolution
        self.items = json.loads((self.split / "metadata.json").read_text())

    def __len__(self) -> int:
        """The number of examples."""
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        """The image, label and objects of the example ``index``."""
        item = self.items[index]
        mode = "L" if self.task == "multimnist" else "RGB"
        image = Image.open(self.split / item["file"]).convert(mode)
        image = image.resize(
            (self.resolution, self.resolution), Image.Resampling.BILINEAR
        )
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)
        pixels = pixels.unsqueeze(0) if pixels.dim() == 2 else pixels.permute(2, 0, 1)
        if self.task == "multimnist":
            objects = list(item["digits"])
            label = sum(objects)
        else:
            objects = [RANKS.index(card) for card in item["cards"]]
            label = HANDS.index(item["hand"])
        padded = torch.full((MAX_OBJECTS,), -1, dtype=torch.long)
        padded[: len(objects)] = torch.tensor(objects, dtype=torch.long)
        return 2 * pixels - 1, label, padded
