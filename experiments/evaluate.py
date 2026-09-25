"""Evaluating a trained model on a split, possibly with more slots than in training.

The paper's metrics: task accuracy, the fraction of images whose label is the
most probable output; object-count accuracy, of images whose number of slots
with objectness above 0.5 is their number of objects; and concept accuracy, of
images whose objects and attributes the model gets exactly, as a multiset.

Usage::

    python -m experiments.evaluate multimnist --data datasets/multimnist/compositional \\
        --checkpoint runs/multimnist/model.pt --split test_ood
    python -m experiments.evaluate multimnist --data datasets/multimnist/compositional \\
        --checkpoint runs/multimnist/model.pt --split test_4 --slots 4
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deepobjectlog import DeepObjectLog
from deepobjectlog import Prediction

from .datasets import Scenes
from .tasks import TASKS


def score(
    prediction: Prediction,
    labels: torch.Tensor,
    objects: torch.Tensor,
    network: str,
    threshold: float = 0.5,
) -> Counter[str]:
    """How many examples of a batch the model gets right, by metric.

    Args:
        prediction: The model's prediction for the batch, of one image an example.
        labels: The label of each example, shaped ``(batch,)``.
        objects: The attribute value of each object of each example, padded with
            -1, shaped ``(batch, objects)``.
        network: The network of the attribute.
        threshold: The objectness above which a slot is an object.
    """
    found = prediction.objectness[:, 0] > threshold
    values = prediction.attributes[network][:, 0].argmax(dim=-1)
    real = objects >= 0
    concepts = sum(
        sorted(values[i][found[i]].tolist()) == sorted(objects[i][real[i]].tolist())
        for i in range(len(labels))
    )
    return Counter(
        task=int((prediction.probabilities.argmax(dim=1) == labels).sum()),
        count=int((found.sum(dim=1) == real.sum(dim=1)).sum()),
        concepts=int(concepts),
        examples=len(labels),
    )


def evaluate(
    model: DeepObjectLog, loader: DataLoader, network: str, device: torch.device
) -> dict[str, float]:
    """The task, object-count and concept accuracy of ``model`` on ``loader``."""
    model.eval()
    totals: Counter[str] = Counter()
    with torch.no_grad():
        for images, labels, objects in loader:
            prediction = model(images.to(device))
            totals += score(prediction, labels.to(device), objects.to(device), network)
    return {
        metric: totals[metric] / totals["examples"]
        for metric in ("task", "count", "concepts")
    }


def main() -> None:
    """Evaluate a checkpoint from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument(
        "--data", type=Path, required=True, help="the dataset's directory"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--slots", type=int, help="slots per image; the training ones by default"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    task = TASKS[args.task]
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = task.model(args.slots or checkpoint["n_slots"], checkpoint["attention"])
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(args.device)
    loader = DataLoader(Scenes(args.data / args.split, args.task), args.batch_size)
    metrics = evaluate(model.to(device), loader, task.network, device)
    print(json.dumps({"split": args.split, "slots": model.n_slots, **metrics}))


if __name__ == "__main__":
    main()
