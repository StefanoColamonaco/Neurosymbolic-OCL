"""Training DeepObjectLog on a generated dataset, from the labels of its images only.

The defaults are the paper's (Appendix B.2): an encoder binding with MESH, AdamW
with learning rate 1e-4 and weight decay 1e-4, batches of 64 and 400 epochs,
keeping the model with the best task accuracy on the validation split. The
learning rate is halved every 100 epochs (``--lr-step``).

Usage::

    python -m experiments.train multimnist --data datasets/multimnist/compositional --output runs/multimnist
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .datasets import Scenes
from .evaluate import evaluate
from .tasks import TASKS


def main() -> None:
    """Train a model from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument(
        "--data", type=Path, required=True, help="the dataset's directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="where the checkpoint and log go"
    )
    parser.add_argument(
        "--slots", type=int, help="slots per image; 3 for multimnist, 4 for poker_rules"
    )
    parser.add_argument(
        "--attention",
        choices=("mesh", "slot_attention"),
        default="mesh",
        help="what binds the features to slots",
    )
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--lr-step",
        type=int,
        default=100,
        help="epochs between halvings of the learning rate",
    )
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--prior-weight", type=float, default=0.0)
    parser.add_argument(
        "--max-batches", type=int, help="batches per epoch, for a quick run"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    task = TASKS[args.task]
    device = torch.device(args.device)
    model = task.model(args.slots, args.attention).to(device)
    train = DataLoader(
        Scenes(args.data / "train", args.task),
        args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    validation = DataLoader(
        Scenes(args.data / "val", args.task), args.batch_size, num_workers=args.workers
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=0.5
    )

    args.output.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for batch, (images, labels, _) in enumerate(train):
            if args.max_batches is not None and batch == args.max_batches:
                break
            prediction = model(images.to(device))
            loss = model.loss(
                prediction,
                labels.to(device),
                reconstruction_weight=args.reconstruction_weight,
                prior_weight=args.prior_weight,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        metrics = evaluate(model, validation, task.network, device)
        record = {
            "epoch": epoch,
            "loss": loss.item(),
            **{f"val_{k}": v for k, v in metrics.items()},
        }
        print(json.dumps(record), flush=True)
        with open(args.output / "log.jsonl", "a") as log:
            log.write(json.dumps(record) + "\n")
        if metrics["task"] > best:
            best = metrics["task"]
            checkpoint = {
                "task": args.task,
                "n_slots": model.n_slots,
                "attention": args.attention,
                "state_dict": model.state_dict(),
            }
            torch.save(checkpoint, args.output / "model.pt")


if __name__ == "__main__":
    main()
