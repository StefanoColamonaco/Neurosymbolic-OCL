"""An end-to-end run of the experiment scripts, on a small fake MultiMNIST."""

import json
import sys

from data import multimnist
from experiments import evaluate
from experiments import train

from .test_data import fake_mnist


def test_train_then_evaluate_with_more_slots(tmp_path, monkeypatch, capsys):
    data, run = tmp_path / "data", tmp_path / "run"
    multimnist.generate(
        "compositional", data, fake_mnist(600, 0), fake_mnist(100, 1), 8, 4
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "multimnist",
            "--data",
            str(data),
            "--output",
            str(run),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ],
    )
    train.main()
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(log) == 1 and 0 <= log[0]["val_task"] <= 1
    assert (run / "model.pt").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "multimnist",
            "--data",
            str(data),
            "--checkpoint",
            str(run / "model.pt"),
            "--split",
            "test_4",
            "--slots",
            "4",
            "--device",
            "cpu",
        ],
    )
    capsys.readouterr()
    evaluate.main()
    result = json.loads(capsys.readouterr().out)
    assert result["split"] == "test_4" and result["slots"] == 4
    assert all(0 <= result[metric] <= 1 for metric in ("task", "count", "concepts"))
