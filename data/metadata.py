"""Writing the metadata of a generated dataset, readable by people and programs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path


def write_items(path: Path, items: Sequence[dict]) -> None:
    """Write the items of a split to ``path`` as a JSON list, one item a line."""
    lines = ",\n".join(json.dumps(item) for item in items)
    path.write_text(f"[\n{lines}\n]\n" if items else "[]\n")


def write_info(path: Path, info: dict) -> None:
    """Write a dataset's description to ``path`` as indented JSON, lists of numbers inline."""
    text = json.dumps(info, indent=2)
    inline = re.sub(r"\[[\d\s,]*\]", lambda m: json.dumps(json.loads(m.group())), text)
    path.write_text(inline + "\n")
