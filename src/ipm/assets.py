"""Validate just the distributed inputs of a calculation or figure."""

import csv
from pathlib import Path

from ipm.io import file_digest

ROOT = Path(__file__).resolve().parents[1]


def asset(relative):
    name = Path(relative).as_posix()
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Path outside distribution")
    with (ROOT / "MANIFEST.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["path"] == name]
    if (
        len(rows) != 1
        or path.stat().st_size != int(rows[0]["bytes"])
        or file_digest(path) != rows[0]["sha256"]
    ):
        raise ValueError("Distribution input mismatch: " + name)
    return path
