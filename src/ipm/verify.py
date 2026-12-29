"""Verify every tracked distribution file before loading any study data."""

import csv
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify():
    seen = set()
    with (ROOT / "MANIFEST.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["path"]
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or name in seen:
                raise ValueError(name)
            seen.add(name)
            data = path.read_bytes()
            if len(data) != int(row["bytes"]) or sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Checksum mismatch for " + name)
    if (
        not {"run.py", "ipm/visualization/figures.py", "data/aggregates/edits.csv", "README.md"}
        <= seen
    ):
        raise ValueError("Missing core files")
    print(len(seen), "file checksums verified")
