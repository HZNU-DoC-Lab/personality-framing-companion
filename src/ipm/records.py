"""Index existing authorised measurement outputs using their producer receipts."""

import argparse
import json
from pathlib import Path

from ipm.io import file_digest, read


def required_records():
    for i in range(4):
        yield f"M1D{i}/behavior.parquet"
        yield f"M234{i}/behavior.parquet"
        if i < 3:
            yield f"M1L{i}/standard.parquet"
            yield f"M5L{i}/standard.parquet"
        if i != 2:
            yield f"M5G{i}/gradient.parquet"
        if i < 2:
            yield f"M5G{i}/validation.parquet"
            yield f"M6E{i}/common.parquet"
    for stage in ("M6E0", "M6E1", "M6F0", "M6F1", "M8B0"):
        for i in range(8):
            yield f"{stage}/shard-{i:03}-of-008.parquet"


def index(root, registration):
    files, receipts = {}, {}
    for item in required_records():
        key, sub = item.split("/")
        path = (root / item).resolve()
        receipt = (root / key / "receipt.json").resolve()
        if not (path.is_relative_to(root) and receipt.is_relative_to(root)):
            raise ValueError("Record outside authorised directory")
        r = read(receipt)
        if not r or r["stage"] != key or r["files"].get(sub) != file_digest(path):
            raise ValueError("Missing or changed producer record: " + item)
        files[item] = r["files"][sub]
        receipts[key] = file_digest(receipt)
    return dict(registration=registration, files=files, receipts=receipts)


def main():
    from ipm.workflow import external

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--registration", required=True)
    args = parser.parse_args()
    root = external(args.inputs)
    data = index(root, args.registration)
    with (root / "refit.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
    print(len(data["files"]), "measurement records verified")
