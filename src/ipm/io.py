"""File identity, resumable shards and tensor operations used by the offline workflow."""

import hashlib
import json
import os
import uuid
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name == "nt":
            return
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def equal_norm_components(direction, basis, target_norm=1.0):
    j = basis @ (basis.T @ direction)
    o = direction - j
    if min(j.norm(), o.norm()) < 1e-9:
        raise ValueError("degenerate component")
    return target_norm * j / j.norm(), target_norm * o / o.norm()


def selected_unembed(wrapper, transported, token_ids):
    import torch

    head = wrapper._lm_head
    norm = next(
        (
            getattr(wrapper, k)
            for k in ("_final_norm", "final_norm", "_norm", "norm")
            if callable(getattr(wrapper, k, None))
        ),
        None,
    )
    if norm is None:
        raise AttributeError("verify pinned wrapper final normalization")
    z = norm(transported.to(head.weight)).reshape(-1)
    bias = None if head.bias is None else head.bias[token_ids]
    return torch.nn.functional.linear(z, head.weight[token_ids], bias).detach().float().cpu()


def write_parquet_atomic(path, records):
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex)
    pd.DataFrame(records).to_parquet(tmp, index=False)
    os.replace(tmp, path)
