"""Centre the unembedding, decompose the shift and round-trip through FP16."""

import torch

from ipm.io import equal_norm_components, file_digest

PROFILE = "author-qr-fp16-bf16-v1"


def author_bank(path, key, high, low, jac, weights):
    hi, lo, j, w = [
        torch.as_tensor(a, dtype=torch.float32, device="cpu") for a in (high, low, jac, weights)
    ]
    if hi.shape != lo.shape or hi.ndim != 2:
        raise ValueError("unpaired activations")
    matrix = hi - lo
    v = matrix.mean(dim=0)
    mag = torch.linalg.vector_norm(v)
    if not torch.isfinite(mag) or mag <= 0:
        raise ValueError("degenerate direction")
    unit = v / mag
    w = w - w.mean(dim=0, keepdim=True)
    q, _ = torch.linalg.qr(j.T @ w.T, mode="reduced")
    if not torch.isfinite(q).all():
        raise ValueError("invalid basis")
    payload = {
        "directions": {key: unit.half()},
        "bases": {key: q.half()},
        "magnitudes": {key: float(mag)},
    }
    torch.save(payload, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    for field in ("directions", "bases"):
        x = loaded[field][key]
        if x.dtype != torch.float16 or not torch.equal(x, payload[field][key]):
            raise ValueError("FP16 round trip")
    empirical = loaded["magnitudes"][key]
    if empirical != float(mag):
        raise ValueError("magnitude changed")
    direction = loaded["directions"][key].float()
    basis = loaded["bases"][key].float()
    readable, orthogonal = equal_norm_components(direction, basis, target_norm=1.0)
    full = direction / torch.linalg.vector_norm(direction)
    bank = {
        name: (empirical * value).numpy()
        for name, value in (("full", full), ("readable", readable), ("orthogonal", orthogonal))
    }
    qc = dict(
        profile=PROFILE,
        qr_columns=q.shape[1],
        magnitude=empirical,
        stored="float16",
        reloaded="float32",
        payload_sha256=file_digest(path),
        split_half_cosine=float(
            torch.nn.functional.cosine_similarity(matrix[::2].mean(0), matrix[1::2].mean(0), dim=0)
        ),
    )
    return bank, qc
