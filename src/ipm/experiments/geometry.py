"""Numerical checks for the reloaded intervention components."""

from io import BytesIO

import numpy as np
import torch

from ipm.io import equal_norm_components


def cosine(x, y):
    a, b = x.double(), y.double()
    if not a.norm() or not b.norm():
        return None
    return float(torch.clamp((a @ b) / (a.norm() * b.norm()), -1, 1))


def controlled_bank(pulled, direction, arm):
    """FP32 J.T @ centered_weights.T, raw high-low mean. Output includes magnitude."""
    if arm not in ("A", "B", "C", "D"):
        raise ValueError("explicit arm required")
    a, v = (torch.as_tensor(x, device="cpu") for x in (pulled, direction))
    if (
        a.ndim != 2
        or v.shape != (len(a),)
        or a.dtype != torch.float32
        or v.dtype != torch.float32
        or not torch.isfinite(a).all()
        or not torch.isfinite(v).all()
        or not v.norm()
    ):
        raise ValueError("finite FP32 basis input and nonzero direction required")
    u, s, _ = torch.linalg.svd(a, full_matrices=False)
    tol = s[0] * max(a.shape) * torch.finfo(torch.float32).eps
    rank = int((s > tol).sum())
    if not 0 < rank < len(v):
        raise ValueError("non-identifiable basis")
    qr, r = torch.linalg.qr(a, mode="reduced")
    q = u[:, :rank] if arm == "D" else qr
    mag = float(v.norm())
    unit = v / mag
    storage = torch.float32 if arm == "C" else torch.float16
    buf = BytesIO()
    saved = [x.to(storage) for x in (unit, q)]
    torch.save(saved, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True, map_location="cpu")
    if not all(x.dtype == storage and torch.equal(x, y) for x, y in zip(loaded, saved)):
        raise ValueError("storage roundtrip")
    d, b = [x.float() for x in loaded]
    j, o = equal_norm_components(d, b, target_norm=1.0)
    p = b @ (b.T @ d)
    q0 = q @ (q.T @ unit)
    bank = {
        k: (mag * x).numpy()
        for k, x in [("full", d / d.norm()), ("readable", j), ("orthogonal", o)]
    }

    def gram(x):
        return float((x.double().T @ x.double() - torch.eye(x.shape[1])).norm())

    qc = dict(
        arm=arm,
        algorithm="effective-SVD" if arm == "D" else "reduced-QR",
        storage=str(storage),
        write="FP32" if arm == "B" else "BF16",
        magnitude=mag,
        rank=rank,
        threshold=float(tol),
        singular=s.tolist(),
        columns=q.shape[1],
        qr_relative_reconstruction=float((qr @ r - a).norm() / a.norm()),
        centered_constraint_ratio=float(a.sum(1).norm() / a.norm()),
        unit_reload_norm=float(d.norm()),
        unit_reload_shift=float((unit - d).norm()),
        unit_reload_cosine=cosine(unit, d),
        basis_reload_shift=float((b - q).norm()),
        gram_fro_before=gram(q),
        gram_fro_after=gram(b),
        projection_shift=float((p - q0).norm()),
        projection_norm=float(p.norm()),
        complement_norm=float((d - p).norm()),
        cross_cosine_before=cosine(q0, unit - q0),
        cross_cosine_after=cosine(j, o),
        reconstruction=float((p + (d - p) - d).norm()),
        normalized={k: float(np.linalg.norm(x / mag)) for k, x in bank.items()},
    )
    return bank, qc
