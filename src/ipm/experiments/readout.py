"""Registered Qwen readout. Use the HF wrapper before selecting any output rows."""

import numpy as np
import pandas as pd
import torch

from ipm.io import atomic, digest

TOLERANCE = 0.02


def full(wrapper, x, ids):
    y = wrapper.unembed(x)
    if y.ndim != 1 or y.dtype != wrapper._lm_head.weight.dtype:
        raise ValueError("unexpected unembed output")
    return y.index_select(0, ids).float().cpu()


def reference(wrapper, x, ids):
    """Separate RMSNorm implementation and full matrix-vector product, no HF calls."""
    head = wrapper._lm_head
    norm = wrapper._final_norm
    if head.bias is not None or wrapper._logit_softcap is not None:
        raise ValueError("unregistered output transform")
    a = x.to(head.weight).float()
    z = (
        a * torch.rsqrt(a.square().mean(-1, keepdim=True) + norm.eps) * (1 + norm.weight.float())
    ).to(head.weight)
    return torch.mv(head.weight, z).float().cpu()[ids.cpu()]


def check(wrapper, x, ids, actual, info, path):
    from ipm.io import selected_unembed

    independent = reference(wrapper, x, ids)
    legacy = selected_unembed(wrapper, x, ids.tolist())
    for name, other in [("legacy", legacy), ("reference", independent)]:
        e = (other - actual).detach().abs().numpy()
        pos = int(e.argmax())
        info[name] = dict(
            max=float(e[pos]),
            mean=float(e.mean()),
            p99=float(np.quantile(e, 0.99)),
            position=pos,
            vocab_id=int(ids[pos]),
            over=int((e > TOLERANCE).sum()),
        )
        if not np.isfinite(e).all() or (name == "reference" and e[pos] > TOLERANCE):
            atomic(path, info)
            raise ValueError(f"full/reference mismatch: {info}")


def readout(frame, lens, wrapper, layers, vocab, dst):
    audit = []

    ids = vocab["ids"]
    groups = vocab["groups"]
    if len(ids) != 2000 or len(set(ids)) != 2000:
        raise ValueError("vocabulary")
    ids = ids + vocab["anchor_ids"]
    weight = wrapper._lm_head.weight
    if not len(frame) or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= weight.shape[0]:
        raise ValueError("empty frame or invalid output ids")
    index = torch.tensor(ids, device=weight.device, dtype=torch.long)
    meta = dict(
        model=str(frame.model.iloc[0]),
        method="full-head then select / explicit RMSNorm+mv",
        ids=digest(ids),
        dimension=list(weight.shape),
        dtype=str(weight.dtype),
        device=str(weight.device),
        autocast=torch.is_autocast_enabled(),
    )
    sample = set(np.linspace(0, len(frame) - 1, min(len(frame), 9), dtype=int))
    checked = {}
    records = []
    with torch.no_grad():
        for i in layers:
            if i not in lens.jacobians:
                raise ValueError(f"missing lens {i}")
            for n, r in enumerate(frame.to_dict("records")):
                h = torch.tensor(r["h" + str(i)])
                j = lens.transport(h.to(lens.jacobians[i].dtype), i)
                v, raw = full(wrapper, j, index), full(wrapper, h, index)
                if n in sample:
                    for mode, x, y in [("transported", j, v), ("direct", h, raw)]:
                        info = dict(meta, layer=int(i), row=n, route=mode)
                        check(wrapper, x, index, y, info, dst / "lens-failure.json")
                        audit.append(info)
                        checked[i] = max(checked.get(i, 0.0), info["reference"]["max"])
                if not torch.isfinite(v).all() or not torch.isfinite(raw).all():
                    atomic(
                        dst / "lens-failure.json",
                        dict(meta, layer=int(i), row=n, reason="nonfinite"),
                    )
                    raise ValueError("nonfinite readout")
                z = {
                    k: r[k]
                    for k in (
                        "model",
                        "parent",
                        "item",
                        "order",
                        "prompt",
                        "type",
                        "bank",
                        "pole",
                        "trait",
                        "target",
                        "task",
                        "set",
                        "condition",
                        "detail",
                        "facet",
                        "format",
                        "split",
                    )
                }
                z.update(layer=i, residual=float(h.mean()), vocabulary=v[:2000].numpy())
                for group, pair in groups.items():
                    a, b = pair
                    if not 3 <= len(a) <= 4 or len(a) != len(b) or set(a) & set(b):
                        raise ValueError("anchors")
                    for prefix, values in [("", v), ("direct", raw)]:
                        diff = values[a] - values[b]
                        z[prefix + group] = float(diff.mean())
                        if prefix == "":
                            z["omit" + group] = ((diff.sum() - diff) / (len(a) - 1)).numpy()
                records.append(z)
    atomic(dst / "lens-check.json", checked)
    atomic(dst / "lens-diagnostics.json", audit)
    return pd.DataFrame(records)
