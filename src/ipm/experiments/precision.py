"""Local FP32 boundary and paired BF16 checks for matched residual edits."""

from contextlib import ExitStack, contextmanager

import numpy as np
import pandas as pd
import torch

from ipm.experiments.backend import blocks, forward, replace_hidden, residual_edit
from ipm.io import atomic, digest

from .geometry import cosine
from .inference import DOSES, FIRST, GRID, MODELS, checkpoint

ARMS = ("QR_FP16_BF16", "QR_FP16_FP32_EDGE")
POLICY = dict(
    arms=list(ARMS),
    parent=1,
    fold=1,
    band="middle",
    doses=list(DOSES),
    write="last_token",
    precision_boundary="next_block_input",
)


@contextmanager
def boundary(model, i, arm):
    """Keep B residual in float through the next block; attention/MLP remain BF16."""
    if arm not in ARMS or not 0 <= i < len(blocks(model)) - 1:
        raise ValueError("explicit arm and non-final layer required")
    src, dst = blocks(model)[i : i + 2]

    def cast(dtype):
        def change(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if dtype == torch.float32 and tensor.dtype != torch.bfloat16:
                raise ValueError("source not BF16")
            return replace_hidden(output, tensor.to(dtype))

        return change

    with ExitStack() as stack:
        if arm == ARMS[1]:
            stack.callback(src.register_forward_hook(cast(torch.float32)).remove)
            for mod in (dst.input_layernorm, dst.post_attention_layernorm, dst):
                stack.callback(mod.register_forward_hook(cast(torch.bfloat16)).remove)
        yield


def probe(model, inputs, answers, i, arm, sign, delta=None):
    received = []

    def capture(mod, args):
        x = args[0]
        if x.dtype != (torch.bfloat16 if arm == ARMS[0] else torch.float32):
            raise ValueError("unexpected next-block input precision")
        received.append(x[0, -1].detach().float().cpu().clone())

    info = {}
    with boundary(model, i, arm), ExitStack() as stack:
        stack.callback(blocks(model)[i + 1].register_forward_pre_hook(capture).remove)
        if delta is not None:
            stack.enter_context(residual_edit(blocks(model)[i], delta, audit=info))
        z, _ = forward(model, inputs, [], answers)
        if len(received) != 1 or not torch.isfinite(received[0]).all():
            raise ValueError("missing or invalid next-block observation")
    return float(sign * (z[0, 0] - z[0, 1])), received[0], info


def paired(model, inputs, answers, i, bank, sign, factor, expected, original):
    if (
        set(bank) != {"full", "readable", "orthogonal"}
        or sign not in (-1, 1)
        or factor not in (-1, 1)
        or model.training
        or inputs["input_ids"].shape[0] != 1
    ):
        raise ValueError("requires one aligned evaluation input")
    rows = []
    for arm in ARMS:
        baseline, base, _ = probe(model, inputs, answers, i, arm, sign)
        if not torch.equal(base, torch.as_tensor(expected)) or (
            arm == ARMS[0] and original != baseline
        ):
            raise ValueError("baseline drift")
        for dose in DOSES:
            requested, actual = {}, {}
            batch = []
            for name in ("full", "readable", "orthogonal"):
                delta = torch.as_tensor(bank[name], dtype=torch.float32) * (factor * dose)
                value, y, info = probe(model, inputs, answers, i, arm, sign, delta)
                change = y - base
                n = float(delta.norm())
                m = float(change.double().norm())
                if not np.isclose(info["edit_norm"][0], m, rtol=1e-5, atol=1e-8):
                    raise ValueError("downstream drift")
                if dose == 0 and (m or abs(value - baseline) > 1e-6):
                    raise ValueError("zero dose")
                if dose and (not n or not m):
                    raise ValueError("vanishing update")
                requested[name], actual[name] = delta, change
                cos = cosine(delta, change)
                batch.append(
                    dict(
                        arm=arm,
                        precision="bf16" if arm == ARMS[0] else "fp32",
                        dose=dose,
                        component=name,
                        x=dose * factor,
                        baseline=baseline,
                        edited=value,
                        E=value - baseline,
                        requested=n,
                        realized=m,
                        cos=cos,
                        angle_deg=np.degrees(np.arccos(cos)) if cos is not None else None,
                        loss_fraction=float((change[delta != 0] == 0).float().mean())
                        if n
                        else None,
                    )
                )
            for kind, vectors in (("requested", requested), ("realized", actual)):
                a, b = vectors["readable"], vectors["orthogonal"]
                left, right = (
                    float(t.norm()) if kind == "requested" else float(t.double().norm())
                    for t in (a, b)
                )
                mismatch = abs(left - right) / max(left, right) if dose else None
                if kind == "requested" and dose and mismatch > 1e-5:
                    raise ValueError("G09 pre-write mismatch")
                for row in batch:
                    row[kind + "_mismatch"] = mismatch
                    row[kind + "_cross_cosine"] = cosine(a, b)
            rows.extend(batch)
    return pd.DataFrame(rows)


def compare(model, key, frame, banks, answers, cache, identity, device, dst):
    if set(frame.split) != {"D"} or set(frame.model) != {key} or key not in MODELS[:2]:
        raise PermissionError("D only")
    i = GRID[key][2]
    s = frame[
        (frame["set"] == "Core")
        & (
            (frame.type == "neutral")
            | (
                (frame.trait == frame.target)
                & (frame.type == "primary")
                & (frame.bank == "A")
                & frame.facet.isin(FIRST)
                & (frame.format == "system")
            )
        )
    ]
    if len(s) != 30 or set(s.task) != {"T" + str(k) for k in range(1, 6)} or set(s.order) != {0, 1}:
        raise ValueError("paired D denominator")
    fragments = []
    for (task, parent, order), g in s.groupby(["task", "parent", "order"]):
        if (
            not str(parent).endswith("-001")
            or len(g) != 3
            or set(g.pole) != {"high", "low", "none"}
            or g.sign.nunique() != 1
        ):
            raise ValueError("unaligned controls")
        for mode, pole, factor in [("removal", "high", -1), ("transfer", "none", 1)]:
            r = g[g.pole == pole].iloc[0]
            bank = banks[r.target, i, "original"]
            ids = [int(x) for x in r.ids]
            meta = dict(
                model=key,
                layer=i,
                parent=parent,
                task=task,
                order=int(order),
                mode=mode,
                prompt=r.prompt,
                trait=r.target,
                sign=int(r.sign),
                method=POLICY,
                ids=ids,
                answers=list(answers),
                baseline=float(r.Y),
                state=digest(r["h" + str(i)].tolist()),
                bank=digest({k: v.tolist() for k, v in bank.items()}),
            )

            def execute(_):
                x = torch.tensor([ids], device=device)
                inputs = dict(input_ids=x, attention_mask=torch.ones_like(x))
                return paired(
                    model,
                    inputs,
                    answers,
                    i,
                    bank,
                    int(r.sign),
                    factor,
                    r["h" + str(i)],
                    float(r.Y),
                )

            part = checkpoint(cache, [identity, "paired-edge-v1"], [meta], execute)
            fragments.append(
                part.assign(
                    model=key,
                    parent=parent,
                    order=int(order),
                    mode=mode,
                    layer=i,
                    task=task,
                    trait=r.target,
                    input_digest=digest(meta),
                )
            )
    f = pd.concat(fragments, ignore_index=True)
    by = ["input_digest", "component", "dose"]
    if len(f) != 840 or f.duplicated(by + ["arm"]).any() or f.input_digest.nunique() != 20:
        raise ValueError("incomplete precision comparison")
    pairs = f[(f.component == "readable") & (f.dose != 0)]
    for arm in ARMS:
        if len(pairs[pairs.arm == arm]) != 120:
            raise ValueError("pair coverage")
    a, b = [f[f.arm == x].set_index(by).sort_index() for x in ARMS]
    if not a.index.equals(b.index) or not a.requested.equals(b.requested):
        raise ValueError("unmatched requests")
    diff = a[["model", "parent", "order", "mode", "task", "layer", "trait"]].copy()
    for col in [
        "baseline",
        "edited",
        "E",
        "realized",
        "angle_deg",
        "realized_mismatch",
        "realized_cross_cosine",
    ]:
        diff[col + "_B_minus_A"] = b[col] - a[col]
    diff.reset_index().to_csv(dst / "same-input.csv", index=False)
    f.to_parquet(dst / "precision.parquet", index=False)
    atomic(
        dst / "precision.json",
        dict(
            policy=POLICY,
            model=key,
            rows=len(f),
            scientific_inference=False,
            zero=int((f.dose == 0).sum()),
            pairs_per_arm=120,
            post_failures={
                x: int((pairs[pairs.arm == x].realized_mismatch > 1e-5).sum()) for x in ARMS
            },
        ),
    )
    return f
