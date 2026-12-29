"""Measure paired responses, readouts, derivatives and dose-dependent edits."""

import numpy as np
import pandas as pd
import torch

from ipm.design import DOSES, EXTRA, FIRST, GRID, GROUP, MODELS
from ipm.experiments.backend import blocks, forward, residual_edit, token_ids
from ipm.experiments.gradients import derivatives
from ipm.io import atomic, digest, file_digest, read
from ipm.statistics.inference import complete, finite, ridge

from .directions import PROFILE, author_bank
from .geometry import controlled_bank
from .materials import render

METHOD = dict(
    name=PROFILE,
    basis="reduced-qr-all",
    store="float16",
    write="bfloat16",
    normalize="each-component-after-reload",
    dose=list(DOSES),
    scale="empirical-fp32",
)


def checkpoint(cache, identity, rows, fn):
    from ipm.io import write_parquet_atomic

    key = digest([identity, rows])
    p = cache / (key + ".parquet")
    receipt = p.with_suffix(".json")
    if receipt.exists():
        if read(receipt) != dict(key=key, sha=file_digest(p)):
            raise ValueError("chunk corruption")
    else:
        f = fn(rows)
        if not len(f):
            raise ValueError("empty chunk")
        write_parquet_atomic(p, f)
        atomic(receipt, dict(key=key, sha=file_digest(p)))
    return pd.read_parquet(p)


def encode(tok, rows, base, device):
    strings = [render(tok, r, base) for r in rows]
    inputs = tok(
        strings, return_tensors="pt", padding=True, add_special_tokens=base, truncation=False
    )
    ids = token_ids(tok, [" A", " B"])
    for s in strings:
        bare = tok.encode(s, add_special_tokens=False)
        for k, v in ids.items():
            if tok.encode(s + k, add_special_tokens=False) != bare + [v]:
                raise ValueError("answer context")
    if inputs["input_ids"].shape[1] > 256:
        raise ValueError("length")
    return (
        strings,
        {k: inputs[k].to(device) for k in ("input_ids", "attention_mask")},
        list(ids.values()),
    )


def kind(r, split, key):
    if r["task"] == "M3":
        return "behavior"
    i = int(r["item"].split("-")[-1])
    if split == "D":
        return (
            "state"
            if r["type"] == "neutral"
            or (
                r["set"] == "Core"
                and r["type"] == "primary"
                and r["bank"] == "A"
                and not r["order"]
                and i <= 10
            )
            else "behavior"
        )
    if r["set"] != "Core" or 21 <= i <= 80:
        return "behavior"
    a = r["bank"] == "A" and r["type"] == "primary"
    if i <= 10 and key != MODELS[2] and (a or r["type"] == "neutral" and key in MODELS[:2]):
        return "gradient"
    if (
        a
        or r["bank"] == "A"
        and r["type"] in ("third_person", "lexical")
        or r["type"] == "neutral"
    ):
        return "state"
    return "behavior"


def measure(model, tok, rows, key, layers, mode, device):
    text, inputs, answers = encode(tok, rows, key == MODELS[2], device)
    sign = np.array([r["sign"] for r in rows])
    if mode == "gradient":
        capture = {}
        sy, g = derivatives(model, inputs, layers, answers, sign.tolist(), capture=capture)
        logit, states = capture["logits"], capture["states"]
    else:
        logit, states = forward(model, inputs, layers if mode != "behavior" else [], answers)
    y = sign * (logit[:, 0] - logit[:, 1]).numpy()
    if mode == "gradient" and not np.array_equal(y, sy.numpy()):
        raise ValueError("gradient baseline")
    out = []
    for j, r in enumerate(rows):
        ids = inputs["input_ids"][j][inputs["attention_mask"][j].bool()].cpu().tolist()
        row = dict(
            **r,
            model=key,
            input_bytes=text[j].encode(),
            ids=ids,
            logitA=float(logit[j, 0]),
            logitB=float(logit[j, 1]),
            Y=y[j],
        )
        for i, h in states.items():
            row["h" + str(i)] = h[j].numpy()
            if mode == "gradient":
                row["g" + str(i)] = g[i][j]
        out.append(row)
    return pd.DataFrame(out)


def collect(model, tok, bank, split, key, job, cache, identity, dst, *, roles=None):
    from .eligibility import routed_plan

    layers = GRID[key] + (EXTRA if key == MODELS[0] else ())
    if (
        len(blocks(model)) != GRID[key][-1] + 2
        or next(model.parameters()).dtype != torch.bfloat16
    ):
        raise ValueError("model architecture/precision")
    groups = {}
    for row in routed_plan(bank, split, roles):
        groups.setdefault(kind(row, split, key), []).append(row)
    allrows = []
    for mode, rows in groups.items():
        b = job["batch"] if mode == "behavior" else 1
        parts = []
        for j in range(0, len(rows), b):
            p = checkpoint(
                cache,
                [identity, job, key, mode, layers],
                rows[j : j + b],
                lambda x: measure(model, tok, x, key, layers, mode, "cuda:0"),
            )
            if set(p.model) != {key} or list(zip(p.item, p.order, p.prompt)) != [
                (v["item"], v["order"], v["prompt"]) for v in rows[j : j + b]
            ]:
                raise ValueError("cache mismatch")
            parts.append(p)
        f = pd.concat(parts, ignore_index=True)
        if mode != "behavior":
            f.to_parquet(dst / (mode + ".parquet"))
        allrows.append(f.drop(columns=[n for n in f if n[0] in "hg" and n[1:].isdigit()]))
    df = pd.concat(allrows, ignore_index=True)
    complete(df, ["item", "order", "prompt"])
    finite(df[["Y", "logitA", "logitB"]])
    df.to_parquet(dst / "behavior.parquet")
    return df


def build_banks(d, key, lens, weights, sets, layers, dst, regkey):
    result = {}
    for trait, f in d.query("type=='primary' and bank=='A' and order==0").groupby("trait"):
        keys = ["parent", "format", "facet"]
        h, low_row = [f[f.pole == s].set_index(keys).sort_index() for s in ("high", "low")]
        if not h.index.is_unique or not h.index.equals(low_row.index) or len(h) != 200:
            raise ValueError("induction pairs")
        # Match draft interleaving before the FP32 sum.
        order = sorted(
            range(len(h)),
            key=lambda j: (
                int(str(h.index[j][0]).split("-")[-1]),
                h.index[j][0],
                h.index[j][2] not in FIRST,
                h.index[j][1] != "system",
            ),
        )
        h, low_row = h.iloc[order], low_row.iloc[order]
        for i in layers:
            col = "h" + str(i)
            high, low = (np.stack(v[col]).astype("float32") for v in (h, low_row))
            J = lens.jacobians[i].float().cpu()
            w = weights[sets["A"]]
            name = f"{trait}-{i}"
            path = dst / (name + ".pt")
            a, q = author_bank(path, name, high, low, J.numpy(), w.numpy())
            v = torch.from_numpy(high - low).mean(0)
            pulled = {s: J.T @ (weights[ids] - weights[ids].mean(0)).T for s, ids in sets.items()}
            check, qc = controlled_bank(pulled["A"], v, "A")
            if any(not np.allclose(a[k], check[k], atol=1e-6) for k in a):
                raise ValueError("QR mismatch")
            if min(qc["projection_norm"], qc["complement_norm"]) < 1e-8:
                raise ValueError("component too small")
            result[trait, i, "original"] = a
            atomic(
                dst / (name + ".json"),
                dict(author=q, diagnostic=qc, method=METHOD, anchors=digest(sets)),
            )
            if key == MODELS[0] and i == 17 and set(sets) >= {"A", "unrelated"}:
                for s, b in ranked(pulled, v, regkey):
                    result[trait, i, s] = b
    return result


def ranked(pulled, v, regkey):
    svd = {k: torch.linalg.svd(x, full_matrices=False) for k, x in pulled.items()}
    rank = min(
        int((s > s[0] * max(pulled[k].shape) * torch.finfo(s.dtype).eps).sum())
        for k, (_, s, _) in svd.items()
    )
    if not regkey or rank <= 0:
        raise ValueError("common rank")
    bases = {k: u[:, :rank] for k, (u, _, _) in svd.items()}
    for j in range(1, 6):
        rng = torch.Generator().manual_seed(int(digest([regkey, j])[:15], 16))
        bases["random" + str(j)] = torch.linalg.qr(
            torch.randn(len(v), rank, generator=rng), mode="reduced"
        ).Q
    for name, q in bases.items():
        u = (v / v.norm()).half().float()
        q = q.half().float()
        p = q @ (q.T @ u)
        if min(p.norm(), (u - p).norm()) < 1e-8:
            raise ValueError("rank projection")
        yield (
            name,
            {
                k: (w / w.norm() * v.norm()).numpy()
                for k, w in [("readable", p), ("orthogonal", u - p)]
            },
        )


def write_test(model, inputs, ids, layer, delta, sign, expected):
    audit = {}
    received = []

    def capture(mod, args):
        received.append(args[0][:, -1].detach().float().cpu()[0])

    handle = blocks(model)[layer + 1].register_forward_pre_hook(capture)
    try:
        with residual_edit(blocks(model)[layer], delta, audit=audit):
            logits, _ = forward(model, inputs, [], ids)
    finally:
        handle.remove()
    if len(received) != 1:
        raise ValueError("write count")
    actual = received[0] - torch.as_tensor(expected)
    if abs(actual.norm().item() - audit["edit_norm"][0]) > 1e-5:
        raise ValueError("downstream drift")
    if delta.norm() and not actual.norm():
        raise ValueError("rounded to zero")
    cos = (
        float(torch.nn.functional.cosine_similarity(actual, delta.cpu(), dim=0))
        if delta.norm()
        else None
    )
    return dict(
        edited=float(sign * (logits[0, 0] - logits[0, 1])),
        requested=audit["requested"],
        realized=float(actual.norm()),
        cos=cos,
        angle_deg=float(np.degrees(np.arccos(np.clip(cos, -1, 1)))) if cos is not None else None,
        unchanged=float((actual == 0).float().mean()),
        length_relative_error=float(actual.norm() / delta.norm().cpu() - 1)
        if delta.norm()
        else None,
    )


def edit_trials(
    model, key, frame, banks, answers, cache, identity, device, variants=False, *, edge=False
):
    if edge and (variants or key not in MODELS[:2]):
        raise ValueError("edge scope")
    selected = frame[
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
    for (task, parent, order), f in selected.groupby(["task", "parent", "order"]):
        if len(f) != 3 or set(f.pole) != {"high", "low", "none"} or f.sign.nunique() != 1:
            raise ValueError("H L N")
        f = f.set_index("pole")
        trait = f.target.iloc[0]
        h, low_row, n = (float(f.loc[k, "Y"]) for k in ["high", "low", "none"])
        local = {}
        for mode, pole, factor in [("removal", "high", -1), ("transfer", "none", 1)]:
            r = f.loc[pole]
            inputs = {"input_ids": torch.tensor([list(r.ids)], device=device, dtype=torch.long)}
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            for (tr, i, basis), bank in banks.items():
                if trait != tr or variants != (basis != "original"):
                    continue
                state = np.asarray(r["h" + str(i)], dtype=np.float32)
                meta = dict(
                    model=key,
                    task=task,
                    parent=parent,
                    order=int(order),
                    mode=mode,
                    layer=i,
                    basis=basis,
                    H=h,
                    L=low_row,
                    N=n,
                    precision="fp32_edge" if edge else "bf16",
                    base=float(r.Y),
                    sign=int(r.sign),
                    input_id=digest(list(map(int, r.ids))),
                    state_id=digest(state.tolist()),
                    axis_id=digest({k: v.tolist() for k, v in bank.items()}),
                )

                def apply(rows):
                    records = []
                    current = meta.copy()
                    if edge:
                        from .geometry import cosine
                        from .precision import ARMS, probe

                        if i not in local:
                            local[i] = {}
                            for p in ("high", "low", "none"):
                                raw = f.loc[p]
                                tokens = torch.as_tensor(list(raw.ids), device=device)[None, :]
                                args = dict(
                                    input_ids=tokens, attention_mask=torch.ones_like(tokens)
                                )
                                value, pre, _ = probe(model, args, answers, i, ARMS[1], raw.sign)
                                if not torch.equal(pre, torch.as_tensor(raw["h" + str(i)])):
                                    raise ValueError("edge baseline state")
                                local[i][p] = value
                        v = local[i]
                        current.update(H=v["high"], L=v["low"], N=v["none"], base=v[pole])
                    for component, d in bank.items():
                        for dose in (-1.0, 0.0, 1.0) if variants else DOSES:
                            delta = torch.as_tensor(d, dtype=torch.float32, device=device) * (
                                dose * factor
                            )
                            if edge:
                                value, post, info = probe(
                                    model, inputs, answers, i, ARMS[1], r.sign, delta
                                )
                                actual = post - torch.as_tensor(state)
                                norm = float(actual.double().norm())
                                if abs(norm - info["edit_norm"][0]) > 1e-5:
                                    raise ValueError("downstream drift")
                                cos = cosine(delta.cpu(), actual)
                                change = dict(
                                    edited=value,
                                    requested=info["requested"],
                                    realized=norm,
                                    cos=cos,
                                    angle_deg=np.degrees(np.arccos(np.clip(cos, -1, 1)))
                                    if cos is not None
                                    else None,
                                )
                            else:
                                change = write_test(
                                    model, inputs, answers, i, delta, r.sign, state
                                )
                            row = dict(
                                **current,
                                component=component,
                                dose=dose,
                                x=dose * factor,
                                **change,
                                E=change["edited"] - current["base"],
                                length_error=change["realized"] - change["requested"],
                            )
                            if dose == 0 and (abs(row["E"]) > 1e-6 or row["realized"] != 0):
                                raise ValueError("zero")
                            records.append(row)
                    return pd.DataFrame(records)

                input_group = digest(
                    {p: list(map(int, f.loc[p].ids)) for p in ("low", "high", "none")}
                )
                result = checkpoint(cache, [identity, METHOD, answers, input_group], meta, apply)
                for k, v in meta.items():
                    if edge and k in ("base", "H", "L", "N"):
                        continue
                    if not (result[k] == v).all():
                        raise ValueError("edit cache")
                yield result


def readout(frame, lens, wrapper, layers, vocab, dst):
    from .readout import readout as checked_readout

    return checked_readout(frame, lens, wrapper, layers, vocab, dst)


def standardize(f, d):
    cols = ["residual"] + [
        p + "A" + str(i) for p in ("", "direct") for i in range(1, 6) if p + "A" + str(i) in f
    ]
    by = ["model", "layer", "task"]
    ref = d[(d.type == "neutral") & (d["set"] == "Core")].groupby(by)[cols]
    a = f.set_index(by)
    a[cols] = (a[cols] - ref.mean().reindex(a.index)) / ref.std().reindex(a.index)
    finite(a[cols])
    return a.reset_index()


def gradient_scores(d, r, layers):
    for (key, t), f in d[(d.type == "neutral") & (d["set"] == "Core")].groupby(["model", "task"]):
        ids = f.item.str.split("-").str[-1].astype(int).to_numpy()
        g = r[(r.task == t) & (r.type == "primary")]
        for i in layers:
            for target in ("Y", "sign"):
                v, qc = ridge(np.stack(f["h" + str(i)]), f[target], ids)
                for row in g.to_dict("records"):
                    grad = np.asarray(row["g" + str(i)])
                    dot = float(grad @ v)
                    yield {
                        **{
                            k: row[k]
                            for k in (
                                "model",
                                "task",
                                "item",
                                "parent",
                                "order",
                                "facet",
                                "format",
                                "trait",
                                "bank",
                                "type",
                                "pole",
                                "target",
                            )
                        },
                        "layer": i,
                        "axis": target,
                        "dot": dot,
                        "cosine": dot / np.linalg.norm(grad) if grad.any() else None,
                        "quality": qc,
                        "valid": qc["valid"],
                    }


def common(f, z, banks, slopes):
    s = slopes[slopes.parent.str.split("-").str[-1].astype(int) <= 10]
    for row in s.to_dict("records"):
        i = row["layer"]
        t = row["task"]

        def take(df):
            a = df[
                (df.parent == row["parent"])
                & (df.order == row["order"])
                & (df.task == t)
                & (df.model == row["model"])
            ]
            a = a[
                (a.type == "neutral")
                | (
                    (a.type == "primary")
                    & (a.bank == "A")
                    & (a.trait == a.target)
                    & a.facet.isin(FIRST)
                    & (a.format == "system")
                )
            ]
            if a.pole.duplicated().any():
                raise ValueError("ambiguous M7 join")
            return a.set_index("pole")

        a = take(f)
        b = take(z[z.layer == i])
        r = a.loc["high" if row["mode"] == "removal" else "none"]
        if (
            row["state_id"] != digest(r["h" + str(i)].tolist())
            or row["input_id"] != digest(list(map(int, r.ids)))
            or row["base"] != r.Y
        ):
            raise ValueError("M7 state mismatch")
        axes = banks[r.target, i, "original"]
        if digest({k: v.tolist() for k, v in axes.items()}) != row["axis_id"]:
            raise ValueError("M7 basis")
        grad = r["g" + str(i)]
        yield dict(
            **row,
            absY=abs(r.Y),
            gap=abs(row["H"] - row["L"]),
            length=np.linalg.norm(axes["full"]),
            R=abs(b.loc["high", GROUP[t]] - b.loc["low", GROUP[t]]),
            G=abs(grad @ axes["readable"]) - abs(grad @ axes["orthogonal"]),
        )
