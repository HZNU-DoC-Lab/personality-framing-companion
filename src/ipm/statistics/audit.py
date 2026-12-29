"""R2 audit outputs. Never use a statistical outcome as a scheduling signal."""

import numpy as np
import pandas as pd

KEY = ["model", "task", "parent", "order", "mode", "layer", "basis", "dose"]


def positions(f):
    z = f[(f["set"] == "Core") & (f.type == "primary")].copy()
    z["letter"] = np.sign(z.logitA - z.logitB)
    if not np.allclose(z.Y, z.sign * (z.logitA - z.logitB)):
        raise ValueError("inconsistent scoring")
    keys = ["model", "task", "bank", "trait"]
    pairs = z.pivot(index=keys + ["parent", "prompt"], columns="order", values=["letter", "sign"])
    if pairs.isna().any().any() or not (pairs.sign[0] * pairs.sign[1] == -1).all():
        raise ValueError("mapping completeness")
    pairs = pairs.letter
    out = []
    for ids, g in pairs.groupby(level=keys):
        tie = g[0] * g[1] == 0
        out.append(
            dict(
                zip(keys, ids),
                pairs=len(g),
                ties=int(tie.sum()),
                fixed_A=float(((g[0] == 1) & (g[1] == 1)).mean()),
                fixed_B=float(((g[0] == -1) & (g[1] == -1)).mean()),
                same_content=float((g[0] * g[1] < 0).mean()),
                fixed_letter_only=bool((g == 1).all().all() or (g == -1).all().all()),
            )
        )
    return pd.DataFrame(out)


def audit_edits(f, edge):
    if set(f.precision) != {"fp32_edge" if edge else "bf16"}:
        raise ValueError("arm mismatch")
    x = f[(f.dose != 0) & (f.component != "full")]
    a = x.pivot(index=KEY, columns="component", values=["requested", "realized"])
    if not np.isfinite(a).all().all() or (a <= 0).any().any():
        raise ValueError("invalid write")
    q = pd.DataFrame(index=a.index)
    for k in ("requested", "realized"):
        q[k] = (a[k].readable - a[k].orthogonal).abs() / a[k].max(axis=1)
    if q.requested.gt(1e-5).any():
        raise ValueError("G09")
    q["actual_match"] = q.realized <= 1e-5
    return q.reset_index()


def comparison(primary, edge):
    keys = KEY + ["component", "input_id", "state_id", "axis_id", "sign", "x"]
    cols = ["base", "edited", "E", "requested", "realized", "H", "L", "N"]
    z = primary[keys + cols].merge(
        edge[keys + cols],
        on=keys,
        how="outer",
        suffixes=("_bf", "_fp"),
        validate="one_to_one",
        indicator=True,
    )
    if not z._merge.eq("both").all() or not np.allclose(
        z.requested_fp, z.requested_bf, atol=0, rtol=1e-5
    ):
        raise ValueError("precision pairing")
    for name in ("base", "H", "L", "N", "E"):
        z[name + "_drift"] = z[name + "_fp"] - z[name + "_bf"]
    return z.drop(columns="_merge")


def conclusions(h, pos):
    q = h.merge(pos[pos.bank == "A"], on=["model", "trait", "task"], validate="one_to_one")
    if len(q) != len(h):
        raise ValueError("letter coverage")
    q["stable_score"] = q.stable
    q["choice_observed"] = (q.reversals > 0) & ~q.fixed_letter_only
    q["choice_rate"] = q.reversals / q.non_ties.replace(0, np.nan)
    q["performance_change_pp"] = q.pp
    q["interpretation"] = np.select(
        [q.fixed_letter_only, ~q.H1, ~q.H2],
        ["letter-bound", "no adjusted score evidence", "score only"],
        default="stable score; specificity requires H3",
    )
    return q
