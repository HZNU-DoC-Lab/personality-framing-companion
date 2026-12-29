"""Predeclared R2 companion tables. No model scoring or dispatch."""

import numpy as np
import pandas as pd

from .inference import adjust, contrasts, finite, infer


def behavior_gates(h, delta, specific, word):
    rows = []
    for model, f in delta.groupby("model"):
        matrix = f.pivot_table(index=["task", "trait"], columns="facet", values="delta")
        pairs = np.array([r.dropna().values for _, r in matrix.iterrows()])
        if pairs.shape != (25, 2):
            raise ValueError("H2 model-wide pairs")
        # Facet codes are ordered by the A presentation protocol, not alphabetically.
        pairs = np.array(
            [
                r.dropna()
                .sort_index(key=lambda idx: ~idx.isin(["O5", "C2", "E2", "A1", "N1"]))
                .values
                for _, r in matrix.iterrows()
            ]
        )
        rows.append(
            dict(model=model, cells=len(pairs), correlation=pd.DataFrame(pairs).corr().iloc[0, 1])
        )
    target = h[h.target][["model", "task", "H1", "H2", "estimate"]].rename(
        columns={"estimate": "primary"}
    )
    linked = []
    for table in [specific, word]:
        z = table.merge(target, on=["model", "task"], validate="one_to_one", how="left")
        if z.H1.isna().any():
            raise ValueError("missing target")
        linked.append(z)
    a, b = linked
    a["H3"] = (
        a.H1 & a.H2 & (a.q < 0.05) & (a[["off", "lexical", "third", "everyday"]] > 0).all(axis=1)
    )
    b["wording_replication"] = (b.q < 0.05) & b.signs & (b.primary * b.estimate > 0)
    return {"H2_across_cells": pd.DataFrame(rows), "H3": a, "wording": b}


def read_gate(tests, functions):
    by = ["model", "task"]
    a = tests[tests.target & tests.family.eq("H4")][by + ["q"]].rename(columns={"q": "read_q"})
    b = tests[tests.target & tests.family.eq("semantic")][
        by + ["q", "lexical_adv", "third_person_adv"]
    ]
    out = a.merge(b, on=by, how="left", validate="one_to_one").merge(
        functions[by + ["selective"]], on=by, how="left", validate="one_to_one"
    )
    out["process_eligible"] = (
        (out.read_q < 0.05)
        & (out.q < 0.05)
        & (out.lexical_adv > 0)
        & (out.third_person_adv > 0)
        & out.selective.eq(True)
    )
    return out


def profile(data, gradient=False, draws=5000):
    from ipm.design import GRID, GROUP

    f = data[(data.type == "primary") & (data.bank == "A")].copy()
    out = []
    if not gradient:
        f["axis"] = "J"
        f["dot"] = np.nan
        for t, k in GROUP.items():
            idx = f.task == t
            if idx.any():
                f.loc[idx, "dot"] = f.loc[idx, k]
    for (m, axis), g in f.groupby(["model", "axis"]):
        x = contrasts(g, "dot")
        for (t, tr, i), d in x.groupby(["task", "trait", "layer"]):
            means = d.groupby("parent").delta.mean()
            r = infer(means, draws=draws)
            src = g[(g.task == t) & (g.trait == tr) & (g.layer == i)]
            valid = not gradient or src.valid.eq(True).all()
            if not valid:
                r["p"] = 1.0
            out.append(
                dict(
                    model=m,
                    task=t,
                    trait=tr,
                    layer=i,
                    axis=axis,
                    target=src.target.iloc[0] == tr,
                    validated=valid,
                    original_depth=i in GRID[m],
                    absolute_mean=abs(means.mean()),
                    mean_absolute=means.abs().mean(),
                    **r,
                )
            )
    return adjust(pd.DataFrame(out), ["model", "axis", "trait"])


def edits(f, s, tests, h, alternative=False, draws=5000):
    keys = ["model", "task", "parent", "order", "mode", "layer", "basis", "dose"]
    pair = f[(f.component != "full") & (f.dose != 0)].pivot(
        index=keys, columns="component", values=["requested", "realized", "E"]
    )
    for v in ("requested", "realized"):
        a = pair[v]
        finite(a)
        if a.isna().any().any() or a.min().min() <= 0:
            raise ValueError("invalid norm pair")
        pair[v + "_gap"] = (a.readable - a.orthogonal).abs() / a.max(axis=1)
    d = pair[["requested_gap", "realized_gap"]].copy()
    d.columns = ["requested_gap", "realized_gap"]
    d["failed"] = d.realized_gap > 1e-5
    d["gap"] = pair.E.readable - pair.E.orthogonal
    d["strength"] = pair.E.readable.abs() - pair.E.orthogonal.abs()
    d = d.reset_index()
    group = ["model", "task", "basis"]
    qc = (
        d.groupby(group)
        .agg(
            pairs=("failed", "size"),
            mismatch=("failed", "sum"),
            realized_max=("realized_gap", "max"),
            requested_max=("requested_gap", "max"),
        )
        .reset_index()
    )
    qc["mismatch_rate"] = qc.mismatch / qc.pairs
    qc["matched_actual"] = qc.mismatch.eq(0) & qc.requested_max.le(1e-5)
    summary = []
    for k, g in s.groupby(group):
        sign = tests[(tests.task == k[1]) & (tests.model == k[0])].independent_sign.unique()
        if len(sign) != 1:
            raise ValueError("inconsistent orientation")
        z = g.groupby("parent")[["readable", "orthogonal", "signed", "C", "endpoint"]].mean()
        gap = abs(z.readable.mean()) - abs(z.orthogonal.mean())
        sel = d[(d.model == k[0]) & (d.task == k[1]) & (d.basis == k[2])]
        z["absolute_nonzero"] = sel.groupby("parent").strength.mean()
        if sign[0]:
            z["aligned"] = sign[0] * z.signed
        for metric in z:
            summary.append(
                dict(
                    zip(group, k),
                    family=metric,
                    absolute_average_gap=gap,
                    sign=sign[0],
                    **infer(z[metric], draws=draws),
                )
            )
    outputs = {"norm_pairs": d, "norm_audit": qc, "components": pd.DataFrame(summary)}
    if alternative:
        return outputs
    from ipm.experiments.materials import TARGET

    levels = []
    for (m, t, layer_index, mode, dose), a in d.groupby(
        ["model", "task", "layer", "mode", "dose"]
    ):
        levels.append(
            dict(
                model=m,
                task=t,
                trait=TARGET[t],
                layer=layer_index,
                mode=mode,
                dose=dose,
                **infer(a.groupby("parent").gap.mean(), draws=draws),
            )
        )
    outputs["nonzero_doses"] = adjust(pd.DataFrame(levels), ["model", "trait"])
    out = tests.merge(
        h[h.target][["model", "task", "H1", "H2"]], on=["model", "task"], validate="many_to_one"
    )
    out["positive_result"] = (out.q < 0.05) & (out.estimate > 0)
    out["supported"] = out.positive_result & out.family.isin(
        ["historical", "H8", "strength", "aligned", "H6", "H7"]
    )
    mask = out.family.isin(["H6", "H7"])
    out.loc[mask, "supported"] &= (out.H1 & out.H2)[mask]
    outputs["intervention_gates"] = out
    return outputs
