"""Estimate model-specific effects from authorised records."""

import numpy as np
import pandas as pd

from ipm.design import FIRST, GRID, GROUP
from ipm.io import atomic

from .inference import adjust, choices, contrasts, infer, sensory


def mixed(f, dst):
    from .mixed import contrasts as estimates
    from .mixed import fit_model

    x = f.query("module=='M2' and type=='primary' and bank=='A'").copy()
    if len(x) != x.parent.nunique() * 2 * 40 or x.groupby("task").parent.nunique().nunique() != 1:
        raise ValueError("ML scope")
    x["semantic_logit_contrast"] = x.Y
    x["pole_code"] = np.where(x.pole == "high", 0.5, -0.5)
    x["task_variable"] = x.task + "_" + x.condition
    x["description_number"] = x.facet.isin(FIRST).astype(int)
    x["wrapper_id"] = x.format
    x["answer_order"] = x.order
    x["item_id"] = x.parent
    key = x.model.iloc[0]
    fit, report, design, cols = fit_model(x, key, dst / "ML.pickle")
    report.update(retained=cols)
    try:
        h, sing = fit.model.hessian(fit.params_object)
        minimum = float(np.linalg.eigvalsh(-h).min())
        score = float(np.linalg.norm(fit.model.score(fit.params_object)))
        variance = float(np.linalg.eigvalsh(fit.cov_re).min())
        report.update(
            hessian_min=minimum,
            gradient=score,
            random_min=variance,
            reliable=bool(not sing and minimum > 0 and variance > 1e-8 and not report["warnings"]),
        )
    except Exception as exc:
        report.update(reliable=False, warning=str(exc))
    atomic(dst / "ML.json", report)
    out = pd.DataFrame(estimates(fit, x, key, design, cols))
    from ipm.experiments.materials import TARGET

    out["family"] = np.where(out.trait == out.task.map(TARGET), "primary", "secondary_specificity")
    out["p"] = out.p_value
    return adjust(out, ["family"])


def read_tests(z, draws=5000):
    out = []
    for (key, t), f in z.groupby(["model", "task"]):
        g = f[(f.bank == "A") & f.layer.isin(GRID[key][1:4])]
        for trait, x in g[g.type == "primary"].groupby("trait"):

            def delta(a, col):
                return contrasts(a, col).groupby("parent").delta.mean()

            v = GROUP[t]
            df = pd.DataFrame({k: delta(x, k) for k in [v, "direct" + v, "residual"]})
            out.append(
                dict(
                    model=key,
                    task=t,
                    trait=trait,
                    family="H4",
                    target=trait == x.target.iloc[0],
                    **sensory(df, list(df), draws),
                )
            )
            if trait == x.target.iloc[0]:
                q = pd.DataFrame(
                    {
                        typ: delta(g[(g.type == typ) & (g.trait == trait)], v)
                        for typ in ["primary", "lexical", "third_person"]
                    }
                )
                test = sensory(q, list(q), draws)
                test["p"] = max(test["lexical_p"], test["third_person_p"])
                out.append(
                    dict(model=key, task=t, trait=trait, family="semantic", target=True, **test)
                )
    return adjust(pd.DataFrame(out), ["model", "family", "target"])


def gradients(f, draws=5000):
    rows = []
    for (m, t, tr, a), g in f.groupby(["model", "task", "trait", "axis"]):
        d = contrasts(g[g.layer.isin(GRID[m][1:4])], "dot")
        x = infer(d.groupby("parent").delta.mean(), draws=draws)
        if not g[g.layer.isin(GRID[m][1:4])].valid.all():
            x["p"] = 1.0
        rows.append(dict(model=m, task=t, trait=tr, axis=a, target=tr == g.target.iloc[0], **x))
    return adjust(pd.DataFrame(rows), ["model", "axis", "target"])


def sign_reference(f):
    a = f.query(
        "module=='M2' and trait==target and bank=='A' and type=='primary' and format=='system'"
    )
    z = contrasts(
        a[a.facet.isin(FIRST) & (a.parent.str.split("-").str[-1].astype(int).between(21, 80))]
    )
    if (
        len(z) != 5 * 60 * 2
        or z.groupby(["task", "parent"]).order.nunique().ne(2).any()
        or z.groupby("task").parent.nunique().ne(60).any()
    ):
        raise ValueError("H7 independent parents")
    return z


def joint(h, c):
    a = h[h.target].merge(
        c[c.family == "H8"], on=["model", "task"], suffixes=("_1", "_8"), validate="one_to_one"
    )
    a["p"] = np.where(a.H2, np.maximum(a.p_1, a.p_8), 1.0)
    z = adjust(a, ["model"], 5)
    z["joint"] = (z.q < 0.05) & (z.estimate_8 > 0)
    return z


def accuracy(f, draws=5000):
    rows = []
    for t, g in f.query("module=='M2' and type=='primary' and bank=='A' and trait==target").groupby(
        "task"
    ):
        d = contrasts(g)
        diff = (np.sign(d.high) - np.sign(d.low)) / 2
        q = infer(diff.groupby(d.parent).mean(), draws=draws)
        rows.append(dict(task=t, model=g.model.iloc[0], **q, **choices(d.high, d.low)))
    return adjust(pd.DataFrame(rows), ["model"], 5)


def save(dst, name, f):
    if f.empty:
        raise ValueError("empty " + name)
    f.to_csv(dst / (name + ".csv"), index=False)
    if "estimate" not in f:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rc_context

    with rc_context({"svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(8, max(3, len(f) * 0.24)))
        labels = (
            f[
                [
                    k
                    for k in ("model", "task", "trait", "family", "left", "right", "axis", "layer")
                    if k in f
                ]
            ]
            .astype(str)
            .agg(" / ".join, axis=1)
        )
        y = np.arange(len(f))
        if "lo" in f:
            ax.hlines(y, f.lo, f.hi, color="#548590")
        ax.scatter(f.estimate, y, c="#12365a")
        ax.axvline(0, color="grey", ls=":")
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(dst / (name + ".svg"))
        plt.close(fig)


def dose_outputs(f, dst):
    group = ["task", "mode", "dose", "component"]
    x = f.groupby(group + ["parent"]).E.mean().reset_index()
    src = x.groupby(group).E.agg(["mean", "sem", "size"]).reset_index()
    src.to_csv(dst / "doses.csv", index=False)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 2, figsize=(10, 14), sharex=True)
    for ax, ((task, mode), a) in zip(axes.flat, src.groupby(["task", "mode"])):
        for component, v in a.groupby("component"):
            ax.errorbar(v.dose, v["mean"], yerr=v["sem"], label=component)
        ax.set_title(task + " / " + mode)
        ax.axhline(0, color="grey", ls=":")
    axes[0, 0].legend()
    fig.supxlabel("Dose multiplier")
    fig.supylabel("Change in Y (mean ± SEM)")
    fig.tight_layout()
    fig.savefig(dst / "dose.svg")
    plt.close(fig)
    result = []
    for k, a in f.groupby(group):
        from .intervals import transition_intervals

        result.append(
            dict(
                zip(group, k),
                **choices(a.edited, a.base),
                **transition_intervals(a.edited, a.base, a.parent),
            )
        )
    pd.DataFrame(result).to_csv(dst / "transitions.csv", index=False)
    d = f[(f.component == "full") & (f.dose == 1)].copy()
    d["overshoot"] = (d.edited - d.L) * (d.H - d.L) < 0
    d["farther"] = abs(d.edited - d.L) > abs(d.H - d.L)
    d["distance_H"] = abs(d.edited - d.H)
    d["change_N"] = d.edited - d.N
    d.to_csv(dst / "distance.csv", index=False)
