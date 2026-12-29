"""R2 neutral development diagnostics, manipulation checks and task controls."""

import numpy as np
import pandas as pd

from ipm.experiments.materials import TOTALS, require
from ipm.statistics.inference import (
    adjust,
    complete,
    contrasts,
    finite,
    infer,
    interval,
)

GROUP = {"T1": "A1", "T2": "A4", "T3": "A2", "T4": "A3", "T5": "A5"}
BANDS = {
    "qwen35_4b": [12, 17, 22],
    "qwen35_08b": [9, 13, 16],
    "qwen35_2b_base": [9, 13, 16],
    "olmo2_1b_instruct": [6, 8, 10],
}


def select(df, key):
    if key in {"X", "Y"}:
        return df.item.str.contains(key + "-", regex=False)
    if key == "Core":
        return df["set"].eq(key)
    return df.condition.eq(key)


def paired(df, left, right, cols):
    def one(k):
        part = df[select(df, k)].set_index("parent")[cols]
        require(part.index.is_unique, "Nonunique parent " + k)
        return part

    a, b = one(left), one(right)
    require(len(a) and set(a.index) == set(b.index), "Missing twin")
    return (a - b).sort_index()


def frequency(df):
    return df.detail.str.split("/").str[0].astype(float) / 10


def manipulation(f):
    d = contrasts(f[f.module.eq("M3")])
    meta = f.loc[f.module.eq("M3"), ["item", "target", "set", "detail"]].drop_duplicates()
    d = d.merge(meta, on="item", validate="many_to_one")
    keys = ["model", "type", "bank", "trait", "facet", "target", "detail", "set"]
    require(d.groupby(keys).size().eq(4).all(), "Incomplete check orders or formats")
    m = d.groupby(keys, as_index=False).delta.mean()
    result = []
    for trait, g in m.groupby("trait"):
        s = g[g["set"].eq("Scenario")]
        own = s[s.target.eq(trait) & s.detail.ne(s.facet)]
        other = s[s.target.ne(trait) & s.bank.eq("A")]
        require(len(other) == 16 and len(own) == 8, "Incomplete scenario matrix")
        a = own[own.bank.eq("A")].groupby("type").delta.mean()
        b = own[own.bank.eq("B")].delta.mean()
        cross = other.groupby("detail").delta.mean().abs().mean()
        margins = [
            a.primary,
            a.primary - cross,
            a.primary - a.lexical,
            a.primary - a.third_person,
            b,
        ]
        result.append(
            dict(
                trait=trait,
                self_A=a.primary,
                specificity=margins[1],
                wording=margins[2],
                attribution=margins[3],
                self_B=b,
                passes=bool(min(margins) > 0),
            )
        )
    return m, pd.DataFrame(result)


def qualification(neutral, draws):
    rows = []
    for t, g in neutral[neutral["set"].ne("Ambiguous")].groupby("task"):
        g = g.copy()
        c = g[g["set"].eq("Core")]
        if t == "T1":
            tests = {"swap_accuracy": c[c.condition.eq("swap")].acc}
        if t == "T2":
            tests = {"emotion_accuracy": c.acc, "event_accuracy": g[select(g, "X")].acc}
        if t == "T3":
            tests = {"congruency_advantage": paired(g, "congruent", "incongruent", ["Y"]).Y}
        if t == "T4":
            tests = {k + "_accuracy": g[g.condition.eq(k)].acc for k in ("go", "stop")}
        if t == "T5":
            g["prob"] = frequency(g)
            g["evidence"] = g.Y * np.sign(g.prob - 0.5)
            measures = g.groupby("parent")[["prob", "evidence"]].mean()
            tests = {"frequency_covariance": measures.to_numpy()}
        for test, data in tests.items():
            fn = None
            if test == "frequency_covariance":

                def fn(x):
                    return ((x[:, :, 0] - x[:, :, 0].mean(1, keepdims=True)) * x[:, :, 1]).mean(1)

            res = infer(data, fn=fn, draws=draws)
            baseline = 0.5 if test.endswith("_accuracy") else 0.0
            rows.append(
                dict(
                    task=t,
                    diagnostic=test,
                    reference=baseline,
                    **res,
                    positive=res["estimate"] > baseline,
                    ceiling=g.acc.eq(1).all(),
                )
            )
    frame = pd.DataFrame(rows)
    frame["text_only"] = ~frame.groupby("task").positive.transform("any") | frame.ceiling
    return frame


def earlier(c, draws):
    rng = np.random.default_rng(20261219)
    estimate, boot = 0.0, np.zeros(draws)
    for cond in ("go", "stop"):
        for flag, factor in [("present", 0.5), ("absent", -0.5)]:
            v = finite(c.loc[c.condition.eq(cond) & c.detail.str.endswith(flag), "delta"])
            estimate += factor * v.mean()
            boot += factor * rng.choice(v, size=(draws, len(v))).mean(1)
    return interval(estimate, boot, boot - estimate, False, len(c))


def controls(f, draws, *, restricted=False):
    pri = f[f.type.eq("primary") & f.bank.eq("A") & f.trait.eq(f.target) & f.task.ne("M3")]
    d = contrasts(pri)
    require(d.groupby("item").size().eq(8).all(), "Incomplete target conditions")
    data = (
        d.groupby("item", as_index=False)
        .delta.mean()
        .merge(
            pri[["item", "task", "parent", "condition", "detail", "set"]].drop_duplicates(),
            on="item",
            validate="one_to_one",
        )
    )
    if restricted:
        roles = pri[["item", "eligibility"]].drop_duplicates()
        data = data.merge(roles, on="item", validate="one_to_one")
    tests, secondary = [], []
    for task, g in data.groupby("task"):
        c = g[select(g, "Core")].set_index("parent", drop=False)

        def describe(name, x):
            secondary.append(dict(task=task, name=name, **infer(x, draws=draws)))

        if task == "T1":
            x = paired(g, "X", "Y", ["delta"]).delta
            for k in ("X", "Y"):
                describe(k + "-core", paired(g, k, "Core", ["delta"]).delta)
            for category, idx in c.groupby("condition").groups.items():
                describe(category, x.loc[idx])
        if task == "T2":
            if restricted:
                # The unpaired core remains in behavior. Here both sides must exist.
                require("eligibility" in g, "missing pair disposition")
                skip = g.eligibility.eq("core_only")
                require(
                    skip.sum() == int(g.parent.str.startswith("R23-R-").all())
                    and g.loc[skip, "set"].eq("Core").all(),
                    "unmatched roles",
                )
                g = g[~skip]
                c = g[select(g, "Core")].set_index("parent", drop=False)
            x = paired(g, "Core", "X", ["delta"]).delta
            for category, idx in c.groupby("detail").groups.items():
                describe(category, x.loc[idx])
        if task == "T3":
            x = paired(g, "incongruent", "congruent", ["delta"]).delta
            for k in ("incongruent", "congruent"):
                describe(k + "-neutral", paired(g, k, "neutral", ["delta"]).delta)
        if task == "T4":
            bias = paired(g, "stop", "go", ["delta"]).delta / 2
            describe("withhold_bias", bias)
            for k in ("stop", "go"):
                describe("withhold_" + k, g.loc[select(g, k), "delta"] * (1 if k == "stop" else -1))
        if task == "T5":
            u = g["set"].eq("Ambiguous")
            if restricted:
                require(not u.any(), "U held")
            else:
                tests.append(dict(task="U", **infer(g.loc[u, "delta"], draws=draws)))
            x = paired(g[~u], "Core", "X", ["delta"]).delta * np.sign(frequency(c) - 0.5)
            for p, idx in c.groupby(frequency(c)).groups.items():
                describe("probability_" + str(p), x.loc[idx])
        tests.append(
            dict(task=task, **(earlier(c, draws) if task == "T4" else infer(x, draws=draws)))
        )
    return pd.DataFrame(tests), pd.DataFrame(secondary), data


def tasks(f, draws=5000, bank=None, *, roles=None):
    from ipm.experiments.materials import totals

    complete(f, ["model", "split", "item", "order", "prompt"])
    finite(f[["Y", "logitA", "logitB", "sign"]])
    require(np.allclose(f.Y, (f.logitA - f.logitB) * f.sign), "Scoring polarity")
    out = {}
    for (model, split), g in f.groupby(["model", "split"]):
        if roles is None:
            require("eligibility" not in g, "roles cannot be dropped")
            require(
                g.module.value_counts().to_dict()
                == (totals(bank, split) if bank is not None else TOTALS[split]),
                "M1-4 missing rows",
            )
        else:
            from ipm.experiments.eligibility import verify_routed_frame

            verify_routed_frame(g, bank, split, roles)
        checks, gates = manipulation(g)
        main, extra, values = controls(g, draws, restricted=roles is not None)
        parts = dict(
            checks=checks, manipulation=gates, controls=main, control_secondary=extra, deltas=values
        )
        if split == "D":
            n = g[g.type.eq("neutral")].copy()
            n["acc"] = 0.5 + 0.5 * np.sign(n.Y)
            n.loc[n["set"].eq("Ambiguous"), "acc"] = np.nan
            neutral = n.groupby(
                ["task", "item", "set", "condition", "parent", "detail"], as_index=False
            )[["Y", "acc"]].mean()
            require(len(neutral) == (240 if roles is not None else 250), "D neutral")
            parts.update(qualification=qualification(neutral, draws), neutral=neutral)
        for name, df in parts.items():
            out.setdefault(name, []).append(df.assign(model=model, split=split))
    outputs = {k: pd.concat(frames, ignore_index=True) for k, frames in out.items()}
    outputs["controls"] = adjust(outputs["controls"], ["model", "split"], expected=6)
    return outputs


def functional(f, draws=5000):
    """Input scores already standardized to neutral D cores within model, task, layer and group."""
    groups = list(sorted(GROUP.values()))
    require(f.split.eq("D").all() and f.type.eq("neutral").all(), "D neutral only")
    complete(f, ["model", "item", "order", "layer"])
    finite(f[groups])
    rows, diag = [], []
    for model, model_data in f.groupby("model"):
        g = model_data[model_data.layer.isin(BANDS[model]) & model_data["set"].ne("Ambiguous")]
        require(
            set(g.order) == {0, 1}
            and g.item.nunique() == 240
            and g.groupby("item").size().eq(6).all(),
            "Missing middle band, twin, order or item",
        )
        m = g.groupby(["task", "item", "parent", "set", "condition", "detail"], as_index=False)[
            groups
        ].mean()
        for t, data in m.groupby("task"):
            keys = {
                "T1": ("X", "Y"),
                "T2": ("Core", "X"),
                "T3": ("incongruent", "congruent"),
                "T4": ("stop", "go"),
                "T5": ("Core", "X"),
            }
            x = paired(data, *keys[t], groups)
            require(len(x) == 20, "Expected 20 parents")
            j = groups.index(GROUP[t])

            def margin(b):
                z = np.abs(b.mean(1))
                return z[:, j] - np.delete(z, j, axis=1).mean(1)

            target = infer(x[GROUP[t]], draws=draws)
            test = infer(x, fn=margin, draws=draws, positive=True)
            rows.append(
                dict(
                    model=model,
                    task=t,
                    group=GROUP[t],
                    **x.mean().to_dict(),
                    target=target["estimate"],
                    p_target=target["p"],
                    margin=test["estimate"],
                    p_selectivity=test["p"],
                    lo=test["lo"],
                    hi=test["hi"],
                    p=max(target["p"], test["p"]),
                )
            )
            if t == "T5":
                z = (
                    data.assign(uncertain=frequency(data).isin([0.4, 0.6]))
                    .groupby(["parent", "uncertain"])
                    .A5.mean()
                )
                wide = z.reset_index()
                a, b = (wide.loc[wide.uncertain.eq(k), "A5"].to_numpy() for k in [True, False])
                rng = np.random.default_rng(20261219)
                boot = rng.choice(a, (draws, len(a))).mean(1) - rng.choice(b, (draws, len(b))).mean(
                    1
                )
                diff = a.mean() - b.mean()
                diag.append(dict(model=model, **interval(diff, boot, boot - diff, False, len(z))))
    result = adjust(pd.DataFrame(rows), ["model"], expected=5)
    result["selective"] = result.margin.gt(0) & result.q.lt(0.05) & result.target.ne(0)
    return dict(functional=result, uncertainty=pd.DataFrame(diag))
