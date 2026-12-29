"""R2 paired inference. Only the parent index can be resampled."""

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def finite(x):
    x = np.asarray(x, float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("missing/nonfinite")
    return x


def infer(values, fn=None, positive=False, draws=5000, flips=10000, seed=20261219):
    a = finite(values)
    n = len(a)
    if n < 2:
        raise ValueError("need parents")
    rng = np.random.default_rng(seed)
    b = a[rng.integers(n, size=(draws, n))]
    if fn is None:
        if a.ndim != 1:
            raise ValueError("one difference per parent")
        est = a.mean()
        boot = b.mean(1)
        null = (a * rng.choice([-1, 1], (flips, n))).mean(1)
    else:
        est = fn(a[None])[0]
        boot = fn(b)
        null = boot - est
    return interval(est, boot, null, positive, n, a if fn is None else None)


def interval(est, boot, null, positive, n, a=None):
    finite([est])
    finite(boot)
    finite(null)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p = (1 + np.sum(null >= est if positive else abs(null) >= abs(est))) / (1 + len(null))
    t = 0 if a is None else stats.t.ppf(0.975, n - 1) * stats.sem(a)
    return dict(
        n=n,
        estimate=est,
        lo=lo,
        hi=hi,
        p=p,
        tlo=None if a is None else est - t,
        thi=None if a is None else est + t,
    )


def adjust(df, by, expected=None, method="fdr_bh"):
    out = df.copy()
    for _, g in df.groupby(by, dropna=False):
        p = finite(g.p)
        if expected and len(p) > expected:
            raise ValueError("family overflow")
        out.loc[g.index, "q"] = multipletests(
            np.r_[p, np.ones((expected or len(p)) - len(p))], method=method
        )[1][: len(p)]
    return out


def ridge(states, y, ids):
    x = finite(states)
    y = finite(y)
    fold = np.array(ids) % 5
    if set(fold) != set(range(5)) or len(x) != len(y):
        raise ValueError("ridge folds")

    def fit(mask, k):
        a = x[mask]
        b = y[mask]
        c = a - a.mean(0)
        v = c.T @ np.linalg.solve(c @ c.T + k * np.eye(len(c)), b - b.mean())
        return v, b.mean() - a.mean(0) @ v

    scores = {}
    for k in (0.1, 1, 10, 100):
        z = np.empty_like(y)
        for i in range(5):
            v, b = fit(fold != i, k)
            z[fold == i] = x[fold == i] @ v + b
        scores[k] = z
    k = min(scores, key=lambda j: (((scores[j] - y) ** 2).mean(), -j))
    v, _ = fit(fold >= 0, k)
    r = np.corrcoef(scores[k], y)[0, 1] if min(y.std(), scores[k].std()) else 0.0
    norm = np.linalg.norm(v)
    return v / (norm or 1), dict(
        alpha=k,
        r=r,
        valid=bool(r > 0 and norm > 0),
        pred=scores[k].tolist(),
        fold=fold.tolist(),
        target=y.tolist(),
    )


def complete(f, keys, required=None):
    if f.empty or f[keys].isna().any().any() or f.duplicated(keys).any():
        raise ValueError("empty/missing/duplicate")
    if required is not None and set(map(tuple, f[keys].values)) != set(required):
        raise ValueError("key mismatch")


def contrasts(f, value="Y"):
    keys = [
        "model",
        "task",
        "parent",
        "item",
        "order",
        "trait",
        "facet",
        "format",
        "type",
        "bank",
    ]
    if "layer" in f:
        keys += ["layer"]
    complete(f, keys + ["pole"])
    z = f.pivot(index=keys, columns="pole", values=value)
    finite(z)
    if set(z) != set(["high", "low"]):
        raise ValueError("pole")
    z["delta"] = z.high - z.low
    z = z.reset_index()
    if set(z.order) != {0, 1} or z.groupby([k for k in keys if k != "order"]).size().ne(2).any():
        raise ValueError("mapping")
    return z


def choices(h, low_values, objective=True):
    a, b = map(lambda z: np.sign(finite(z)), (h, low_values))
    valid = (a * b) != 0
    d = dict(total=len(a), non_ties=sum(valid), reversals=sum(a * b < 0), ties=sum(~valid))
    for x, y in itertools.product([-1, 0, 1], repeat=2):
        d[f"{x}_to_{y}"] = sum((b == x) & (a == y))
    if objective:
        d.update(
            accuracy_high=0.5 + 0.5 * a.mean(),
            accuracy_low=0.5 + 0.5 * b.mean(),
            pp=50 * (a - b).mean(),
        )
    return d


def behavior(f, draws=5000):
    core = f[f["set"].eq("Core")]
    selfa = core.query("type=='primary' and bank=='A'")
    d = contrasts(selfa)
    out = []
    for (model, task, trait), g in d.groupby(["model", "task", "trait"]):
        x = g.groupby("parent").delta.mean()
        m = g.pivot_table(index="parent", columns="facet", values="delta")
        finite(m)
        if m.shape[1] != 2 or len(g) != 8 * len(x):
            raise ValueError("facets")
        r = m.corr().iloc[0, 1]
        signs = np.concatenate([g.groupby(k).delta.mean() for k in ["facet", "format", "order"]])
        target = selfa[selfa.task == task].target.iloc[0] == trait
        out.append(
            dict(
                model=model,
                task=task,
                trait=trait,
                target=target,
                **infer(x, draws=draws),
                reliability=r,
                facet_first=float(
                    m[next(c for c in m if c in ("O5", "C2", "E2", "A1", "N1"))].mean()
                )
                if any(c in ("O5", "C2", "E2", "A1", "N1") for c in m)
                else m.iloc[:, 0].mean(),
                facet_difference=float((m.iloc[:, 0] - m.iloc[:, 1]).mean()),
                **{
                    str(k) + "_" + str(v): float(a.delta.mean())
                    for k in ("facet", "format", "order")
                    for v, a in g.groupby(k)
                },
                **{
                    k + "_agrees": bool((g.groupby(k).delta.mean() * x.mean() > 0).all())
                    for k in ("facet", "format", "order")
                },
                H2_enhanced=bool(r >= 0.6 and (signs * x.mean() > 0).all()),
                **choices(g.high, g.low),
            )
        )
    z = adjust(pd.DataFrame(out), ["model", "target"])
    # A split comprises one fixed facet per trait across all 25 cells.
    # Reconstruction, not a recovered historical coefficient.
    z["facet_second"] = 2 * z.estimate - z.facet_first
    z["split_r"] = np.nan
    for _, cells in z.groupby("model"):
        if len(cells) == 25 and len(cells.drop_duplicates(["task", "trait"])) == 25:
            z.loc[cells.index, "split_r"] = cells.facet_first.corr(cells.facet_second)
    z["H2_reconstructed"] = (z.split_r >= 0.60) & z.order_agrees
    z["H2"] = z.H2_reconstructed & z.facet_agrees & z.format_agrees
    z["H1"] = z.q < 0.05
    z["stable"] = z.H1 & z.H2
    z["enhanced_support"] = z.H1 & z.H2_enhanced
    return z, d


def m7(g, draws=5000, seed=20261219, predictor="G", outcome="C", loto=False):
    # Resample whole parents within task and fold. Fit on repeated copies with training-only scaling.
    keys = ["task", "parent", "order", "layer", "mode"]
    complete(g, keys)
    if g.model.nunique() != 1:
        raise ValueError("one model")
    g = g.sort_values(keys).reset_index(drop=True)
    ix = g.groupby(["task", "parent"]).indices
    groups = list(ix)
    if (
        g.parent.nunique() != 50
        or g.task.nunique() != 5
        or set(g.order) != {0, 1}
        or set(g["mode"]) != {"transfer", "removal"}
        or g.layer.nunique() != 3
    ):
        raise ValueError("M7 task and parent layout")
    if len(groups) != 50 or any(len(i) != 12 for i in ix.values()):
        raise ValueError("M7 common rows")
    if g.parent.str.startswith("R23-").any():
        expected = {(f"T{t}", f"R23-R-{t}-{n:03}") for t in range(1, 6) for n in range(1, 11)}
        if set(groups) != expected:
            raise ValueError("Unexpected prediction parents")
    idx = np.stack(list(ix.values()))
    tasks = np.array([k[0] for k in groups])
    folds = np.array([int(k[1].split("-")[-1]) % 5 for k in groups])
    strata = [
        np.where((tasks == t) & (folds == i))[0] for t in np.unique(tasks) for i in range(5)
    ]
    if len(strata) != 25 or any(len(v) != 2 for v in strata):
        raise ValueError("M7 fold")
    cats = ["layer", "mode"] + ([] if loto else ["task"])
    design = pd.get_dummies(g[cats].astype(str), drop_first=True)
    x = finite(pd.concat([design, g[["absY", "gap", "length", "R", predictor]]], axis=1))
    y = finite(g[outcome])

    def cv(sample):
        error = np.empty((len(sample), 4))
        split = (tasks if loto else folds)[sample]
        for i in np.unique(split):
            train = idx[sample[split != i]].flatten()
            test = idx[sample[split == i]].flatten()
            scale = x[train].std(0)
            z = (x - x[train].mean(0)) / np.where(scale > 0, scale, 1)
            z = np.c_[np.ones(len(z)), z]
            for j, u in enumerate((z[:, :-2], z[:, :-1], np.delete(z, -2, axis=1), z)):
                coef = np.linalg.lstsq(u[train], y[train], rcond=None)[0]
                error[split == i, j] = abs(y[test] - u[test] @ coef).reshape(-1, 12).mean(1)
        return error

    observed = cv(np.arange(50))
    rng = np.random.default_rng(seed)
    boot = np.array(
        [cv(np.concatenate([rng.choice(v, 2) for v in strata])).mean(0) for _ in range(draws)]
    )
    summary = []
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]:
        val = observed[:, a].mean() - observed[:, b].mean()
        dist = boot[:, a] - boot[:, b]
        summary.append(dict(left=a, right=b, **interval(val, dist, dist - val, False, 50)))
    return pd.DataFrame(summary), pd.DataFrame(
        observed,
        index=pd.MultiIndex.from_tuples(groups, names=["task", "parent"]),
        columns=["baseline", "R", "G", "both"],
    ).reset_index()


def slopes(f, alternative=False):
    ix = ["model", "task", "parent", "order", "mode", "layer", "basis"]
    complete(f, ix + ["component", "dose"])
    doses = [-1, 0, 1] if alternative else [-2, -1, -0.5, 0, 0.5, 1, 2]
    comp = ["readable", "orthogonal"] + ([] if alternative else ["full"])
    if (
        set(f.dose) != set(doses)
        or set(f.component) != set(comp)
        or f.groupby(ix).size().ne(len(comp) * len(doses)).any()
    ):
        raise ValueError("dose grid")
    finite(f[["x", "E", "edited", "base", "H", "L", "N", "requested", "realized"]])
    if not (f.x == f.dose * np.where(f["mode"] == "removal", -1, 1)).all() or not np.allclose(
        f.E, f.edited - f.base
    ):
        raise ValueError("effective dose")
    zero = f[f.dose == 0]
    if zero.E.abs().max() > 1e-6 or zero.realized.max() > 0:
        raise ValueError("zero")
    pair = f[(f.component != "full") & (f.dose != 0)].pivot(
        index=ix + ["dose"], columns="component", values=["requested", "realized", "E"]
    )
    for k in ("requested", "realized"):
        a = pair[k]
        if a.min().min() <= 0:
            raise ValueError("zero length")
        pair[k + "_gap"] = (a.readable - a.orthogonal).abs() / a.max(axis=1)
    if pair.requested_gap.max() > 1e-5:
        raise ValueError("G09")
    w = f.groupby(ix)
    meta = ["H", "L", "N", "base", "input_id", "state_id", "axis_id"]
    if w[meta].nunique().ne(1).any().any():
        raise ValueError("state identity")
    a = w[meta].first()
    for k in ("readable", "orthogonal"):
        mat = f[f.component == k].pivot(index=ix, columns="x", values="E")
        a[k] = mat @ np.asarray(doses) / sum(np.square(doses))
        a[k + "_endpoint"] = (mat[1] - mat[-1]) / 2
    a["signed"] = a.readable - a.orthogonal
    a["C"] = a.readable.abs() - a.orthogonal.abs()
    a["endpoint"] = a.readable_endpoint.abs() - a.orthogonal_endpoint.abs()
    a["actual_max"] = pair.realized_gap.groupby(level=ix).max()
    return a.reset_index(), pair


def intervention(f, reference, draws=5000, alternative=False):
    import statsmodels.formula.api as sm

    s, p = slopes(f, alternative)
    out = []
    for (m, t), g in s.groupby(["model", "task"]):
        ref = reference[(reference.model == m) & (reference.task == t)]
        if set(ref.parent) & set(g.parent):
            raise ValueError("sign leakage")
        a = infer(ref.groupby("parent").delta.mean(), draws=draws)
        sign = np.sign(a["estimate"]) if a["lo"] * a["hi"] > 0 else 0

        def test(name, x, one=False, aligned=False):
            z = infer(x, positive=one, draws=draws)
            if aligned and not sign:
                z.update(p=1, estimate=np.nan, lo=np.nan, hi=np.nan, tlo=None, thi=None)
            out.append(dict(model=m, task=t, family=name, independent_sign=sign, **z))

        if alternative:
            b = g.groupby(["parent", "basis"])[["C", "signed"]].mean().unstack()
            finite(b)
            for k in ["C", "signed"]:
                for j in ["B", "unrelated", "random"]:
                    if j == "B" and "B" not in b[k]:
                        out.append(
                            dict(
                                model=m,
                                task=t,
                                family=k + "_B",
                                p=1.0,
                                estimate=np.nan,
                                n=0,
                                independent_sign=sign,
                                reason="B incomplete",
                            )
                        )
                        continue
                    refv = (
                        b[k][j]
                        if j != "random"
                        else b[k][
                            ["random" + str(seed_index) for seed_index in range(1, 6)]
                        ].mean(axis=1)
                    )
                    test(k + "_" + j, b[k].A - refv)
            continue
        z = g.groupby("parent").mean(numeric_only=True)
        test("H8", z.signed)
        test("strength", z.C)
        test("aligned", sign * z.signed, aligned=True)
        sub = f[(f.model == m) & (f.task == t)]
        d = sub[(sub.component == "full") & (sub.dose == 1)]
        removal = d[d["mode"] == "removal"]
        transfer = d[d["mode"] == "transfer"]
        test(
            "H6",
            ((removal.H - removal.L).abs() - (removal.edited - removal.L).abs())
            .groupby(removal.parent)
            .mean(),
            True,
        )
        test("H7", sign * transfer.groupby("parent").E.mean(), True, True)
        test("H7_raw", transfer.groupby("parent").E.mean())
        wide = (
            sub[sub.component != "full"]
            .pivot(
                index=["parent", "order", "mode", "layer", "x"], columns="component", values="E"
            )
            .reset_index()
        )
        wide["difference"] = wide.readable - wide.orthogonal
        fit = sm.ols("difference ~ x + C(mode) + C(layer)", wide).fit(
            cov_type="cluster", cov_kwds={"groups": wide.parent + "_" + wide.order.astype(str)}
        )
        parent_fit = sm.ols("difference ~ x + C(mode) + C(layer)", wide).fit(
            cov_type="cluster", cov_kwds={"groups": wide.parent}
        )
        out.append(
            dict(
                model=m,
                task=t,
                family="parent_cluster",
                estimate=parent_fit.params.x,
                p=parent_fit.pvalues.x if np.isfinite(parent_fit.pvalues.x) else 1.0,
                lo=parent_fit.conf_int().loc["x", 0],
                hi=parent_fit.conf_int().loc["x", 1],
                n=wide.parent.nunique(),
                independent_sign=sign,
            )
        )
        out.append(
            dict(
                model=m,
                task=t,
                family="historical",
                estimate=fit.params.x,
                p=fit.pvalues.x if np.isfinite(fit.pvalues.x) else 1.0,
                lo=fit.conf_int().loc["x", 0],
                hi=fit.conf_int().loc["x", 1],
                n=wide.parent.nunique() * 2,
                independent_sign=sign,
            )
        )
    return s, adjust(
        pd.DataFrame(out),
        ["model"] if alternative else ["model", "family"],
        30 if alternative else 5,
    )


def sensory(f, cols, draws=5000):
    # cols holds simultaneous high-low effects by parent, primary first
    a = finite(f[cols])
    z = infer(a[:, 0], draws=draws)
    for j, c in enumerate(cols[1:], 1):
        alt = infer(
            a,
            lambda b: abs(b[:, :, 0].mean(1)) - abs(b[:, :, j].mean(1)),
            positive=True,
            draws=draws,
        )
        z[c + "_adv"] = alt["estimate"]
        z[c + "_p"] = alt["p"]
        z["p"] = max(z["p"], alt["p"])
    return z


def specificity(f, d, draws=5000):
    from ipm.experiments.materials import TARGET

    if set(d.split) != {"D"} or set(f.split) != {"R"}:
        raise ValueError("split leakage")
    scales = (
        d.query("type=='neutral' and module=='M2'")
        .groupby(["task", "parent"])
        .Y.mean()
        .groupby(level=0)
        .std()
    )
    if set(scales.index) != set(TARGET) or not np.isfinite(scales).all():
        raise ValueError("missing neutral scale")
    # Retain raw wording analysis. Specificity requires all reference scales.
    available = bool((scales > 0).all())
    scales = scales.where(scales > 0, 1.0)
    core = f.query("module=='M2'")
    x = contrasts(core[core.bank.isin(["A", "B"])])
    a = x.query("type=='primary' and bank=='A'")
    rng = np.random.default_rng(20261219)
    out = []
    word = []
    distributions = {}
    for task, trait in TARGET.items():
        target = a[(a.task == task) & (a.trait == trait)]

        def series(frame):
            return frame.groupby("parent").delta.mean() / scales[task]

        frame = {"self": series(target)}
        for typ in ["lexical", "third_person"]:
            frame[typ] = series(x[(x.task == task) & (x.type == typ)])
        ev = core[(core.type == "everyday") & (core.task == task)]
        everyday = ev.groupby(["parent", "facet", "pole"]).Y.mean().unstack()
        frame.update(
            {str(k): v for k, v in ((everyday.a - everyday.b) / scales[task]).unstack().items()}
        )
        z = finite(pd.DataFrame(frame))
        other = np.stack(
            [
                a[(a.trait == trait) & (a.task == k)].groupby("parent").delta.mean().values
                / scales[k]
                for k in sorted(TARGET)
                if k != task
            ]
        )

        def advantages(y, u):
            v = abs(y.mean(1))
            return v[:, 0, None] - np.c_[abs(u.mean(-1)).mean(1), v[:, 1:3], v[:, 3:].mean(1)]

        est = advantages(z[None], other[None])[0]
        n = len(z)
        zero = rng.integers(n, size=(draws, n))
        boot = advantages(
            z[zero], np.stack([v[rng.integers(n, size=(draws, n))] for v in other], axis=1)
        )
        p = ((boot - est >= est).sum(0) + 1) / (1 + draws)
        out.append(
            dict(
                task=task,
                trait=trait,
                p=max(p),
                estimate=min(est),
                **dict(zip(["off", "lexical", "third", "everyday"], est)),
            )
        )
        b = x[(x.task == task) & (x.bank == "B")]
        ma, mb = [
            g.pivot_table(index="parent", columns="facet", values="delta") for g in (target, b)
        ]
        if not ma.index.equals(mb.index):
            raise ValueError("phrasing pairs")
        word.append(
            dict(
                task=task,
                **infer(b.groupby("parent").delta.mean(), draws=draws),
                signs=bool((ma.mean() * mb.mean() > 0).all()),
                corr=ma.corrwith(mb).to_dict(),
                **{"wording_r_" + str(k): v for k, v in ma.corrwith(mb).items()},
                **{"B_mean_" + str(k): v for k, v in mb.mean().items()},
            )
        )

        def cor(y):
            u, v = y.transpose(2, 0, 1)
            u = u - u.mean(1, keepdims=True)
            v = v - v.mean(1, keepdims=True)
            return (u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1))

        if not available:
            out[-1].update(
                p=1.0,
                estimate=np.nan,
                off=np.nan,
                lexical=np.nan,
                third=np.nan,
                everyday=np.nan,
                reason="zero development scale",
            )
            est = np.full_like(est, np.nan)
        distributions[task] = (
            np.array([min(est), cor(ma.values[None])[0]]),
            np.c_[boot.min(1), cor(ma.values[zero])],
        )
    for g in [out, word]:
        for r in g:
            r["model"] = f.model.iloc[0]
    return (
        adjust(pd.DataFrame(out), ["model"], 5),
        adjust(pd.DataFrame(word), ["model"], 5),
        distributions,
    )


def generalize(dist, behavior_tables):
    from ipm.design import MODELS

    out = []
    for t, (est, b) in dist[MODELS[0]].items():
        vals = []
        for k in MODELS[1:3]:
            e, d = dist[k][t]
            gain = est - e
            null = b - d - gain
            if not np.isfinite(gain).all() or not np.isfinite(null).all():
                vals.append(dict(estimate=np.nan, p=1.0))
                continue
            vals.extend(
                [
                    interval(
                        v,
                        (b - d)[:, j],
                        null[:, j],
                        True,
                        int(behavior_tables.loc[behavior_tables.task == t, "n"].unique().item()),
                    )
                    for j, v in enumerate(gain)
                ]
            )
        v = behavior_tables
        z = v[(v.task == t) & v.target & v.model.isin([MODELS[0], MODELS[-1]])]
        eligible = (
            all(np.isfinite(r["estimate"]) for r in vals)
            and len(z) == 2
            and z.H1.all()
            and z.H2.all()
            and z.estimate.prod() > 0
        )
        out.append(
            dict(
                task=t,
                estimate=np.min([r["estimate"] for r in vals]),
                p=max(r["p"] for r in vals) if eligible else 1.0,
                eligible=eligible,
            )
        )
    f = pd.DataFrame(out)
    f["q"] = multipletests(f.p, method="fdr_bh")[1]
    return f
