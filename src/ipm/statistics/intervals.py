import numpy as np
import pandas as pd

from .inference import adjust, finite, infer


def tost(delta, s, sd):
    rows = []
    for model, t in sd[["model", "task"]].itertuples(index=False, name=None):
        r = sd[(sd.model == model) & (sd.task == t) & (sd.scenario == "one")]
        if len(r) != 1:
            raise ValueError("calibration identity")
        for family, f, col, n in [
            ("H1", delta, "delta", int(r.n_behavior.iat[0])),
            ("H8", s, "signed", int(r.n_edit.iat[0])),
        ]:
            a = f[(f.model == model) & (f.task == t)].groupby("parent")[col].mean()
            if len(a) != n:
                raise ValueError("parent count")
            rows.append(
                dict(
                    model=model,
                    task=t,
                    family=family,
                    **equivalence(a, r[family + "_sd"].iat[0], family),
                )
            )
    z = adjust(pd.DataFrame(rows), ["model", "family"], 5)
    z["equivalent"] = z.inside & (z.q < 0.05)
    return z


def transition_intervals(x, y, parent, draws=5000):
    h = np.sign(finite(x))
    low_sign = np.sign(finite(y))
    f = pd.DataFrame(
        dict(
            parent=parent,
            difference=(h - low_sign) / 2,
            reversal=h * low_sign < 0,
            valid=h * low_sign != 0,
        )
    )
    a = f.groupby("parent").agg(dict(difference="mean", reversal="sum", valid="sum"))
    z = infer(a.difference, draws=draws)
    rng = np.random.default_rng(20261219)
    b = a[["reversal", "valid"]].values[rng.integers(len(a), size=(draws, len(a)))].sum(1)
    good = b[:, 1] > 0
    z["empty_draws"] = int((~good).sum())
    if good.any():
        z["reversal_lo"], z["reversal_hi"] = np.quantile(b[good, 0] / b[good, 1], [0.025, 0.975])
    return z


def equivalence(x, sd, kind):
    from scipy.stats import sem, t

    from .inference import finite

    a = finite(x)
    width = {"H1": 0.4, "H8": 0.5}[kind] * sd
    if width <= 0 or not np.isfinite(width) or len(a) < 2 or not sem(a) > 0:
        raise ValueError("unavailable variance")
    e = sem(a)
    df = len(a) - 1
    center = a.mean()
    bound = t.ppf(0.95, df) * e
    return dict(
        margin=width,
        estimate=center,
        lo90=center - bound,
        hi90=center + bound,
        inside=bool(abs(center) + bound < width),
        p=max(t.sf((center + width) / e, df), t.cdf((center - width) / e, df)),
    )
