"""Aggregate checks and standalone definitions of the intervention contrasts."""

from ipm.assets import ROOT as ROOT, asset

import numpy as np
import pandas as pd


MODELS = ["4B", "0.8B", "2B Base", "OLMo"]
TASKS = ["Change detection", "Emotion matching", "Conflict", "Cue following", "Anticipation"]


def load(name):
    return pd.read_csv(asset(f"data/aggregates/{name}.csv"))


def slope(dose, effect, removal=False):
    """One mapping, layer and mode. Effects must be relative to own baseline."""
    x, y = np.asarray(dose, float), np.asarray(effect, float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite([x, y]).all() or not x @ x:
        raise ValueError("Expected paired finite values and nonzero dose range")
    return float((-1 if removal else 1) * (x @ y) / (x @ x))


def contrasts(aligned, orthogonal):
    """Last axis enumerates matched observations within a question."""
    a, o = np.asarray(aligned, float), np.asarray(orthogonal, float)
    if a.shape != o.shape or not a.size or not np.isfinite([a, o]).all():
        raise ValueError("Need matched, nonempty, finite slopes")
    return (a - o).mean(-1), (abs(a) - abs(o)).mean(-1)


def bh(p):
    values = np.asarray(p, float)
    if values.ndim != 1 or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Invalid family")
    order = values.argsort()
    adj = values[order] * len(values) / np.arange(1, len(values) + 1)
    return np.minimum.accumulate(adj[::-1])[::-1][order.argsort()]


def checks():
    if not __debug__:
        raise RuntimeError("Run checks without the -O flag")
    b, g, n, p = map(load, ["behavior", "edits", "norms", "prediction"])
    assert len(b) == 20 and b.n.eq(120).all() and not b.duplicated(["model", "task"]).any()
    assert (b.H1.sum(), (b.H1 & b.H2).sum(), b.H3.sum()) == (5, 2, 0)
    for _, x in b.groupby("model"):
        np.testing.assert_allclose(bh(x.p), x.q)
    for _, x in g.groupby(["model", "precision", "family"]):
        assert len(x) == x.task.nunique() == 5
        np.testing.assert_allclose(bh(x.p), x.q)
    strength = g[g.family == "strength"]
    assert len(strength) == 20 and strength.estimate.lt(0).all() and strength.q.lt(0.001).all()
    assert (
        len(
            g.query(
                "family == 'H8' and precision == 'BF16' and model == '4B' and q < .05 and estimate > 0"
            )
        )
        == 0
    )
    assert (n.requested_max <= 1e-5).all()
    t = (
        n.assign(matches=n.pairs - n.mismatch)
        .groupby(["model", "precision"])
        .sum(numeric_only=True)
    )
    assert t.pairs.eq(21600).all()
    assert t.matches.to_dict() == {
        ("4B", "BF16"): 52,
        ("0.8B", "BF16"): 42,
        ("4B", "FP32"): 21600,
        ("0.8B", "FP32"): 21600,
    }
    np.testing.assert_allclose(p.R - p.G, p.estimate)
    assert list((100 * (1 - p.G / p.R)).round()) == [23, 46]
    assert p.n.eq(50).all() and p.q.lt(0.001).all()
    a = load("accuracy")
    np.testing.assert_allclose(100 * a.estimate, a.pp)
    r = load("readout")
    assert (len(r), (r.read_q < 0.05).sum(), r.selective.sum(), r.process_eligible.sum()) == (
        15,
        2,
        4,
        0,
    )
    assert load("basis").estimate.count() == 20
    assert np.isclose(load("similarity").exact_one_sided.min(), 0.175)
    print(
        "Behavior 5/20 detected, 2 reliable, 0 specific. Strength negative in 10/10 at both precisions."
    )
    print("Error reduction (%)", dict(zip(p.model, (100 * (1 - p.G / p.R)).round(2))))


if __name__ == "__main__":
    checks()
