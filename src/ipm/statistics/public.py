"""Recompute quantities identifiable from the released aggregate inputs."""

import argparse
from pathlib import Path
import numpy as np

from ipm.statistics.aggregates import bh, load, ROOT


def holm(p):
    a = np.asarray(p, float)
    if a.ndim != 1 or not np.all((a >= 0) & (a <= 1)):
        raise ValueError("Invalid family")
    i = a.argsort()
    return np.minimum(1, np.maximum.accumulate(a[i] * np.arange(len(a), 0, -1)))[i.argsort()]


def corrected(table, by, size):
    t = table.copy()
    groups = t.groupby(by, sort=False) if by else [(None, t)]
    for _, g in groups:
        if len(g) != size or set(g.task) != {f"T{i}" for i in range(1, 6)}:
            raise ValueError("Incomplete family")
        t.loc[g.index, "recalculated_q"] = bh(g.p)
    np.testing.assert_allclose(t.q, t.recalculated_q, rtol=0, atol=1e-12)
    return t


def recalculate():
    b = corrected(load("behavior"), ["model"], 5)
    a = load("accuracy")
    r = load("readout")
    edits = corrected(load("edits"), ["model", "precision", "family"], 5)
    basis = corrected(load("basis"), [], 30)
    p = load("prediction")
    b["detected"] = b.recalculated_q < 0.05
    np.testing.assert_array_equal(b.detected, b.H1)
    b["reliable"] = b.detected & b.H2
    a["change_pp"] = 100 * a.estimate
    np.testing.assert_allclose(a.change_pp, a.pp, rtol=0, atol=1e-12)
    r["eligible"] = (
        (r.read_q < 0.05)
        & (r.q < 0.05)
        & (r.lexical_adv > 0)
        & (r.third_person_adv > 0)
        & r.selective
    )
    np.testing.assert_array_equal(r.eligible, r.process_eligible)
    p["error_difference"] = p.R - p.G
    p["reduction_percent"] = 100 * p.error_difference / p.R
    p["holm"] = holm(p.p)
    np.testing.assert_allclose(p.holm, p.q, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.estimate, p.error_difference, rtol=0, atol=1e-12)
    # Undefined signs keep their correction slot but do not receive an estimate.
    for t in (edits, basis):
        t["estimable"] = t.estimate.notna()
        if not t.loc[~t.estimable, "p"].eq(1).all():
            raise ValueError("Missing endpoint was not reserved")
    k = ["model", "task", "family"]
    paired = edits[edits.precision == "BF16"].merge(
        edits[edits.precision == "FP32"],
        on=k,
        validate="1:1",
        suffixes=("_bf16", "_local"),
        how="outer",
        indicator=True,
    )
    if not paired.pop("_merge").eq("both").all():
        raise ValueError("Unpaired precision comparison")
    ok = paired.estimable_bf16 & paired.estimable_local
    paired["sign_agrees"] = (
        (np.sign(paired.estimate_bf16) == np.sign(paired.estimate_local))
        .astype("boolean")
        .where(ok)
    )
    paired["decision_agrees"] = (
        ((paired.recalculated_q_bf16 < 0.05) == (paired.recalculated_q_local < 0.05))
        .astype("boolean")
        .where(ok)
    )
    joint = b[["model", "task", "H2", "p"]].merge(
        edits[edits.family == "H8"][["model", "task", "precision", "estimate", "p"]],
        on=["model", "task"],
        suffixes=("_behavior", "_signed"),
        validate="1:m",
    )
    joint["p"] = np.where(joint.H2, np.maximum(joint.p_behavior, joint.p_signed), 1.0)
    joint["q"] = joint.groupby(["model", "precision"]).p.transform(bh)
    joint["joint"] = joint.estimate.gt(0) & joint.q.lt(0.05)
    return dict(
        joint=joint,
        behavior=b,
        accuracy=a,
        readout=r,
        edits=edits,
        basis=basis,
        prediction=p,
        precision=paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/statistics")
    dest = parser.parse_args().out.resolve()
    if dest.is_relative_to(ROOT) and not dest.is_relative_to(ROOT / "build"):
        parser.error("Choose build/ or an external output directory")
    tables = recalculate()
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(dest / (name + ".csv"), index=False)
        print(name, len(df))
    print(
        tables["prediction"][
            ["model", "error_difference", "reduction_percent", "holm"]
        ].to_string(index=False)
    )
