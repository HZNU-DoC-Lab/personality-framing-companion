"""Audit all M7 error differences and multiplicity families using Python 3.11+."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "aggregates"
MODELS = {"qwen35_4b": "4B", "qwen35_08b": "0.8B"}
ANALYSES = ("primary", "endpoint", "task")
PREDICTORS = ("baseline", "R", "G", "both")
PAIRS = {"Holm": ((1, 2),), "BH": ((0, 1), (0, 2), (1, 3), (2, 3))}
KEYS = {(m, a) for m in MODELS for a in ANALYSES}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b, label):
    require(math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=0), label)


def adjust(values, method):
    """Holm step-down or Benjamini-Hochberg step-up, restored to input order."""
    require(method in PAIRS and all(0 <= x <= 1 for x in values), "Invalid family")
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    q = [0.0] * n
    if method == "Holm":
        bound = 0.0
        for rank, i in enumerate(order):
            bound = max(bound, values[i] * (n - rank))
            q[i] = min(1.0, bound)
    else:
        bound = 1.0
        for rank in reversed(range(n)):
            i = order[rank]
            bound = min(bound, n * values[i] / (rank + 1))
            q[i] = bound
    return q


def validate_losses(folder, means):
    """Optional local audit. Never write or print individual observations."""
    for i, model in enumerate(MODELS):
        for name in ANALYSES:
            values = rows(folder / f"{name}{i}-loss.csv")
            require(len(values) == len({r["parent"] for r in values}) == 50,
                    "Expected 50 distinct questions")
            require(Counter(r["task"] for r in values) == {f"T{j}": 10 for j in range(1, 6)},
                    "Expected ten questions per task")
            for k, key in enumerate(PREDICTORS):
                losses = [float(r[key]) for r in values]
                require(all(math.isfinite(v) and v >= 0 for v in losses), "Invalid loss")
                close(math.fsum(losses) / 50, means[model, name][k], "Mean loss mismatch")


def audit(data=DATA, losses=None):
    src = data / "m7"
    means = {}
    for r in rows(src / "mean_errors.csv"):
        key = r["model"], r["analysis"]
        require(key not in means and r["n"] == "50", "Repeated cell or wrong sample size")
        means[key] = [float(r[p]) for p in PREDICTORS]
        require(all(math.isfinite(x) and x >= 0 for x in means[key]), "Invalid mean")
    require(set(means) == KEYS, "Incomplete mean table")
    if losses is not None:
        validate_losses(losses, means)
    unavailable = rows(src / "availability.csv")
    require(len(unavailable) == 2 and {r["model"] for r in unavailable} == set(MODELS)
            and all((r["analysis"], r["status"], r["reason"]) ==
                    ("ridge", "unavailable", "invalid axis") for r in unavailable),
            "Unexpected ridge status")
    primary = rows(data / "prediction.csv")
    require(len(primary) == 2 and {r["model"] for r in primary} == set(MODELS.values()),
            "Incorrect Figure 4 cells")
    results = []
    for method, pairs in PAIRS.items():
        records = rows(src / f"M7_{method}.csv")
        expected = {(m, a, l, r) for m, a in KEYS for l, r in pairs}
        actual = {(r["model"], r["analysis"], int(r["left"]), int(r["right"])) for r in records}
        require(actual == expected and len(records) == len(expected), "Incomplete or duplicate contrasts")
        for analysis in ANALYSES:
            family = [r for r in records if r["analysis"] == analysis]
            adjusted = adjust([float(r["p"]) for r in family], method)
            for r, q in zip(family, adjusted):
                model = r["model"]
                key = model, analysis
                l, h = int(r["left"]), int(r["right"])
                delta = means[key][l] - means[key][h]
                require(r["n"] == "50" and r["tlo"] == r["thi"] == "", "Unexpected interval fields")
                lo, hi = float(r["lo"]), float(r["hi"])
                require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "Invalid interval")
                close(delta, r["estimate"], "Error difference mismatch")
                close(q, r["q"], "Adjusted probability mismatch")
                if method == "Holm" and analysis == "primary":
                    ref = next(x for x in primary if x["model"] == MODELS[model])
                    for k in ("n", "estimate", "lo", "hi", "p", "q"):
                        close(ref[k], r[k], "Figure 4 comparison mismatch")
                    for name, value in zip(PREDICTORS, means[key]):
                        close(ref[name], value, "Figure 4 error mismatch")
                results.append(dict(model=model, analysis=analysis, method=method,
                                    left=PREDICTORS[l], right=PREDICTORS[h],
                                    recalculated_difference=delta, recalculated_q=q,
                                    reported_lo=lo, reported_hi=hi, reported_p=float(r["p"])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss-dir", type=Path, help="Optional authorised directory of six loss CSVs")
    parser.add_argument("--out", type=Path, help="New aggregate CSV, never overwrites existing files")
    args = parser.parse_args()
    result = audit(losses=args.loss_dir)
    if args.out:
        with args.out.open("x", newline="", encoding="utf-8") as dest:
            writer = csv.DictWriter(dest, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    print("M7 verified: 30 error differences, 6 Holm and 24 BH adjusted probabilities.")
    if args.loss_dir:
        print("Six sets of local question losses matched all 24 mean errors.")
    print("Bootstrap intervals and raw p values are reported inputs, not refitted.")


if __name__ == "__main__":
    main()
