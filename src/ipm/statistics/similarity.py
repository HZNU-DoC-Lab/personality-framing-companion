"""Exact one-sided rank comparison of five-condition dissimilarity matrices."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ipm.statistics.aggregates import load
from ipm.workflow import external


def compare(x, y):
    """Permute rows and corresponding columns together, keeping the diagonal out."""
    for a in (x, y):
        if a.shape != (5, 5) or not np.isfinite(a).all() or not np.allclose(a, a.T):
            raise ValueError("Expected symmetric 5 by 5 matrices")
    idx = np.triu_indices(5, 1)
    observed = spearmanr(x[idx], y[idx]).statistic
    if not np.isfinite(observed):
        raise ValueError("Undefined rank correlation")
    null = [spearmanr(x[np.ix_(p, p)][idx], y[idx]).statistic for p in permutations(range(5))]
    return float(observed), float(np.mean(np.array(null) >= observed - 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = pd.read_csv(external(args.inputs))
    layout = sorted(data.row_condition.unique())
    matrices = {}
    for system, g in data.groupby("system"):
        matrix = g.pivot(
            index="row_condition", columns="column_condition", values="correlation_distance"
        )
        if set(matrix.columns) != set(layout) or set(matrix.index) != set(layout):
            raise ValueError("Conditions differ")
        matrices[system] = matrix.loc[layout, layout].to_numpy()
    results = load("similarity")[["model_id", "cohort", "condition_count"]].copy()
    for i, row in results.iterrows():
        results.loc[i, ["spearman_rho", "exact_one_sided"]] = compare(
            matrices[row.model_id], matrices[row.cohort]
        )
    dest = external(args.out)
    dest.parent.mkdir(exist_ok=True, parents=True)
    results.to_csv(dest, index=False, mode="x")
