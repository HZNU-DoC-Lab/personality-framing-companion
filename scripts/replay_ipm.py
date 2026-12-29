"""Re-estimate the historical five-condition comparison from public group distances."""
from pathlib import Path

import numpy as np
import pandas as pd
from ipm.statistics.similarity import compare

data = pd.read_csv("data/aggregates/group_distances.csv")
ref = pd.read_csv("data/aggregates/similarity.csv")
conditions = sorted(data.row_condition.unique())
if len(conditions)!=5 or len(ref)!=8 or len(data)!=150:
    raise ValueError("Expected six 5 by 5 matrices and eight comparisons")
matrices = {}
for system,g in data.groupby("system"):
    pivot = g.pivot(index="row_condition", columns="column_condition", values="correlation_distance")
    if sorted(pivot.index)!=conditions or sorted(pivot.columns)!=conditions:
        raise ValueError("Condition mismatch")
    matrices[system] = pivot.loc[conditions, conditions].to_numpy()
out = ref[["model_id","cohort"]].copy()
cols = ["spearman_rho","exact_one_sided"]
out[cols] = [compare(matrices[r.model_id],matrices[r.cohort]) for r in out.itertuples()]
np.testing.assert_allclose(out[cols], ref[cols], rtol=0, atol=1e-12)
Path("outputs").mkdir(exist_ok=True)
out.to_csv("outputs/similarity.csv",index=False)
print("8 comparisons, 120 permutations each. Maximum absolute difference:", abs(out[cols]-ref[cols]).to_numpy().max())

