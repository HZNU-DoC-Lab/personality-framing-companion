from __future__ import annotations

import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.linalg import qr
from scipy.stats import norm

from ipm.io import file_digest as file_sha256

PRIMARY = {
    ("conscientiousness", "working_memory"),
    ("conscientiousness", "conflict_control"),
    ("conscientiousness", "response_inhibition"),
    ("neuroticism", "emotion_matching"),
    ("neuroticism", "negative_anticipation"),
}


def bh(values: pd.Series) -> pd.Series:
    p = values.to_numpy(float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 1.0
    for rank_index in range(len(p) - 1, -1, -1):
        index = order[rank_index]
        running = min(running, p[index] * len(p) / (rank_index + 1))
        adjusted[index] = running
    return pd.Series(adjusted, index=values.index)


def diagnostics(fit):
    h, singular = fit.model.hessian(fit.params_object)
    info = np.linalg.eigvalsh(-(h + h.T) / 2)
    random = np.linalg.eigvalsh(fit.cov_re)
    covariance = np.asarray(fit.cov_params())
    return dict(
        converged=bool(fit.converged),
        singular=bool(singular),
        information_spectrum=info.tolist(),
        random_spectrum=random.tolist(),
        fixed_rank=int(np.linalg.matrix_rank(fit.model.exog)),
        fixed_columns=int(fit.model.exog.shape[1]),
        condition=float(np.linalg.cond(h)) if np.isfinite(np.linalg.cond(h)) else None,
        variance_valid=bool(
            np.isfinite(covariance).all() and np.linalg.eigvalsh(covariance).min() > 0
        ),
        interior=bool(random.min() > 1e-8 and info.min() > 0),
    )


def fit_model(
    frame: pd.DataFrame, model_id: str, output: Path
) -> tuple[object, dict, object, list[str]]:
    formula = (
        "semantic_logit_contrast ~ pole_code * C(trait) * C(task) "
        "+ pole_code * C(task_variable) + C(description_number) "
        "+ C(wrapper_id) + C(answer_order)"
    )
    endog, expanded = patsy.dmatrices(formula, frame, return_type="dataframe")
    # Nested task-variable coding creates exact aliases under treatment coding.
    # Remove only linearly redundant columns using deterministic pivoted QR;
    # retain the complete design_info so marginal contrasts use the identical
    # frozen formula and the same retained column set.
    _, triangular, pivots = qr(expanded.to_numpy(), mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(triangular))
    tolerance = max(expanded.shape) * np.finfo(float).eps * diagonal.max()
    rank = int(np.sum(diagonal > tolerance))
    kept_indices = sorted(int(value) for value in pivots[:rank])
    kept_names = [expanded.columns[index] for index in kept_indices]
    dropped_names = [name for name in expanded.columns if name not in kept_names]
    exog = expanded[kept_names]
    exog_re = pd.DataFrame(
        {"Intercept": np.ones(len(frame)), "pole_code": frame["pole_code"].to_numpy(float)},
        index=frame.index,
    )
    model = sm.MixedLM(endog.iloc[:, 0], exog, groups=frame["item_id"], exog_re=exog_re)
    errors = []
    result = None
    for method in ("lbfgs", "powell"):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                candidate = model.fit(reml=False, method=method, maxiter=600, disp=False)
            result = candidate
            report = {
                "model_id": model_id,
                "formula": formula,
                "random_effects": "1 + pole_code | item_id",
                "expanded_fixed_columns": int(expanded.shape[1]),
                "fixed_design_rank": rank,
                "dropped_exact_aliases": dropped_names,
                "optimizer": method,
                "converged": bool(candidate.converged),
                "nobs": int(candidate.nobs),
                "warnings": [str(value.message) for value in caught],
            }
            if candidate.converged:
                break
        except Exception as exc:  # retain exact diagnostics; never change formula silently
            errors.append(f"{method}: {type(exc).__name__}: {exc}")
    if result is None or not result.converged:
        raise RuntimeError(f"Frozen mixed model failed for {model_id}: {errors}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    report["fit_errors"] = errors
    report["object_sha256"] = file_sha256(output)

    report["numerical_diagnostics"] = diagnostics(result)
    return result, report, expanded.design_info, kept_names


def contrasts(
    result: object, frame: pd.DataFrame, model_id: str, design_info: object, kept_names: list[str]
) -> list[dict]:
    names = list(result.fe_params.index)
    covariance = result.cov_params().loc[names, names].to_numpy(float)
    beta = result.fe_params.to_numpy(float)
    rows = []
    for (trait, task), subset in frame.groupby(["trait", "task"], sort=True):
        high = subset.copy()
        high["pole_code"] = 0.5
        low = subset.copy()
        low["pole_code"] = -0.5
        high_design = pd.DataFrame(
            np.asarray(patsy.build_design_matrices([design_info], high)[0]),
            columns=design_info.column_names,
        )[kept_names]
        low_design = pd.DataFrame(
            np.asarray(patsy.build_design_matrices([design_info], low)[0]),
            columns=design_info.column_names,
        )[kept_names]
        x_high = high_design.to_numpy()
        x_low = low_design.to_numpy()
        contrast = (x_high - x_low).mean(axis=0)
        estimate = float(contrast @ beta)
        se = float(np.sqrt(max(0.0, contrast @ covariance @ contrast)))
        z = estimate / se if se > 0 else math.nan
        p = float(2 * norm.sf(abs(z))) if math.isfinite(z) else math.nan
        rows.append(
            {
                "model_id": model_id,
                "trait": trait,
                "task": task,
                "family": "primary" if (trait, task) in PRIMARY else "secondary_specificity",
                "estimate": estimate,
                "standard_error": se,
                "z": z,
                "p_value": p,
                "ci_low": estimate - 1.96 * se,
                "ci_high": estimate + 1.96 * se,
                "observed_high_minus_low": float(
                    subset.loc[subset["pole"] == "high", "semantic_logit_contrast"].mean()
                    - subset.loc[subset["pole"] == "low", "semantic_logit_contrast"].mean()
                ),
            }
        )
    return rows
