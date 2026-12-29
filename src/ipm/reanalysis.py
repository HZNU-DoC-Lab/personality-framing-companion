"""Refit the paper comparisons from authorised row-level exports, without model weights."""

from pathlib import Path

import numpy as np
import pandas as pd

from ipm.design import GRID, MODELS
from ipm.io import digest, file_digest, read
from ipm.stages import evaluate, validate_edits
from ipm.statistics import audit, criteria, estimates, inference
from ipm.statistics.controls import functional
from ipm.workflow import run_stage


def refit(root, base):
    """Require a digest for every file read. Keep the output separate from source records."""
    index = read(root / "refit.json")
    if not index or not index.get("files") or not index.get("registration"):
        raise ValueError("Expected a registered, checksum-indexed row-level export")
    for name, sha in index["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_digest(path) != sha:
            raise ValueError("Row-level source mismatch")

    from ipm.records import index as from_receipts

    if "receipts" in index and from_receipts(root, index["registration"]) != index:
        raise ValueError("Measurement receipts or files changed")
    grad_keys = {f"M5G{i}/gradient.parquet" for i in (0, 1, 3)}
    has_grad = grad_keys.intersection(index["files"])
    if has_grad and has_grad != grad_keys:
        raise ValueError("Supply all three gradient records or use the original subset")

    def load(key, stem):
        name = f"{key}/{stem}.parquet"
        if name not in index["files"]:
            raise ValueError("Missing record digest: " + name)
        f = pd.read_parquet(root / name)
        if set(f.model) != {MODELS[int(key[-1])]}:
            raise ValueError("Mixed model identities")
        return f

    def compute(tmp, cache):
        def save(key, stem, df):
            path = tmp / key
            path.mkdir(exist_ok=True)
            if df.empty:
                raise ValueError("Empty table: " + key + "/" + stem)
            df.to_csv(path / (stem + ".csv"), index=False)

        dist, global_tables = {}, []
        for i, model in enumerate(MODELS):
            j = str(i)
            key = "M234" + j
            d = load("M1D" + j, "behavior")
            r = load(key, "behavior")
            for frame, split, size in [(d, "D", 20), (r, "R", 120)]:
                f = frame[frame["set"] == "Core"]
                counts = f.groupby("task").parent.nunique()
                if set(frame.split) != {split} or len(counts) != 5 or not counts.eq(size).all():
                    raise ValueError("Incomplete split")
                if not np.allclose(frame.Y, frame.sign * (frame.logitA - frame.logitB)):
                    raise ValueError("Outcome coding")
            if set(d.parent) & set(r.parent):
                raise ValueError("Development and evaluation parents overlap")
            h, delta = inference.behavior(r)
            a, b, dist[model] = inference.specificity(r, d)
            global_tables.append(h)
            if has_grad and i != 2:
                grad = load("M5G" + j, "gradient")
                save("M5G" + j, "H5", estimates.gradients(grad))
                save("M5G" + j, "H5_depth", criteria.profile(grad, gradient=True))
            for name, df in dict(
                H1=h, accuracy=estimates.accuracy(r), **criteria.behavior_gates(h, delta, a, b)
            ).items():
                save(key, name, df)
            if i < 3:
                dev = load("M1L" + j, "standard")
                standard = load("M5L" + j, "standard")
                checks = functional(dev)
                tests = estimates.read_tests(standard)
                save("M5L" + j, "H4", tests)
                save("M5L" + j, "H4_eligibility", criteria.read_gate(tests, checks["functional"]))
            if i >= 2:
                continue
            for node in ["M6E" + j, "M6F" + j] + (["M8B0"] if i == 0 else []):
                control = node.startswith("M8B")
                edits = pd.concat(
                    [load(node, f"shard-{k:03}-of-008") for k in range(8)], ignore_index=True
                )
                validate_edits(edits, 120, list(GRID[model][1:4]), control, include_b=False)
                save(node, "precision_audit", audit.audit_edits(edits, node.startswith("M6F")))
                slopes, tests = inference.intervention(
                    edits, estimates.sign_reference(r), alternative=control
                )
                save(node, "tests", tests)
                if not control:
                    save(node, "joint", estimates.joint(h, tests))
                    if node.startswith("M6E"):
                        primary_edits = edits
                    else:
                        save(node, "precision_pairs", audit.comparison(primary_edits, edits))
                    save(
                        node,
                        "intervention_gates",
                        criteria.edits(edits, slopes, tests, h)["intervention_gates"],
                    )
            load("M6E" + j, "common")
            load("M5G" + j, "validation")
        allh = inference.adjust(pd.concat(global_tables, ignore_index=True), ["target"])
        allh["H1"] = allh.q < 0.05
        allh["stable"] = allh.H1 & allh.H2
        allh["enhanced_support"] = allh.H1 & allh.H2_enhanced
        save("M9", "H1_global", allh)
        save("M9", "H9", inference.generalize(dist, allh))
        if not has_grad:
            from ipm.io import atomic

            atomic(
                tmp / "gradient-scope.json",
                dict(reason="Legacy record subset has no H5 measurement tables"),
            )
        (tmp / "M7").mkdir()
        evaluate("M7", "r2_prediction", root, root, tmp / "M7", cache, identity, index, {})

    base.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    identity = digest(
        [index, {p.relative_to(code).as_posix(): file_digest(p) for p in code.rglob("*.py")}]
    )
    print(run_stage(base, "refitted", identity, compute))
