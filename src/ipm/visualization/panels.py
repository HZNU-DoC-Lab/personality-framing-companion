"""Map aggregate estimates or refitted outputs to the five manuscript tables."""

import argparse
from pathlib import Path

import pandas as pd

from ipm.assets import asset
from ipm.design import MODELS
from ipm.io import file_digest
from ipm.statistics.aggregates import ROOT, load

LABELS = dict(zip(MODELS, ["4B", "0.8B", "2B Base", "OLMo"]))
NODES = [
    (f"M6{x}{j}", LABELS[MODELS[j]], p)
    for j in range(2)
    for x, p in [("E", "BF16"), ("F", "FP32")]
]


def frames(base):
    if base is None:
        names = ("behavior", "accuracy", "readout", "edits", "norms", "prediction")
        b, a, r, e, n, p = map(load, names)
        numeric = (
            n.assign(delivered=n.pairs - n.mismatch)
            .groupby(["model", "precision"])[["pairs", "delivered"]]
            .sum()
        )
        norm = []
        for node, model, precision in NODES:
            z = numeric.loc[model, precision]
            if (
                not n[(n.model == model) & (n.precision == precision)]
                .requested_max.le(1e-5)
                .all()
            ):
                raise ValueError("Requested magnitudes exceed tolerance")
            norm.append((node, z.pairs, z.delivered, z.pairs))
        # No row-level length audit for the alternate basis in the public archive.
        supplied = pd.read_csv(asset("data/panels/norms.csv")).set_index("node").loc["M8B0"]
        norm.append(("M8B0", supplied.request, supplied.delivered, supplied.pairs))
    else:

        def table(k, name):
            return pd.read_csv(base / k / (name + ".csv"))

        def stack(prefix, name, n):
            return pd.concat([table(prefix + str(i), name) for i in range(n)], ignore_index=True)

        b = stack("M234", "H1", 4)
        b = b[b.target].merge(
            stack("M234", "H3", 4)[["model", "task", "H3"]], on=["model", "task"], validate="1:1"
        )
        a = stack("M234", "accuracy", 4)
        a["pp"] = 100 * a.estimate
        r = stack("M5L", "H4_eligibility", 3)
        e = pd.concat([table(k, "intervention_gates").assign(precision=v) for k, _, v in NODES])
        norm = []
        for k in [x[0] for x in NODES] + ["M8B0"]:
            z = table(k, "precision_audit")
            norm.append((k, z.requested.le(1e-5).sum(), z.realized.le(1e-5).sum(), len(z)))
        f = table("M7", "M7_Holm")
        p = f[f.analysis == "primary"].copy()
        for i, model in enumerate(MODELS[:2]):
            errors = table("M7", "primary" + str(i) + "-loss")
            for key in ("baseline", "R", "G", "both"):
                p.loc[p.model == model, key] = errors[key].mean()
        for df in [b, a, r, e, p]:
            df["model"] = df.model.map(LABELS)
            if df.model.isna().any():
                raise ValueError("Unknown model")
    keys = ["model", "task"]
    b = b.merge(a[keys + ["pp"]], on=keys, validate="1:1")
    b["reliable"] = b.H1 & b.H2
    b = b.rename(
        columns=dict(
            H1="detected", estimate="margin", pp="accuracy_pp", lo="margin_lo", hi="margin_hi"
        )
    )
    r = (
        r.rename(columns=dict(process_eligible="eligible"))
        .drop(columns=["q"])
        .rename(columns=dict(read_q="q"))
    )
    rows = []
    for _, model, precision in NODES:
        part = e[(e.model == model) & (e.precision == precision)]
        for t in range(1, 6):
            task = f"T{t}"
            side = part[part.task == task].set_index("family", verify_integrity=True)
            row = dict(model=model, precision=precision, task=task)
            for label, fam in [
                ("signed", "H8"),
                ("strength", "strength"),
                ("transfer", "H7"),
                ("removal", "H6"),
            ]:
                z = side.loc[fam]
                row[label + "_q"] = z.q if pd.notna(z.estimate) else float("nan")
                if fam in ("H8", "strength"):
                    row.update({label: z.estimate, label + "_lo": z.lo, label + "_hi": z.hi})
            rows.append(row)
    p = p.rename(
        columns={
            "R": "readout",
            "G": "gradient",
            "estimate": "reduction",
            "lo": "reduction_lo",
            "hi": "reduction_hi",
            "q": "adjusted_p",
        }
    )
    p["model"] = p.model.map({v: k for k, v in LABELS.items()})
    result = dict(
        behavior=b,
        readout=r,
        interventions=pd.DataFrame(rows),
        norms=pd.DataFrame(norm, columns=["node", "request", "delivered", "pairs"]),
        prediction=p,
    )
    for name, frame in result.items():
        template = pd.read_csv(asset(f"data/panels/{name}.csv"))
        order = {
            "behavior": keys,
            "readout": keys,
            "prediction": ["model"],
            "interventions": ["model", "precision", "task"],
            "norms": ["node"],
        }[name]
        if len(frame) != len(template):
            raise ValueError("Incorrect denominator for " + name)
        result[name] = template[order].merge(
            frame[list(template)], on=order, validate="1:1", how="left", indicator=True
        )
        if not result[name].pop("_merge").eq("both").all():
            raise ValueError("Missing keys in " + name)
        result[name] = result[name][list(template)]
    result["behavior"]["specific"] = (
        result["behavior"][keys].merge(b[keys + ["H3"]], on=keys, validate="1:1").H3
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results", type=Path, help="Full workflow output or the refitted subdirectory"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == ROOT or (
        ROOT in args.out.resolve().parents
        and (ROOT / "build") not in args.out.resolve().parents
        and args.out.resolve() != ROOT / "build"
    ):
        parser.error("Use build/ or a destination outside the repository")
    tables = frames(args.results)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in tables.items():
        path = args.out / (name + ".csv")
        data.to_csv(path, index=False)
        print(name, len(data), file_digest(path))
