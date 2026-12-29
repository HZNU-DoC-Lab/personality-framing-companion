"""Evaluate the 24 prespecified nodes from an external, authorised input bundle."""

import numpy as np
import pandas as pd

from ipm.design import EXTRA, GRID, MODELS, TARGET
from ipm.experiments.eligibility import checked_roles
from ipm.experiments.materials import load_bank, r_size, require
from ipm.io import atomic, file_digest, read
from ipm.statistics import criteria as extra
from ipm.statistics import estimates as rs
from ipm.statistics.calibration import update
from ipm.statistics.controls import functional, tasks
from ipm.statistics.inference import (
    adjust,
    behavior,
    generalize,
    intervention,
    m7,
    ridge,
    specificity,
)


def evaluate(stage, op, root, base, dst, cache, identity, registry, models):
    """Keep each model and split separate until the matched comparison."""

    def save(n, x):
        rs.save(dst, n, x)

    def get(s, n="behavior"):
        return pd.read_parquet(base / s / (n + ".parquet"))

    if op == "r2_models":
        dist = {}
        h = []
        for j, k in enumerate(MODELS):
            f = get("M234" + str(j))
            h.append(pd.read_csv(base / ("M234" + str(j)) / "H1.csv"))
            dist[k] = specificity(f, get("M1D" + str(j)))[2]
        allh = adjust(pd.concat(h, ignore_index=True), ["target"])
        allh["H1"] = allh.q < 0.05
        allh["stable"] = allh.H1 & allh.H2
        allh["enhanced_support"] = allh.H1 & allh.H2_enhanced
        save("H1_global", allh)
        save("H9", generalize(dist, allh))
        return
    if op == "r2_prediction":
        results = []
        for j in ("0", "1"):
            a = get("M6E" + j, "common")
            g = get("M5G" + j, "validation")
            a = a.merge(
                g,
                on=["model", "task", "parent", "order", "layer", "mode"],
                validate="one_to_one",
                how="left",
            )
            for name, pred, y, loto in [
                ("primary", "G", "C", False),
                ("endpoint", "G", "endpoint", False),
                ("ridge", "ridge", "C", False),
                ("task", "G", "C", True),
            ]:
                if pred == "ridge" and not a.valid.eq(True).all():
                    atomic(dst / ("ridge-unavailable" + j + ".json"), dict(reason="invalid axis"))
                    continue
                q, loss = m7(a, predictor=pred, outcome=y, loto=loto)
                results.append(q.assign(model=MODELS[int(j)], analysis=name))
                save(name + j + "-loss", loss)
        z = pd.concat(results, ignore_index=True)
        holm = (z.left == 1) & (z.right == 2)
        save("M7_BH", adjust(z[~holm], ["analysis"], 8))
        save("M7_Holm", adjust(z[holm], ["analysis"], 2, "holm"))
        return

    idx = stage[-1]
    k = MODELS[int(idx)]
    d = "M1D" + idx
    r = "M234" + idx
    split = "D" if stage.startswith("M1") else "R"
    folder = root / "manifests/r2"
    freeze = read(folder / "freeze.json")
    job = registry["models"][k]
    layers = GRID[k] + (EXTRA if idx == "0" else ())
    if op == "r2_gradient":
        from ipm.experiments.inference import gradient_scores

        a = get(r, "gradient")
        g = pd.DataFrame(gradient_scores(get(d, "state"), a, layers))
        g.to_parquet(dst / "gradient.parquet")
        save("H5", rs.gradients(g))
        save("H5_depth", extra.profile(g, gradient=True))
        if idx in ("0", "1"):
            dev = get(d, "state")
            rows = []
            for task, f in dev[(dev.type == "neutral") & (dev["set"] == "Core")].groupby("task"):
                for i in GRID[k][1:4]:
                    v, q = ridge(
                        np.stack(f["h" + str(i)]),
                        f.Y,
                        f.item.str.split("-").str[-1].astype(int).values,
                    )
                    b = a[
                        (a.task == task)
                        & (
                            (a.type == "neutral")
                            | (
                                (a.format == "system")
                                & (a.trait == a.target)
                                & (a.pole == "high")
                                & a.facet.isin(rs.FIRST)
                            )
                        )
                    ]
                    for x in b.to_dict("records"):
                        rows.append(
                            dict(
                                model=k,
                                task=task,
                                layer=i,
                                mode="transfer" if x["type"] == "neutral" else "removal",
                                parent=x["parent"],
                                order=x["order"],
                                ridge=float(x["g" + str(i)] @ v),
                                valid=q["valid"],
                            )
                        )
            pd.DataFrame(rows).to_parquet(dst / "validation.parquet")
        return

    import torch

    from ipm.experiments.backend import pinned, lens_path
    from ipm.experiments.inference import (
        build_banks,
        collect,
        common,
        edit_trials,
        readout,
        standardize,
        token_ids,
    )

    torch.set_num_threads(12 if idx == "0" else 8)
    if op == "r2_forward":
        roles = checked_roles(freeze)
        if roles is None:
            raise ValueError("Missing allocation of matched pairs")
    else:
        vocab = read(folder / (k + ".json"))
        expected = (
            k,
            models[k]["revision"],
            registry["freeze_sha256"],
            freeze["version"],
            freeze["sources"]["SHA256SUMS.txt"],
        )
        actual = tuple(
            vocab[x] for x in ("model", "revision", "freeze_sha256", "version", "bank_sha256")
        )
        require(
            actual == expected and vocab.get("research_authorized") is False, "vocabulary version"
        )
        require(file_digest(folder / (k + ".json")) == job["vocab_sha256"], "vocabulary checksum")
    model, tok = pinned(
        root / "data/raw/public_resources/models" / k,
        k,
        models,
        read(root / "manifests/model-files.json")[k],
        "cuda:0",
        0.5,
    )
    if op == "r2_forward":
        bank = load_bank(root / "data/r2")
        f = collect(model, tok, bank, split, k, {"batch": 1}, cache, identity, dst, roles=roles)
        del model
        for n, q in tasks(f, bank=bank, roles=roles).items():
            save(n, q)
        if split == "D":
            save("power_inputs", update(f).reset_index())
        else:
            h, delta = behavior(f)
            save("H1", h)
            from ipm.statistics.audit import positions

            pos = positions(f)
            save("positions", pos)
            from ipm.statistics.audit import conclusions

            save("claims", conclusions(h, pos))
            save("contrasts", delta)
            save("accuracy", rs.accuracy(f))
            h3, w, _ = specificity(f, get(d))
            for n, q in extra.behavior_gates(h, delta, h3, w).items():
                save(n, q)
            try:
                save("ML", rs.mixed(f, dst))
            except Exception as e:
                atomic(dst / "ML-unavailable.json", dict(error=str(e), inference=False))
        return

    path = lens_path(root, k, models)
    if file_digest(path) != job["lens_sha256"]:
        raise ValueError("lens checksum")
    import jlens

    lens = jlens.JacobianLens.load(str(path))
    if op == "r2_lens":
        wrapper = jlens.from_hf(model, tok, force_bos=False)
        if split == "D":
            f = get(d, "state").query("type=='neutral'")
        else:
            f = get(r, "state")
            if idx != "2":
                f = pd.concat([f, get(r, "gradient")], ignore_index=True)
            f = f[f.type != "neutral"]
        z = readout(f, lens, wrapper, layers, vocab, dst)
        z.to_parquet(dst / "scores.parquet")
        a = standardize(z, z if split == "D" else get("M1L" + idx, "scores"))
        a.to_parquet(dst / "standard.parquet")
        if not all(k in a for k in ("A1", "A2", "A3", "A4", "A5")):
            atomic(
                dst / "partial-groups.json",
                dict(held=vocab["held"], available=list(vocab["groups"]), inference=False),
            )
            return
        if split == "D":
            for n, q in functional(a).items():
                save(n, q)
        else:
            h4 = rs.read_tests(a)
            save("H4", h4)
            save("H4_depth", extra.profile(a))
            save(
                "H4_eligibility",
                extra.read_gate(h4, pd.read_csv(base / ("M1L" + idx) / "functional.csv")),
            )
        return
    weights = (
        model.get_output_embeddings()
        .weight.detach()[vocab["ids"] + vocab["anchor_ids"]]
        .float()
        .cpu()
    )
    layers = [8] if idx == "3" else list(GRID[k][1:4])
    alternative = op == "r2_basis"
    if "A" not in vocab["sets"]:
        raise ValueError("no pooled A")
    sets = vocab["sets"] if alternative else {"A": vocab["sets"]["A"]}
    if not freeze["pooled_A"] or (alternative and not {"A", "unrelated"} <= set(sets)):
        raise ValueError("basis eligibility")
    banks = build_banks(
        get(d, "state"), k, lens, weights, sets, layers, dst, registry["registration"]
    )
    frame = pd.concat([get(r, "state"), get(r, "gradient")], ignore_index=True)
    answers = list(token_ids(tok, [" A", " B"]).values())
    edge = stage.startswith("M6F")
    edits = pd.concat(
        edit_trials(
            model, k, frame, banks, answers, cache, identity, "cuda:0", alternative, edge=edge
        ),
        ignore_index=True,
    )

    count = r_size(load_bank(root / "data/r2"))
    validate_edits(edits, count, layers, alternative, include_b="B" in sets)
    from ipm.statistics.audit import audit_edits, comparison

    audit = audit_edits(edits, edge)
    save("precision_audit", audit)
    atomic(
        dst / "precision_summary.json",
        dict(
            method="fp32_edge" if edge else "bf16",
            nonzero_pairs=len(audit),
            requested_max=float(audit.requested.max()),
            actual_max=float(audit.realized.max()),
            g09_pre=bool(audit.requested.le(1e-5).all()),
            realized_pass=int(audit.actual_match.sum()),
            equal_strength_eligible=bool(audit.actual_match.all()),
        ),
    )
    if edge:
        previous = base / ("M6E" + idx)
        primary = pd.concat(
            [pd.read_parquet(previous / f"shard-{i:03}-of-008.parquet") for i in range(8)]
        )
        save("precision_pairs", comparison(primary, edits))
    for i in range(8):
        edits.iloc[i::8].to_parquet(dst / f"shard-{i:03}-of-008.parquet")
    s, tests = intervention(edits, rs.sign_reference(get(r)), alternative=alternative)
    save("tests", tests)
    if edge:
        prior = pd.read_csv(previous / "tests.csv")
        pairing = prior.merge(
            tests,
            on=["model", "task", "family"],
            suffixes=("_bf", "_fp"),
            validate="one_to_one",
            how="outer",
            indicator=True,
        )
        if not pairing._merge.eq("both").all():
            raise ValueError("precision endpoint mismatch")
        pairing["sign_agreement"] = np.sign(pairing.estimate_bf) == np.sign(pairing.estimate_fp)
        pairing["q_decision_agreement"] = (pairing.q_bf < 0.05) == (pairing.q_fp < 0.05)
        pairing = pairing.astype(
            {k: "boolean" for k in ("sign_agreement", "q_decision_agreement")}
        )
        missing = pairing.estimate_bf.isna() | pairing.estimate_fp.isna()
        pairing.loc[missing, ["sign_agreement", "q_decision_agreement"]] = None
        save("precision_endpoints", pairing)
    save("slopes", s)
    for n, q in extra.edits(
        edits, s, tests, pd.read_csv(base / r / "H1.csv"), alternative
    ).items():
        if n == "intervention_gates":
            match = audit.groupby(["model", "task"]).actual_match.all()
            q = q.join(match, on=["model", "task"])
            q["matched_strength_support"] = q.supported & q.actual_match & q.family.eq("strength")
        save(n, q)
    if not alternative:
        if count > 80:
            subset = edits[edits.parent.str.split("-").str[-1].astype(int) <= 20]
            _, small = intervention(subset, rs.sign_reference(get(r)))
            save("original_size_descriptive", small)

        if idx in ("0", "1"):
            calibration_file = folder / ("calibration-" + k + ".csv")
            if job.get("calibration_sha256"):
                from ipm.statistics.intervals import tost

                if file_digest(calibration_file) != job["calibration_sha256"]:
                    raise ValueError("D calibration mismatch")
                sd = pd.read_csv(calibration_file)
                if set(sd.model) != {k} or set(sd.task) != {f"T{i}" for i in range(1, 6)}:
                    raise ValueError("D identity")
                delta = pd.read_csv(base / r / "contrasts.csv")
                save("equivalence", tost(delta[delta.trait == delta.task.map(TARGET)], s, sd))
            else:
                atomic(
                    dst / "equivalence-unavailable.json",
                    dict(reason="no D margins", inference=False),
                )
        rs.dose_outputs(edits, dst)
        save("joint", rs.joint(pd.read_csv(base / r / "H1.csv"), tests))
        if idx != "3" and not edge:
            pd.DataFrame(common(frame, get("M5L" + idx, "standard"), banks, s)).to_parquet(
                dst / "common.parquet"
            )
    return


def validate_edits(edits, count, layers, alternative, include_b=True):
    """Each order is repeated within a parent. R21-80 are never edited."""
    ids = {
        f"R23-R-{t}-{i:03}" for t in range(1, 6) for i in range(1, count + 1) if not 21 <= i <= 80
    }
    per_order = 2 * ((7 + int(include_b)) * 2 * 3 if alternative else len(layers) * 3 * 7)
    keys = ["parent", "order", "mode", "basis", "layer", "component", "dose"]
    if alternative:
        expected = {"A", "unrelated", *("random" + str(j) for j in range(1, 6))}
        if include_b:
            expected.add("B")
        if set(edits.basis) != expected or set(edits.layer) != {17}:
            raise ValueError("alternative basis identity")
    if set(edits.layer) != ({17} if alternative else set(layers)):
        raise ValueError("wrong layer")
    if (
        set(edits.parent) != ids
        or set(edits.order) != {0, 1}
        or edits.duplicated(keys).any()
        or len(edits) != len(ids) * 2 * per_order
        or edits.groupby(keys[:2]).size().ne(per_order).any()
        or not (edits.task == "T" + edits.parent.str.split("-").str[2]).all()
    ):
        raise ValueError("intervention denominator")
