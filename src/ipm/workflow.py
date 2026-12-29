"""Select the study stages and verify local inputs, dependencies and outputs."""

import argparse
import os
import sys
from pathlib import Path

from ipm.design import MODELS
from ipm.io import atomic, digest, file_digest, read

ROOT = Path(__file__).resolve().parents[1]


def graph():
    tasks = {}
    for index in range(len(MODELS)):
        i = str(index)
        tasks["M1D" + i] = ("r2_forward",)
        tasks["M234" + i] = ("r2_forward", "M1D" + i)
        if index != 3:
            tasks["M1L" + i] = ("r2_lens", "M1D" + i)
            tasks["M5L" + i] = ("r2_lens", "M1L" + i, "M234" + i)
        if index != 2:
            tasks["M5G" + i] = ("r2_gradient", "M234" + i)
        if index < 2:
            tasks["M6E" + i] = ("r2_edit", "M5L" + i)
            tasks["M6F" + i] = ("r2_edit", "M6E" + i)
    tasks["M8B0"] = ("r2_basis", "M6E0")
    tasks["M7"] = ("r2_prediction", "M6E0", "M6E1", "M5G0", "M5G1")
    tasks["M9"] = ("r2_models", *["M234" + str(i) for i in range(4)])
    return tasks


def plan(targets):
    nodes = graph()
    ordered = {}

    def visit(key, path):
        if key in path:
            raise ValueError("Dependency cycle")
        if key not in ordered:
            for parent in nodes[key][1:]:
                visit(parent, path + [key])
            ordered[key] = nodes[key]

    for key in targets or nodes:
        visit(key, [])
    return ordered


def check_output(path, identity):
    receipt = read(path / "receipt.json")
    if not receipt:
        return False
    if receipt["identity"] != identity:
        raise ValueError(
            f"Different inputs or version for {path.name}. Choose another output root."
        )
    files = receipt["files"]
    if not files or any(file_digest(path / key) != checksum for key, checksum in files.items()):
        raise ValueError("Damaged output: " + path.name)
    return True


def run_stage(base, key, identity, execute):
    # Interruption leaves only a cache and an incomplete directory. Publish by rename.
    output = base / key
    if check_output(output, identity):
        return "reused"
    lock = base / (key + ".lock")
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        if check_output(output, identity):
            return "reused"
        tmp = base / ("." + key + "-" + identity[:12])
        if tmp.exists():
            import uuid

            tmp.rename(tmp.with_name(tmp.name + "-partial-" + uuid.uuid4().hex))
        tmp.mkdir()
        cache = base / "cache" / identity
        cache.mkdir(exist_ok=True, parents=True)
        execute(tmp, cache)
        files = {
            p.relative_to(tmp).as_posix(): file_digest(p) for p in tmp.rglob("*") if p.is_file()
        }
        if not files:
            raise ValueError("Empty stage " + key)
        atomic(tmp / "receipt.json", dict(stage=key, identity=identity, files=files))
        tmp.rename(output)
        check_output(output, identity)
        return "written"
    finally:
        lock.unlink()


def external(path):
    p = path.resolve()
    if p == ROOT or ROOT in p.parents:
        raise ValueError("Keep restricted inputs and derived records outside the checkout")
    return p


def validate(root):
    import yaml

    from ipm.experiments.eligibility import checked_roles
    from ipm.experiments.materials import load_bank, r_size

    registry = read(root / "manifest.json")
    if not registry or not registry.get("registration"):
        raise ValueError("Missing study manifest or registered randomisation key")
    folder = root / "manifests/r2"
    freeze = read(folder / "freeze.json")
    if (
        file_digest(folder / "freeze.json") != registry["freeze_sha256"]
        or freeze["algorithm"] != "reviewed-pairs-v2"
        or not freeze["version"].startswith("v03-")
        or not checked_roles(freeze)
    ):
        raise ValueError("Material allocation does not match the study")
    data = root / "data/r2"
    for name in [
        "SHA256SUMS.txt",
        "Questions.tsv",
        "Checks.tsv",
        "Prompts.tsv",
        "Anchors.tsv",
        "Presentations.tsv",
    ]:
        if file_digest(data / name) != freeze["sources"][name]:
            raise ValueError("Incorrect material version: " + name)
    if r_size(load_bank(data)) != 120:
        raise ValueError("Evaluation parent count")
    if file_digest(root / "manifests/model-files.json") != registry["model_files_sha256"]:
        raise ValueError("Model manifest changed")
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
    return registry, models


def execute(root, base, tasks):
    from ipm.stages import evaluate

    registry, models = validate(root)
    code = {
        str(p.relative_to(ROOT)): file_digest(p)
        for p in [*ROOT.glob("ipm/**/*.py"), ROOT / "configs/models.yaml"]
    }
    base.mkdir(exist_ok=True, parents=True)
    failed = set()
    for key, (op, *deps) in tasks.items():
        if failed.intersection(deps):
            print(key, "waiting for upstream input")
            failed.add(key)
            continue
        identity = digest(
            [key, registry, code, [file_digest(base / k / "receipt.json") for k in deps]]
        )

        def compute(dst, cache):
            evaluate(key, op, root, base, dst, cache, identity, registry, models)

        try:
            print(key, run_stage(base, key, identity, compute), flush=True)
        except Exception as exc:
            print(key, type(exc).__name__, str(exc), file=sys.stderr)
            failed.add(key)
    if failed:
        raise SystemExit("Incomplete: " + ", ".join(sorted(failed)))


def cli(action):
    parser = argparse.ArgumentParser()
    if action not in ("refit", "check-inputs"):
        parser.add_argument("--target", action="append", choices=sorted(graph()))
    if action != "plan":
        parser.add_argument("--inputs", required=True, type=Path)
        if action != "check-inputs":
            parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if action == "plan":
        for key, (op, *deps) in plan(args.target).items():
            print(key, op.removeprefix("r2_"), "after", ", ".join(deps) or "materials")
        return
    if action == "check-inputs":
        import collections
        from ipm.experiments.eligibility import checked_roles, routed_plan
        from ipm.experiments.materials import load_bank

        root = external(args.inputs)
        registry, models = validate(root)
        bank = load_bank(root / "data/r2")
        folder = root / "manifests/r2"
        roles = checked_roles(read(folder / "freeze.json"))
        for split in ("D", "R"):
            print(
                split,
                dict(collections.Counter(x["module"] for x in routed_plan(bank, split, roles))),
            )
        from ipm.experiments.backend import check_files, lens_path

        files = read(root / "manifests/model-files.json")
        for model_id in MODELS:
            job = registry["models"][model_id]
            check_files(
                root / "data/raw/public_resources/models" / model_id,
                model_id,
                models,
                files[model_id],
            )
            if "lens" in models[model_id]:
                for path, key in [
                    (lens_path(root, model_id, models), "lens_sha256"),
                    (folder / (model_id + ".json"), "vocab_sha256"),
                ]:
                    if file_digest(path) != job[key]:
                        raise ValueError("Mismatched file for " + model_id)
                vocab = read(folder / (model_id + ".json"))
                if (vocab["model"], vocab["revision"], vocab["freeze_sha256"]) != (
                    model_id,
                    models[model_id]["revision"],
                    registry["freeze_sha256"],
                ):
                    raise ValueError("Inconsistent vocabulary binding")
            print(model_id, "file identities verified")
        return
    root, base = external(args.inputs), external(args.out)
    if root == base or root in base.parents or base in root.parents:
        parser.error("Use disjoint input and output paths")
    if action == "refit":
        from ipm.reanalysis import refit

        refit(root, base)
    else:
        execute(root, base, plan(args.target))
