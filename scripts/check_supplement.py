"""Compare published, rounded supplementary estimates to the aggregate release."""
import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SI = DATA / "supplementary"


def load(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def one(source, **keys):
    rows = [r for r in load(DATA / (source + ".csv"))
            if all(r[k] == v for k, v in keys.items())]
    if len(rows) != 1:
        raise ValueError((source, keys, len(rows)))
    return rows[0]


def compare(value, expected):
    if isinstance(expected, str):
        if value != expected:
            raise ValueError((value, expected))
    else:
        digits = len(value.partition(".")[2])
        if not math.isclose(float(value), expected, rel_tol=0, abs_tol=0.50001 * 10**-digits):
            raise ValueError((value, expected))


def check():
    checked = 0
    for file, count in zip(("S1", "S2", "S3_D", "S3_C", "S4_D", "S4_C",
                            "S5", "S6_errors", "S6_contrasts", "S7", "S8"),
                           (20, 15, 10, 10, 10, 10, 5, 2, 2, 4, 8)):
        rows = load(SI / (file + ".csv"))
        seen = set()
        if len(rows) != count:
            raise ValueError(file)
        for r in rows:
            values = list(r.values())
            key = tuple(values[:1 if file.startswith(("S5", "S6", "S7")) else 2])
            if key in seen:
                raise ValueError((file, key))
            seen.add(key)
            def test(v, expected):
                nonlocal checked
                try:
                    compare(v, expected)
                except ValueError as exc:
                    raise ValueError((file, key, str(exc))) from exc
                checked += 1

            def numbers(row, fields, v):
                vals = re.findall(r"[+-]?\d+(?:\.\d+)?", v)
                for field, number in zip(fields.split(), vals, strict=True):
                    test(number, float(row[field]))

            def flags(row, fields, vs):
                for field, v in zip(fields.split(), vs, strict=True):
                    test(v, {"True": "Yes", "False": "No"}[row[field]])

            if file in ("S1", "S2"):
                args = dict(model=values[0], task=values[1])
                if file == "S1":
                    a = one("aggregates/behavior", **args)
                    numbers(a, "estimate lo hi q", " ".join(values[2:4]))
                    flags(a, "H1 H2", values[4:6])
                    test(values[6], float(one("aggregates/accuracy", **args)["pp"]))
                else:
                    a = one("aggregates/readout", **args)
                    test(values[2], float(a["read_q"]))
                    flags(a, "selective process_eligible", values[3:])
            elif file.startswith(("S3", "S4")):
                args = dict(model="4B" if file.startswith("S3") else "0.8B",
                            precision=values[0], task=values[1])
                a = one("aggregates/edits", family="H8" if file.endswith("D") else "strength", **args)
                numbers(a, "estimate lo hi q", " ".join(values[2:4]))
                for field, v in zip(("H6", "H7"), values[4:]):
                    if v != "—":
                        test(v, float(one("aggregates/edits", family=field, **args)["q"]))
            elif file == "S5":
                node = {"4B BF16":"M6E0", "4B local FP32":"M6F0",
                        "0.8B BF16":"M6E1", "0.8B local FP32":"M6F1",
                        "4B rank controls":"M8B0"}[values[0]]
                numbers(one("panels/norms", node=node), "request delivered pairs",
                        " ".join(values[1:]).replace(",", ""))
            elif file.startswith("S6"):
                a = one("aggregates/prediction", model=values[0])
                numbers(a, "baseline R G both" if file.endswith("errors") else "estimate lo hi q",
                        " ".join(values[1:]))
            elif file == "S7":
                text = (ROOT / "configs/models.yaml").read_text(encoding="utf8")
                if not re.search(r"hf_id: " + re.escape(values[0]) + r"\s+revision: " +
                                 re.escape(values[1]) + r"[0-9a-f]{28}\b", text):
                    raise ValueError(key)
                checked += 1
            else:
                model = {"OLMo 2 1B Instruct":"olmo2_1b_instruct", "Qwen3.5 4B":"qwen35_4b",
                         "Qwen3.5 0.8B":"qwen35_08b", "Qwen3.5 2B Base":"qwen35_2b_base"}[values[0]]
                a = one("aggregates/similarity", model_id=model, cohort=values[1].lower())
                test(values[2], float(a["spearman_rho"]))
    print(f"{checked} aggregate comparisons passed. S8 checks rho only.")


if __name__ == "__main__":
    check()
