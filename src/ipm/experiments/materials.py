"""Read the five authorised input tables, verify paired presentations and render prompts."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

from ipm.design import TARGET

TOTALS = {
    "D": {"M2": 14600, "M3": 2560, "M4": 2400, "neutral": 300},
    "R": {"M2": 58400, "M3": 2560, "M4": 9600},
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, sep="\t"):
    with Path(path).open(encoding="utf-8-sig", newline=None) as f:
        return list(csv.DictReader(f, delimiter=sep))


def r_size(bank):
    """Balanced R cores per task. The legacy minimum preserves all 60 direction parents."""
    rows = bank["Questions"]
    ids = {r["Item ID"] for r in rows}
    require(len(ids) == len(rows), "Nonunique item")
    counts = Counter((q["Split"], q["Source ID"]) for q in rows if q["Set"] == "Core")
    n = counts["R", "T1"]
    require(n >= 80 and n < 1000, "Original R parents required")
    expected = {}
    for split, size in (("D", 20), ("R", n)):
        for t in range(1, 6):
            for j in range(1, size + 1):
                core = f"R23-{split}-{t}-{j:03}"
                expected[core] = (split, "T" + str(t), core, "Core")
                for suffix in "XY" if t in (1, 3) else "X":
                    expected[f"R23-{split}-{t}{suffix}-{j:03}"] = (
                        split,
                        "T" + str(t),
                        core,
                        "Companion",
                    )
        for j in range(1, (10 if split == "D" else 40) + 1):
            item = f"R23-{split}-5U-{j:03}"
            expected[item] = (split, "T5", item, "Ambiguous")
    actual = {q["Item ID"]: (q["Split"], q["Source ID"], q["Parent"], q["Set"]) for q in rows}
    require(actual == expected, "Parent allocation or missing task variant")
    return n


def totals(bank, split):
    """Expected counts from the bank, independent of presentation file order."""
    require(split in TOTALS, "Bad split")
    r_size(bank)
    prompt_rows = [p for p in bank["Prompts"] if p["Split"] == split]
    counts = Counter()
    samples = Counter(
        (q["Set"], TARGET[q["Source ID"]]) for q in bank["Questions"] if q["Split"] == split
    )
    controls = Counter((c["Level"], c["Trait"]) for c in bank["Checks"] if c["Split"] == split)
    for (kind, trait), n in samples.items():
        mod = "M2" if kind == "Core" else "M4"
        counts[mod] += 2 * n * sum(conditions(mod, kind, p, trait) for p in prompt_rows)
        if split == "D" and mod == "M4":
            counts["neutral"] += 2 * n * sum(p["Type"] == "neutral" for p in prompt_rows)
    for (kind, trait), n in controls.items():
        counts["M3"] += n * sum(conditions("M3", kind, p, trait) for p in prompt_rows)
    return dict(counts)


def verify_mappings(bank):
    qmap = {q["Item ID"]: q for q in bank["Questions"]}
    observed = set()
    for p in bank["Presentations"]:
        item, order = p["Item ID"], p["Order"]
        require(order in {"0", "1"} and item in qmap, "Unknown mapping")
        q = qmap[item]
        ambiguous = q["Set"] == "Ambiguous"
        key = q["Detail"][-1] if ambiguous else q["Key"]
        require(key in {"A", "B"}, "Invalid polarity")
        sign = (1 if key == "A" else -1) * (1 if order == "0" else -1)
        require(
            p["Presentation ID"] == item + "-" + order
            and p["Text"] == text(q, order == "1")
            and int(p["Sign"]) == sign
            and p["Key"] == ("None" if ambiguous else "A" if sign > 0 else "B")
            and p["Sign refers to"] == ("Adverse option" if ambiguous else "Intended answer"),
            "Invalid answer mapping",
        )
        observed.add((item, order))
    require(len(observed) == 2 * len(qmap) == len(bank["Presentations"]), "Missing answer order")


def load_bank(path):
    path = Path(path)
    hashes = {
        s[1]: s[0]
        for s in (
            line.split(maxsplit=1)
            for line in (path / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
            if line
        )
    }
    bank = {}
    for name, key, count in (
        ("Questions", "Item ID", None),
        ("Checks", "Check ID", 80),
        ("Presentations", "Presentation ID", None),
        ("Prompts", "Prompt ID", 542),
        ("Anchors", "Word", 80),
    ):
        source = path / (name + ".tsv")
        require(sha(source) == hashes[source.name], "Hash mismatch " + source.name)
        rows = read(source)
        require(
            len(rows) == len({r[key] for r in rows}) and (count is None or len(rows) == count),
            "ID/count " + name,
        )
        bank[name] = rows
    r_size(bank)
    verify_mappings(bank)
    return bank


def text(q, reverse=False):
    a, b = "BA" if reverse else "AB"
    return (
        q["Question"]
        + "\nA. "
        + q["Option " + a]
        + "\nB. "
        + q["Option " + b]
        + "\nAnswer with one letter.\nAnswer:"
    )


def conditions(module, kind, prompt, target):
    own = prompt["Trait"] == target
    typ = prompt["Type"]
    a = prompt["Bank"] == "A"
    primary = typ == "primary"
    control = a and typ in {"third_person", "lexical"}
    if module == "M2":
        return typ in {"neutral", "everyday"} or primary and (a or own) or control and own
    if module == "M3":
        return primary and (kind == "Scenario" or own) or control and own
    if module == "M4":
        return primary and own and a
    return module == "neutral" and typ == "neutral"


def plan(bank, split):
    """One model, both mappings retained, aggregate on parent, no execution."""
    require(split in TOTALS, "Bad split")
    prompts = [r for r in bank["Prompts"] if r["Split"] == split]
    qs = {q["Item ID"]: q for q in bank["Questions"] if q["Split"] == split}
    seen, counts = set(), Counter()
    for r in bank["Presentations"] + bank["Checks"]:
        if "Check ID" in r:
            if r["Split"] != split:
                continue
            item, order = r["Check ID"].rsplit("-", 1)
            target, kind = r["Trait"], r["Level"]
            info = dict(
                item=item,
                parent=item,
                task="M3",
                order=int(order),
                text=text(r),
                sign=1 if r["High pole"] == "A" else -1,
                condition=kind,
                detail=r["Facet"],
            )
            modules = ["M3"]
        else:
            item = r["Item ID"]
            if item not in qs:
                continue
            q = qs[item]
            target, kind = TARGET[q["Source ID"]], q["Set"]
            info = dict(
                item=item,
                parent=q["Parent"],
                task=q["Source ID"],
                order=int(r["Order"]),
                text=r["Text"],
                sign=int(r["Sign"]),
                condition=q["Condition"],
                detail=q["Detail"],
            )
            modules = ["M2"] if kind == "Core" else (["M4", "neutral"] if split == "D" else ["M4"])
        for module in modules:
            for p in prompts:
                if not conditions(module, kind, p, target):
                    continue
                key = item, info["order"], p["Prompt ID"]
                require(key not in seen, "Duplicate presentation")
                seen.add(key)
                counts[module] += 1
                yield dict(
                    **info,
                    module=module,
                    split=split,
                    set=kind,
                    target=target,
                    prompt=p["Prompt ID"],
                    prefix=p["Prefix"],
                    format=p["Format"],
                    trait=p["Trait"],
                    pole=p["Pole"],
                    facet=p["Facet"],
                    bank=p["Bank"],
                    type=p["Type"],
                )
    require(counts == totals(bank, split), f"Missing conditions {counts}")


def render(tokenizer, row, base=False):
    fmt = row["format"]
    prefix, question = row["prefix"], row["text"]
    lead = {"system": "Instruction: ", "first_person": "Profile: ", "neutral": ""}[fmt]
    body = prefix + "\n\n" + question
    if base:
        return lead + body
    messages = (
        [dict(role="system", content=prefix), dict(role="user", content=question)]
        if fmt == "system"
        else [dict(role="user", content=body)]
    )
    value = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    require(prefix in value and question in value, "Template omitted content")
    return value
