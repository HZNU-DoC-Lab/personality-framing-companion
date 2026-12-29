"""Apply frozen question roles before scoring."""

from collections import Counter

from .materials import plan, require


def constrain(rows, held_pair):
    """U remains held. Core T2 remains available outside the affected twin contrast."""
    for row in rows:
        if row["set"] == "Ambiguous":
            continue
        role = "standard"
        if row["parent"] == held_pair:
            if row["set"] != "Core":
                continue
            role = "core_only"
        if row["task"] == "M3" and row["set"] == "Preference":
            role = "descriptive"
        yield dict(row, eligibility=role)


def checked_roles(freeze):
    """Roles must be part of the M0 version identity; no separate runtime override."""
    import re

    from ipm.io import digest

    roles = freeze.get("analysis_roles")
    sources = freeze["sources"]
    if "analysis_roles" not in freeze and "analysis_roles" not in sources:
        return None
    require(
        isinstance(roles, dict)
        and set(roles) == {"policy", "bank", "mapping", "held_pair"}
        and roles["policy"] == "paired-core-only-v1"
        and roles["bank"] == sources.get("SHA256SUMS.txt")
        and re.fullmatch(r"[a-f0-9]{64}", roles["mapping"])
        and re.fullmatch(r"R23-R-2-\d{3}", roles["held_pair"])
        and sources.get("analysis_roles") == digest(roles),
        "unbound analysis roles",
    )
    return roles


def routed_plan(bank, split, roles):
    if roles is None:
        yield from plan(bank, split)
        return
    held = roles["held_pair"]
    twins = [q for q in bank["Questions"] if q["Parent"] == held]
    require(
        len(twins) == 2
        and {q["Set"] for q in twins} == {"Core", "Companion"}
        and all(q["Split"] == "R" and q["Source ID"] == "T2" for q in twins),
        "held pair absent from bank",
    )
    yield from constrain(plan(bank, split), held)


def verify_routed_frame(frame, bank, split, roles):
    """Do not accept equal counts with different parent, display, polarity or role."""
    require(roles is not None and "eligibility" in frame, "missing role metadata")
    fields = (
        "item",
        "parent",
        "prompt",
        "order",
        "sign",
        "task",
        "set",
        "module",
        "eligibility",
        "pole",
        "bank",
        "trait",
        "facet",
        "format",
        "type",
    )
    expected = Counter(tuple(r[k] for k in fields) for r in routed_plan(bank, split, roles))
    actual = Counter(frame[list(fields)].itertuples(index=False, name=None))
    require(actual == expected and len(actual) == len(frame), "routed identity or coverage")
