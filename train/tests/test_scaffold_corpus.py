#!/usr/bin/env python3
"""The scaffold-row regression net (train/tests/fixtures/scaffold_corpus.json).

WHY THIS FILE EXISTS. Successive hardening waves closing a name hole in
`lint_stages.py` have repeatedly opened a refusal on CORRECT input: `elytra`,
every boat / raft / minecart and 88 spawn eggs, and item component ids, real
non-block tags and any selector containing a space. The cause is structural
rather than careless: fixtures in the red-team suites test milestones and
guards, not a **scaffold command row**, so the scaffold half of the gate has
always been hardened blind.

THE RULE THIS FILE MECHANISES: *a gate that rejects correct input is worse than
the hole it closed.* Every scaffold rule gets a PASSING twin here, not only a
failing one.

WHAT IT ASSERTS
  * `positive` — 150 real 26.2 rows, taken from stages.json, run_stages.sh and
    families that have no stage yet. Each must add **no fatal
    finding**. A row here failing is a FALSE POSITIVE in the linter and a work
    item for the fix agent — it is never a reason to delete the row.
  * `negative` — 30 rows that must be refused. Each must add **at least one
    fatal finding**. Without them the corpus would be satisfiable by a linter
    that accepts everything.

HOW IT MEASURES. Each row is linted twice inside a real shipped stage (the
"carrier"): once with `kit.scaffold` empty, once with `[row]`, and the two FATAL
sets are diffed. Whatever the carrier's own state is, it cancels — so this file
does not need the carrier to be clean and cannot be quietly satisfied by a
carrier that was made clean.

Carriers are real registry stages rather than a hand-rolled fixture on purpose:
a synthetic carrier would be one more thing written against the linter's current
behaviour, and the corpus is worthless if it is derived from the gate it
measures. For the same reason the row is placed on the carrier whose world block
it is HONEST on — a hostile summon does not belong on a peaceful stage (the
server refuses it: "Monsters cannot be summoned in Peaceful difficulty"), and
a nether stage has no clock and no weather.

MECHANISM: the repo's dual-mode standalone runner. pytest is not installed on
this box (`python` is not on PATH, no venv carries it) — run this file as
`python3 train/tests/test_scaffold_corpus.py`.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone

REPO = pathlib.Path(__file__).resolve().parents[2]
LINTER = REPO / "train" / "stages" / "lint_stages.py"
REGISTRY = REPO / "train" / "stages" / "stages.json"
CORPUS = pathlib.Path(__file__).resolve().parent / "fixtures" / "scaffold_corpus.json"


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def corpus() -> dict:
    return json.loads(CORPUS.read_text())


def registry() -> dict:
    return json.loads(REGISTRY.read_text())


def _stage(reg: dict, stage_id: str) -> dict:
    for s in reg["stages"]:
        if s["id"] == stage_id:
            return copy.deepcopy(s)
    raise AssertionError(
        f"carrier stage {stage_id!r} is not in the registry any more — pick another "
        "shipped stage with the same world block and update `carriers` in the corpus"
    )


# --------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------

def lint(reg: dict) -> dict:
    """Run the real linter over a synthetic registry and return its JSON report.

    The CLI rather than the internals: `--registry ... --json` is the interface
    CI keys on, and a corpus that reached inside the module would break on every
    refactor of a file it is not allowed to touch.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(reg, fh)
        path = fh.name
    try:
        proc = subprocess.run(
            [sys.executable, str(LINTER), "--registry", path, "--json"],
            capture_output=True, text=True,
        )
        if proc.returncode == 2 or not proc.stdout.strip():
            raise AssertionError(
                f"lint_stages.py could not run (rc={proc.returncode}). "
                f"stderr: {proc.stderr.strip()[:800]}"
            )
        return json.loads(proc.stdout)
    finally:
        os.unlink(path)


def fatals(report: dict) -> set[tuple[str, str, str]]:
    """Fatal findings keyed on (rule, where, message).

    Not on `rule` alone: a carrier could already carry the same rule for an
    unrelated reason, and the diff would then hide the row's own finding.
    """
    return {
        (f["rule"], f["where"], f["message"])
        for f in report["findings"] if f["severity"] == "fatal"
    }


def carrier_registry(reg: dict, carrier_id: str, rows: list[dict]) -> dict:
    stage = _stage(reg, carrier_id)
    stage.setdefault("kit", {})
    stage["kit"]["scaffold"] = [{"cmd": r["cmd"], "expect": r["expect"]} for r in rows]
    return {
        "registry_version": reg["registry_version"],
        "criteria_sets": copy.deepcopy(reg.get("criteria_sets", {})),
        "stages": [stage],
    }


_BASELINE: dict[str, set] = {}


def baseline(reg: dict, carriers: dict, carrier: str) -> set:
    """The carrier's own fatals with NO scaffold rows. Cached — one lint per carrier."""
    if carrier not in _BASELINE:
        _BASELINE[carrier] = fatals(lint(carrier_registry(reg, carriers[carrier], [])))
    return _BASELINE[carrier]


def added_fatals(reg: dict, carriers: dict, row: dict) -> set:
    carrier = row.get("carrier", "overworld")
    assert carrier in carriers, f"unknown carrier {carrier!r} on row {row['cmd']!r}"
    with_row = fatals(lint(carrier_registry(reg, carriers[carrier], [row])))
    return with_row - baseline(reg, carriers, carrier)


def _render(row: dict, found: set) -> str:
    lines = [
        f"  cmd    : {row['cmd']}",
        f"  expect : {row['expect']!r}",
        f"  carrier: {row.get('carrier', 'overworld')}",
        f"  source : {row['source']}",
        f"  why    : {row['why']}",
    ]
    for rule, where, message in sorted(found):
        lines.append(f"  -> {rule}  [{where}]  {message}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# the corpus itself must be well-formed before it is worth anything
# --------------------------------------------------------------------------

def test_corpus_is_well_formed():
    doc = corpus()
    assert doc["mc_version"] == "26.2", \
        "the corpus was written against 26.2 ids; re-verify every row before bumping this"
    for key, lo, hi in (("positive", 80, 150), ("negative", 15, 30)):
        rows = doc[key]
        assert lo <= len(rows) <= hi, f"{key}: {len(rows)} rows, expected {lo}..{hi}"
        for row in rows:
            extra = set(row) - {"cmd", "expect", "why", "source", "carrier"}
            assert not extra, f"{key} row {row.get('cmd')!r} has unknown keys {extra}"
            for field in ("cmd", "expect", "why", "source"):
                assert field in row, f"{key} row {row.get('cmd')!r} is missing {field!r}"
            assert row["cmd"].strip(), f"{key} row has an empty cmd"
            assert row["why"].strip() and row["source"].strip(), \
                f"{key} row {row['cmd']!r} must say what it is for and where it came from"


def test_every_positive_row_is_distinct():
    """Ten near-identical fills prove less than ten different verbs."""
    cmds = [r["cmd"] for r in corpus()["positive"]]
    dupes = {c for c in cmds if cmds.count(c) > 1}
    assert not dupes, f"duplicate positive rows: {sorted(dupes)}"


def test_the_corpus_covers_more_than_the_registry_already_does():
    """The important half is the half no stage has used yet.

    If the corpus only ever restates shipped rows it cannot catch the NEXT
    over-rejection, which is where all four of them have landed.
    """
    doc = corpus()
    shipped = {
        r["cmd"]
        for s in registry()["stages"]
        for r in (s.get("kit", {}).get("scaffold") or [])
    }
    novel = [r for r in doc["positive"] if r["cmd"] not in shipped]
    assert len(novel) >= 100, (
        f"only {len(novel)} of {len(doc['positive'])} positive rows are not already in "
        "stages.json — the corpus is measuring the registry, not the families"
    )
    families = {r["source"] for r in doc["positive"] if r["source"].startswith("family:")}
    for needed in ("family:brew_enchant", "family:husbandry", "family:villager",
                   "family:enemies", "family:water_ocean", "family:elytra",
                   "family:end", "family:nether_structures"):
        assert needed in families, f"no positive row for {needed}"


def test_carriers_are_real_shipped_stages():
    reg, doc = registry(), corpus()
    ids = {s["id"] for s in reg["stages"]}
    for name, stage_id in doc["carriers"].items():
        if name == "_comment":
            continue
        assert stage_id in ids, f"carrier {name!r} points at {stage_id!r}, not in the registry"
    used = {r.get("carrier", "overworld") for r in doc["positive"] + doc["negative"]}
    known = set(doc["carriers"]) - {"_comment"}
    assert used <= known, f"rows reference unknown carriers {sorted(used - known)}"


# --------------------------------------------------------------------------
# the two assertions the file exists for
# --------------------------------------------------------------------------

def test_every_positive_row_lints_with_no_fatal():
    reg, doc = registry(), corpus()
    carriers = {k: v for k, v in doc["carriers"].items() if k != "_comment"}
    broken = []
    for row in doc["positive"]:
        found = added_fatals(reg, carriers, row)
        if found:
            broken.append(_render(row, found))
    assert not broken, (
        f"\n\n{len(broken)} of {len(doc['positive'])} CORRECT scaffold rows are REFUSED "
        "by the linter.\nEach one is a false positive — a family the authoring wave "
        "cannot write.\nFix the rule, never the row:\n\n" + "\n\n".join(broken) + "\n"
    )


def test_every_negative_row_lints_fatal():
    reg, doc = registry(), corpus()
    carriers = {k: v for k, v in doc["carriers"].items() if k != "_comment"}
    slipped = []
    for row in doc["negative"]:
        if not added_fatals(reg, carriers, row):
            slipped.append(_render(row, set()))
    assert not slipped, (
        f"\n\n{len(slipped)} of {len(doc['negative'])} rows that MUST be refused lint "
        "clean.\nThese are the holes; without them the positive set is satisfiable by a "
        "linter that accepts everything:\n\n" + "\n\n".join(slipped) + "\n"
    )


if __name__ == "__main__":
    raise SystemExit(run_standalone(globals()))
