#!/usr/bin/env python3
"""The spec_key denylist, CLOSED by test (SPEC_HASH_DECISION.md §5).

spec_key is the behavioral identity of a stage: sha256 over the stage object
with a pinned descriptive DENYLIST removed and criteria_set references
expanded inline (train/stages/spec_key.jq — the single statement of the
algorithm, run by run_stages.sh, gen_spec_key_backfill.py and this file
byte-identically). The denylist form is the safety: a NEW field lands inside
the hash by default, so the worst drift is an unnecessary re-collection, never
non-comparable rows that look comparable.

What this file pins:
  * the denylist here == the denylist in spec_key.jq — removing a field from
    the hash means editing BOTH files, on purpose;
  * CLOSURE over the real registry: every top-level key present in any stage
    (and every budgets sub-key) is either hashed (perturbing it changes
    spec_key) or on the denylist (perturbing it does not) — no third state;
  * a criteria_sets CONTENT edit changes spec_key for exactly the stages
    referencing that set (milestone or guard), and a set RENAME with
    identical content changes nothing (the §1 false-comparable hole, closed);
  * comment / title / budgets.par_turns edits are no-ops (the §2 lanes_max
    class of orphaning, closed);
  * the doc's own regression value: combat_zombie_1v1 at its first committed
    revision hashes to the spec_key the decision memo's table states.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone, skip

REPO = pathlib.Path(__file__).resolve().parents[2]
STAGES_DIR = REPO / "train" / "stages"
REGISTRY = STAGES_DIR / "stages.json"
FILTER = STAGES_DIR / "spec_key.jq"
RUNNER = STAGES_DIR / "run_stages.sh"

# THE pinned denylist — verbatim from SPEC_HASH_DECISION.md §5. Removing a
# field from the hash requires editing this constant AND spec_key.jq.
DENYLIST_TOP = frozenset({"title", "comment", "tags", "capability", "ladder",
                          "requires", "lanes_max"})
DENYLIST_BUDGETS = frozenset({"par_turns", "calibrated_from"})


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def spec_key(registry: dict, stage_id: str) -> str:
    """spec_key exactly as run_stages.sh computes it: spec_key.jq through
    `jq -cS`, sha256 over the output INCLUDING jq's trailing newline (the
    runner pipes into sha256sum)."""
    if not shutil.which("jq"):
        skip("jq is not on PATH; spec_key is computed by jq")
    proc = subprocess.run(
        ["jq", "-cS", "--arg", "id", stage_id, "-f", str(FILTER)],
        input=json.dumps(registry), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"spec_key.jq failed: {proc.stderr}"
    assert proc.stdout.strip(), f"stage {stage_id!r} matched nothing"
    return hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()


def _perturbed(value):
    """A same-shape-ish, guaranteed-different JSON value."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, dict):
        out = dict(value)
        out["spec_key_probe"] = True
        return out
    if isinstance(value, list):
        return value + [{"spec_key_probe": True}]
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return value + " spec-key-probe"
    return "spec-key-probe"  # None


# --------------------------------------------------------------------------------------
# The two statements of the denylist agree
# --------------------------------------------------------------------------------------
def test_denylist_matches_spec_key_jq():
    src = FILTER.read_text(encoding="utf-8")
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    top = re.search(r"\|\s*del\(([^)]*)\)", body)
    assert top, "spec_key.jq no longer has the top-level del(...) — the denylist moved"
    got_top = frozenset(f.strip().lstrip(".") for f in top.group(1).split(","))
    assert got_top == DENYLIST_TOP, (
        f"spec_key.jq excludes {sorted(got_top)} but this test pins "
        f"{sorted(DENYLIST_TOP)} — the two statements of the denylist must be "
        f"edited together, on purpose")
    bud = re.search(r"\.budgets\s*\|=\s*del\(([^)]*)\)", body)
    assert bud, "spec_key.jq no longer strips the budgets sub-keys"
    got_bud = frozenset(f.strip().lstrip(".") for f in bud.group(1).split(","))
    assert got_bud == DENYLIST_BUDGETS, (
        f"spec_key.jq excludes budgets.{sorted(got_bud)} but this test pins "
        f"budgets.{sorted(DENYLIST_BUDGETS)}")


def test_runner_computes_spec_key_through_the_filter_file():
    src = RUNNER.read_text(encoding="utf-8")
    assert re.search(r'SPEC_KEY="\$\(jq -cS .*-f "\$SCRIPT_DIR/spec_key\.jq"', src), (
        "run_stages.sh no longer computes SPEC_KEY through spec_key.jq — the "
        "algorithm must have exactly one statement")


# --------------------------------------------------------------------------------------
# Closure: present => hashed XOR denylisted
# --------------------------------------------------------------------------------------
def test_every_stage_key_is_hashed_or_on_the_pinned_denylist():
    reg = _registry()
    stages = reg["stages"]
    assert stages, "stages.json has no stages"
    # First stage carrying each top-level key; likewise for budgets sub-keys.
    carrier: dict[str, dict] = {}
    budget_carrier: dict[str, dict] = {}
    for st in stages:
        for k in st:
            carrier.setdefault(k, st)
        for k in (st.get("budgets") or {}):
            budget_carrier.setdefault(k, st)

    for key, st in sorted(carrier.items()):
        if key == "budgets":
            continue  # sub-key granularity below
        reg2 = copy.deepcopy(reg)
        st2 = next(s for s in reg2["stages"] if s["id"] == st["id"])
        st2[key] = _perturbed(st2[key])
        lookup_id = st2["id"]  # perturbing `id` moves the stage; follow it
        before = spec_key(reg, st["id"])
        after = spec_key(reg2, lookup_id)
        if key in DENYLIST_TOP:
            assert after == before, (
                f"{key!r} is on the pinned denylist but editing it changed "
                f"spec_key on {st['id']} — spec_key.jq and this test disagree")
        else:
            assert after != before, (
                f"{key!r} is NOT on the pinned denylist yet editing it left "
                f"spec_key unchanged on {st['id']} — a field has silently "
                f"left the hash. Removing a field from the hash requires "
                f"adding it to DENYLIST_TOP here AND to spec_key.jq")

    for key, st in sorted(budget_carrier.items()):
        reg2 = copy.deepcopy(reg)
        st2 = next(s for s in reg2["stages"] if s["id"] == st["id"])
        st2["budgets"][key] = _perturbed(st2["budgets"][key])
        before = spec_key(reg, st["id"])
        after = spec_key(reg2, st["id"])
        if key in DENYLIST_BUDGETS:
            assert after == before, (
                f"budgets.{key} is on the pinned denylist but editing it "
                f"changed spec_key on {st['id']}")
        else:
            assert after != before, (
                f"budgets.{key} is NOT on the pinned denylist yet editing it "
                f"left spec_key unchanged on {st['id']} — the calibration "
                f"exclusion has silently widened")


def test_comment_title_and_par_turns_edits_are_no_ops():
    reg = _registry()
    st = reg["stages"][0]
    before = spec_key(reg, st["id"])
    reg2 = copy.deepcopy(reg)
    st2 = reg2["stages"][0]
    st2["comment"] = "rewritten laziest-policy analysis (the edit the plan encourages)"
    st2["title"] = "a better name"
    st2.setdefault("budgets", {})["par_turns"] = 999
    assert spec_key(reg2, st["id"]) == before, (
        "a comment/title/par_turns edit changed spec_key — that is the "
        "lanes_max orphaning class §2 measured at 62% of the archive")


# --------------------------------------------------------------------------------------
# criteria_sets: content cuts exactly the referencing stages; renames are no-ops
# --------------------------------------------------------------------------------------
def _synth_registry() -> dict:
    def stage(sid, milestone, guards=None):
        return {"id": sid, "family": "mine", "title": sid, "comment": "c",
                "enabled": True,
                "world": {"seed": "random", "difficulty": "peaceful",
                          "time": 1000, "weather": "clear", "site": "flat_open"},
                "kit": {"inventory": [], "variants": []},
                "budgets": {"timeout_s": 300, "max_turns": 10,
                            "par_turns": None},
                "milestones": [milestone], "guards": guards or [],
                "reset": "world"}

    return {
        "registry_version": 1,
        "criteria_sets": {
            "broke_rock": ["minecraft.mined:minecraft.stone",
                           "minecraft.mined:minecraft.andesite"],
            "chopped": ["minecraft.mined:minecraft.oak_log"],
        },
        "stages": [
            stage("uses_in_milestone",
                  {"id": "dug", "desc": "d", "type": "stat",
                   "criteria_set": "broke_rock", "target": 3,
                   "completion": True}),
            stage("uses_in_guard",
                  {"id": "done", "desc": "d", "type": "stat",
                   "criteria": ["minecraft.crafted:minecraft.crafting_table"],
                   "target": 1, "completion": True},
                  guards=[{"id": "g", "type": "stat",
                           "criteria_set": "broke_rock", "max": 5}]),
            stage("uses_other_set",
                  {"id": "chop", "desc": "d", "type": "stat",
                   "criteria_set": "chopped", "target": 1,
                   "completion": True}),
            stage("uses_no_set",
                  {"id": "plain", "desc": "d", "type": "stat",
                   "criteria": ["minecraft.mined:minecraft.stone"],
                   "target": 1, "completion": True}),
        ],
    }


def test_a_criteria_sets_content_edit_cuts_exactly_the_referencing_stages():
    reg = _synth_registry()
    before = {s["id"]: spec_key(reg, s["id"]) for s in reg["stages"]}
    reg2 = copy.deepcopy(reg)
    reg2["criteria_sets"]["broke_rock"] = ["minecraft.mined:minecraft.diamond_ore"]
    after = {s["id"]: spec_key(reg2, s["id"]) for s in reg2["stages"]}
    changed = {sid for sid in before if before[sid] != after[sid]}
    assert changed == {"uses_in_milestone", "uses_in_guard"}, (
        f"editing criteria_sets.broke_rock changed {sorted(changed)}; it must "
        f"change exactly the stages that reference the set, in a milestone or "
        f"a guard — this is the §1 hole spec_hash never covered")


def test_a_criteria_set_rename_with_identical_content_is_a_no_op():
    reg = _synth_registry()
    before = {s["id"]: spec_key(reg, s["id"]) for s in reg["stages"]}
    reg2 = copy.deepcopy(reg)
    reg2["criteria_sets"]["rock_broke"] = reg2["criteria_sets"].pop("broke_rock")
    for st in reg2["stages"]:
        for slot in st["milestones"] + st["guards"]:
            if slot.get("criteria_set") == "broke_rock":
                slot["criteria_set"] = "rock_broke"
    after = {s["id"]: spec_key(reg2, s["id"]) for s in reg2["stages"]}
    assert after == before, (
        "renaming a criteria_set with identical content changed a spec_key — "
        "the references must be expanded INLINE, so the set's name never "
        "reaches the hash")


def test_set_entry_order_never_reaches_the_hash():
    reg = _synth_registry()
    before = spec_key(reg, "uses_in_milestone")
    reg2 = copy.deepcopy(reg)
    reg2["criteria_sets"]["broke_rock"] = list(
        reversed(reg2["criteria_sets"]["broke_rock"]))
    assert spec_key(reg2, "uses_in_milestone") == before, (
        "reordering a criteria_set's entries changed spec_key — the expanded "
        "criteria must be sorted")


# --------------------------------------------------------------------------------------
# The decision memo's own regression value
# --------------------------------------------------------------------------------------
def test_the_memo_table_value_reproduces_from_committed_history():
    # SPEC_HASH_DECISION.md §5 "What it recovers": combat_zombie_1v1's
    # spec_key is 8e9dff93… at every committed revision carrying it.
    proc = subprocess.run(
        ["git", "-C", str(REPO), "show", "bcca830:train/stages/stages.json"],
        capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        skip("rev bcca830 not available in this clone")
    key = spec_key(json.loads(proc.stdout), "combat_zombie_1v1")
    assert key.startswith("8e9dff93"), (
        f"combat_zombie_1v1 at bcca830 hashed to {key[:12]}, not the memo's "
        f"8e9dff93… — the spec_key algorithm drifted from the one the "
        f"backfill numbers were argued with")


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
