"""T5 — the builder's tool table is GENERATED from the live surface dump
(data/mc/tools_controls1.json, docs/INTERFACES.md §1), never hand-written.

The finding: the hand-written TOOL_SCHEMAS dict was an era behind bot/src/skills.rs
(range drift dropped real turns the serve accepted). Pins: table == dump in
lockstep, the table tracks the FILE (not code), the default surface is controls-1,
and legacy is an explicit opt-in only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import TRAIN_DIR, run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402

DUMP_PATH = os.path.join(os.path.dirname(TRAIN_DIR), "data", "mc",
                         "tools_controls1.json")


def test_builder_table_matches_the_dump_in_lockstep():
    bd.set_tool_surface("controls-1")
    with open(DUMP_PATH, encoding="utf-8") as fh:
        dump = json.load(fh)
    assert sorted(e["function"]["name"] for e in dump) == sorted(bd.TOOL_NAMES)
    for entry in dump:
        fn = entry["function"]
        sch = bd.TOOL_SCHEMAS[fn["name"]]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        assert sch["required"] == list(params.get("required") or []), fn["name"]
        # allowed keys == exactly the dump's properties, split required/optional
        assert set(sch["required"]) | set(sch["optional"]) == set(props), fn["name"]
        assert not (set(sch["required"]) & set(sch["optional"])), fn["name"]
        for arg, spec in props.items():
            if "minimum" in spec or "maximum" in spec:
                lo, hi = sch["ranges"][arg]
                assert lo == spec.get("minimum", float("-inf")), (fn["name"], arg)
                assert hi == spec.get("maximum", float("inf")), (fn["name"], arg)
            if "enum" in spec:
                assert sch["enums"][arg] == spec["enum"], (fn["name"], arg)


def test_live_surface_constraints_pinned_by_hand():
    # Hand-written expectations, independent of the loader — a silent dump change
    # OR a loader bug fails here even though the lockstep property still holds.
    bd.set_tool_surface("controls-1")
    assert sorted(bd.TOOL_NAMES) == [
        "chat", "craft", "drop", "end_turn", "equip", "follow", "goto", "hit",
        "hunt", "ping", "plan_step_done", "remember", "set_plan", "smelt",
        "sneak", "transfer", "use", "wait"]
    assert bd.TOOL_SCHEMAS["sneak"]["required"] == ["on"]
    assert bd.TOOL_SCHEMAS["hit"]["required"] == ["target"]
    assert bd.TOOL_SCHEMAS["hit"]["ranges"]["count"] == (1, 16)
    assert bd.TOOL_SCHEMAS["use"]["required"] == ["intent"]
    assert bd.TOOL_SCHEMAS["use"]["enums"]["intent"] == ["hand", "focus"]
    # `use` carries NO count. It used to take 1..8 for the pillar climb; the
    # 2026-07-29 era cut made one call place one block, so that a climb is eight
    # decisions with eight observations rather than one call fanning out into
    # eight unobserved placements. This pin is the hand-written half of the
    # lockstep — it is here so the argument cannot quietly come back.
    assert "count" not in bd.TOOL_SCHEMAS["use"].get("ranges", {})
    assert "count" not in bd.TOOL_SCHEMAS["use"]["types"]
    # wait v2 (DOJO_PLAN.md §2): body-side, conditioned. `seconds` is GAME
    # seconds up to 600; `until` is the tiny closed condition vocabulary.
    # NOTHING is required at the schema level — "exactly one of until/seconds"
    # is enforced in the tool (a oneOf would leave grammar-land).
    assert bd.TOOL_SCHEMAS["wait"]["ranges"]["seconds"] == (1, 600)
    assert bd.TOOL_SCHEMAS["wait"]["enums"]["until"] == ["morning", "chat"]
    assert bd.TOOL_SCHEMAS["wait"]["required"] == []
    assert bd.TOOL_SCHEMAS["ping"]["ranges"]["radius"] == (1, 100)
    assert bd.TOOL_SCHEMAS["remember"]["enums"]["op"] == ["save", "replace", "forget"]
    assert bd.TOOL_SCHEMAS["end_turn"] == {"required": [], "optional": [],
                                           "types": {}}


def test_table_tracks_the_dump_file_not_a_hand_written_dict():
    with open(DUMP_PATH, encoding="utf-8") as fh:
        dump = json.load(fh)
    for entry in dump:
        if entry["function"]["name"] == "hit":
            entry["function"]["parameters"]["properties"]["count"]["maximum"] = 9
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(dump, fh)
        tmp = fh.name
    try:
        table = bd.load_tool_schemas_from_dump(tmp)
        assert table["hit"]["ranges"]["count"] == (1, 9), \
            "table did not follow the dump file — a hand-written copy is back"
    finally:
        os.unlink(tmp)


def test_controls1_gate_rejects_legacy_names_and_enum_violations():
    bd.set_tool_surface("controls-1")
    for name, args in (("mine_block", {"kind": "OakLog"}),
                       ("place_block", {"item": "Dirt", "x": 0, "y": 64, "z": 0}),
                       ("interact_entity", {"name": "Villager"})):
        try:
            bd.validate_tool_call(name, args, where="t")
            raise AssertionError(f"legacy tool {name} passed the controls-1 gate")
        except bd.ValidationError:
            pass
    try:
        bd.validate_tool_call("use", {"intent": "look"}, where="t")
        raise AssertionError("enum violation passed")
    except bd.ValidationError:
        pass
    bd.validate_tool_call("use", {"intent": "hand", "item": "CookedBeef"}, where="t")
    bd.validate_tool_call("hit", {"target": "#3", "count": 4}, where="t")


def test_default_surface_is_controls1_and_legacy_is_explicit_only():
    assert bd.DEFAULT_TOOL_SURFACE == "controls-1"
    env = dict(os.environ)
    try:
        os.environ.pop("TOOL_SURFACE", None)
        assert bd.resolve_tool_surface() == "controls-1"
        os.environ["TOOL_SURFACE"] = "legacy"
        assert bd.resolve_tool_surface() == "legacy"
    finally:
        os.environ.clear()
        os.environ.update(env)
    bd.set_tool_surface("legacy")
    try:
        assert "mine_block" in bd.TOOL_NAMES  # archaeology builds still validate
        assert bd.TOOL_SCHEMAS is bd.LEGACY_TOOL_SCHEMAS
    finally:
        bd.set_tool_surface("controls-1")
    try:
        bd.set_tool_surface("controls-2")
        raise AssertionError("unknown surface accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
