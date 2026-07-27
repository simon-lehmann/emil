"""T11 (D-followup) — scenario follow-up observations are GONE: the
`_bodydone_obs` synthesis fabricated world state (inventory frozen at the
pre-plan snapshot, pos teleported to the last goto arg), and invented state
must never be a training context. Scenarios render as ONE turn: obs → flat
call sequence (movement results as serve-time acks); the per-target-turn
split downstream makes each call its own example.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402

SCENARIO = {
    "id": "walk-then-craft-1",
    "tool_surface": "controls-1",
    "situation": {
        "health": 20, "hunger": 20, "position": {"x": 0, "y": 64, "z": 0},
        "inventory": {"OakLog": 3},
        "nearby_blocks": ["OakLog", "Stone"],
    },
    "ideal_actions": [
        {"tool": "goto", "args": {"x": 10, "y": 64, "z": -5},
         "why": "the oak stand is there"},
        {"tool": "craft", "args": {"item": "OakPlanks"},
         "why": "planks come first"},
    ],
    "results": ["arrived at the oak stand", "crafted 4 OakPlanks"],
}


def _build(scenario):
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "s.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(scenario) + "\n")
        return bd.build_from_scenarios(d, "SYS")


def test_followup_synthesis_code_path_and_counters_are_gone():
    assert not hasattr(bd, "_bodydone_obs")
    src = inspect.getsource(bd)
    assert "scenario_followup" not in src
    _examples, drops = _build(SCENARIO)
    assert "scenario_followup_turns" not in drops
    assert "scenario_followup_unparseable" not in drops


def test_movement_then_action_renders_one_turn_with_no_fabricated_wake_obs():
    examples, drops = _build(SCENARIO)
    assert len(examples) == 1
    msgs = examples[0].messages
    users = [m for m in msgs if m.get("role") == "user"]
    assert len(users) == 1, "exactly the rendered situation obs — no synthesized wake"
    assert "done:" not in json.dumps(msgs), "no `{tool} done:` wake events anywhere"
    # Movement result is the CONTROLS-1 serve-time ack — the C11 JSON facts
    # exactly as bot/src/skills.rs::ack_outcome renders Ack::Queued (the exact
    # bytes are pinned Rust-side in queue_acks_state_facts_not_restart_claims).
    # The pre-cut prose ack ("queued: {label} — starting now; ...") was RETIRED
    # at the controls cut and is pinned dead by bot/src/prompt.rs; this test
    # used to pin it as "the serve-time ack" (re-review 2026-07-27).
    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    assert tool_msgs[0]["content"] == (
        '{"ok":true,"queued":"walking to (10, 64, -5)","position":0,'
        '"note":"nothing has happened yet; the result arrives when it finishes"}')
    # The quick action keeps its authored outcome, wrapped exactly as
    # skills.rs::as_result wraps prose ({"ok":…,"note":…}) — every result the
    # controls-1 model reads is JSON, bare prose is a legacy-era shape.
    assert tool_msgs[1]["content"] == '{"ok":true,"note":"crafted 4 OakPlanks"}'
    assert drops["scenario_ack_rewrites"] == 1
    assert "queued: " not in json.dumps(msgs), "retired prose ack resurfaced"


def test_controls1_movement_verbs_all_get_acks_and_unauthored_results_are_json():
    # The controls-1 movement set is goto/follow/hunt — `hunt`/`follow` got NO
    # ack treatment before (the old MOVEMENT_TOOLS froze the legacy names), and
    # an unauthored result must be Outcome::ok()'s bytes, not bare prose "ok".
    scenario = {
        "id": "hunt-follow-goto-1",
        "tool_surface": "controls-1",
        "situation": {
            "health": 20, "hunger": 20, "position": {"x": 0, "y": 64, "z": 0},
            "inventory": {"OakLog": 3},
        },
        "ideal_actions": [
            {"tool": "hunt", "args": {"target": "Zombie"}},
            {"tool": "follow", "args": {"target": "Simon"}},
            {"tool": "goto", "args": {"target": "#3"}},
            {"tool": "hit", "args": {"target": "#3"}},  # no authored result
        ],
    }
    examples, drops = _build(scenario)
    assert len(examples) == 1
    tool_msgs = [m for m in examples[0].messages if m.get("role") == "tool"]
    note = '"note":"nothing has happened yet; the result arrives when it finishes"'
    assert tool_msgs[0]["content"] == (
        '{"ok":true,"queued":"hunting the Zombie","position":0,' + note + "}")
    assert tool_msgs[1]["content"] == (
        '{"ok":true,"queued":"walking to Simon","position":1,' + note + "}")
    assert tool_msgs[2]["content"] == (
        '{"ok":true,"queued":"walking to #3","position":2,' + note + "}")
    assert tool_msgs[3]["content"] == '{"ok":true}', \
        "unauthored controls-1 result is Outcome::ok()'s bytes"
    assert drops["scenario_ack_rewrites"] == 3


def test_legacy_build_still_renders_the_legacy_prose_shapes():
    # TOOL_SURFACE=legacy is archaeology: that era's serve DID speak the prose
    # ack, so a legacy build must keep it (and never the C11 JSON ack).
    legacy = {
        "id": "legacy-walk-1",
        "tool_surface": "legacy",
        "situation": {
            "health": 20, "hunger": 20, "position": {"x": 0, "y": 64, "z": 0},
            "inventory": {"OakLog": 3},
        },
        "ideal_actions": [
            {"tool": "goto", "args": {"x": 10, "y": 64, "z": -5}},
        ],
        "results": ["arrived"],
    }
    bd.set_tool_surface("legacy")
    try:
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "s.jsonl"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps(legacy) + "\n")
            examples, drops = bd.build_from_scenarios(d, "SYS")
    finally:
        bd.set_tool_surface("controls-1")
    assert len(examples) == 1
    tool_msgs = [m for m in examples[0].messages if m.get("role") == "tool"]
    assert tool_msgs[0]["content"].startswith("queued: walking to (10, 64, -5)")
    assert drops["scenario_ack_rewrites"] == 1


def test_scenario_examples_still_validate_against_the_live_surface():
    examples, _ = _build(SCENARIO)
    assert bd.validate_all(examples) == []


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
