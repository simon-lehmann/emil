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
    # movement result is the serve-time ack, the quick action keeps its authored result
    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    assert tool_msgs[0]["content"].startswith("queued: walking to (10, 64, -5)")
    assert tool_msgs[1]["content"] == "crafted 4 OakPlanks"
    assert drops["scenario_ack_rewrites"] == 1


def test_scenario_examples_still_validate_against_the_live_surface():
    examples, _ = _build(SCENARIO)
    assert bd.validate_all(examples) == []


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
