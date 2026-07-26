"""T8 — `(ep_id, turn)` is defined ONCE, in train/episode_turns.py, and `step`
records key identically through all three consumers (build_dataset,
distill_thinks, synthesize_thinks).

The finding: build enumerated turn+step records while distill counted only
`turn` rows, so on any episode containing `step` records the thinks sidecar
keyed different turns than the builder attached them to.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
import distill_thinks  # noqa: E402
import episode_turns  # noqa: E402
import synthesize_thinks  # noqa: E402
from fixtures import FIXTURE_OBS, session_row, write_episode  # noqa: E402

RAW_REASONING = "because the pickaxe broke I look at what I hold"

# turn 0 (turn/action/result), turn 1 (a `step` record), turn 2
# (turn/action/result with a logged reasoning block).
ROWS = [
    session_row("controls-1"),
    {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
    {"kind": "action", "ts": 1, "name": "craft", "arguments": {"item": "OakPlanks"}},
    {"kind": "result", "ts": 1, "name": "craft",
     "content": '{"crafted":"OakPlanks","count":4}', "is_error": False},
    {"kind": "step", "ts": 2, "obs": FIXTURE_OBS,
     "action": {"name": "equip", "arguments": {"item": "WoodenPickaxe"}},
     "result": "ok", "is_error": False},
    {"kind": "turn", "ts": 3, "obs": FIXTURE_OBS},
    {"kind": "reasoning", "ts": 3, "text": RAW_REASONING},
    {"kind": "action", "ts": 3, "name": "hit", "arguments": {"target": "#3"}},
    {"kind": "result", "ts": 3, "name": "hit",
     "content": '{"broke":"OakLog","got":1}', "is_error": False},
]


def test_step_records_open_their_own_turn_in_the_shared_segmentation():
    turns, meta = episode_turns.segment(ROWS)
    assert len(turns) == 3
    assert turns[1]["pairs"][0]["name"] == "equip", "the step IS turn index 1"
    assert turns[2]["reasoning"] == RAW_REASONING
    assert meta["sandboxed"] is False


def test_builder_attaches_sidecar_thinks_by_the_shared_step_inclusive_key():
    bd.set_tool_surface("controls-1")
    ep_id = "ep-1784800000-Emil"
    thinks = {(ep_id, 0): "THINK-T0", (ep_id, 1): "THINK-STEP",
              (ep_id, 2): "THINK-T2"}
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, ROWS)
        examples, _ = bd.build_from_episodes(d, "SYS", min_score=1.0,
                                             thinks=thinks)
    assert len(examples) == 3
    firsts = [next(m for m in ex.messages if m.get("role") == "assistant")
              for ex in examples]
    by_call = {m["tool_calls"][0]["name"]: m.get("reasoning_content")
               for m in firsts}
    # The step's example carries the (ep_id, 1) think — under the old
    # distill-side keying its think would have been written for turn 1 while
    # the builder looked it up at a different index.
    assert by_call == {"craft": "THINK-T0", "equip": "THINK-STEP",
                       "hit": "THINK-T2"}


def test_distill_keys_reasoning_after_a_step_record_at_the_builder_index():
    # Pre-T8 distill counted only `turn` rows: the reasoning row here sat in
    # its turn_idx 1 (step invisible) while build rendered that turn as
    # example index 2 — the sidecar row landed on the WRONG turn.
    assert distill_thinks.turn_reasonings(ROWS) == [(2, RAW_REASONING)]


def test_synthesize_walks_the_same_shared_segmentation():
    # synthesize's private _segment clone is gone; its (ep_id, ti) loop
    # enumerates episode_turns.segment output directly.
    assert synthesize_thinks.segment is episode_turns.segment
    turns, _ = synthesize_thinks.segment(ROWS)
    assert [synthesize_thinks.turn_primary(t)["name"] for t in turns] == \
        ["craft", "equip", "hit"]


def test_episode_id_is_the_shared_definition_in_build_and_synthesize():
    assert bd._episode_id is episode_turns.episode_id
    assert synthesize_thinks._episode_id is episode_turns.episode_id
    assert episode_turns.episode_id("/x/ep-17-Emil.jsonl.gz") == "ep-17-Emil"


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
