#!/usr/bin/env python3
"""E3: a settled event already visible when a step was issued cannot advance
the script; only observations issued after the dispatch (or hold expiry) do.
Per-stage state is an explicit ScriptState object, not process-global.

The old server matched "<tool> failed:/done:" against the newest user message
of every request — rounds within a turn re-send the same observation, so one
stale event advanced the cursor once per round, burning species fallbacks
while the body was still walking.
"""
import json
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import mock_llm  # noqa: E402

STEPS = [
    {"tool": "mine_block", "args": {"kind": "SpruceLog", "count": 3}, "hold_s": 60},
    {"tool": "craft", "args": {"item": "SprucePlanks", "count": 4}, "hold_s": 60},
    {"tool": "craft", "args": {"item": "Stick", "count": 4}, "hold_s": 60},
]


def _body(events, tick):
    obs = json.dumps({"t": tick, "events": events})
    return {"messages": [{"role": "user", "content": obs}]}


def test_stale_event_in_issuance_observation_holds_the_cursor():
    state = mock_llm.ScriptState(list(STEPS))
    # Step 1 is issued against an observation that ALREADY carries a settled
    # event (the previous stage-turn's outcome).
    stale = _body(["mine_block done: got 1 SpruceLog"], tick=100)
    assert mock_llm.next_step(state, stale, now=0.0)["tool"] == "mine_block"

    # Round 2 of the same turn re-sends the identical observation one second
    # later. The old cursor advanced here off the stale event.
    assert mock_llm.next_step(state, stale, now=1.0)["tool"] == "end_turn"
    assert state.cursor == 1

    # A NEW observation without a settled event still holds.
    calm = _body(["dawn"], tick=200)
    assert mock_llm.next_step(state, calm, now=2.0)["tool"] == "end_turn"
    assert state.cursor == 1

    # A new observation whose events settle the dispatched step advances.
    settled = _body(["mine_block done: got 3 SpruceLog"], tick=300)
    assert mock_llm.next_step(state, settled, now=3.0)["tool"] == "craft"
    assert state.cursor == 2


def test_hold_expiry_still_advances_as_deadlock_guard():
    state = mock_llm.ScriptState(list(STEPS))
    quiet = _body([], tick=100)
    assert mock_llm.next_step(state, quiet, now=0.0)["tool"] == "mine_block"
    assert mock_llm.next_step(state, quiet, now=59.0)["tool"] == "end_turn"
    assert mock_llm.next_step(state, quiet, now=61.0)["tool"] == "craft"


def test_settled_event_consumed_once_not_once_per_round():
    state = mock_llm.ScriptState(list(STEPS))
    assert mock_llm.next_step(state, _body([], tick=100), now=0.0)["tool"] == "mine_block"
    settled = _body(["mine_block done: got 3 SpruceLog"], tick=200)
    assert mock_llm.next_step(state, settled, now=1.0)["tool"] == "craft"
    # The same settled observation re-sent (round 2 of the craft turn) must
    # not also advance past the craft step.
    assert mock_llm.next_step(state, settled, now=2.0)["tool"] == "end_turn"
    assert state.cursor == 2


def test_script_state_is_per_instance_not_process_global():
    a = mock_llm.ScriptState(list(STEPS))
    b = mock_llm.ScriptState(list(STEPS))
    mock_llm.next_step(a, _body([], tick=100), now=0.0)
    assert a.cursor == 1
    assert b.cursor == 0 and b.last_step_at is None and b.settled_seen == 0


if __name__ == "__main__":
    test_stale_event_in_issuance_observation_holds_the_cursor()
    test_hold_expiry_still_advances_as_deadlock_guard()
    test_settled_event_consumed_once_not_once_per_round()
    test_script_state_is_per_instance_not_process_global()
    print("test_e3_stale_settled_event_does_not_advance_script: OK")
