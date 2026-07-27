"""T6 — cancelled-round reconstruction is STRUCTURAL: the builder consumes the
episode's recorded `round` markers and `injection` rows (docs/INTERFACES.md §2),
rebuilding each round as ONE assistant message with all its calls and its results
intact — cancelled ones included — never re-split into fabricated re-emits.

The finding: `cancelled:true` was never read, and the retired _merge_runs
substring heuristic invented round shapes (and broke honest ones on accidents
like an arg value "100" substring-matching a prior result's "1000").
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
from fixtures import FIXTURE_OBS, session_row, write_episode  # noqa: E402


def _build(rows):
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, rows)
        examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0)
    return examples, drops


def _assistants(msgs):
    return [m for m in msgs if m.get("role") == "assistant"]


def test_mid_chain_abort_rebuilds_one_assistant_message_with_cancelled_results_intact():
    cancel_msg = "cancelled: an earlier call in this response failed"
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
        # round 2: three calls in ONE response; the first fails, the abort
        # cancels the rest (bot/src/episode.rs result_cancelled rows).
        {"kind": "round", "ts": 2, "n": 2},
        {"kind": "action", "ts": 2, "name": "craft",
         "arguments": {"item": "CraftingTable"}},
        {"kind": "action", "ts": 2, "name": "use", "arguments": {"intent": "focus"}},
        {"kind": "action", "ts": 2, "name": "end_turn", "arguments": {}},
        {"kind": "result", "ts": 2, "name": "craft",
         "content": '{"cause":"missing_ingredients"}', "is_error": True},
        {"kind": "result", "ts": 2, "name": "use",
         "content": cancel_msg, "is_error": True, "cancelled": True},
        {"kind": "result", "ts": 2, "name": "end_turn",
         "content": cancel_msg, "is_error": True, "cancelled": True},
    ]
    examples, _ = _build(rows)
    assert len(examples) == 1
    msgs = examples[0].messages
    asst = _assistants(msgs)
    assert len(asst) == 2, "exactly one assistant message per RECORDED round"
    assert [tc["name"] for tc in asst[1]["tool_calls"]] == \
        ["craft", "use", "end_turn"], "all the round's calls on one message"
    # the three results follow the round's assistant message, contents intact —
    # the cancelled ones exactly as the model saw them, never dropped or re-split
    i = msgs.index(asst[1])
    results = msgs[i + 1:i + 4]
    assert [r["role"] for r in results] == ["tool"] * 3
    assert results[0]["content"] == '{"cause":"missing_ingredients"}'
    assert results[1]["content"] == cancel_msg
    assert results[2]["content"] == cancel_msg
    ids = [tc["id"] for tc in asst[1]["tool_calls"]]
    assert [r["tool_call_id"] for r in results] == ids
    assert len(msgs) == i + 4, "nothing fabricated after the round's results"


def test_structural_rounds_ignore_result_substring_coincidences():
    # The retired heuristic flagged goto's x=100 as "derived" from the prior
    # result's "1000" (substring hit) and split the round. The recorded marker
    # says both calls were one response; the rebuild must keep them together.
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"Stone","got":1000}', "is_error": False},
        {"kind": "action", "ts": 1, "name": "goto",
         "arguments": {"x": 100, "y": 64, "z": 7}},
        {"kind": "result", "ts": 1, "name": "goto",
         "content": "queued: walking to (100, 64, 7)", "is_error": False},
    ]
    examples, drops = _build(rows)
    asst = _assistants(examples[0].messages)
    assert len(asst) == 1, "one recorded round == one assistant message"
    assert [tc["name"] for tc in asst[0]["tool_calls"]] == ["hit", "goto"]
    assert drops["multicall_rounds"] == 1
    assert drops["multicall_round_calls"] == 2


def test_unmarked_episodes_render_one_call_per_round():
    # Pre-marker episodes recorded no grouping truth; the honest rebuild is one
    # call per assistant message — nothing fabricates a multi-call round.
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
        {"kind": "action", "ts": 1, "name": "craft",
         "arguments": {"item": "OakPlanks"}},
        {"kind": "result", "ts": 1, "name": "craft",
         "content": '{"crafted":"OakPlanks","count":4}', "is_error": False},
    ]
    examples, drops = _build(rows)
    asst = _assistants(examples[0].messages)
    assert [len(a["tool_calls"]) for a in asst] == [1, 1]
    assert drops["multicall_rounds"] == 0


def test_injection_rows_splice_into_the_result_they_rode_in():
    # lc-agent appends mid-turn event text to the round's last tool message via
    # raw push_str; the injection row carries the exact bytes and the rebuild
    # concatenates them onto that result (docs/INTERFACES.md §2).
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
        {"kind": "injection", "ts": 1, "ts_ms": 1000,
         "text": "\n[meanwhile] <Simon> over here"},
        {"kind": "round", "ts": 2, "n": 2},
        {"kind": "action", "ts": 2, "name": "end_turn", "arguments": {}},
        {"kind": "result", "ts": 2, "name": "end_turn", "content": "ok",
         "is_error": False},
    ]
    examples, _ = _build(rows)
    msgs = examples[0].messages
    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    assert tool_msgs[0]["content"] == \
        '{"broke":"OakLog","got":1}\n[meanwhile] <Simon> over here'
    assert tool_msgs[1]["content"] == "ok", "later results untouched"


def test_injection_targets_the_rounds_last_result_in_history_order():
    # bot/src/episode.rs injection(): the splice target is the round's LAST
    # tool-result message in rebuilt-history order. Truncated-call error
    # results precede executed results in history, so "last" is the last
    # executed call's result whenever the round had one — even though the
    # truncated error's `result` row is recorded AFTER the executed results
    # (stream end) and immediately precedes the injection row. The truncated
    # result has no `action` row (tool_started never fires for it), so it is
    # unpairable and drops out (A10); the splice must land on the executed
    # result, never on row-order's nearest-preceding.
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
        # the same response then truncated mid-call: event row + error result,
        # NO action row (bot/src/brain.rs truncated_call + tool_finished)
        {"kind": "event", "ts": 1, "event": "truncated_call", "id": "call_7",
         "name": "craft", "raw": '{"item": "CraftingT'},
        {"kind": "result", "ts": 1, "name": "craft",
         "content": "the response ended mid-call; the call did not run "
                    "(response truncated at max_tokens (finish_reason=length))",
         "is_error": True},
        {"kind": "injection", "ts": 1, "ts_ms": 1000,
         "text": "\n[meanwhile] <Simon> over here"},
        {"kind": "round", "ts": 2, "n": 2},
        {"kind": "action", "ts": 2, "name": "end_turn", "arguments": {}},
        {"kind": "result", "ts": 2, "name": "end_turn", "content": "ok",
         "is_error": False},
    ]
    examples, _ = _build(rows)
    tool_msgs = [m for m in examples[0].messages if m.get("role") == "tool"]
    assert tool_msgs[0]["content"] == \
        '{"broke":"OakLog","got":1}\n[meanwhile] <Simon> over here'
    assert tool_msgs[1]["content"] == "ok", "later results untouched"


def test_injection_after_an_all_truncated_round_never_splices_backwards():
    # A max_tokens response can cut off a round's ONLY call. The rebuild drops
    # the unpairable truncated pair (A10), so the message the injection rode on
    # does not exist in the rebuild. Splicing the text onto the PREVIOUS
    # round's result would fabricate bytes on a message the model saw WITHOUT
    # them — the text drops with its message, counted.
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
        # round 2: the response truncated mid-call — its error result is the
        # round's ONLY tool message, and it never becomes a pair
        {"kind": "round", "ts": 2, "n": 2},
        {"kind": "event", "ts": 2, "event": "truncated_call", "id": "call_9",
         "name": "craft", "raw": '{"item": "CraftingT'},
        {"kind": "result", "ts": 2, "name": "craft",
         "content": "the response ended mid-call; the call did not run "
                    "(response truncated at max_tokens (finish_reason=length))",
         "is_error": True},
        {"kind": "injection", "ts": 2, "ts_ms": 2000,
         "text": "\n[meanwhile] creeper NE7"},
        {"kind": "round", "ts": 3, "n": 3},
        {"kind": "action", "ts": 3, "name": "end_turn", "arguments": {}},
        {"kind": "result", "ts": 3, "name": "end_turn", "content": "ok",
         "is_error": False},
    ]
    examples, drops = _build(rows)
    tool_msgs = [m for m in examples[0].messages if m.get("role") == "tool"]
    assert all("[meanwhile]" not in m["content"] for m in tool_msgs), \
        "injection text from a dropped truncated-error message must never " \
        "be spliced onto another round's result"
    assert tool_msgs[0]["content"] == '{"broke":"OakLog","got":1}'
    assert tool_msgs[1]["content"] == "ok"
    assert drops["unanchored_injections"] == 1


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
