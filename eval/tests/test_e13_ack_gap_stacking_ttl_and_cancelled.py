#!/usr/bin/env python3
"""E13: the interaction scorecard's T3/T4 semantics.

- stacking is only charged to acks whose settle FAILED: same-tool calls
  queued during a doomed attempt inherited its failure sight-unseen;
  a successful settle absolves its gap;
- goto/wait/follow re-issues supersede by design and never count;
- an in-flight ack expires after ACK_TTL_TURNS turns — superseded queued
  calls emit no `[meanwhile]` line and must not poison the FIFO matching;
- cancelled results (round abort) count into the wasted-call rate.
"""
import json
import pathlib
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

from interaction_scorecard import score_episode

ACK = json.dumps({"ack": "hit", "task": "t1"})


def rows_to_file(rows) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    for r in rows:
        f.write(json.dumps(r) + "\n")
    f.close()
    return f.name


def R(**kw):
    kw.setdefault("ts", 0)
    return kw


def test_stacking_charged_only_on_failed_settles():
    rows = [
        R(kind="session", system_prompt="s"),
        R(kind="turn", obs="{}"), R(kind="round", n=1),
        R(kind="action", name="hit", arguments={"target": "#1"}),
        R(kind="result", name="hit", content=ACK, is_error=False),
        R(kind="action", name="hit", arguments={"target": "#1"}),  # stacked
        R(kind="turn", obs="{}"),
        R(kind="injection", text='[meanwhile] hit failed: {"ok":false,"cause":"unreachable"}'),
    ]
    s = score_episode(rows_to_file(rows))
    assert s["t4_failed_settles"] == 1, s
    assert s["t4_stacked_failures"] == 1, s
    assert s["t4_stacked_calls"] == 1, s

    # same shape, but the settle SUCCEEDS — pipelining, not pathology
    rows[-1] = R(kind="injection", text='[meanwhile] hit done: {"ok":true,"got":1}')
    s2 = score_episode(rows_to_file(rows))
    assert s2["t4_failed_settles"] == 0, s2
    assert s2["t4_stacked_failures"] == 0, s2


def test_superseding_tools_never_stack():
    ack_goto = json.dumps({"ack": "goto", "task": "t2"})
    rows = [
        R(kind="session", system_prompt="s"),
        R(kind="turn", obs="{}"), R(kind="round", n=1),
        R(kind="action", name="goto", arguments={"target": "1,2,3"}),
        R(kind="result", name="goto", content=ack_goto, is_error=False),
        R(kind="action", name="goto", arguments={"target": "4,5,6"}),  # steering
        R(kind="turn", obs="{}"),
        R(kind="injection", text='[meanwhile] goto failed: {"ok":false,"cause":"unreachable"}'),
    ]
    s = score_episode(rows_to_file(rows))
    assert s["t4_stacked_failures"] == 0, s


def test_ack_expires_after_ttl_turns():
    rows = [
        R(kind="session", system_prompt="s"),
        R(kind="turn", obs="{}"), R(kind="round", n=1),
        R(kind="action", name="hit", arguments={"target": "#1"}),
        R(kind="result", name="hit", content=ACK, is_error=False),
    ]
    rows += [R(kind="turn", obs="{}")] * 5  # well past ACK_TTL_TURNS
    rows += [R(kind="injection",
               text='[meanwhile] hit failed: {"ok":false,"cause":"unreachable"}')]
    s = score_episode(rows_to_file(rows))
    # the settle found no living ack: the failure still counts (T1) but no
    # ack is marked settled, so nothing can be charged with stacking
    assert s["t4_settled"] == 0, s
    assert s["t4_stacked_failures"] == 0, s
    assert s["failures"] == 1, s


def test_cancelled_results_feed_the_wasted_rate():
    rows = [
        R(kind="session", system_prompt="s"),
        R(kind="turn", obs="{}"), R(kind="round", n=1),
        R(kind="action", name="goto", arguments={"target": "1,2,3"}),
        R(kind="result", name="goto", content='{"ok":false,"cause":"unreachable"}',
          is_error=True),
        R(kind="action", name="craft", arguments={"item": "Stick"}),
        R(kind="result", name="craft", content="not executed — cancelled",
          is_error=True, cancelled=True),
    ]
    s = score_episode(rows_to_file(rows))
    assert s["t3_cancelled"] == 1, s
    assert s["t3_calls_issued"] == 2, s
    assert s["t3_wasted_rate"] == 0.5, s
    # the cancelled row is bookkeeping, not a model failure
    assert s["failures"] == 1, s


if __name__ == "__main__":
    test_stacking_charged_only_on_failed_settles()
    test_superseding_tools_never_stack()
    test_ack_expires_after_ttl_turns()
    test_cancelled_results_feed_the_wasted_rate()
    print("e13 ok")
