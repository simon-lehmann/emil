#!/usr/bin/env python3
"""E14: the probe miners' ground truth and pairing rules.

- t1_belief: truth is the NEXT turn's obs inventory total for the block the
  hit reported, summed across stacks;
- t6_trim: the evicted variant differs from its full twin in exactly one
  message — the load-bearing tool output replaced by the evict stub — and
  the pair shares a pair id;
- t8_attribution: the first sighting of the deaths ledger only SEEDS (a
  backlog makes "your most recent death" ambiguous); a death line appearing
  later anchors a case whose expected keyword is the killer;
- contexts never end on an unanswered assistant tool call.
"""
import json
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

from mine_probes import EVICT_STUB, build_messages, mine_attribution, mine_belief_and_trim


def obs(inv=None, deaths=None, events=None):
    o = {"you": {"pos": [0, 0, 0], "inventory": inv or []}}
    if deaths is not None:
        o["deaths"] = deaths
    if events is not None:
        o["events"] = events
    return json.dumps(o)


def R(**kw):
    kw.setdefault("ts", 0)
    return kw


BASE = [R(kind="session", system_prompt="sys")]


def test_belief_truth_sums_stacks_of_next_obs():
    rows = BASE + [
        R(kind="turn", obs=obs(inv=["BirchLog x2"])),
        R(kind="action", name="hit", arguments={"target": "#1"}),
        R(kind="result", name="hit",
          content=json.dumps({"ok": True, "block": "BirchLog", "got": 1}),
          is_error=False),
        R(kind="turn", obs=obs(inv=["BirchLog x64", "BirchLog x3", "Stick x2"])),
    ]
    cases = mine_belief_and_trim(rows, "ep-test.jsonl", limit=5)
    belief = [c for c in cases if c["touchpoint"] == "t1_belief"]
    assert len(belief) == 1
    assert belief[0]["expect"]["number"] == 67, belief[0]["expect"]

    trim = [c for c in cases if c["touchpoint"] == "t6_trim"]
    assert len(trim) == 2
    full = next(c for c in trim if c["variant"] == "full")
    evic = next(c for c in trim if c["variant"] == "evicted")
    assert full["pair"] == evic["pair"]
    assert evic["expect"]["uncertainty_ok"] is True
    diff = [(a, b) for a, b in zip(full["messages"], evic["messages"]) if a != b]
    assert len(diff) == 1 and diff[0][1]["content"] == EVICT_STUB, diff


def test_attribution_seeds_backlog_then_anchors_new_deaths():
    old = "(1,2,3): Emil was slain by Skeleton"
    new = "(4,5,6): Emil was slain by Zombie"
    rows = BASE + [
        R(kind="turn", obs=obs(deaths=[old])),      # backlog: seed only
        R(kind="turn", obs=obs(deaths=[old, new])),  # new death: anchor
    ]
    cases = mine_attribution(rows, "ep-test.jsonl", limit=5)
    assert len(cases) == 1, [c["id"] for c in cases]
    assert cases[0]["expect"]["keywords"] == ["Zombie"], cases[0]["expect"]


def test_context_never_ends_on_unanswered_tool_call():
    rows = BASE + [
        R(kind="turn", obs=obs()),
        R(kind="action", name="hit", arguments={"target": "#1"}),
    ]
    msgs = build_messages(rows, len(rows) - 1)
    assert msgs[-1]["role"] != "assistant", msgs[-1]


if __name__ == "__main__":
    test_belief_truth_sums_stacks_of_next_obs()
    test_attribution_seeds_backlog_then_anchors_new_deaths()
    test_context_never_ends_on_unanswered_tool_call()
    print("e14 ok")
