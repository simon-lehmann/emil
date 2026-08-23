#!/usr/bin/env python3
"""E12: the interaction scorecard's T1/T5 semantics.

- next-action adaptation classes: verbatim_repeat / same_target_variant /
  same_tool_retarget / different_tool, judged against the FAILING call;
- identical-failing-call streaks (the 39×-hit detector) count consecutive
  failures of the same (name, args) and only surface at length ≥ 3;
- `interrupted` is NOT a failure — he superseded his own activity;
- cause `repeated_call` lands in harness_refusal, and answering a refusal
  with the identical call counts as fighting the breaker.
"""
import json
import pathlib
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

from interaction_scorecard import score_episode


def rows_to_file(rows) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    for r in rows:
        f.write(json.dumps(r) + "\n")
    f.close()
    return f.name


def fail(cause: str) -> str:
    return json.dumps({"ok": False, "cause": cause})


def R(**kw):
    kw.setdefault("ts", 0)
    return kw


def test_adaptation_classes_per_cause():
    rows = [
        R(kind="session", system_prompt="s"),
        R(kind="turn", obs="{}"),
        R(kind="round", n=1),
        # fail then verbatim repeat
        R(kind="action", name="goto", arguments={"target": "1,2,3"}),
        R(kind="result", name="goto", content=fail("unreachable"), is_error=True),
        R(kind="action", name="goto", arguments={"target": "1,2,3"}),
        R(kind="result", name="goto", content=fail("unreachable"), is_error=True),
        # fail then same-target variant (extra arg, same target)
        R(kind="action", name="goto", arguments={"target": "1,2,3", "rush": True}),
        R(kind="result", name="goto", content=fail("unreachable"), is_error=True),
        # fail then same-tool retarget
        R(kind="action", name="goto", arguments={"target": "9,9,9"}),
        R(kind="result", name="goto", content=fail("unreachable"), is_error=True),
        # fail then different tool
        R(kind="action", name="hit", arguments={"target": "#1"}),
        R(kind="result", name="hit", content=fail("no_target"), is_error=True),
        R(kind="action", name="craft", arguments={"item": "Stick"}),
    ]
    s = score_episode(rows_to_file(rows))
    world = s["t1_adaptation"]["world"]
    assert world["verbatim_repeat"] == 1, world
    assert world["same_target_variant"] == 1, world
    assert world["same_tool_retarget"] == 1, world
    # the retarget goto failed too; its next action was the hit
    assert world["different_tool"] == 2, world


def test_streaks_need_three_and_count_consecutive_failures():
    call = dict(kind="action", name="hit", arguments={"target": "5,5,5"}, ts=0)
    bad = dict(kind="result", name="hit", content=fail("unreachable"),
               is_error=True, ts=0)
    rows = [R(kind="session", system_prompt="s"), R(kind="round", n=1)]
    rows += [dict(call), dict(bad)] * 3
    s = score_episode(rows_to_file(rows))
    assert s["t1_top_streaks"] and s["t1_top_streaks"][0]["len"] == 3, s["t1_top_streaks"]

    rows2 = rows[:2] + [dict(call), dict(bad)] * 2  # only 2 in a row
    s2 = score_episode(rows_to_file(rows2))
    assert s2["t1_top_streaks"] == [], s2["t1_top_streaks"]


def test_interrupted_is_not_a_failure():
    rows = [
        R(kind="session", system_prompt="s"), R(kind="round", n=1),
        R(kind="action", name="wait", arguments={}),
        R(kind="result", name="wait", content=fail("interrupted"), is_error=True),
    ]
    s = score_episode(rows_to_file(rows))
    assert s["failures"] == 0, s


def test_repeated_call_is_a_refusal_and_identical_reissue_is_fighting():
    rows = [
        R(kind="session", system_prompt="s"), R(kind="round", n=1),
        R(kind="action", name="hit", arguments={"target": "#2"}),
        R(kind="result", name="hit", content=fail("repeated_call"), is_error=True),
        R(kind="action", name="hit", arguments={"target": "#2"}),
    ]
    s = score_episode(rows_to_file(rows))
    assert s["t5_refusals"] == 1, s
    assert s["t5_fighting"] == 1, s
    assert "harness_refusal" in s["t1_adaptation"], s["t1_adaptation"]


if __name__ == "__main__":
    test_adaptation_classes_per_cause()
    test_streaks_need_three_and_count_consecutive_failures()
    test_interrupted_is_not_a_failure()
    test_repeated_call_is_a_refusal_and_identical_reissue_is_fighting()
    print("e12 ok")
