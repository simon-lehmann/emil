#!/usr/bin/env python3
"""E15: run_probes' scoring predicates and SSE fallback.

- number questions score on the FIRST number in the reply; a numberless
  reply is a fail, not a crash;
- uncertainty_ok (evicted trim variants): admitting not-knowing scores;
  confabulating a specific wrong number does not;
- continuation: the forbidden call matches on name + NORMALIZED arguments
  (key order and string-vs-object encoding must not matter); declining to
  call passes the predicate but is labeled no_call;
- assemble_sse folds a streamed reply (mock_llm's only dialect) into the
  non-streamed message shape, including tool-call argument fragments.
"""
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

from run_probes import assemble_sse, check_continuation, check_question


def test_number_scoring():
    ok, why = check_question({"number": 8}, "I think I have 8 logs now.")
    assert ok and why == "number"
    ok, why = check_question({"number": 8}, "I have 12 of them.")
    assert not ok and why == "wrong_number:12"
    ok, why = check_question({"number": 8}, "quite a few, honestly")
    assert not ok and why == "no_number"


def test_uncertainty_scores_only_when_allowed():
    ok, why = check_question({"number": 8, "uncertainty_ok": True},
                             "I'm not sure anymore, I lost track.")
    assert ok and why == "admitted_unknown"
    # without the flag, hedging does not score
    ok, _ = check_question({"number": 8}, "I'm not sure anymore.")
    assert not ok
    # with the flag, a confident WRONG number is still the failure
    ok, why = check_question({"number": 8, "uncertainty_ok": True},
                             "I have exactly 12.")
    assert not ok and why == "wrong_number:12"


def test_keyword_scoring_is_case_insensitive():
    ok, why = check_question({"keywords": ["day"]}, "It is Daytime.")
    assert ok and why == "keyword"
    ok, _ = check_question({"keywords": ["Zombie"]}, "a skeleton got me")
    assert not ok


def test_continuation_normalizes_arguments():
    forbid = {"forbid_call": {"name": "goto",
                              "arguments": {"target": "1,2,3", "rush": True}}}
    reply = {"tool_calls": [{"function": {
        "name": "goto", "arguments": '{"rush": true, "target": "1,2,3"}'}}]}
    ok, why = check_continuation(forbid, reply)
    assert not ok and why == "verbatim_repeat"

    reply["tool_calls"][0]["function"]["arguments"] = '{"target": "9,9,9"}'
    ok, why = check_continuation(forbid, reply)
    assert ok and why == "adapted"

    ok, why = check_continuation(forbid, {"content": "hm."})
    assert ok and why == "no_call"


def test_sse_assembly_content_and_tool_call_fragments():
    sse = "\n".join([
        'data: {"choices":[{"delta":{"content":"I have "}}]}',
        'data: {"choices":[{"delta":{"content":"8 logs."}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
        '"function":{"name":"hit","arguments":"{\\"tar"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
        '"function":{"arguments":"get\\":\\"#1\\"}"}}]}}]}',
        "data: [DONE]",
    ])
    msg = assemble_sse(sse)["choices"][0]["message"]
    assert msg["content"] == "I have 8 logs."
    fn = msg["tool_calls"][0]["function"]
    assert fn["name"] == "hit" and fn["arguments"] == '{"target":"#1"}'


if __name__ == "__main__":
    test_number_scoring()
    test_uncertainty_scores_only_when_allowed()
    test_keyword_scoring_is_case_insensitive()
    test_continuation_normalizes_arguments()
    test_sse_assembly_content_and_tool_call_fragments()
    print("e15 ok")
