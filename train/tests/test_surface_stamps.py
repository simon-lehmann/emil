"""T5 — every synthetic source carries an explicit tool_surface stamp; unstamped is
rejected with a counted reason, NEVER defaulted; a controls-1 build ingests a
current live episode end-to-end and rejects other-era rows.

The finding: scenarios/QA/converted rows carried no era stamp, and the old default
surface (legacy) silently discarded live episodes from the default build.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
from fixtures import FIXTURE_OBS, session_row, write_episode  # noqa: E402


def _scenario(scn_id: str, stamp=None) -> dict:
    obj = {"id": scn_id,
           "situation": {"health": 20, "hunger": 20,
                         "inventory": {"OakLog": 3},
                         "position": {"x": 1, "y": 64, "z": 2}},
           "ideal_actions": [{"tool": "hit", "args": {"target": "#3"}}]}
    if stamp is not None:
        obj["tool_surface"] = stamp
    return obj


def test_unstamped_or_mismatched_scenarios_are_rejected_with_counted_reasons():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "scn.jsonl"), "w", encoding="utf-8") as fh:
            for obj in (_scenario("s-unstamped"),
                        _scenario("s-legacy", stamp="legacy"),
                        _scenario("s-live", stamp="controls-1")):
                fh.write(json.dumps(obj) + "\n")
        examples, drops = bd.build_from_scenarios(d, "SYS")
    assert [e.ex_id for e in examples] == ["s-live"]
    assert drops["scenario_unstamped"] == 1
    assert drops["scenario_surface_mismatch"] == 1


def test_unstamped_or_mismatched_converted_lines_are_rejected_with_counted_reasons():
    bd.set_tool_surface("controls-1")
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": FIXTURE_OBS},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c0", "name": "hit", "arguments": {"target": "#3"}}]}]
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "corpus.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"messages": msgs, "meta": {"id": "conv-nostamp"}})
                     + "\n")
            fh.write(json.dumps({"messages": msgs, "meta": {
                "id": "conv-legacy", "tool_surface": "legacy"}}) + "\n")
            fh.write(json.dumps({"messages": msgs, "meta": {
                "id": "conv-live", "tool_surface": "controls-1"}}) + "\n")
        examples, drops = bd.build_from_converted(d, max_n=100)
    assert [e.ex_id for e in examples] == ["conv-live"]
    assert drops["unstamped_lines"] == 1
    assert drops["surface_mismatch_lines"] == 1


def test_unstamped_or_mismatched_qa_lines_are_rejected_with_counted_reasons():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "qa.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"question": "Q1?", "answer": "A1."}) + "\n")
            fh.write(json.dumps({"question": "Q2?", "answer": "A2.",
                                 "tool_surface": "legacy"}) + "\n")
            fh.write(json.dumps({"question": "Q3?", "answer": "A3.",
                                 "tool_surface": "controls-1"}) + "\n")
        examples, drops = bd.build_from_knowledge_qa(d, "SYS", max_n=100)
    assert len(examples) == 1
    assert examples[0].messages[1]["content"] == "Q3?"
    assert drops["qa_unstamped"] == 1
    assert drops["qa_surface_mismatch"] == 1


def test_system_prompt_comes_from_the_newest_era_matching_episode():
    # T5 residue (re-review 2026-07-27): get_system_prompt scanned ALL episodes
    # newest-first with no sandbox/obs_v2/tool-surface gate, so every synthetic
    # example inherited whatever era the newest episode happened to be — a
    # controls-1 prompt on a TOOL_SURFACE=legacy archaeology build, a sandboxed
    # or obs_v2 prompt on a live-era build. The prompt now comes from the
    # newest episode the builder's own era gates would accept.
    bd.set_tool_surface("controls-1")
    try:
        with tempfile.TemporaryDirectory() as d:
            # Newest → oldest: sandboxed, obs_v2, legacy, plain controls-1.
            write_episode(d, [session_row("controls-1", sandboxed=True,
                                          system_prompt="SANDBOX PROMPT")],
                          name="ep-1784800400-Emil.jsonl")
            v2 = session_row("controls-1", system_prompt="V2 PROMPT")
            v2["config"]["obs_v2"] = True
            write_episode(d, [v2], name="ep-1784800300-Emil.jsonl")
            write_episode(d, [session_row(None, system_prompt="LEGACY PROMPT")],
                          name="ep-1784800200-Emil.jsonl")
            write_episode(d, [session_row("controls-1",
                                          system_prompt="LIVE PROMPT")],
                          name="ep-1784800100-Emil.jsonl")

            # Since the P1 gate flip (2026-07-31, eval/OBS_V2_MEMO.md) an
            # obs_v2 episode IS current-era, so its prompt is the newest
            # acceptable one; sandboxed episodes stay skipped.
            assert bd.get_system_prompt(d) == "V2 PROMPT", \
                "a controls-1 build must skip sandboxed/legacy episodes, and " \
                "obs_v2 is admissible by default since 2026-07-31"

            # A pre-judgment rebuild (OBS_V2_EPISODES=0) still fences the
            # obs_v2 prompt out — the escape hatch keeps working.
            saved = os.environ.get("OBS_V2_EPISODES")
            try:
                os.environ["OBS_V2_EPISODES"] = "0"
                assert bd.get_system_prompt(d) == "LIVE PROMPT", \
                    "OBS_V2_EPISODES=0 must fence the obs_v2 prompt back out"
            finally:
                if saved is None:
                    os.environ.pop("OBS_V2_EPISODES", None)
                else:
                    os.environ["OBS_V2_EPISODES"] = saved

            # The archaeology build keeps its own era's prompt too — not the
            # newest controls-1 one.
            bd.set_tool_surface("legacy")
            assert bd.get_system_prompt(d) == "LEGACY PROMPT"
    finally:
        bd.set_tool_surface("controls-1")


def test_controls1_build_ingests_a_live_episode_and_rejects_other_eras():
    bd.set_tool_surface("controls-1")
    rows_live = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit",
         "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
    ]
    # post-era-cut header shape: tool_surface top-level (docs/INTERFACES.md §3)
    rows_postcut = [session_row("controls-1", top_level=True)] + rows_live[1:]
    rows_legacy = [session_row(None)] + rows_live[1:]
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, rows_live, name="ep-1784800000-Emil.jsonl")
        write_episode(d, rows_postcut, name="ep-1784800001-Emil.jsonl")
        write_episode(d, rows_legacy, name="ep-1784800002-Emil.jsonl")
        examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0)
    assert len(examples) == 2, "config-stamped AND top-level-stamped both ingest"
    assert drops["tool_surface_mismatch"] == 1, "the unstamped (legacy) episode"
    msgs = examples[0].messages
    assert msgs[0]["content"] == "You are Emil. TESTPROMPT"
    assert msgs[2]["tool_calls"][0]["name"] == "hit"
    assert msgs[3] == {"role": "tool",
                       "content": '{"broke":"OakLog","got":1}',
                       "tool_call_id": msgs[2]["tool_calls"][0]["id"]}


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
