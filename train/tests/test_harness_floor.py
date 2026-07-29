"""T9 — an episode records a MODEL AND A HARNESS, and only current-harness
recordings may train.

The finding (2026-07-28): 44% of the 11,939 tool results in the live corpus were
errors, and the largest harness-authored class was the `repeated_call` breaker —
14% of all errors — which 2159d1e declared a bug. Those turns teach a model to
work around a refusal the harness no longer emits. `config.bot_built` (the unix
second the recording binary was compiled) is the stamp that separates them, and
train/episode_gate.py is where the rule lives so the builder and tools/dash can
never disagree about it.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
import episode_gate  # noqa: E402
from fixtures import (FIXTURE_BOT_BUILT, FIXTURE_OBS, session_row,  # noqa: E402
                      write_episode)

FLOOR = episode_gate.DEFAULT_HARNESS_MIN_BUILT


def _turn_rows() -> list:
    return [
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
    ]


def test_an_episode_from_an_older_harness_is_dropped_and_counted():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, [session_row("controls-1", bot_built=FLOOR)] + _turn_rows(),
                      name="ep-1784800001-Emil.jsonl")
        write_episode(d, [session_row("controls-1", bot_built=FLOOR - 1)] + _turn_rows(),
                      name="ep-1784800002-Emil.jsonl")
        examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0)
    assert len(examples) == 1, "only the at-or-above-floor episode trains"
    assert drops["stale_harness_episodes"] == 1
    assert drops["pre_cutoff_episodes"] == 0, "this is the harness floor, not the era one"


def test_an_episode_with_no_bot_built_stamp_is_treated_as_ancient():
    # The field postdates most of the corpus. An unstamped episode cannot prove
    # which harness recorded it, and unprovable is not the same as fine.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, [session_row("controls-1", bot_built=None)] + _turn_rows(),
                      name="ep-1784800003-Emil.jsonl")
        examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0)
    assert examples == []
    assert drops["stale_harness_episodes"] == 1


def test_the_floor_can_be_disabled_for_a_deliberate_archaeology_build():
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, [session_row("controls-1", bot_built=1)] + _turn_rows(),
                      name="ep-1784800004-Emil.jsonl")
        examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0,
                                                 harness_min_built=0)
    assert len(examples) == 1
    assert drops["stale_harness_episodes"] == 0


def test_the_system_prompt_comes_from_a_current_harness_episode():
    # The prompt describes the tool surface, so a stale-harness episode describes
    # a stale surface. get_system_prompt shares the gate rather than restating it.
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, [session_row("controls-1", bot_built=FLOOR - 1,
                                      system_prompt="STALE PROMPT")],
                      name="ep-1784800400-Emil.jsonl")
        write_episode(d, [session_row("controls-1", bot_built=FIXTURE_BOT_BUILT,
                                      system_prompt="CURRENT PROMPT")],
                      name="ep-1784800100-Emil.jsonl")
        assert bd.get_system_prompt(d) == "CURRENT PROMPT"


def test_the_gate_is_one_definition_the_dash_reads_too():
    # tools/dash/server.py imports this module. If the drop keys or the entry
    # points move, the dashboard silently shows a different corpus than the one
    # that trains — which is exactly the drift this module exists to prevent.
    cfg = episode_gate.GateConfig.from_env("controls-1")
    assert cfg.harness_min_built == FLOOR
    stale = session_row("controls-1", bot_built=FLOOR - 1)
    fresh = session_row("controls-1", bot_built=FLOOR)
    assert episode_gate.session_drop(stale, cfg) == "stale_harness_episodes"
    assert episode_gate.session_drop(fresh, cfg) is None
    assert episode_gate.harness_build(fresh) == FLOOR
    assert episode_gate.episode_epoch("ep-1785249718-Emil") == 1785249718
    for key in ("pre_cutoff_episodes", "sandboxed_episodes", "obs_v2_episodes",
                "tool_surface_mismatch", "stale_harness_episodes"):
        assert key in episode_gate.DROP_REASONS


def test_env_opt_in_is_resolved_identically_wherever_the_gate_is_built():
    prior = os.environ.get("HARNESS_MIN_BUILT")
    os.environ["HARNESS_MIN_BUILT"] = "0"
    try:
        assert episode_gate.GateConfig.from_env("controls-1").harness_min_built == 0
        # An explicit argument (the builder's CLI flag) still wins over the env.
        assert episode_gate.GateConfig.from_env(
            "controls-1", harness_min_built=FLOOR).harness_min_built == FLOOR
    finally:
        if prior is None:
            os.environ.pop("HARNESS_MIN_BUILT", None)
        else:
            os.environ["HARNESS_MIN_BUILT"] = prior


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
