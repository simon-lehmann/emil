"""Drill admission (STAGE_PLAN.md §6) — the sandbox guard's one narrow exception.

The guard exists because sandbox-world facts are only true in throwaway worlds,
and it keeps existing: bench and smoke episodes carry no `stage` stamp and stay
unconditionally excluded. A drill — sandboxed AND stage-stamped by the bot — may
pass that one gate, and only when DRILL_EPISODES=1 opts in. Everything else about
admission is deliberately unchanged: a drill recorded by a stale harness is still
stale, so the era cutoff, obs shape, tool surface, and harness build floor all
apply to drills exactly as to live episodes.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import episode_gate  # noqa: E402
from episode_gate import GateConfig  # noqa: E402
from fixtures import session_row  # noqa: E402

FLOOR = episode_gate.DEFAULT_HARNESS_MIN_BUILT

# The shape the bot stamps into the session header (passed via env by the
# runner). The gate only asks for truthiness — provenance lives in the header,
# never in training rows — but the fixture mirrors the real stamp anyway.
STAGE = {"id": "wood-to-stone-1", "registry_version": 1,
         "spec_hash": "deadbeef", "rollout": 3}


def _cfg(**kw) -> GateConfig:
    return GateConfig(tool_surface="controls-1", **kw)


def test_a_plain_sandbox_episode_is_dropped_regardless_of_the_opt_in():
    # Bench/smoke episodes have no stage stamp; DRILL_EPISODES=1 must not widen
    # the door for them — no stage, no admission path.
    plain = session_row("controls-1", sandboxed=True)
    assert episode_gate.session_drop(plain, _cfg()) == "sandboxed_episodes"
    assert episode_gate.session_drop(plain, _cfg(allow_drill=True)) == \
        "sandboxed_episodes"


def test_a_stage_stamped_drill_is_still_dropped_without_the_opt_in():
    # Default remains drop: a dataset build that doesn't ask for drills gets
    # none, and the drop key stays the MANIFEST's existing stat name.
    drill = session_row("controls-1", sandboxed=True, stage=STAGE)
    assert episode_gate.session_drop(drill, _cfg()) == "sandboxed_episodes"


def test_an_admitted_drill_still_faces_the_harness_floor():
    # Admission relaxes exactly one gate. A drill recorded by a pre-2159d1e
    # harness carries the same harness-authored lies as any stale episode.
    stale_drill = session_row("controls-1", sandboxed=True, stage=STAGE,
                              bot_built=FLOOR - 1)
    assert episode_gate.session_drop(stale_drill, _cfg(allow_drill=True)) == \
        "stale_harness_episodes"


def test_an_admitted_drill_still_faces_the_other_session_gates():
    # Obs shape and tool surface are era fences, not sandbox fences; being a
    # drill buys passage through neither. allow_obs_v2 is pinned False here
    # because this test is about the MECHANISM (the fence exists and drills
    # don't skip it) — the DEFAULT flipped to admissible on 2026-07-31 with
    # the P1 judgment (eval/OBS_V2_MEMO.md), which the next test pins.
    cfg = _cfg(allow_drill=True, allow_obs_v2=False)
    v2_drill = session_row("controls-1", sandboxed=True, stage=STAGE,
                           config={"obs_v2": True})
    assert episode_gate.session_drop(v2_drill, cfg) == "obs_v2_episodes"
    old_surface_drill = session_row("legacy", sandboxed=True, stage=STAGE)
    assert episode_gate.session_drop(old_surface_drill, cfg) == \
        "tool_surface_mismatch"


def test_obs_v2_is_admissible_by_default_since_the_p1_judgment():
    # THE GATE FLIP (2026-07-31, eval/OBS_V2_MEMO.md): 0 machine findings over
    # all 32 drill episodes, A/B within noise, cost accepted. obs_v2 episodes
    # pass the observation-shape fence with no env opt-in; OBS_V2_EPISODES=0
    # remains the explicit way to rebuild a pre-judgment dataset.
    v2_drill = session_row("controls-1", sandboxed=True, stage=STAGE,
                           config={"obs_v2": True})
    assert episode_gate.session_drop(v2_drill, _cfg(allow_drill=True)) is None
    saved = os.environ.get("OBS_V2_EPISODES")
    try:
        os.environ.pop("OBS_V2_EPISODES", None)
        assert GateConfig.from_env("controls-1").allow_obs_v2 is True
        os.environ["OBS_V2_EPISODES"] = "0"
        assert GateConfig.from_env("controls-1").allow_obs_v2 is False
    finally:
        if saved is None:
            os.environ.pop("OBS_V2_EPISODES", None)
        else:
            os.environ["OBS_V2_EPISODES"] = saved


def test_a_current_harness_drill_with_the_opt_in_trains():
    drill = session_row("controls-1", sandboxed=True, stage=STAGE,
                        bot_built=FLOOR)
    assert episode_gate.session_drop(drill, _cfg(allow_drill=True)) is None


def test_drill_episodes_env_is_resolved_identically_wherever_the_gate_is_built():
    prior = os.environ.get("DRILL_EPISODES")
    try:
        os.environ.pop("DRILL_EPISODES", None)
        assert GateConfig.from_env("controls-1").allow_drill is False
        os.environ["DRILL_EPISODES"] = "0"
        assert GateConfig.from_env("controls-1").allow_drill is False
        os.environ["DRILL_EPISODES"] = "1"
        assert GateConfig.from_env("controls-1").allow_drill is True
        # An explicit argument (the builder's CLI flag) still wins over the env.
        assert GateConfig.from_env("controls-1",
                                   allow_drill=False).allow_drill is False
    finally:
        if prior is None:
            os.environ.pop("DRILL_EPISODES", None)
        else:
            os.environ["DRILL_EPISODES"] = prior


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
