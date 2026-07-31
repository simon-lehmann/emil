#!/usr/bin/env python3
"""episode_gate.py — the ONE definition of which episodes may enter a training set.

Every gate here is decidable from an episode's `session` record plus its filename,
which is what makes a single definition possible: the builder applies it while
assembling, and tools/dash/server.py applies the identical rule so the dashboard
shows the corpus training will actually see. It lived in two places inside
build_dataset.py before (build_from_episodes and _session_matches_build) and they
had already drifted once; a third copy in the dash would have drifted again.

The gates, in the order they are evaluated:

  ERA CUTOFF (filename)   Episodes below `min_epoch` predate the honest-harness
                          floor — a lying world (frozen clock, phantom yields,
                          stale-inventory desync) and a pre-amendment observation
                          contract. Un-datable names are excluded too: we cannot
                          prove what recorded them.

  SANDBOX GUARD           Eval/smoke episodes (any non-25565 port) never train.
                          Their world facts are only true in throwaway worlds.
                          One narrow, opt-in exception (STAGE_PLAN.md §6): a
                          DRILL — sandboxed AND carrying a top-level `stage`
                          header stamp ({"id", "registry_version", "spec_hash",
                          "rollout"}, written by the bot) — may pass this gate
                          when DRILL_EPISODES=1 asks for it. The stamp is the
                          admission path: bench/smoke episodes never carry it,
                          so they stay unconditionally excluded, and a build
                          that does not opt in gets no drills at all. Only
                          THIS gate relaxes — a drill recorded by a stale
                          harness is still stale, an obs_v2 drill still saw
                          the wrong observation — so every gate below applies
                          to drills unchanged.

  OBSERVATION SHAPE       EMIL_OBS_V2=1 episodes saw a different observation (4
                          egocentric layers + `#N` references, not the flat
                          nearby_blocks noun list). OBSERVATION_OVERHAUL.md §7
                          held everything from that work out of training until
                          the representation was judged good — and on 2026-07-31
                          it WAS: eval/OBS_V2_MEMO.md (facts audit: 0 machine
                          findings over all 32 drill episodes / 69 transitions;
                          bench A/B within noise on every stage; 2.41× token
                          cost accepted). obs_v2 episodes are admissible BY
                          DEFAULT since then; OBS_V2_EPISODES=0 is the explicit
                          escape hatch for rebuilding a pre-judgment dataset.

  TOOL SURFACE            2026-07-26's controls overhaul was a hard cut, not a
                          rename. Under EMIL_TOOL_CHOICE=required the old shapes
                          are unsamplable, so a mixed corpus teaches calls the
                          harness refuses. One era per dataset. CONTROLS_MIXED=1
                          is a deliberate experiment only.

  HARNESS BUILD           The gate this module was added for. An episode is a
                          recording of a MODEL AND A HARNESS together: every tool
                          result in it is something the harness said. When the
                          harness is wrong, the recording teaches the model to
                          work around a bug that no longer exists.

                          Measured on the 2026-07-26..28 corpus: 44% of 11,939
                          tool results were errors, and the single largest
                          harness-authored class was the `repeated_call` breaker
                          (14% of all errors) — which 2159d1e declared a bug,
                          because a within-turn streak was outliving its turn and
                          refusing calls made on premises the model had only just
                          read. Station errors (7%) are the crafting-table-is-wood
                          confusion fixed in the same commit.

                          So the floor is not a date, it is a BUILD: `bot_built`
                          in the session config, the unix second the running
                          binary was compiled. An episode with no stamp predates
                          the field entirely and is treated as ancient.

BUMPING THE FLOOR. Raise DEFAULT_HARNESS_MIN_BUILT whenever a harness change
alters what Emil is TOLD — tool results, observation fields, refusals, error
text. Not for changes he cannot observe (a supervisor fix, a serve flag). Read
the new value off the first episode recorded by the new binary:

    python3 -c "import json;print(json.load... config['bot_built'])"
    # or: tools/dash → training data → the gate line names the current floor

Note that `bot_built` stamps the BINARY, not the commit — a build from a dirty
working tree gets a stamp like any other. That is deliberate (Emil is often run
from uncommitted code) but it means the floor certifies "at least as new as",
never "exactly this source".
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# Floors
# --------------------------------------------------------------------------------------
# Era cutoff: first honest-harness episode (2026-07-22 ~14:07, TOOLS.md amendment
# 2026-07-22). Previous boundaries: 1784568188 (first Phase-6 async-movement
# episode), 1784292620 (the goto-only era that regressed npc-v1). Kept as the
# coarse belt for episodes recorded before `bot_built` existed; the harness floor
# below is the sharp edge.
DEFAULT_EPISODE_MIN_EPOCH = 1784722062

# Harness floor: bot_built of the run that restarted 41 seconds after 2159d1e
# ("death-spiral fixes + stall watchdog") landed on 2026-07-28. Everything below
# it was recorded against the turn-outliving call breaker, the wood-not-station
# crafting table, and the pre-watchdog death-site stamp. The four episodes at or
# above it show the fix in the data: live error rate 70% → 52% → 20/17/14%.
DEFAULT_HARNESS_MIN_BUILT = 1785249717


@dataclass(frozen=True)
class GateConfig:
    """What this build (or this dashboard view) considers admissible."""
    tool_surface: str = "controls-1"
    min_epoch: int = DEFAULT_EPISODE_MIN_EPOCH
    harness_min_built: int = DEFAULT_HARNESS_MIN_BUILT
    # True since 2026-07-31 — the P1 judgment (eval/OBS_V2_MEMO.md). Flip
    # back per-build with OBS_V2_EPISODES=0, never by editing this default.
    allow_obs_v2: bool = True
    mixed_surface: bool = False
    allow_drill: bool = False

    @classmethod
    def from_env(cls, tool_surface: str, **overrides) -> "GateConfig":
        """Resolve the env-controlled opt-ins exactly once, so the builder and the
        dash can never disagree about what OBS_V2_EPISODES=1 means. Explicit
        keyword overrides (the builder's CLI flags) win over the environment."""
        base = dict(
            tool_surface=tool_surface,
            min_epoch=_env_int("EPISODE_MIN_EPOCH", DEFAULT_EPISODE_MIN_EPOCH),
            harness_min_built=_env_int("HARNESS_MIN_BUILT", DEFAULT_HARNESS_MIN_BUILT),
            allow_obs_v2=os.environ.get("OBS_V2_EPISODES", "1") != "0",
            mixed_surface=os.environ.get("CONTROLS_MIXED", "0") != "0",
            allow_drill=os.environ.get("DRILL_EPISODES", "0") != "0",
        )
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------------------
# Reading an episode's identity
# --------------------------------------------------------------------------------------
def episode_epoch(ep_id_or_path: str) -> int | None:
    """The unix-second epoch in an `ep-<epoch>-<name>` filename/id, or None if the
    name carries no parseable epoch (such an episode is un-datable and, to be
    safe, excluded while a cutoff is in force)."""
    base = os.path.basename(str(ep_id_or_path))
    m = re.match(r"ep-(\d+)-", base)
    return int(m.group(1)) if m else None


def session_of(records) -> dict:
    """The `session` header record, or {} — episodes carry exactly one."""
    for r in records:
        if isinstance(r, dict) and r.get("kind") == "session":
            return r
    return {}


def harness_build(session: dict) -> int | None:
    """The `bot_built` stamp: the unix second the recording binary was compiled.
    None for episodes that predate the field."""
    built = (session.get("config") or {}).get("bot_built")
    return int(built) if isinstance(built, (int, float)) else None


# --------------------------------------------------------------------------------------
# The gates
# --------------------------------------------------------------------------------------
# Drop keys are the builder's existing stat names — they are what MANIFEST.json
# reports, so they are part of the record and are not renamed casually.
DROP_REASONS = {
    "pre_cutoff_episodes": "recorded before the honest-harness era floor",
    "sandboxed_episodes": "sandbox/eval world — its facts are not true here",
    "obs_v2_episodes": "obs_v2 observation shape, excluded by this build's "
                       "explicit OBS_V2_EPISODES=0 (judged good 2026-07-31, "
                       "eval/OBS_V2_MEMO.md — admissible by default since)",
    "tool_surface_mismatch": "a different tool surface than this build's",
    "stale_harness_episodes": "recorded by a harness older than the current floor",
}


def epoch_drop(ep_id: str, cfg: GateConfig) -> str | None:
    """The gate that needs only the filename — checked first so a pre-cutoff
    episode never has to be read off disk."""
    if cfg.min_epoch <= 0:
        return None
    epoch = episode_epoch(ep_id)
    if epoch is None or epoch < cfg.min_epoch:
        return "pre_cutoff_episodes"
    return None


def session_drop(session: dict, cfg: GateConfig) -> str | None:
    """The gates decidable from the `session` header record. Evaluated in the
    builder's historical order so drop counts stay comparable across builds; the
    harness floor is last and therefore only counted for episodes that clear
    everything else."""
    session = session or {}
    config = session.get("config") or {}

    if session.get("sandboxed"):
        # STAGE_PLAN.md §6: a stage-stamped drill may pass this one gate when
        # the build opts in. Same drop key either way — MANIFEST stat names are
        # part of the record — and the gates below still apply to what passes.
        if not (cfg.allow_drill and session.get("stage")):
            return "sandboxed_episodes"

    if not cfg.allow_obs_v2 and config.get("obs_v2"):
        return "obs_v2_episodes"

    if not cfg.mixed_surface:
        # The stamp lives top-level in post-era-cut session headers
        # (docs/INTERFACES.md §3) and inside `config` before the cut; an episode
        # with neither predates the stamp entirely — a real legacy recording.
        surface = session.get("tool_surface") or config.get("tool_surface", "legacy")
        if surface != cfg.tool_surface:
            return "tool_surface_mismatch"

    if cfg.harness_min_built > 0:
        built = harness_build(session)
        if built is None or built < cfg.harness_min_built:
            return "stale_harness_episodes"

    return None


def episode_drop(ep_id: str, session: dict, cfg: GateConfig) -> str | None:
    """Both halves. Returns a DROP_REASONS key, or None if the episode may train."""
    return epoch_drop(ep_id, cfg) or session_drop(session, cfg)
