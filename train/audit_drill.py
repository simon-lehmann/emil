#!/usr/bin/env python3
"""audit_drill.py — the drill scrub auditor (STAGE_PLAN.md §7, enforcing §2 P1).

P1: the stage is invisible to Emil and leaves no trace in the data. Before a
drill-inclusive dataset build, every candidate drill episode must be PROVEN free
of stage-scaffolding leaks — stage/runner vocabulary, command-feedback chatter,
an unsettled first observation, live-memory bleed. A hit fails the episode; a
failing episode is dropped (optionally quarantined), NEVER edited: we build
stages that produce clean trajectories and drop the ones that aren't. Rewriting
would put words in the harness's mouth after the fact.

RENDERER: the audited text is what training would actually see, produced by
build_dataset.build_from_episodes IMPORTED AND CALLED on a one-episode
directory — the same function, the same gates, the same turn filters, the same
message assembly. Not a second implementation: episode_gate.py's docstring
records what happened the last time this logic was duplicated (it drifted).
build_from_episodes has no narrower per-turn seam (the per-turn message
assembly is inline in its loop); if one is ever extracted (a
`render_turn(turn, ep_system) -> messages`), this auditor should switch to it.
To make the render a SUPERSET of any real build's:
  * DRILL_EPISODES=1 is forced for the render (the gate config of the
    drill-inclusive build this audit fronts; see episode_gate.GateConfig);
  * min_score=0.0, so no turn a stricter build might keep is left unscanned;
  * keep_error_context=True (the default), the larger render of the two.
Turns build_from_episodes drops (no successful action, diversity, meta-chat)
never render for ANY build configuration and are therefore not scanned.

PROMPT-VISIBLE TEXT scanned per rendered example: the system prompt (the
episode's own session prompt — a drill must not have a special one), every
user/tool message content (observations, recall blocks, tool results including
spliced injections), assistant content and reasoning_content, and the
tool_calls JSON (names + arguments render into the chat template).

DENYLIST (any hit fails the episode):
  * stage/runner vocabulary — stage ids from train/stages/stages.json (read at
    runtime when present; --stages-file overrides), plus the literal tokens
    "rollout", "registry_version", "spec_hash", "emil-stage-", "bench"
    (word-bounded, case-insensitive where a word);
  * command-feedback shapes (case-sensitive server strings) — "Teleported",
    "Gave ", "Summoned", "[Server", "Set the time", "Set own game mode",
    "gamerule", and scoreboard objective name patterns (bm_*, stage_*).

STRUCTURAL CHECKS (row-shape-limited — what an episode actually records):
  * settled start — on the episode's FIRST turn observation:
      - obs.body.doing / obs.body.queued non-empty: the body was mid-action at
        the first brain turn, i.e. scaffolding raced the brain (the
        EMIL_HOLD_BRAIN handshake exists so this never happens);
      - a hostile_mobs entry ("Kind DIR<dist>", e.g. "Zombie NE19") closer than
        --min-actor-dist (default 12, the §3 example's minimum; 0 disables) —
        a jump-scare artifact, not honest perception.
    NOT checkable from the rows: velocity and airborne state are not recorded
    in the observation, so "nonzero velocity / mid-air" from §7 cannot be
    audited here and remains the runner's verification duty.
  * memory/diary bleed (sandboxed episodes only — a drill is always
    sandboxed; a live episode rendering its own live memory is the normal
    case) — recall snippets and the obs `memories`/`deaths`
    fields carry store content but not file paths; the recorded provenance is
    the session config's diary_dir/session_dir (bot/src/config.rs gives
    non-real-server runs sandboxed dirs). If any memory-store content RENDERS
    (recall snippet with a `memory:`/`diary:` source, or a non-empty
    `memories`/`deaths` obs field) while those dirs are not sandbox-scoped —
    or are unrecorded — the episode fails. A recall snippet source that is
    itself a path outside data/sandbox/ fails regardless. Corpus sources
    ("<file>.md#Heading") are the shared RAG knowledge corpus, not memory,
    and are allowed.

The session header (stage stamp, sandboxed flag, config) is provenance and
never renders into a training row — a header-only stage stamp PASSES.

USAGE:
    python3 train/audit_drill.py EP.jsonl [EP2.jsonl ...]
    python3 train/audit_drill.py --results results.jsonl      # rows carry "episode"
    python3 train/audit_drill.py --quarantine ...             # move failures
Exit 0 only if every audited episode is clean (gate-excluded episodes render
nothing, cannot train, and are reported but do not fail the audit).

--quarantine follows the existing convention (eval/audit_episodes.py,
data/diary/quarantine/): move the file into <episode_dir>/quarantine/ and
append a dated entry to that directory's MANIFEST.md. Nothing is deleted and
the episode bytes are never modified.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "train"))
import build_dataset as bd  # noqa: E402  (THE renderer — never duplicated here)
import episode_turns  # noqa: E402

DEFAULT_STAGES_FILE = os.path.join(_REPO_ROOT, "train", "stages", "stages.json")
# The SPAWN contract is >=12 (the §3 minimum), but the audit sees the first
# OBSERVATION, not the spawn: a mob summoned at an honest 12 walks ~1-2 blocks
# before the first obs lands (measured 2026-07-30: front-placed zombie at 12
# reads "S11 closing" on turn 0). 10 tolerates that legitimate closing while
# still catching a genuinely dishonest spawn — a mob already inside 10m on
# turn 0 did not walk there from 12.
DEFAULT_MIN_ACTOR_DIST = 10

_EPISODE_NAME_RE = re.compile(r"^ep-.*\.jsonl(\.gz)?$")
# "Zombie NE19", "Drowned N8 closing" — direction letters then the distance.
_MOB_DIST_RE = re.compile(r"\b[NSEW]{1,2}(\d+)\b")
# The session-config keys that scope memory/diary stores (bot/src/config.rs).
_MEM_DIR_KEYS = ("diary_dir", "session_dir")


# --------------------------------------------------------------------------------------
# Denylist
# --------------------------------------------------------------------------------------
def load_stage_ids(stages_file: str | None) -> list[str]:
    """Stage ids from a stages.json registry (STAGE_PLAN.md §3 shape). A missing
    file is an empty list — the registry may not exist yet."""
    if not stages_file or not os.path.exists(stages_file):
        return []
    try:
        with open(stages_file, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARN: {stages_file}: unreadable stages file ({exc}); "
              f"auditing without stage ids", file=sys.stderr)
        return []
    stages = data.get("stages") if isinstance(data, dict) else None
    return [s["id"] for s in (stages or [])
            if isinstance(s, dict) and isinstance(s.get("id"), str) and s["id"]]


def build_denylist(stage_ids: list[str]) -> list[tuple[str, re.Pattern]]:
    """(name, compiled pattern) pairs. Command-feedback shapes are matched
    case-sensitively (they are exact server strings); vocabulary tokens are
    word-bounded and case-insensitive."""
    pats: list[tuple[str, re.Pattern]] = []
    for tok in ("Teleported", "Gave ", "Summoned", "[Server",
                "Set the time", "Set own game mode", "gamerule"):
        pats.append((f"cmd:{tok.strip()}", re.compile(re.escape(tok))))
    pats.append(("cmd:scoreboard-objective",
                 re.compile(r"\b(?:bm|stage)_[A-Za-z0-9]\w*")))
    for tok in ("rollout", "bench"):
        pats.append((f"vocab:{tok}",
                     re.compile(r"\b" + re.escape(tok) + r"\b", re.IGNORECASE)))
    for tok in ("registry_version", "spec_hash", "emil-stage-"):
        pats.append((f"vocab:{tok}", re.compile(re.escape(tok), re.IGNORECASE)))
    for sid in stage_ids:
        pats.append((f"stage_id:{sid}",
                     re.compile(r"\b" + re.escape(sid) + r"\b", re.IGNORECASE)))
    return pats


# --------------------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------------------
@dataclass
class Hit:
    row: int | None      # episode-file record index of the turn's opening row
    where: str           # e.g. "turn 3 / tool msg 5"
    pattern: str         # denylist/check name
    context: str         # ~80 chars around the match


@dataclass
class Verdict:
    path: str
    status: str          # "clean" | "dirty" | "excluded" | "error"
    reason: str = ""     # gate drop key / error text
    hits: list[Hit] = field(default_factory=list)
    rendered: int = 0    # examples (turns) build_from_episodes rendered


# --------------------------------------------------------------------------------------
# Rendering (build_dataset's own path, on a one-episode directory)
# --------------------------------------------------------------------------------------
_GATE_DROP_KEYS = ("pre_cutoff_episodes", "sandboxed_episodes", "obs_v2_episodes",
                   "tool_surface_mismatch", "stale_harness_episodes")


def render_episode(path: str):
    """(examples, drops) exactly as build_from_episodes produces them for this
    one episode, under the gate config of a drill-inclusive build."""
    prev = os.environ.get("DRILL_EPISODES")
    os.environ["DRILL_EPISODES"] = "1"  # the build this audit fronts (§6)
    try:
        with tempfile.TemporaryDirectory(prefix="audit-drill-") as tmp:
            dest = os.path.join(tmp, os.path.basename(path))
            try:
                os.symlink(os.path.abspath(path), dest)
            except OSError:
                shutil.copy2(path, dest)
            return bd.build_from_episodes(tmp, bd.FALLBACK_SYSTEM_PROMPT,
                                          min_score=0.0)
    finally:
        if prev is None:
            os.environ.pop("DRILL_EPISODES", None)
        else:
            os.environ["DRILL_EPISODES"] = prev


def _turn_open_rows(records: list[dict]) -> list[int]:
    """Record index of each turn's opening row, in episode_turns.segment()
    order: a turn opens on every `turn` and every `step` record."""
    return [i for i, r in enumerate(records)
            if isinstance(r, dict) and r.get("kind") in ("turn", "step")]


def _match_examples_to_turns(examples, turns) -> list[int | None]:
    """Map each rendered example back to its segment() turn index by walking
    the turns in order and matching the example's observation message (the
    obs string is passed through the renderer verbatim)."""
    out: list[int | None] = []
    j = 0
    for ex in examples:
        obs = ex.messages[1]["content"] if len(ex.messages) > 1 else None
        found = None
        while j < len(turns):
            if turns[j]["obs"] == obs:
                found = j
                j += 1
                break
            j += 1
        out.append(found)
    return out


# --------------------------------------------------------------------------------------
# Scans
# --------------------------------------------------------------------------------------
def _visible_texts(msg: dict):
    """The prompt-visible strings of one rendered chat message."""
    if isinstance(msg.get("content"), str) and msg["content"]:
        yield "content", msg["content"]
    if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"]:
        yield "reasoning", msg["reasoning_content"]
    if msg.get("tool_calls"):
        yield "tool_calls", json.dumps(msg["tool_calls"], ensure_ascii=False)


def _context(text: str, start: int, end: int, width: int = 80) -> str:
    pad = max(0, (width - (end - start)) // 2)
    lo, hi = max(0, start - pad), min(len(text), end + pad)
    return text[lo:hi].replace("\n", "\\n")


def scan_messages(messages: list, denylist, row: int | None, turn_no) -> list[Hit]:
    hits: list[Hit] = []
    for mi, msg in enumerate(messages):
        role = msg.get("role", "?")
        for part, text in _visible_texts(msg):
            for name, pat in denylist:
                for m in pat.finditer(text):
                    hits.append(Hit(row, f"turn {turn_no} / {role} msg {mi} ({part})",
                                    name, _context(text, m.start(), m.end())))
    return hits


def _parse_obs(obs_str):
    try:
        obs = json.loads(obs_str)
        return obs if isinstance(obs, dict) else None
    except (TypeError, ValueError):
        return None


def settled_start_hits(turns, turn_rows, min_actor_dist: int) -> list[Hit]:
    """The first-observation checks §7 asks for, limited to what the row shape
    records (see module docstring)."""
    if not turns:
        return []
    obs = _parse_obs(turns[0]["obs"])
    row = turn_rows[0] if turn_rows else None
    if obs is None:
        return []
    hits: list[Hit] = []
    body = obs.get("body") or {}
    if isinstance(body, dict) and (body.get("doing") or body.get("queued")):
        hits.append(Hit(row, "turn 0 / first observation",
                        "unsettled_start:body_busy",
                        json.dumps(body, ensure_ascii=False)[:80]))
    if min_actor_dist > 0:
        for mob in obs.get("hostile_mobs") or []:
            m = _MOB_DIST_RE.search(str(mob))
            if m and int(m.group(1)) < min_actor_dist:
                hits.append(Hit(row, "turn 0 / first observation",
                                f"unsettled_start:actor_within_{min_actor_dist}m",
                                str(mob)[:80]))
    return hits


def _sandbox_scoped(config: dict) -> bool:
    """Whether the recorded memory/diary dirs are sandbox dirs. Unrecorded dirs
    are NOT proof of scoping — fail-safe False."""
    vals = [config.get(k) for k in _MEM_DIR_KEYS]
    known = [v for v in vals if isinstance(v, str) and v]
    if not known:
        return False
    return all("sandbox" in v.replace("\\", "/").split("/") for v in known)


def memory_bleed_hits(examples, ex_turns, turns, turn_rows, session: dict) -> list[Hit]:
    """Rendered memory-store content whose recorded provenance is not
    data/sandbox/-scoped (belt and suspenders on the config.rs live/sandbox
    split). Only RENDERED turns are checked — dropped turns never train.

    Applies to SANDBOXED episodes only: a drill is always sandboxed, and the
    leak this catches is a sandboxed drill wired to the live stores. A live
    episode rendering its own live memory is the normal case, not bleed."""
    if not session.get("sandboxed"):
        return []
    sandbox_ok = _sandbox_scoped(session.get("config") or {})
    hits: list[Hit] = []
    for ex, ti in zip(examples, ex_turns):
        if ti is None:
            continue
        row = turn_rows[ti] if ti < len(turn_rows) else None
        turn = turns[ti]
        # Recall snippets: `memory:`/`diary:` sources are store content (scoped
        # by the config dirs); a path-shaped source is checked directly.
        for snip in turn.get("recall_snippets") or []:
            src = str(snip.get("source", ""))
            base = src.split("#", 1)[0]
            if "/" in base and "sandbox" not in base.replace("\\", "/").split("/"):
                hits.append(Hit(row, f"turn {ti} / recall block",
                                "memory_bleed:source_path", src[:80]))
            elif (src.startswith(("memory:", "diary:")) and not sandbox_ok):
                hits.append(Hit(row, f"turn {ti} / recall block",
                                "memory_bleed:store_recall", src[:80]))
        if sandbox_ok:
            continue
        obs = _parse_obs(turn["obs"])
        if obs is None:
            continue
        for key in ("memories", "deaths"):
            vals = obs.get(key)
            if vals:
                hits.append(Hit(row, f"turn {ti} / observation",
                                f"memory_bleed:obs_{key}",
                                json.dumps(vals, ensure_ascii=False)[:80]))
    return hits


# --------------------------------------------------------------------------------------
# Per-episode audit
# --------------------------------------------------------------------------------------
def audit_episode(path: str, denylist,
                  min_actor_dist: int = DEFAULT_MIN_ACTOR_DIST) -> Verdict:
    if not os.path.exists(path):
        return Verdict(path, "error", reason="file not found")
    if not _EPISODE_NAME_RE.match(os.path.basename(path)):
        return Verdict(path, "error",
                       reason="not an episode filename (ep-*.jsonl[.gz])")

    examples, drops = render_episode(path)
    if not examples:
        for key in _GATE_DROP_KEYS:
            if drops.get(key):
                return Verdict(path, "excluded", reason=key)

    records = episode_turns.read_records(path)
    turns, _meta = episode_turns.segment(records)
    turn_rows = _turn_open_rows(records)
    ex_turns = _match_examples_to_turns(examples, turns)
    session = next(
        (r for r in records if isinstance(r, dict) and r.get("kind") == "session"),
        {})

    hits: list[Hit] = []
    for ex, ti in zip(examples, ex_turns):
        row = turn_rows[ti] if ti is not None and ti < len(turn_rows) else None
        hits.extend(scan_messages(ex.messages, denylist, row,
                                  ti if ti is not None else "?"))
    hits.extend(settled_start_hits(turns, turn_rows, min_actor_dist))
    hits.extend(memory_bleed_hits(examples, ex_turns, turns, turn_rows, session))

    return Verdict(path, "dirty" if hits else "clean", hits=hits,
                   rendered=len(examples))


# --------------------------------------------------------------------------------------
# Quarantine (the existing convention: <dir>/quarantine/ + MANIFEST.md)
# --------------------------------------------------------------------------------------
_MANIFEST_HEADER = (
    "# Episode quarantine\n\n"
    "Nothing deleted; these episodes are excluded from training pools but kept\n"
    "for audit. Same convention as `data/diary/quarantine/`.\n\n"
)


def quarantine_episode(verdict: Verdict) -> str:
    """Move the failing episode into its directory's quarantine/ and append a
    dated MANIFEST.md entry. The episode is moved, never edited."""
    src = os.path.abspath(verdict.path)
    qdir = os.path.join(os.path.dirname(src), "quarantine")
    os.makedirs(qdir, exist_ok=True)
    dest = os.path.join(qdir, os.path.basename(src))
    shutil.move(src, dest)

    counts: dict[str, int] = {}
    for h in verdict.hits:
        counts[h.pattern] = counts.get(h.pattern, 0) + 1
    summary = ", ".join(f"{p} x{n}" for p, n in sorted(counts.items()))
    manifest = os.path.join(qdir, "MANIFEST.md")
    fresh = not os.path.exists(manifest)
    with open(manifest, "a", encoding="utf-8") as fh:
        if fresh:
            fh.write(_MANIFEST_HEADER)
        fh.write(f"- **{os.path.basename(src)}** — quarantined "
                 f"{time.strftime('%Y-%m-%d')} by train/audit_drill.py "
                 f"(drill scrub, STAGE_PLAN.md §7): {len(verdict.hits)} "
                 f"hit(s): {summary}. Dropped, never edited.\n")
    return dest


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def collect_paths(episodes: list[str], results_file: str | None) -> list[str]:
    """Positional paths plus the `episode` field of every results.jsonl row
    (the §5 runner's per-rollout result rows), deduplicated in order."""
    paths = list(episodes)
    if results_file:
        for rec in episode_turns.read_records(results_file):
            ep = rec.get("episode") if isinstance(rec, dict) else None
            if isinstance(ep, str) and ep:
                paths.append(ep)
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        key = os.path.abspath(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scrub-audit drill episodes for stage-scaffolding leaks "
                    "(STAGE_PLAN.md §7). Renders each episode with "
                    "build_dataset.build_from_episodes and scans the "
                    "prompt-visible text. Report-only by default.")
    ap.add_argument("episodes", nargs="*", help="episode files (ep-*.jsonl[.gz])")
    ap.add_argument("--results", help="runner results.jsonl; rows carry an "
                                      "`episode` path field")
    ap.add_argument("--stages-file", default=DEFAULT_STAGES_FILE,
                    help=f"stage registry for stage-id tokens "
                         f"(default: {DEFAULT_STAGES_FILE}; missing file = "
                         f"no stage ids)")
    ap.add_argument("--min-actor-dist", type=int, default=DEFAULT_MIN_ACTOR_DIST,
                    help="settled-start minimum hostile distance in the first "
                         "observation (0 disables; default %(default)s)")
    ap.add_argument("--quarantine", action="store_true",
                    help="move failing episodes to <dir>/quarantine/ and append "
                         "MANIFEST.md (default: report only)")
    args = ap.parse_args(argv)

    paths = collect_paths(args.episodes, args.results)
    if not paths:
        ap.print_usage(sys.stderr)
        print("error: no episodes given (positional paths and/or --results)",
              file=sys.stderr)
        return 2

    denylist = build_denylist(load_stage_ids(args.stages_file))
    n_dirty = n_error = 0
    for path in paths:
        v = audit_episode(path, denylist, min_actor_dist=args.min_actor_dist)
        name = os.path.basename(path)
        if v.status == "clean":
            print(f"{name}: CLEAN — {v.rendered} rendered turn(s), 0 hits")
        elif v.status == "excluded":
            print(f"{name}: EXCLUDED by episode gate ({v.reason}) — renders "
                  f"nothing, cannot train")
        elif v.status == "error":
            n_error += 1
            print(f"{name}: ERROR — {v.reason}")
        else:
            n_dirty += 1
            print(f"{name}: DIRTY — {len(v.hits)} hit(s) across "
                  f"{v.rendered} rendered turn(s)")
            for h in v.hits:
                row = h.row if h.row is not None else "?"
                print(f"  row {row} [{h.where}] {h.pattern} | {h.context}")
            if args.quarantine:
                dest = quarantine_episode(v)
                print(f"  -> quarantined to {dest}")
    print(f"\n{len(paths)} episode(s): {len(paths) - n_dirty - n_error} "
          f"clean/excluded, {n_dirty} dirty, {n_error} error(s).")
    return 1 if (n_dirty or n_error) else 0


if __name__ == "__main__":
    sys.exit(main())
