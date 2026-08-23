#!/usr/bin/env python3
"""
build_dataset.py — assemble SFT training data for the emil NPC.

Emits chat-format JSONL that matches the SERVED format exactly. The served format was
derived from real logs, NOT invented:

  * data/sessions/*.jsonl  — the raw OpenAI-compatible chat transcript the bot sends to
    vLLM. Message shape observed there:
        {"role":"system",   "content": "<system prompt>"}          (see note below)
        {"role":"user",     "content": "<observation JSON string>"}
        {"role":"assistant","content": "<reasoning/chat text>",
                            "tool_calls":[{"id":..,"name":..,"arguments":{...}}]}
        {"role":"tool",     "content":"<result string>", "tool_call_id": "<id>"}
    NOTE: the session files start at the first `user` turn — they do NOT persist a
    `system` message. The canonical system prompt lives in the episode `session` record
    (`system_prompt`), which is what we splice back in here.

  * data/episodes/ep-*.jsonl — the structured, SCORED per-turn log. Two layouts coexist:
        (1) turn/action/result records:
              {"kind":"session","system_prompt":..,"model":..,"npc":..}
              {"kind":"turn","obs":"<json string>"}
              {"kind":"action","name":..,"arguments":{...}}
              {"kind":"result","name":..,"content":..,"is_error":bool}
              {"kind":"event","event":"notice","detail":..}   (turn boundary noise)
        (2) bundled `step` records (one obs+action+result each):
              {"kind":"step","obs":..,"text":..,"action":{"name":..,"arguments":..},
               "result":..,"is_error":bool}

The tool_call wire shape is the one detail that can only be pinned against a live serve:
the app LOGS a flat {"id","name","arguments":<dict>} object, but the OpenAI wire schema
(and most trainer chat templates) NEST it as {"id","type":"function",
"function":{"name","arguments":<JSON string>}}. We emit the flat logged shape because it
round-trips the served logs; the trainer's `apply_chat_template` step is where this must
be reconciled. Search this file for FORMAT-VERIFY for every such spot.

SFT is a FILTER, not a reformat: from episodes we keep only turns whose actions actually
succeeded and made progress. Six sources, one function each:
  (a) build_from_episodes     — real episodes, filtered + scored
  (b) build_from_scenarios    — scenario bank -> system+obs user msg -> ideal tool calls
  (c) build_from_replays      — corrected replays (STUB, see TODO)
  (d) build_from_knowledge_qa — Q/A knowledge pairs -> tool-call-free in-persona chat
  (e) build_from_converted    — external corpora already converted to the served format
  (f) build_from_drills       — stage-rollout drill episodes, SELECTED against the
                                runner's world-truth result rows

Refuses to emit anything if any assembled tool call fails validation against the tool
vocabulary GENERATED from the live surface dump (data/mc/tools_controls1.json —
docs/INTERFACES.md §1); TOOL_SURFACE=legacy swaps in the frozen pre-controls-1 table
for archaeology builds only.
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "train"))
# THE episode segmentation — (ep_id, turn) is defined in episode_turns and
# nowhere else, so the thinks sidecars (distill/synthesize) key the exact
# turns build_from_episodes attaches them to (T8).
# THE definition of which episodes may train — shared with tools/dash so the
# dashboard shows the corpus this builder would actually pick up (T9).
import episode_gate
import episode_turns
from episode_gate import GateConfig

# --------------------------------------------------------------------------------------
# Tool vocabulary — GENERATED from the live tool-surface dump (T5).
#
# data/mc/tools_controls1.json is the exact `body["tools"]` value of a live request
# (skills::dump_tool_schemas, serialized by lc_provider::tools_json — see
# docs/INTERFACES.md §1). The builder's table is derived from that file at load time,
# so it can never fall an era behind bot/src/skills.rs the way the old hand-written
# dict did. We validate every emitted tool call against it: (1) name must be
# registered, (2) every argument key must be allowed for that tool, (3) all `required`
# keys present, (4) the type/range/enum checks the runtime schema states explicitly.
# Under EMIL_TOOL_CHOICE=required these schemas are xgrammar-enforced at serve time,
# so a call this gate rejects is a call the served model could never emit — training
# on it would be a train/serve mismatch.
# --------------------------------------------------------------------------------------
TOOLS_DUMP_PATH = os.path.join(_REPO_ROOT, "data", "mc", "tools_controls1.json")

_JSON_TYPE_MAP = {"string": str, "integer": int, "boolean": bool,
                  "array": list, "object": dict, "number": float}


def load_tool_schemas_from_dump(path: str = TOOLS_DUMP_PATH) -> dict[str, dict]:
    """Derive the validation table from the request-byte tools dump.

    One entry per tool: required/optional key lists, per-arg Python types, and the
    ranges/enums the runtime JSON schema states explicitly. Nested item schemas
    (transfer put/take rows) are not deep-validated here — the runtime schema owns
    that — so an `array` arg checks list-ness only."""
    with open(path, encoding="utf-8") as fh:
        dump = json.load(fh)
    table: dict[str, dict] = {}
    for entry in dump:
        fn = entry["function"]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        required = list(params.get("required") or [])
        types, ranges, enums = {}, {}, {}
        for arg, spec in props.items():
            py = _JSON_TYPE_MAP.get(spec.get("type"))
            if py is not None:
                types[arg] = py
            lo, hi = spec.get("minimum"), spec.get("maximum")
            if lo is not None or hi is not None:
                ranges[arg] = (lo if lo is not None else float("-inf"),
                               hi if hi is not None else float("inf"))
            if spec.get("enum"):
                enums[arg] = list(spec["enum"])
        sch: dict = {"required": required,
                     "optional": sorted(set(props) - set(required)),
                     "types": types}
        if ranges:
            sch["ranges"] = ranges
        if enums:
            sch["enums"] = enums
        table[fn["name"]] = sch
    return table


# --------------------------------------------------------------------------------------
# FROZEN legacy vocabulary — the pre-controls-1 surface (bot/TOOLS.md "Total tools: 21"
# amendment), kept ONLY so `TOOL_SURFACE=legacy` archaeology builds can
# still validate their era's calls. Never updated: the live surface is the dump above.
# --------------------------------------------------------------------------------------
LEGACY_TOOL_SCHEMAS: dict[str, dict] = {
    "chat":          {"required": ["message"], "optional": [],
                      "types": {"message": str}},
    "hunt_player":   {"required": ["name"], "optional": [],
                      "types": {"name": str}},
    "hunt_mob":      {"required": ["kind"], "optional": ["radius"],
                      "types": {"kind": str, "radius": int},
                      "ranges": {"radius": (1, 32)}},
    "goto":          {"required": ["x", "y", "z"], "optional": ["allow_break"],
                      "types": {"x": int, "y": int, "z": int, "allow_break": bool}},
    "follow_player": {"required": ["name"], "optional": [],
                      "types": {"name": str}},
    "wait":          {"required": ["seconds"], "optional": [],
                      "types": {"seconds": int}, "ranges": {"seconds": (1, 60)}},
    # mine_block — exact x/y/z OR kind(+count,radius); the runtime schema keeps all
    # keys optional (the XOR can't be expressed in JSON Schema)
    "mine_block":    {"required": [], "optional": ["x", "y", "z", "kind", "count", "radius"],
                      "types": {"x": int, "y": int, "z": int, "kind": str,
                                "count": int, "radius": int},
                      "ranges": {"count": (1, 16), "radius": (1, 32)}},
    "eat":           {"required": [], "optional": ["item"],
                      "types": {"item": str}},
    "craft":         {"required": ["item"], "optional": ["count"],
                      "types": {"item": str, "count": int},
                      "ranges": {"count": (1, 64)}},
    # smelt — alias verb, same planner as craft (furnace recipes)
    "smelt":         {"required": ["item"], "optional": ["count"],
                      "types": {"item": str, "count": int},
                      "ranges": {"count": (1, 64)}},
    "equip":         {"required": [], "optional": ["item"],
                      "types": {"item": str}},
    # place_block — placement only, all four args required
    # (under_self/count moved to pillar_up)
    "place_block":   {"required": ["item", "x", "y", "z"], "optional": [],
                      "types": {"item": str, "x": int, "y": int, "z": int}},
    "pillar_up":     {"required": ["item"], "optional": ["count"],
                      "types": {"item": str, "count": int},
                      "ranges": {"count": (1, 4)}},
    "use_block":     {"required": ["x", "y", "z"], "optional": [],
                      "types": {"x": int, "y": int, "z": int}},
    # use_chest — put/take are lists of {item, count?}; nested rows are not
    # deep-validated here (the runtime schema owns that)
    "use_chest":     {"required": ["x", "y", "z"], "optional": ["put", "take"],
                      "types": {"x": int, "y": int, "z": int,
                                "put": list, "take": list}},
    "drop_item":     {"required": ["item"], "optional": ["count"],
                      "types": {"item": str, "count": int}},
    # use_item — bare use only (no coords/entity since the redesign)
    "use_item":      {"required": ["item"], "optional": ["hold_ms"],
                      "types": {"item": str, "hold_ms": int},
                      "ranges": {"hold_ms": (0, 1200)}},
    "use_item_on_block":  {"required": ["item", "x", "y", "z"], "optional": [],
                           "types": {"item": str, "x": int, "y": int, "z": int}},
    "use_item_on_entity": {"required": ["item", "entity"], "optional": ["hold_ms"],
                           "types": {"item": str, "entity": str, "hold_ms": int},
                           "ranges": {"hold_ms": (0, 1200)}},
    "interact_entity": {"required": [],
                        "optional": ["name", "radius", "trade_index", "dismount"],
                        "types": {"name": str, "radius": int, "trade_index": int,
                                  "dismount": bool},
                        "ranges": {"radius": (1, 32), "trade_index": (0, 1 << 30)}},
    "remember":      {"required": ["name", "body"], "optional": [],
                      "types": {"name": str, "body": str}},
    "set_plan":      {"required": ["plan"], "optional": [],
                      "types": {"plan": str}},
    # plan_step_done — the live schema has NO min/max on step; the old (1,10) range
    # here was dropping real era-2 turns (step=11) the serve happily accepted
    "plan_step_done": {"required": ["step"], "optional": [],
                       "types": {"step": int}},
    "end_turn":      {"required": [], "optional": [], "types": {}},
}

# --------------------------------------------------------------------------------------
# Active surface selection. Default: controls-1 (the live surface). `legacy` is an
# EXPLICIT opt-in (TOOL_SURFACE=legacy) for archaeology builds only; nothing defaults
# to it — an unstamped synthetic row is rejected, never assumed legacy (see the
# per-source stamp gates).
# --------------------------------------------------------------------------------------
DEFAULT_TOOL_SURFACE = "controls-1"


def resolve_tool_surface() -> str:
    return os.environ.get("TOOL_SURFACE", DEFAULT_TOOL_SURFACE)


def set_tool_surface(surface: str, dump_path: str = TOOLS_DUMP_PATH) -> None:
    """Install the validation table for `surface` (module-global: validate_tool_call,
    _normalize_args and the importers — synthesize_thinks — all read TOOL_SCHEMAS)."""
    global ACTIVE_TOOL_SURFACE, TOOL_SCHEMAS, TOOL_NAMES
    if surface == "controls-1":
        TOOL_SCHEMAS = load_tool_schemas_from_dump(dump_path)
    elif surface == "legacy":
        TOOL_SCHEMAS = LEGACY_TOOL_SCHEMAS
    else:
        raise ValueError(f"unknown TOOL_SURFACE {surface!r} "
                         f"(known: controls-1, legacy)")
    ACTIVE_TOOL_SURFACE = surface
    TOOL_NAMES = frozenset(TOOL_SCHEMAS)


ACTIVE_TOOL_SURFACE: str = ""
TOOL_SCHEMAS: dict[str, dict] = {}
TOOL_NAMES: frozenset = frozenset()
set_tool_surface(resolve_tool_surface())

# Fallback system prompt: only used if no episode `session` record is found. The real
# one is read from the episodes at runtime (get_system_prompt). Kept verbatim from a
# real ep-*.jsonl `session` record so a fallback build is still served-faithful.
FALLBACK_SYSTEM_PROMPT = (
    "You are Emil, a player in a Minecraft survival world. You are not an assistant — "
    "you live here. Survive, explore, gather, build, and be good company to the other "
    "players."
)


class ValidationError(Exception):
    """Raised when an assembled tool call violates the bot/TOOLS.md contract."""


class ObsSchemaError(Exception):
    """Raised when a scenario `situation` cannot be rendered into a served-faithful
    observation — i.e. the rendered obs has a null/missing you.pos or you.health.

    This is the observation-side sibling of the tool-name gate: a schema mismatch must
    fail the build LOUDLY and refuse to emit, never silently ship an example whose
    `you` block the model would never see in that shape at serve time."""


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate_tool_call(name: str, arguments: dict, where: str) -> None:
    """Raise ValidationError if (name, arguments) is not a legal call per TOOL_SCHEMAS."""
    if name not in TOOL_SCHEMAS:
        raise ValidationError(f"{where}: unknown tool name {name!r} "
                              f"(not in the {ACTIVE_TOOL_SURFACE} tool vocabulary)")
    if not isinstance(arguments, dict):
        raise ValidationError(f"{where}: tool {name!r} arguments must be an object, "
                              f"got {type(arguments).__name__}")
    schema = TOOL_SCHEMAS[name]
    allowed = set(schema["required"]) | set(schema["optional"])
    for key in arguments:
        if key not in allowed:
            raise ValidationError(f"{where}: tool {name!r} has unknown arg {key!r} "
                                  f"(allowed: {sorted(allowed)})")
    for key in schema["required"]:
        if key not in arguments:
            raise ValidationError(f"{where}: tool {name!r} missing required arg {key!r}")
    for key, want in schema.get("types", {}).items():
        if key in arguments and arguments[key] is not None:
            val = arguments[key]
            # bool is a subclass of int in Python; guard int fields against stray bools.
            if want is int and isinstance(val, bool):
                raise ValidationError(f"{where}: tool {name!r} arg {key!r} should be int, "
                                      f"got bool")
            if not isinstance(val, want):
                raise ValidationError(f"{where}: tool {name!r} arg {key!r} should be "
                                      f"{want.__name__}, got {type(val).__name__}")
    for key, (lo, hi) in schema.get("ranges", {}).items():
        if key in arguments and arguments[key] is not None:
            v = arguments[key]
            if isinstance(v, (int, float)) and not (lo <= v <= hi):
                raise ValidationError(f"{where}: tool {name!r} arg {key!r}={v} out of "
                                      f"range [{lo},{hi}]")
    for key, allowed_vals in schema.get("enums", {}).items():
        if key in arguments and arguments[key] is not None:
            if arguments[key] not in allowed_vals:
                raise ValidationError(f"{where}: tool {name!r} arg {key!r}="
                                      f"{arguments[key]!r} not in enum {allowed_vals}")


# --------------------------------------------------------------------------------------
# Example container
# --------------------------------------------------------------------------------------
@dataclass
class Example:
    ex_id: str            # split key: episode id or scenario id (all turns of one id
                          # land in the same split, so val never leaks the train episode)
    source: str           # "episodes" | "scenarios" | "replays" | "knowledge_qa" |
                          # a converted corpus's own meta.source ("converted" fallback)
    messages: list        # served chat-format messages
    score: float = 0.0    # progress score (episodes); 1.0 for curated sources
    meta: dict = field(default_factory=dict)  # extra provenance merged into the written
                                              # meta (e.g. {"repeat": k} on floor copies)


def _normalize_args(name: str, arguments: dict) -> dict:
    """Coerce whole-number floats to int for int-typed args. Real episodes log some
    coordinates as floats (e.g. goto x=58.0); TOOLS.md types them as integer, so we
    canonicalize to int rather than reject legitimate served data."""
    if not isinstance(arguments, dict):
        return arguments
    types = TOOL_SCHEMAS.get(name, {}).get("types", {})
    out = {}
    for key, val in arguments.items():
        if (types.get(key) is int and isinstance(val, float)
                and not isinstance(val, bool) and val.is_integer()):
            val = int(val)
        out[key] = val
    return out


def _tool_call(name: str, arguments: dict, call_id: str) -> dict:
    # FORMAT-VERIFY: flat {id,name,arguments-as-dict} — the shape the app LOGS. The
    # OpenAI wire schema nests under "function" with arguments as a JSON *string*. Which
    # one the trainer's chat template expects must be confirmed against a live serve /
    # the base tokenizer template; sft_lora.py is where the reconciliation happens.
    return {"id": call_id, "name": name, "arguments": _normalize_args(name, arguments)}


def _assistant_msg(text: str, tool_calls: list) -> dict:
    msg = {"role": "assistant", "content": text or ""}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _tool_msg(content: str, call_id: str) -> dict:
    # FORMAT-VERIFY: tool result carried as {"role":"tool","content":..,"tool_call_id":..}
    # exactly as seen in data/sessions/*.jsonl. Confirm the base chat template renders
    # the `tool` role + tool_call_id linkage the same way at serve time.
    return {"role": "tool", "content": content, "tool_call_id": call_id}


# --------------------------------------------------------------------------------------
# System prompt sourcing
# --------------------------------------------------------------------------------------
def _session_matches_build(rec: dict) -> bool:
    """Whether an episode `session` record belongs to THIS build's era — the same
    session-level gates build_from_episodes applies to whole episodes, on one
    record. T5 residue (re-review 2026-07-27): get_system_prompt took the newest
    episode's prompt with NO era filter, so a TOOL_SURFACE=legacy archaeology
    build stamped every synthetic example with the newest controls-1-era prompt,
    and a sandboxed or obs_v2 newest episode would hand its prompt to a live-era
    build.

    Delegated to episode_gate (T9) rather than restated: this predicate and the
    loop in build_from_episodes were two copies of one rule and had already
    drifted once. The harness floor is part of it now, so the system prompt comes
    off a CURRENT-harness episode — the prompt describes the tools, and a stale
    harness described a stale surface."""
    return episode_gate.session_drop(rec, GateConfig.from_env(ACTIVE_TOOL_SURFACE)) is None


def get_system_prompt(episodes_dir: str) -> str:
    """Return the canonical system prompt from the NEWEST *era-matching* episode
    `session` record.

    Newest-first matters: alphabetically-first was a pre-cutoff Hunter episode, so
    every synthetic example (scenarios/QA/converted) trained "You are Hunter" until
    2026-07-20. Era-matching matters too (T5 residue): the newest episode outright
    could be sandboxed, obs_v2, or another tool surface than this build's — its
    prompt then belongs to a corpus every other gate in this builder rejects.
    (Episode-sourced examples use their own episode's prompt — see PERSONA FIX.)"""
    def _epoch(p):
        e = _episode_epoch(_episode_id(p))
        return e if e is not None else 0
    for path in sorted(_episode_glob(episodes_dir), key=_epoch, reverse=True):
        try:
            with _open_episode(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("kind") != "session":
                        continue
                    if not _session_matches_build(rec):
                        break  # other-era episode — skip the whole file
                    if rec.get("system_prompt"):
                        return rec["system_prompt"]
        # EOFError: truncated .gz from an interrupted rotation (BadGzipFile is
        # already an OSError subclass) — skip the damaged file, keep looking.
        except (OSError, EOFError, json.JSONDecodeError):
            continue
    print("WARN: no era-matching episode `session` record with system_prompt found; "
          "using FALLBACK_SYSTEM_PROMPT", file=sys.stderr)
    return FALLBACK_SYSTEM_PROMPT


# --------------------------------------------------------------------------------------
# Progress scoring (episodes)
# --------------------------------------------------------------------------------------
# SFT is a filter. A turn "made progress" if it contains at least one SUCCESSFUL action
# that changed the world/inventory/social state. `wait` and a bare `chat` are legitimate
# turn-enders but carry little to imitate, so they score low; movement/build/craft/combat
# actions that returned ok score high. Errored actions score nothing (we never train the
# model to repeat a call the game rejected).
_HIGH_VALUE = {"goto", "mine_block", "place_block", "craft", "equip",
               "hunt_player", "hunt_mob", "follow_player", "eat", "remember",
               # controls-1 surface: the world-changing verbs
               "hit", "use", "hunt", "follow", "transfer", "smelt"}
_LOW_VALUE = {"wait", "chat"}


def _action_score(name: str, is_error: bool) -> float:
    if is_error:
        return 0.0
    if name in _HIGH_VALUE:
        return 1.0
    if name in _LOW_VALUE:
        return 0.25
    return 0.5


# --------------------------------------------------------------------------------------
# Episode-era cutoff (npc-v1 regression fix) — defined in episode_gate
# --------------------------------------------------------------------------------------
# npc-v1 REGRESSED because 51/136 training examples were episode replays from the
# GOTO-ONLY era — a pre-skill-body bot that could only walk. The adapter learned to walk
# and UNLEARNED crafting (eval: goto 83%, ZERO craft/mine/equip/eat). That is the reason
# the era cutoff exists at all; the floor itself, the harness-build floor beside it, and
# the reasoning for both now live in train/episode_gate.py, which tools/dash reads too.
DEFAULT_EPISODE_MIN_EPOCH = episode_gate.DEFAULT_EPISODE_MIN_EPOCH
DEFAULT_HARNESS_MIN_BUILT = episode_gate.DEFAULT_HARNESS_MIN_BUILT
_episode_epoch = episode_gate.episode_epoch


# --------------------------------------------------------------------------------------
# Meta-language guard (npc-v1 chat-leak fix)
# --------------------------------------------------------------------------------------
# npc-v1 leaked internal SCHEDULER/AGENT notice phrasing straight into game chat, e.g. a
# degenerate run emitted a `chat` call with message:
#     "got woken early — no events since last turn, just a long wait"
# That register is NOT authored chat — it is the internal wording that saturates the
# TRAINED CONTEXT of every episode turn: it lives in the observation `events` array
# ("nothing has happened for a while (idle wake) — check on your goals") and in tool
# `result.content` agent notices ("movement budget for this turn is spent …", "stopped
# after 10 tool rounds"). No CLEAN chat target in the data uses this phrasing — only the
# degenerate adapter's own output does — so the most plausible leak path is that the model
# absorbed the ubiquitous idle-wake / movement-budget / tool-rounds notice register from
# obs+tool-result context and reproduced it as a chat message. This guard drops any
# chat-action training example whose message reads as an internal notice, from BOTH the
# episode and scenario sources, so that register can never be reinforced as game chat.
_META_NOTICE_PATTERNS = (
    "woken early",
    "idle wake",
    "movement budget",
    "no events since",
    "tool rounds",
    "nothing has happened for a while",
    "wrap up this turn",
    "long wait",
)


def _is_meta_notice(text) -> bool:
    if not isinstance(text, str):
        return False
    low = text.lower()
    return any(p in low for p in _META_NOTICE_PATTERNS)


# --------------------------------------------------------------------------------------
# Tool-diversity filter (npc-v1 regression fix)
# --------------------------------------------------------------------------------------
# Even above the era cutoff, degenerate runs (e.g. a bad-adapter episode)
# are almost all goto/wait spam plus the occasional notice-parroting chat. Training on
# those re-teaches "just walk". So a turn is kept ONLY if it carries real skill-body
# signal: at least one successful action that is neither goto NOR wait NOR chat (craft,
# mine, place, equip, eat, hunt, remember, follow), OR a successful chat that actually
# RESPONDS to a player line present in the observation. `chat` is excluded from the first
# clause on purpose — otherwise every idle/notice chat would pass; the second clause is
# what admits genuinely social chat, gated on a real player utterance being visible.
_MOVEMENT_ONLY = {"goto", "wait", "end_turn"}
# A player chat line renders as "<name> …" in obs events/recent_chat.
_PLAYER_LINE_RE = re.compile(r"<[^>\s][^>]*>")


def _obs_has_player_line(obs_str) -> bool:
    """True if the observation shows a player utterance (a '<name> …' line) in its
    recent_chat or events — the signal that a chat turn is a genuine social response."""
    if not isinstance(obs_str, str) or not obs_str:
        return False
    try:
        obs = json.loads(obs_str)
    except (json.JSONDecodeError, ValueError, TypeError):
        return bool(_PLAYER_LINE_RE.search(obs_str))
    if not isinstance(obs, dict):
        return False
    for key in ("recent_chat", "events"):
        for s in obs.get(key, []) or []:
            if isinstance(s, str) and _PLAYER_LINE_RE.search(s):
                return True
    return False


# --------------------------------------------------------------------------------------
# Source (a): real episodes, filtered + scored
# --------------------------------------------------------------------------------------
def _apply_repairs(name, args: dict, repairs: list[dict], drops: dict) -> dict:
    """Rewrite auto-applied name repairs (raw -> canonical) into the SFT target args.

    The bot repaired the name at serve time and the result the model saw notes the
    canonical form; training on the canonical argument teaches the next model
    generation to emit correct names natively, so the repair crutch trains away.
    Only `applied` repairs rewrite; a raw that matches no argument value is counted
    (repair_unmatched) and left untouched — never guess."""
    for rep in repairs:
        if not rep.get("applied"):
            continue
        raw, canonical = rep.get("raw"), rep.get("canonical")
        if not raw or not canonical:
            continue
        done = False
        for key in ("kind", "item"):
            if args.get(key) == raw:
                args = {**args, key: canonical}
                done = True
                break
        if not done and name == "use_chest":
            for side in ("put", "take"):
                entries = args.get(side)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("item") == raw:
                        entry["item"] = canonical
                        done = True
                        break
                if done:
                    break
        drops["repair_rewrites" if done else "repair_unmatched"] += 1
    return args


def _round_groups(pairs: list) -> list[list]:
    """Group (name, args, result, is_error, round) pairs by the episode's RECORDED
    round boundaries (docs/INTERFACES.md `round` rows — 1-based, reset each turn).

    Consecutive pairs sharing a round number were ONE assistant message at serve
    time — all its calls, then all their results in call order — and rebuild as
    exactly that, cancelled/errored results intact. A mid-chain abort therefore
    stays one assistant message + N results, never re-split into fabricated
    re-emits the serve never produced.

    Pairs without a marker (round=None: episodes recorded before `round` rows
    existed) render one call per assistant message: their true grouping was never
    recorded. The retired substring heuristic (_merge_runs) FABRICATED groupings
    for them instead — and broke honest ones on accidents like an arg value "100"
    substring-matching a prior result's "1000"."""
    groups: list[list] = []
    prev_round: object = None
    for pair in pairs:
        rid = pair[4]
        if groups and rid is not None and rid == prev_round:
            groups[-1].append(pair)
        else:
            groups.append([pair])
        prev_round = rid
    return groups


# The EXACT bytes of lc-agent's recall injection (crates/lc-agent/src/assemble.rs,
# assemble()): sha256 9c5c9a3b9d70… of this constant matches the Rust literal.
# D-recall: the retrieval block stays IN the rebuilt example
# with this framing verbatim — recorded=served — and completion masking keeps it
# out of the loss. Any drift here is a byte-diff failure in train/verify_render.py.
RECALL_FRAMING = (
    "[memory recall — background reference your own memory surfaced just "
    "now. Nobody said this to you and it is not part of the conversation: "
    "use it silently to inform what you do next, and never thank, "
    "acknowledge, or reply to it.]\n"
)


def render_recall_block(snippets: list) -> str:
    """The recall user-message content exactly as assemble() builds it:
    RECALL_FRAMING, then "\\n[{source}]\\n{text}\\n" per snippet."""
    block = RECALL_FRAMING
    for s in snippets:
        block += f"\n[{s.get('source', '')}]\n{s.get('text', '')}\n"
    return block


def build_from_episodes(episodes_dir: str, system_prompt: str,
                        min_score: float,
                        min_epoch: int = DEFAULT_EPISODE_MIN_EPOCH,
                        keep_error_context: bool = True,
                        thinks: dict | None = None,
                        harness_min_built: int = DEFAULT_HARNESS_MIN_BUILT,
                        skip_ids: frozenset = frozenset(),
                        ) -> tuple[list[Example], dict[str, int]]:
    """Reconstruct served chat turns from scored episode logs, keeping only turns whose
    actions succeeded and cleared the progress threshold.

    ERROR CONTEXT (round-3, bootstrap-from-base): the filters below decide WHICH turns
    qualify — unchanged — but what we RENDER for a qualifying turn is a separate choice.
      * keep_error_context=True (default): emit the FULL round sequence for the turn,
        INCLUDING its errored (action,result) pairs, so the example teaches
        error -> corrected call -> success. The base model recovers from teaching errors
        well and the adapters don't; retaining the errors is how we train that pattern.
      * keep_error_context=False: legacy behavior — emit only the successful pairs, so the
        assistant/tool alternation contains imitable successes alone.

    WHOLE-EPISODE gates come from episode_gate (era cutoff, sandbox, obs_v2, tool
    surface, harness build) — one definition, shared with tools/dash so the dashboard
    can show exactly this corpus. Their drop keys land in the returned stats unchanged.

    Per-TURN filters run here (also logged into the drop stats):
      * META GUARD     — chat actions whose message reads as an internal notice are dropped.
      * DIVERSITY      — turns with no real skill-body action (and no player-responsive
                         chat) are dropped, so goto/wait spam can't re-teach "just walk".

    `skip_ids` (drill selection): episode ids the drill-selection
    path already ingests via their result rows — rendering them here too would
    double-ingest one trajectory. Only main() passes them, and only while
    DRILL_RESULTS is active; the default leaves this function byte-identical.

    One more gate when keep_error_context is on:
      * ERROR-CONTEXT VALIDATION — a retained errored pair can carry a hallucinated tool
        (e.g. a 'pickup' call the game rejected) that the frozen vocabulary must never let
        into training data. Every call in the rendered sequence is validated; if ANY fails,
        the whole turn is dropped, counted (error_context_invalid_turns), and logged — the
        build is NOT aborted (validate_all still guards the final emitted set).

    Returns (examples, drop_stats)."""
    examples: list[Example] = []
    drops = {"pre_cutoff_episodes": 0, "no_success_turns": 0, "meta_chat_actions": 0,
             "diversity_turns": 0, "low_score_turns": 0,
             "error_context_invalid_turns": 0, "recall_blocks_attached": 0,
             "sandboxed_episodes": 0, "obs_v2_episodes": 0, "tool_surface_mismatch": 0,
             "stale_harness_episodes": 0,
             "repair_rewrites": 0, "repair_unmatched": 0,
             "multicall_rounds": 0, "multicall_round_calls": 0,
             "short_thinks_attached": 0, "unanchored_injections": 0}
    if skip_ids:
        # Key exists only when the drill-selection path is active, so a build
        # without drills keeps its historical drop-stat set (MANIFEST parity).
        drops["drill_selected_elsewhere"] = 0
    # Speculation telemetry (reasoning-mention rows) — summarized, never rendered.
    spec = {"mentions": 0, "resolve_ok": 0, "matched": 0, "headstarts_ms": []}
    # One resolved gate for the whole build. Explicit arguments (the CLI flags)
    # win over the environment opt-ins; see train/episode_gate.py for what each
    # gate rejects and why.
    gate = GateConfig.from_env(ACTIVE_TOOL_SURFACE, min_epoch=min_epoch,
                               harness_min_built=harness_min_built)
    for path in sorted(_episode_glob(episodes_dir)):
        ep_id = _episode_id(path)  # e.g. ep-1784283316-Emil

        if ep_id in skip_ids:
            # A drill whose result row routes it through build_from_drills.
            drops["drill_selected_elsewhere"] += 1
            continue

        # Filename-only gate first: a pre-cutoff episode is never read off disk.
        reason = episode_gate.epoch_drop(ep_id, gate)
        if reason:
            drops[reason] += 1
            continue

        records = _read_jsonl(path)

        # The session-header gates: sandbox, observation shape, tool surface, and
        # the harness build that recorded it. A stale-harness episode is a
        # recording of tool results the current harness no longer produces —
        # keeping it trains a model to work around bugs that are already fixed.
        reason = episode_gate.session_drop(episode_gate.session_of(records), gate)
        if reason:
            drops[reason] += 1
            continue

        # PERSONA FIX: use THIS episode's own session system_prompt. The passed-in
        # global prompt comes from the alphabetically-first episode file — which can
        # be a different persona's episode, so falling back to it would train that
        # persona's name onto Emil's turns. Fallback: the global prompt.
        ep_system = next((r["system_prompt"] for r in records
                          if r.get("kind") == "session" and r.get("system_prompt")),
                         system_prompt)

        # Split the flat record stream into turns — the SHARED segmentation
        # (train/episode_turns.py): (ep_id, ti) below is the same key the
        # thinks sidecars are written under (T8). Repairs stay raw on the
        # shared pairs; applying them (with drop counting) is this builder's
        # concern, so it happens here at consumption. pairs become
        # (name, args, result, is_error, round) — `round` is the recorded
        # model-round number (None before `round` rows existed), the
        # structural boundary _round_groups rebuilds from.
        turns, seg_meta = episode_turns.segment(records)
        for turn in turns:
            turn["pairs"] = [
                (p["name"],
                 _apply_repairs(p["name"], p["arguments"], p["repairs"], drops),
                 p["result"], p["is_error"], p["round"])
                for p in turn["pairs"]]
        # Injections whose round contributed no pairs (all-truncated round):
        # the segmentation drops the text with the message it rode on
        # (bot/src/episode.rs injection()) — surfaced here as a drop stat.
        drops["unanchored_injections"] += seg_meta.get("unanchored_injections", 0)
        for rec in seg_meta["speculation"]:
            spec["mentions"] += 1
            if rec.get("resolve_ok"):
                spec["resolve_ok"] += 1
            if rec.get("matched"):
                spec["matched"] += 1
                if rec.get("headstart_ms") is not None:
                    spec["headstarts_ms"].append(rec["headstart_ms"])

        # Turn each accepted turn into a chat example.
        for ti, turn in enumerate(turns):
            good = [p for p in turn["pairs"] if not p[3] and p[0]]
            if not good:
                drops["no_success_turns"] += 1
                continue

            # META GUARD: drop successful chat actions whose message is an internal notice
            # (see _META_NOTICE_PATTERNS). Done before diversity/scoring so a notice-chat
            # can never keep an otherwise-empty turn alive.
            kept = []
            for p in good:
                if p[0] == "chat" and _is_meta_notice((p[1] or {}).get("message")):
                    drops["meta_chat_actions"] += 1
                    continue
                kept.append(p)
            good = kept
            if not good:
                drops["no_success_turns"] += 1
                continue

            # DIVERSITY: require a real skill-body action, or a player-responsive chat.
            obs = turn["obs"]
            has_substantive = any(p[0] not in _MOVEMENT_ONLY and p[0] != "chat"
                                  for p in good)
            has_responsive_chat = any(p[0] == "chat" and _obs_has_player_line(obs)
                                      for p in good)
            if not (has_substantive or has_responsive_chat):
                drops["diversity_turns"] += 1
                continue

            # Scoring is over the SUCCESSES (`good`) only — the presence of a qualifying
            # success is what admits the turn; retained errors never earn score.
            score = sum(_action_score(p[0], False) for p in good)
            if score < min_score:
                drops["low_score_turns"] += 1
                continue

            # RENDER SEQUENCE — what actually goes into the example (distinct from the
            # qualification above). With error context on, replay the FULL turn in order,
            # including errored pairs, so the model sees error -> corrected call -> success.
            # Meta-notice chats are still excluded (the guard is register-level, not
            # error-level) and nameless/malformed pairs are dropped. Without it, fall back
            # to the successful `good` pairs (legacy behavior).
            if keep_error_context:
                render = [p for p in turn["pairs"]
                          if p[0] and not (p[0] == "chat"
                                           and _is_meta_notice((p[1] or {}).get("message")))]
            else:
                render = good

            # ERROR-CONTEXT VALIDATION GATE: the retained errored pairs may include a
            # hallucinated tool the frozen vocabulary forbids. Validate every call in the
            # sequence we are about to render; on any failure, drop THIS turn (count + log)
            # rather than aborting the whole build. The success-only path defers to
            # validate_all exactly as before.
            if keep_error_context:
                bad = None
                for (name, args, _result, _err, _rid) in render:
                    try:
                        validate_tool_call(name, _normalize_args(name, args),
                                           where=f"episodes:{ep_id}:turn{ti}")
                    except ValidationError as exc:
                        bad = exc
                        break
                if bad is not None:
                    drops["error_context_invalid_turns"] += 1
                    print(f"WARN: dropping turn {ep_id}:turn{ti} — invalid call in "
                          f"retained error context: {bad}", file=sys.stderr)
                    continue

            # turn["obs"] is the raw served JSON string logged at record time, passed
            # through opaquely (never re-parsed here) — old episodes recorded with
            # the legacy hostile_mobs {dist,pos} dicts still build fine.
            msgs = [{"role": "system", "content": ep_system},
                    {"role": "user", "content": obs}]
            # Retrieved-context block, byte-matching lc-agent's assemble():
            # RECALL_FRAMING + "\n[{source}]\n{text}\n" per snippet, in a user
            # message after the observation — exactly where assemble() appends it
            # for the turn's FIRST request (recorded=served, D-recall). Later
            # rounds re-append it at the tail at serve time; the flat SFT
            # conversation renders it once, at the first-round position.
            # Completion masking keeps the block loss-free.
            if turn.get("recall_snippets"):
                msgs.append({"role": "user",
                             "content": render_recall_block(turn["recall_snippets"])})
                drops["recall_blocks_attached"] += 1
            # Attach any reasoning text to the FIRST assistant message only. `ci` keeps the
            # synthesized tool_call_id unique within a turn — with error context a retried
            # identical call (same name+args) would otherwise collide.
            # STRUCTURAL ROUNDS (T6): each recorded round rebuilds as ONE assistant
            # message with all its calls, then its results in call order — the shape
            # the model actually committed, cancelled results intact (_round_groups).
            runs = _round_groups(render)
            # SHORT-THINK TARGET: the distilled 1–2-sentence
            # compression of THIS turn's own logged reasoning goes on the first
            # assistant message as `reasoning_content` (template-verified: renders
            # inside <think> mid-conversation). Later rounds get grounded
            # fallback thinks from the coverage gate in main() — NEVER empty
            # (empty-think targets lobotomized v6/v7/v8).
            think = (thinks or {}).get((ep_id, ti), "")
            first = True
            ci = 0
            for run in runs:
                calls, results_msgs = [], []
                for (name, args, result, _err, _rid) in run:
                    call_id = _synth_id(ep_id, ti, ci, name, args)
                    ci += 1
                    calls.append(_tool_call(name, args, call_id))
                    results_msgs.append(_tool_msg(result, call_id))
                amsg = _assistant_msg(turn["text"] if first else "", calls)
                if first and think:
                    amsg["reasoning_content"] = think
                    drops["short_thinks_attached"] += 1
                msgs.append(amsg)
                msgs.extend(results_msgs)
                first = False
                if len(run) > 1:
                    drops["multicall_rounds"] += 1
                    drops["multicall_round_calls"] += len(run)
            examples.append(Example(ex_id=ep_id, source="episodes",
                                    messages=msgs, score=score))
    if spec["mentions"]:
        hs = sorted(spec["headstarts_ms"])
        median = hs[len(hs) // 2] if hs else None
        print(f"speculation telemetry: {spec['mentions']} mentions, "
              f"{spec['resolve_ok']} resolved, {spec['matched']} matched a call"
              f" (hit rate {spec['matched'] / spec['mentions']:.0%}), "
              f"median headstart {median} ms", file=sys.stderr)
    return examples, drops


# --------------------------------------------------------------------------------------
# Source (b): scenario bank -> ideal tool calls
# --------------------------------------------------------------------------------------
def _render_item(kind: str, count) -> str:
    """Inventory/holding item as the served string form, e.g. "Dirt x4".

    CONFIRMED against bot/src/observe.rs::observation(): inventory items are rendered
    `format!("{item} x{n}")` UNCONDITIONALLY, so count==1 serves as "Stone x1" (never a
    bare "Stone"). This "Kind xN" form is therefore correct for every N, including 1."""
    try:
        n = int(count)
    except (TypeError, ValueError):
        n = 1
    return f"{kind} x{n}"


# Exactly the OPTIONAL top-level fields bot/src/observe.rs::observation() puts on the
# wire, beyond the always-present base set (events/hostile_mobs/players_nearby/
# recent_chat/you). observe.rs emits: you, players_nearby, hostile_mobs, nearby_blocks,
# armor, furnace_ready, recent_chat, events — and NOTHING else. Anything a scenario adds
# that is NOT in this list (items_on_ground, world, dimension, weather, time_of_day, ...)
# is scenario-authoring meta the live bot never serves and is DROPPED here, so a scenario
# can never train the model on a field it will not see at serve time.
_LIVE_OBS_EXTRAS = (
    "nearby_blocks", "armor", "furnace_ready",
    # observation additions (bot/src/observe.rs): the standing plan
    # with [done]/[next] markers + provenance stamp, long-range sightlines,
    # the tech-tree pointer, spatial-memory summaries, craftable-now list, and
    # background body status. Scenarios teaching the new affordances
    # (plan_step_done, horizon-aimed treks) must be able to render them.
    "plan", "horizon", "progression", "explored", "known_places",
    "craftable_now", "body",
)


def render_situation_to_obs(situation: dict) -> str:
    """Render a scenario `situation` block into the SERVED observation JSON string.

    The served observation shape (ground-truthed against bot/src/observe.rs) is:
        {"events":[..],"hostile_mobs":["Blaze E22",..],
         "players_nearby":[{"alive":..,"dist":..,"name":..,"pos":[..]}..],
         "recent_chat":[..],
         "you":{"health":float,"holding":str|null,"hunger":int,
                "inventory":["Kind xN",..],"pos":[x,y,z]},
         # plus, when present: "nearby_blocks":[..],"armor":[..],"furnace_ready":..}
    serialized with sort_keys=True and compact (",",":") separators (matching the bot).

    Two situation LAYOUTS are detected (fix: variant detection):
      * FLAT   — self fields (health/hunger/holding/inventory/position) at the top level
                 of `situation`. This is the schema the scenario bank uses today (a repair
                 agent is normalizing fortress-blazes.jsonl to it).
      * NESTED — those same self fields under a `you` sub-object, mirroring the served
                 obs. Detected + supported anyway so a nested scenario can never silently
                 render an empty `you`.

    FIELD WHITELIST (fix: strip fields the live bot never emits): only the top-level
    fields in bot/src/observe.rs are kept (see _LIVE_OBS_EXTRAS). items_on_ground and
    other scenario meta are dropped rather than passed through.

    HARD SANITY GATE (fix): refuses (raises ObsSchemaError) to render any situation whose
    resulting obs has a null/missing you.pos or you.health — the load-bearing self fields.
    A miss there means the situation matched neither layout, which must fail the build
    loudly (like the tool-name gate), not ship a malformed example.
    """
    if not isinstance(situation, dict):
        raise ObsSchemaError(
            f"situation must be an object, got {type(situation).__name__}")

    # --- variant detection: nested `you` sub-object vs flat top level -----------------
    nested = situation.get("you")
    you_src = nested if isinstance(nested, dict) else situation

    # --- self fields (from whichever layout) ------------------------------------------
    inv_in = you_src.get("inventory") or {}
    if isinstance(inv_in, dict):
        inventory = [_render_item(k, v) for k, v in inv_in.items()]
    else:  # already a list of served strings
        inventory = list(inv_in)

    holding = you_src.get("holding")
    if holding and isinstance(inv_in, dict) and holding in inv_in:
        holding = _render_item(holding, inv_in[holding])

    # position: dict {x,y,z} (scenario/flat) or list [x,y,z] (served/nested).
    raw_pos = you_src.get("pos", you_src.get("position"))
    if isinstance(raw_pos, dict):
        pos_list = [raw_pos.get("x"), raw_pos.get("y"), raw_pos.get("z")]
    elif isinstance(raw_pos, (list, tuple)) and len(raw_pos) == 3:
        pos_list = list(raw_pos)
    else:
        pos_list = [None, None, None]

    # --- world/other fields (top level in both layouts) -------------------------------
    obs: dict = {
        "events": situation.get("events", []),
        # Pass through unchanged: the scenario bank already authors `nearby_mobs` as
        # compact "{Kind} {DIR}{dist}" strings (e.g. "Blaze E22"), matching what
        # observe.rs serves for hostile_mobs — no re-rendering here.
        "hostile_mobs": situation.get("nearby_mobs", situation.get("hostile_mobs", [])),
        "players_nearby": (situation.get("players_nearby")
                           or situation.get("nearby_players")
                           or situation.get("players") or []),
        "recent_chat": situation.get("recent_chat", []),
        "you": {
            "health": you_src.get("health"),
            "holding": holding,
            "hunger": you_src.get("hunger"),
            "inventory": inventory,
            "pos": pos_list,
        },
    }
    # Whitelist ONLY the extra fields observe.rs actually emits; drop everything else.
    for extra in _LIVE_OBS_EXTRAS:
        val = situation.get(extra)
        if val is None and isinstance(nested, dict):
            val = nested.get(extra)  # armor/etc. may live under a nested `you`
        if val is not None:
            obs[extra] = val

    # --- hard sanity gate: you.pos / you.health must be present -----------------------
    you = obs["you"]
    if you["health"] is None:
        raise ObsSchemaError(
            "rendered obs has null/missing you.health "
            "(situation matched neither the flat nor the nested `you` layout)")
    if any(c is None for c in you["pos"]):
        raise ObsSchemaError(
            f"rendered obs has null/missing you.pos ({you['pos']!r}) "
            "(situation matched neither the flat nor the nested `you` layout)")

    # Match the bot's own serialization: sorted keys, compact separators.
    return json.dumps(obs, sort_keys=True, separators=(",", ":"))


# Tools that ENQUEUE under the body-action queue: their serve-time result is an
# ack, never the outcome. PER SURFACE: the legacy names died in the controls cut,
# and controls-1's movement verbs are goto/follow/hunt (skills.rs: `hunt` always
# enqueues; `goto`/`follow` queue beyond arm's reach — where every authored
# scenario walk lands).
MOVEMENT_TOOLS_BY_SURFACE = {
    "legacy": frozenset({"goto", "follow_player", "hunt_player", "hunt_mob",
                         "mine_block"}),
    "controls-1": frozenset({"goto", "follow", "hunt"}),
}


def _movement_label(name: str, args: dict) -> str:
    """The human plan label — mirrors the LEGACY-era bot/src/skills.rs enqueue
    call sites. Legacy builds only; controls-1 labels come from _c1_movement_label."""
    a = args or {}
    if name == "goto":
        return f"walking to ({a.get('x', 0)}, {a.get('y', 64)}, {a.get('z', 0)})"
    if name == "follow_player":
        return f"walking to {a.get('name', 'them')}"
    if name == "hunt_player":
        return f"hunting player {a.get('name', 'them')}"
    if name == "hunt_mob":
        return f"hunting the {a.get('kind', 'mob')}"
    # mine_block: kind mode or exact mode
    if a.get("kind"):
        return f"mining {a.get('count', 1)} {a.get('kind')}"
    return f"mining the block at ({a.get('x', 0)}, {a.get('y', 0)}, {a.get('z', 0)})"


def _movement_ack(label: str, step: int) -> str:
    """The LEGACY-era ack wording (pre-cut bot/src/skills.rs::enqueue_body).
    RETIRED on controls-1 — since the cut the harness emits the C11 JSON fact
    ack (_queue_ack below), and bot/src/prompt.rs pins the "queued: ..." prose
    as dead. Only a TOOL_SURFACE=legacy archaeology build may render this."""
    if step == 0:
        return (f"queued: {label} — starting now; you'll wake when the plan finishes "
                f"or something happens. You can keep talking or end the turn.")
    return f"queued: {label} (step {step + 1} of the plan)"


def _c1_movement_label(name: str, args: dict) -> str:
    """The queue label — mirrors the controls-1 bot/src/skills.rs enqueue call
    sites (Goto/Follow/Hunt). A coordinate goto reproduces the exact serve
    label; reference/name forms carry the target string (the live label's
    extra detail — object block lists, player-vs-mob hunt phrasing — needs
    world state a scenario does not have)."""
    a = args or {}
    if name == "goto":
        if all(k in a for k in ("x", "y", "z")):
            return f"walking to ({a['x']}, {a['y']}, {a['z']})"
        return f"walking to {a.get('target', '?')}"
    if name == "follow":
        return f"walking to {a.get('target', '?')}"
    return f"hunting the {a.get('target', '?')}"


def _queue_ack(label: str, position: int) -> str:
    """The controls-1 queue ack EXACTLY as bot/src/skills.rs::ack_outcome
    renders Ack::Queued (C11; json-2 since 2026-08-01, slimmed 2026-08-09):
    the verdict slot is `ack` — an ack carries NO `ok`, so there is no
    success token to misread — then `task`, and `position` only when the
    task queued BEHIND something (the note and position-0 are gone; the ack
    shape itself says "nothing has happened yet"). Byte-shape parity with
    controls::Outcome::render (key order ack/facts, compact separators,
    unescaped unicode)."""
    body = {"ack": "queued", "task": label}
    if position > 0:
        body["position"] = position
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def _as_result_json(msg: str, ok: bool = True) -> str:
    """Python mirror of bot/src/skills.rs::as_result — the single boundary where
    a body outcome becomes the JSON result the model reads. Every controls-1
    result is JSON: shaped results pass through byte-identical, prose wraps as
    {"ok":…,"note":…}. Scenario results must go through here on controls-1
    builds or they train a prose shape the serve stopped producing at the cut."""
    if msg.startswith("{") and msg.endswith("}") and ('"ok":' in msg or '"ack":' in msg):
        return msg
    return json.dumps({"ok": ok, "note": msg}, ensure_ascii=False,
                      separators=(",", ":"))


def build_from_scenarios(scenarios_dir: str,
                         system_prompt: str,
                         scenario_thinks: dict | None = None
                         ) -> tuple[list[Example], dict[str, int]]:
    """Render curated scenarios into served chat examples.

    Real scenario schema (data/datasets/scenarios/*.jsonl, one object per line):
        {"id":"cave-mining-survival-1",
         "situation":{...},                # -> rendered into the served observation
         "context":"...", "teach":[...], "tags":[...],   # meta, not trained
         "ideal_actions":[{"tool":"place_block","args":{...},"why":"..."}, ...]}

    The `situation` is NOT already an observation — it is rendered by
    render_situation_to_obs. Actions use keys `tool`/`args` (not name/arguments).
    Assistant `content` is left empty: `why` is authored rationale in imperative voice,
    not first-person model text, so it is deliberately not trained as reasoning.
    Unauthored tool results default to the surface's bare success shape, and every
    result renders in the ACTIVE surface's serve shape (controls-1: C11 JSON acks +
    as_result-wrapped JSON; legacy prose only under TOOL_SURFACE=legacy).
    FORMAT-VERIFY: see render_situation_to_obs re: observation field set.
    """
    examples: list[Example] = []
    drops = {"meta_chat_actions": 0, "scenario_ack_rewrites": 0,
             "scenario_thinks_attached": 0,
             "scenario_unstamped": 0, "scenario_surface_mismatch": 0}
    if not os.path.isdir(scenarios_dir):
        return examples, drops
    # STAGED VISIBILITY GUARD: this build reads only scenarios_dir/*.json{,l} and
    # deliberately does NOT descend into the staged/ drop-zone. Warn (loudly, to stderr)
    # about any *.json{,l} sitting there so staged files are never silently invisible —
    # they must be promoted into scenarios_dir proper to enter the build.
    staged = sorted(glob.glob(os.path.join(scenarios_dir, "staged", "*.json")) +
                    glob.glob(os.path.join(scenarios_dir, "staged", "*.jsonl")))
    if staged:
        print(f"WARN: {len(staged)} staged scenario file(s) in "
              f"{os.path.join(scenarios_dir, 'staged')} are NOT included in this build:",
              file=sys.stderr)
        for p in staged:
            print(f"  - {os.path.basename(p)}", file=sys.stderr)
    paths = sorted(glob.glob(os.path.join(scenarios_dir, "*.json")) +
                   glob.glob(os.path.join(scenarios_dir, "*.jsonl")))
    for path in paths:
        for obj in _read_scenario_objects(path):
            scn_id = obj.get("id") or os.path.splitext(os.path.basename(path))[0]

            # TOOL-SURFACE STAMP GATE (T5): a synthetic row without an explicit
            # `tool_surface` is rejected with a counted reason, NEVER defaulted —
            # an unstamped scenario is exactly how a stale-era trace slips into a
            # fresh-era build. A stamp from another surface is likewise rejected.
            stamp = obj.get("tool_surface")
            if not isinstance(stamp, str) or not stamp:
                drops["scenario_unstamped"] += 1
                print(f"WARN: scenario {scn_id}: no tool_surface stamp — rejected "
                      f"(never defaulted)", file=sys.stderr)
                continue
            if stamp != ACTIVE_TOOL_SURFACE:
                drops["scenario_surface_mismatch"] += 1
                continue

            sys_prompt = obj.get("system_prompt") or system_prompt

            situation = obj.get("situation")
            obs = obj.get("observation", obj.get("obs"))
            if situation is not None:
                try:
                    obs_str = render_situation_to_obs(situation)
                except ObsSchemaError as exc:
                    # Attach the scenario id and re-raise: the schema gate must abort the
                    # whole build, exactly like a tool-name validation failure.
                    raise ObsSchemaError(f"scenario {scn_id}: {exc}") from exc
            elif obs is not None:
                obs_str = obs if isinstance(obs, str) else json.dumps(
                    obs, sort_keys=True, separators=(",", ":"))
            else:
                print(f"WARN: scenario {scn_id} has no situation/observation; skipping",
                      file=sys.stderr)
                continue

            ideal = obj.get("ideal_actions") or []
            if not ideal:
                print(f"WARN: scenario {scn_id} has no ideal_actions; skipping",
                      file=sys.stderr)
                continue
            results = obj.get("results") or []

            msgs = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": obs_str}]
            pairs = []
            for ai, act in enumerate(ideal):
                # Real schema uses tool/args; tolerate name/arguments as a fallback.
                name = act.get("tool", act.get("name"))
                args = act.get("args", act.get("arguments")) or {}
                # META GUARD (same as episodes): a curated scenario should never author a
                # chat that reads as an internal notice, but gate it here too so the guard
                # is source-agnostic and a future bad scenario can't reintroduce the leak.
                if name == "chat" and _is_meta_notice((args or {}).get("message")):
                    drops["meta_chat_actions"] += 1
                    continue
                # results align to the ORIGINAL ideal index (a dropped action must not
                # shift later results). The unauthored default is the surface's own
                # bare success: controls-1's Outcome::ok() renders {"ok":true} — a
                # bare prose "ok" is a legacy-era shape.
                default = "ok" if ACTIVE_TOOL_SURFACE == "legacy" else '{"ok":true}'
                result = results[ai] if ai < len(results) else default
                pairs.append((name, args, result, False))
            if not pairs:
                # every action was dropped (e.g. a lone meta chat) — nothing to train.
                continue

            # PHASE 6 ASYNC CONTRACT (TOOLS.md amendment): movement
            # results in the authored scenario are OUTCOMES ("arrived"), but at
            # serve time movement returns an ACK — render the acks the model
            # actually sees. D-followup (T11): scenarios are SINGLE-turn
            # examples. The retired _bodydone_obs synthesis fabricated a wake
            # observation (stale inventory frozen at the pre-plan state, pos
            # teleported to the last goto arg) — invented world state must
            # never be a training context, so the authored plan renders flat
            # in ONE turn and the per-target-turn split downstream makes each
            # call its own example.
            # RESULT-SHAPE PARITY: render the result
            # shapes THIS build's surface serves. controls-1 emits the
            # C11 JSON fact ack and as_result-wrapped JSON for every outcome —
            # synthesizing the pre-cut "queued: ..." prose (or
            # bare-prose results) would train strings the harness retired.
            movement = MOVEMENT_TOOLS_BY_SURFACE.get(ACTIVE_TOOL_SURFACE,
                                                     frozenset())
            move_step = 0
            rendered = []
            for (name, args, result, err) in pairs:
                if name in movement:
                    if ACTIVE_TOOL_SURFACE == "legacy":
                        ack = _movement_ack(_movement_label(name, args), move_step)
                    else:
                        ack = _queue_ack(_c1_movement_label(name, args), move_step)
                    move_step += 1
                    rendered.append((name, args, ack, False))
                    drops["scenario_ack_rewrites"] += 1
                else:
                    if ACTIVE_TOOL_SURFACE != "legacy" and isinstance(result, str):
                        result = _as_result_json(result, ok=not err)
                    rendered.append((name, args, result, err))

            # Scenarios carry NO recorded round boundaries, so one call per
            # assistant message is the only honest grouping — a synthesized
            # multi-call round would fabricate a commit shape no serve produced
            # (the retired _merge_runs heuristic did exactly that).
            ci = 0
            first_asst = True
            for (name, args, result, _err) in rendered:
                call_id = _synth_id(scn_id, ci, name or "?", args)
                ci += 1
                amsg = _assistant_msg("", [_tool_call(name, args, call_id)])
                # SCENARIO DECISION THINK: the authored `why`, rewritten
                # first-person (train/scenario_thinks.py), on the scenario's
                # FIRST assistant message — replaces the _fallback_think
                # "Next: {action}" restatement. Later assistant messages get the
                # coverage-gate fallback (never empty).
                if first_asst:
                    th = (scenario_thinks or {}).get(scn_id)
                    if th:
                        amsg["reasoning_content"] = th
                        drops["scenario_thinks_attached"] += 1
                    first_asst = False
                msgs.append(amsg)
                msgs.append(_tool_msg(result, call_id))
            examples.append(Example(ex_id=scn_id, source="scenarios",
                                    messages=msgs, score=1.0))
    return examples, drops


# --------------------------------------------------------------------------------------
# Source (c): corrected replays  (STUB)
# --------------------------------------------------------------------------------------
def build_from_replays(replays_dir: str, system_prompt: str) -> list[Example]:
    """Corrected replays: episodes a human/critic edited so a failed or suboptimal turn
    is replaced by the action that SHOULD have been taken, then re-labeled as success.

    TODO(replays): design + wire once the replay-correction tool exists. Intended input
    is a per-turn diff record:
        {"id":"ep-...-turnN", "obs":"<json string>",
         "corrected_actions":[{"name":..,"arguments":..}],
         "note":"was: goto into a wall; should have mined through"}
    Rendering is identical to build_from_scenarios (obs -> corrected tool calls), so this
    will likely collapse into a shared renderer. Returns [] until then so the pipeline
    runs end-to-end on episodes + scenarios alone.
    """
    _ = (replays_dir, system_prompt)
    return []


# --------------------------------------------------------------------------------------
# Source (d): knowledge Q/A pairs -> tool-call-free in-persona chat
# --------------------------------------------------------------------------------------
def build_from_knowledge_qa(qa_dir: str, system_prompt: str,
                            max_n: int) -> tuple[list[Example], dict[str, int]]:
    """Render knowledge Q/A pairs (data/datasets/qa/*.jsonl) into TOOL-CALL-FREE chat
    examples so game knowledge is learned in-persona, under the SAME served system
    prompt as every other source.

    Line schema (one object per line):
        {"question": str, "answer": str, "source": "<url>", "bucket": "<topic>"?,
         "tool_surface": "controls-1"}

    The example is system + user(question) + assistant(answer) — content only, never a
    tool_calls key, so the model learns to ANSWER from knowledge, not to act on it.
    Lines with an empty/whitespace question or answer are skipped (counted).

    TOOL-SURFACE STAMP GATE (T5): QA rows are synthetic, so each line must carry an
    explicit `tool_surface` matching the build's — no tool calls appear in them, but
    they ride the same served system prompt and their era must be attested, not
    assumed. Unstamped or mismatched lines are rejected with a counted reason.

    CAP + STRATIFICATION: at most `max_n` examples are taken, round-robin across the
    `bucket` values (missing bucket -> ""), so no single topic swamps the mix. Order is
    deterministic: buckets sorted by name, lines in sorted-file/line order within each.

    Like replays, an absent qa_dir is quietly zero examples. Returns (examples, drops)."""
    examples: list[Example] = []
    drops = {"empty_qa_lines": 0, "qa_unstamped": 0, "qa_surface_mismatch": 0}
    if not os.path.isdir(qa_dir):
        return examples, drops

    buckets: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(os.path.join(qa_dir, "*.jsonl"))):
        for rec in _read_jsonl(path):
            stamp = rec.get("tool_surface")
            if not isinstance(stamp, str) or not stamp:
                drops["qa_unstamped"] += 1
                continue
            if stamp != ACTIVE_TOOL_SURFACE:
                drops["qa_surface_mismatch"] += 1
                continue
            q = rec.get("question")
            a = rec.get("answer")
            if (not isinstance(q, str) or not q.strip()
                    or not isinstance(a, str) or not a.strip()):
                drops["empty_qa_lines"] += 1
                continue
            bucket = rec.get("bucket")
            key = bucket if isinstance(bucket, str) else ""
            buckets.setdefault(key, []).append(rec)

    # Stratified round-robin take: one line per bucket per pass, buckets in sorted-name
    # order, until the cap is hit or every bucket is exhausted. Fully deterministic.
    picked: list[dict] = []
    queues = [buckets[k] for k in sorted(buckets)]
    idxs = [0] * len(queues)
    while len(picked) < max_n:
        progressed = False
        for qi, queue in enumerate(queues):
            if len(picked) >= max_n:
                break
            if idxs[qi] < len(queue):
                picked.append(queue[idxs[qi]])
                idxs[qi] += 1
                progressed = True
        if not progressed:
            break

    for rec in picked:
        question = rec["question"].strip()
        answer = rec["answer"].strip()
        # Stable content-keyed id: the SAME question always lands in the SAME split.
        ex_id = "qa-" + hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]
        msgs = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
                _assistant_msg(answer, [])]  # content only — no tool_calls key
        meta = {}
        if isinstance(rec.get("source"), str) and rec["source"]:
            meta["url"] = rec["source"]  # provenance; "source" key is the pipeline's
        if isinstance(rec.get("bucket"), str) and rec["bucket"]:
            meta["bucket"] = rec["bucket"]
        examples.append(Example(ex_id=ex_id, source="knowledge_qa",
                                messages=msgs, score=1.0, meta=meta))
    return examples, drops


# --------------------------------------------------------------------------------------
# Source (e): converted external corpora (already in the served format)
# --------------------------------------------------------------------------------------
def build_from_converted(conv_dir: str,
                         max_n: int) -> tuple[list[Example], dict[str, int]]:
    """Ingest converted corpora (data/datasets/converted/**/*.jsonl) where every line is
    ALREADY a full served-format example: {"messages":[...], "meta":{...}} exactly as
    this script writes them.

    PER-LINE VALIDATION (deliberately NOT the whole-build abort): each line runs through
    the same validate_all tool-vocabulary gate as every other source, but a failure only
    skips THAT line (counted + logged). Converted corpora are external — one bad line
    must not kill the build. Lines that survive here also pass the final validate_all.

    Provenance: the line's meta.source is preserved when set ("converted" otherwise);
    meta.id keys the split (content-hash fallback), meta.score carries through (1.0
    fallback), and any other meta keys ride along via Example.meta.

    CAP: at most `max_n` lines, deterministic (sorted-path/line order). Like replays,
    an absent conv_dir is quietly zero examples. Returns (examples, drops)."""
    examples: list[Example] = []
    drops = {"invalid_tool_calls": 0, "malformed_lines": 0,
             "unstamped_lines": 0, "surface_mismatch_lines": 0}
    if not os.path.isdir(conv_dir):
        return examples, drops

    paths = sorted(glob.glob(os.path.join(conv_dir, "**", "*.jsonl"), recursive=True))
    for path in paths:
        if len(examples) >= max_n:
            break
        for li, rec in enumerate(_read_jsonl(path)):
            if len(examples) >= max_n:
                break
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or not msgs:
                drops["malformed_lines"] += 1
                print(f"WARN: converted {path}:line{li}: missing/empty `messages`; "
                      f"skipping line", file=sys.stderr)
                continue
            meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            # TOOL-SURFACE STAMP GATE (T5): converted corpora are synthetic —
            # every line attests its surface in meta.tool_surface or is rejected
            # with a counted reason, never defaulted into the build's era.
            stamp = meta.get("tool_surface")
            if not isinstance(stamp, str) or not stamp:
                drops["unstamped_lines"] += 1
                print(f"WARN: converted {path}:line{li}: no meta.tool_surface "
                      f"stamp — rejected (never defaulted)", file=sys.stderr)
                continue
            if stamp != ACTIVE_TOOL_SURFACE:
                drops["surface_mismatch_lines"] += 1
                continue
            source = meta.get("source") or "converted"
            ex_id = meta.get("id") or ("conv-" + hashlib.sha1(
                json.dumps(rec, sort_keys=True, ensure_ascii=False)
                .encode("utf-8")).hexdigest()[:16])
            score = meta.get("score")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                score = 1.0
            extra = {k: v for k, v in meta.items()
                     if k not in ("id", "source", "score")}
            ex = Example(ex_id=str(ex_id), source=str(source), messages=msgs,
                         score=float(score), meta=extra)
            # Same gate as everyone else — but skip-with-counter, not build-abort.
            errors = validate_all([ex])
            if errors:
                drops["invalid_tool_calls"] += 1
                print(f"WARN: converted {path}:line{li}: tool-call validation failed; "
                      f"skipping line: {errors[0]}", file=sys.stderr)
                continue
            examples.append(ex)
    return examples, drops


# --------------------------------------------------------------------------------------
# Source (f): drill episodes — stage rollouts SELECTED against runner result rows
# --------------------------------------------------------------------------------------
# Admission (episode_gate's DRILL_EPISODES exception) says a drill
# MAY train; selection says whether THIS rollout is worth imitating, and only the
# runner's world-truth result rows can answer that — never the episode's own ok:true
# chatter (success-shaped lies). The row shape is a FIXED contract with
# train/stages/run_stages.sh, one row per rollout — DRILL_RESULT_FIELDS below
# is the single statement of it, and test_runner_results_contract.py pins the
# runner's jq template, this constant, and a golden captured row to each other.
DRILL_RESULT_FIELDS = frozenset({
    "stage_id", "family", "registry_version", "spec_hash", "spec_key",
    "registry_dirty", "rollout", "seed",
    "variant", "seed_level", "completion", "guards_ok", "turns", "par_turns",
    "wall_s", "env_fail", "episode",
})
# DRILL_RESULTS (colon-separated paths and/or globs of results.jsonl) names those
# rows; it is honored only while DRILL_EPISODES=1 also opens the admission path, and
# when unset this whole source is inert — a build that doesn't ask for drills is
# byte-identical to one built before this source existed.
DRILL_K_EFF_DEFAULT = 1.5          # completion must land inside ceil(par_turns * K_eff)
DRILL_K_REC_DEFAULT = 2.0          # ...or inside ceil(par_turns * K_rec) WITH a setback
DRILL_MAX_PER_STAGE_DEFAULT = 50   # selected trajectories per stage_id
DRILL_MAX_FRAC_DEFAULT = 0.4       # drills may not outnumber organic play (§8)

# The two shapes §3 keeps: *efficient success* inside K_eff, and *tight
# recovery* — completion despite a mid-trajectory setback, inside the looser
# K_rec budget. Golden-path-only selection manufactures the brittleness the
# stage pivot exists to fix; recovery-shape data is exactly what the live
# corpus lacks (a live setback is usually a death chain, not a recovery).
# Which setbacks count is env-tunable (DRILL_SETBACK_MARKERS, comma list) so
# the list can be set from real rollout batches like par itself:
#   failed_call — an ok:false WORLD result (repeated_call refusals and
#                 round-abort cancelled rows are harness bookkeeping, not
#                 setbacks; rewarding flailing is the failure mode here)
#   damage      — you.health fell between consecutive observations
#   death       — the obs deaths ledger grew mid-trajectory
DRILL_SETBACK_MARKERS_DEFAULT = "failed_call,damage,death"

# Every reason a seen rollout does not train, counted per stage in the MANIFEST —
# the no-silent-caps rule: a trajectory that vanishes must vanish into a number.
DRILL_DROP_REASONS = ("no_spec_key", "no_completion", "guard_tripped",
                      "over_par",
                      "no_setback", "gate_excluded", "no_engagement", "dedup",
                      "per_stage_cap", "frac_cap")

# Same episode-filename shape audit_drill accepts; a result row pointing anywhere
# else could never render (the tempdir glob is ep-*.jsonl) and must fail loudly.
_DRILL_EPISODE_NAME_RE = re.compile(r"^ep-.*\.jsonl(\.gz)?$")


class DrillSelectionError(Exception):
    """Raised when drill selection cannot be done HONESTLY — a missing result row,
    an unreadable results file, a scrub-audit hit, a garbage knob. Always fails
    the build: each of these is a bug in the run or the wiring, not a data
    condition to be skipped past."""


def _drill_env(name: str, default, cast):
    """Env-knob read, LOUD on garbage: a typo'd DRILL_K_EFF silently falling back
    to the default would change what trains without saying so."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError) as exc:
        raise DrillSelectionError(f"{name}={raw!r} is not a valid {cast.__name__}") from exc


def drill_results_spec() -> str | None:
    """The active DRILL_RESULTS value, or None when drill selection is off.
    DRILL_EPISODES is the admission opt-in (episode_gate); without it no drill can
    train, so DRILL_RESULTS alone is a no-op — warned, never silent, because the
    operator plainly thought they were building with drills."""
    spec = os.environ.get("DRILL_RESULTS", "").strip()
    if not spec:
        return None
    # Same truthiness as GateConfig.from_env, so builder and gate can't disagree.
    if os.environ.get("DRILL_EPISODES", "0") == "0":
        print("WARN: DRILL_RESULTS is set but DRILL_EPISODES is not — the gate "
              "admits no drills, so no drill episodes will be ingested",
              file=sys.stderr)
        return None
    return spec


def resolve_drill_results(spec: str) -> list[str]:
    """Expand the colon-separated DRILL_RESULTS paths/globs into results.jsonl
    files (deduplicated, spec order). Any part naming nothing is an error: a
    typo'd path silently contributing zero rollouts is exactly the quiet
    undercount §8 forbids."""
    out: list[str] = []
    seen: set[str] = set()
    for part in spec.split(":"):
        part = part.strip()
        if not part:
            continue
        matches = sorted(glob.glob(part)) if glob.has_magic(part) else \
            ([part] if os.path.exists(part) else [])
        if not matches:
            raise DrillSelectionError(f"DRILL_RESULTS part {part!r} matches no file")
        for m in matches:
            key = os.path.abspath(m)
            if key not in seen:
                seen.add(key)
                out.append(m)
    return out


def load_drill_results(paths: list[str]) -> list[dict]:
    """The runner's result rows, in file/line order. A row without a stage_id is
    not a result row and fails loudly rather than being skipped into an
    undercount; so does a file with no rows at all."""
    rows: list[dict] = []
    for path in paths:
        n = len(rows)
        for li, rec in enumerate(_read_jsonl(path)):
            if not isinstance(rec, dict) or not isinstance(rec.get("stage_id"), str):
                raise DrillSelectionError(
                    f"{path}:line{li}: not a runner result row (no stage_id)")
            rows.append(rec)
        if len(rows) == n:
            raise DrillSelectionError(f"{path}: no result rows")
    return rows


# Rows written before 2026-08-03 carry only `spec_hash` (full-object
# provenance). The backfill map — train/stages/spec_key_backfill.json,
# GENERATED by train/stages/gen_spec_key_backfill.py, never hand-written —
# recovers the behavioral `spec_key` for every spec_hash reproducible from a
# COMMITTED revision of stages.json: {old_spec_hash: {spec_key, git_rev}}.
# Hashes from never-committed registry states have no entry, and their rows
# stay excluded from selection (counted as no_spec_key): unauditable is
# unpoolable (SPEC_HASH_DECISION.md §5 step 5).
SPEC_KEY_BACKFILL_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "stages",
    "spec_key_backfill.json")


def load_spec_key_backfill(path: str | None = None) -> dict:
    """The generated spec_hash -> {spec_key, git_rev} map; {} when the file is
    absent (rows lacking spec_key then simply stay excluded, counted). A file
    that exists but does not parse or holds the wrong shape fails loudly — a
    corrupt map silently excluding 144 recoverable rows is the quiet
    undercount §8 forbids."""
    path = path or SPEC_KEY_BACKFILL_FILE
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise DrillSelectionError(f"unreadable spec_key backfill map {path}: {exc}") from exc
    if not isinstance(raw, dict) or not all(
            isinstance(v, dict) and isinstance(v.get("spec_key"), str)
            for v in raw.values()):
        raise DrillSelectionError(
            f"{path}: not a {{spec_hash: {{spec_key, git_rev}}}} map — "
            f"regenerate it with train/stages/gen_spec_key_backfill.py")
    return raw


def _row_spec_key(r: dict, backfill: dict) -> str | None:
    """The comparability key of one result row: its own spec_key when the
    runner stamped one, else the backfill map's answer for its spec_hash,
    else None (excluded)."""
    key = r.get("spec_key")
    if isinstance(key, str) and key:
        return key
    entry = backfill.get(r.get("spec_hash") or "")
    if isinstance(entry, dict):
        key = entry.get("spec_key")
        if isinstance(key, str) and key:
            return key
    return None


def drill_skip_ids(episodes_dir: str, rows: list[dict],
                   gate: GateConfig) -> frozenset:
    """The normal-dir episodes the drill-selection path owns — and the §6 check
    that every admissible drill HAS a result row.

    An admissible (stage-stamped, gate-passing) drill episode sitting in the
    normal episodes dir with NO result row is an ERROR: the runner writes one row
    per rollout, so a rowless drill means the run is broken — a bug, not data.
    One WITH a row is ingested by build_from_drills and skipped by
    build_from_episodes (via the returned ids) so it can't ride in twice.
    Only called while DRILL_RESULTS is active; costs one extra read of the
    episodes the builder reads anyway."""
    by_ep_id = {_episode_id(r["episode"]): r for r in rows
                if isinstance(r.get("episode"), str) and r["episode"]}
    skip: set[str] = set()
    for path in sorted(_episode_glob(episodes_dir)):
        ep_id = _episode_id(path)
        if episode_gate.epoch_drop(ep_id, gate):
            continue
        session = episode_gate.session_of(_read_jsonl(path))
        if not session.get("stage"):
            continue
        if episode_gate.session_drop(session, gate) is not None:
            continue
        if ep_id in by_ep_id:
            skip.add(ep_id)
        else:
            raise DrillSelectionError(
                f"{path}: admissible drill episode with NO result row in "
                f"DRILL_RESULTS — the runner writes one row per rollout, so this "
                f"is a bug, not data (STAGE_PLAN.md §6)")
    return frozenset(skip)


def _drill_call_names(records: list[dict]) -> tuple:
    """The trajectory's ordered tool-call NAME sequence — the near-dup key (§8
    first cut, P6). Same segmentation as the renderer (episode_turns.segment),
    every recorded call in order, errored ones included (they are part of the
    trajectory's shape), names only: two rollouts that made the same calls
    against different coordinates/counts are one solution, and the dataset
    should hold k DISTINCT solutions, not n copies of one."""
    turns, _meta = episode_turns.segment(records)
    return tuple(p["name"] for t in turns for p in t["pairs"] if p.get("name"))


def _drill_setbacks(records: list[dict]) -> list[str]:
    """The setback markers present in a trajectory, for the K_rec recovery
    class. Conservative by construction: every marker is body/world truth
    read off the recorded rows — never model self-report — and anything
    unparseable is silence, not a marker."""
    found: set[str] = set()
    prev_health, prev_deaths = None, None
    for ev in records:
        kind = ev.get("kind")
        if kind == "result" and not ev.get("cancelled"):
            c = ev.get("content")
            c = c if isinstance(c, dict) else (json.loads(c) if isinstance(c, str)
                                               and c.startswith("{") else None)
            if isinstance(c, dict) and c.get("ok") is False \
                    and c.get("cause") != "repeated_call":
                found.add("failed_call")
        elif kind == "turn" and isinstance(ev.get("obs"), str):
            try:
                obs = json.loads(ev["obs"])
            except json.JSONDecodeError:
                continue
            you = obs.get("you") or {}
            health = you.get("health")
            if isinstance(health, (int, float)):
                if prev_health is not None and health < prev_health:
                    found.add("damage")
                prev_health = health
            deaths = obs.get("deaths")
            if isinstance(deaths, list):
                if prev_deaths is not None and len(deaths) > prev_deaths:
                    found.add("death")
                prev_deaths = len(deaths)
    return sorted(found)


def _drill_variant_key(row: dict) -> str:
    """One kit variant = one ranking pool. The registry's variant idx is the
    key when present; otherwise the canonical JSON of the variant object, so
    rows from a runner predating idx still group correctly."""
    v = row.get("variant")
    if isinstance(v, dict) and isinstance(v.get("idx"), int):
        return f"v{v['idx']}"
    return json.dumps(v, sort_keys=True)


def _reg_version_key(v):
    """Sort order for the informational registry_version set: numbers first and
    numerically (v5 before v10 — a string sort reads [10, 5] and looks like a
    bug), then anything non-numeric, then unknown. The field is provenance, so
    a hand-edited row with a junk value must not crash a build over it."""
    if v is None:
        return (2, 0, "")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (0, v, "")
    return (1, 0, str(v))


def _engage_ack_required(episode_path: str) -> bool:
    """Whether this rollout's stage requires the engine `engaging` ack for
    selection (ENGAGE-SELECT, 2026-08-07). Read from the rollout's
    milestones.json — the runner->selector side file with a free shape (the
    results row is contract-pinned and its golden is never hand-edited). A
    retreat-shaped combat stage declares `selection.engage_ack_required:
    false` because its honest completion is equip+use, which contains no
    engagement verb — the old unconditional filter dropped every honest
    retreat and the stage manufactured zero rows forever. Any miss (no file,
    no key, old runner) defaults to True: the reflex-kill hole the filter
    exists for stays closed unless a stage explicitly opts out."""
    try:
        rollout_dir = os.path.dirname(os.path.dirname(episode_path))
        with open(os.path.join(rollout_dir, "milestones.json")) as f:
            meta = json.load(f)
        return bool(meta.get("engage_ack_required", True))
    except (OSError, ValueError):
        return True


def _drill_engaged(records: list[dict]) -> bool:
    """Combat stages train the engage/disengage DECISION, so a selectable
    combat trajectory must contain one: the combat engine's `engaging` ack on
    a hit result — harness-recorded body truth, not model self-report. The
    scoreboard cannot see this (its damage/kill stats also count reflex
    swings), and the first combat smoke (2026-07-30) proved the hole is real:
    the defensive-swing reflex killed the stage zombie while the brain looked
    for trees, and world-truth scored it a clean completion. That trajectory
    teaches 'wander around, zombies die' — the opposite of the stage's
    purpose."""
    return any(ev.get("kind") == "result" and ev.get("name") in ("hit", "hunt")
               and '"engaging"' in str(ev.get("content", ""))
               for ev in records)


def select_drills(rows: list[dict], gate: GateConfig,
                  k_eff: float | None = None,
                  max_per_stage: int | None = None,
                  backfill: dict | None = None
                  ) -> tuple[list[dict], dict]:
    """Apply the §8 selection rule per stage_id: admissible ≠ selected. Returns
    (selected_rows, meta) — meta is the MANIFEST `drills` block minus the frac
    cap, which is applied later on final example counts.

    Selected means completion AND guards_ok AND turns <= ceil(K_eff * par_turns).
    While par_turns is null (uncalibrated stage) completion+guards_ok is accepted
    as-is — the runner already refuses completion past max_turns — and the
    stage's stats carry "par": "uncalibrated" so the looseness is visible, never
    silent. A passing row must name a readable episode: the row IS the promise
    one exists. Selection compares only within one `spec_key` — the BEHAVIORAL
    hash of the stage (SPEC_HASH_DECISION.md §5: the object minus the
    descriptive denylist, criteria_set references expanded) — so rows of one
    stage whose behavior differs fail the build, while descriptive edits
    (comment, title, lanes_max, par_turns calibration) leave the population
    intact. Rows written before the field exists resolve through the generated
    backfill map (spec_hash -> spec_key, committed registries only); a row
    with neither is excluded and counted as no_spec_key — its spec was never
    committed, so nobody can ever say what drill it ran. `spec_hash` stays on
    every row as full-object provenance, and `registry_version` is
    informational only (BREADTH_PLAN B5 — otherwise no batch ever accumulates
    across an authoring wave). Every version and every spec_hash seen ride
    into the stats (`registry_versions`, `spec_hashes`), so the mixing is
    recorded, never hidden.

    Beyond K_eff there is the K_rec recovery class: a
    completion that missed the efficient cut but landed inside
    ceil(K_rec * par) AND carries a setback marker (_drill_setbacks) is
    selected as "recovery" — completion despite the world going off-script
    is the data class the stage pivot exists for. Over K_eff with NO
    setback is just slow and drops as no_setback; over K_rec drops as
    over_par regardless.

    Then, within a stage: gate check (excluded episodes skip with a counted
    reason — they could never render), near-dup dedup on the ordered tool-call
    name sequence keeping the lowest-turns representative, and the
    DRILL_MAX_PER_STAGE cap. Dedup and the cap are VARIANT-AWARE: the dedup
    key includes the kit variant and the cap round-robins across variants —
    ranking raw turns across variants preferentially keeps
    easiest-kit trajectories and silently undoes P6-the-principle (k
    DISTINCT solutions, not n copies of the easy one)."""
    if k_eff is None:
        k_eff = _drill_env("DRILL_K_EFF", DRILL_K_EFF_DEFAULT, float)
    k_rec = _drill_env("DRILL_K_REC", DRILL_K_REC_DEFAULT, float)
    if k_rec < k_eff:
        raise DrillSelectionError(
            f"DRILL_K_REC={k_rec} < DRILL_K_EFF={k_eff} — the recovery budget "
            f"cannot be tighter than the efficient one")
    markers_enabled = frozenset(
        m.strip() for m in os.environ.get(
            "DRILL_SETBACK_MARKERS", DRILL_SETBACK_MARKERS_DEFAULT).split(",")
        if m.strip())
    if max_per_stage is None:
        max_per_stage = _drill_env("DRILL_MAX_PER_STAGE",
                                   DRILL_MAX_PER_STAGE_DEFAULT, int)
    if backfill is None:
        backfill = load_spec_key_backfill()

    by_stage: dict[str, list[dict]] = {}
    for row in rows:
        by_stage.setdefault(row["stage_id"], []).append(row)

    selected_all: list[dict] = []
    stages_meta: list[dict] = []
    # abspath(episode) -> {"class": efficient|recovery|uncalibrated,
    #                      "setbacks": [...]} — provenance for the MANIFEST,
    # carried beside the rows (never on them: the row shape is the runner
    # contract and the selector may not invent fields on it).
    selected_as: dict[str, dict] = {}
    for sid in sorted(by_stage):
        srows = by_stage[sid]
        # Informational: the SETs of registry_versions and spec_hashes this
        # population spans. Keeping only one would hide exactly the mixing now
        # allowed — a spec_key pools rows across descriptive edits, and each
        # of those edits minted a new spec_hash.
        stats = {"stage_id": sid,
                 "spec_key": None,
                 "spec_hashes": sorted({r.get("spec_hash") for r in srows},
                                       key=str),
                 "registry_versions": sorted(
                     {r.get("registry_version") for r in srows},
                     key=_reg_version_key),
                 "rollouts_seen": len(srows), "selected": 0,
                 "dropped_by_reason": {k: 0 for k in DRILL_DROP_REASONS}}
        reasons = stats["dropped_by_reason"]

        # The grouping key is the BEHAVIORAL spec (SPEC_HASH_DECISION §5, on
        # top of BREADTH_PLAN B5): rows pool on spec_key, stamped by the
        # runner since 2026-08-03 and backfilled from committed registry
        # history for older rows. A row that resolves to NO spec_key ran a
        # spec nobody committed — it is excluded and counted, never silently
        # skipped. A differing spec_key is a different drill, and ranking
        # turns across it is a lie — that still fails the build.
        keyed: list[dict] = []
        for r in srows:
            key = _row_spec_key(r, backfill)
            if key is None:
                reasons["no_spec_key"] += 1
                print(f"drills: {sid} r{r.get('rollout')}: row carries no "
                      f"spec_key and its spec_hash "
                      f"{str(r.get('spec_hash'))[:12]!r} resolves through no "
                      f"committed registry (spec_key_backfill.json) — "
                      f"excluded; an unauditable spec is unpoolable",
                      file=sys.stderr)
                continue
            keyed.append((key, r))
        specs = sorted({key for key, _ in keyed})
        if len(specs) > 1:
            raise DrillSelectionError(
                f"stage {sid}: result rows span {len(specs)} spec_key values "
                f"{specs} — a changed behavioral spec is a changed drill and "
                f"selection compares only within one spec_key "
                f"(SPEC_HASH_DECISION.md §5); split DRILL_RESULTS")
        if keyed:
            stats["spec_key"] = specs[0]
        srows = [r for _, r in keyed]

        # -- the selection rule -------------------------------------------------
        cands: list[dict] = []
        pending_class: dict[int, str] = {}  # id(row) -> efficient|recovery?|uncalibrated
        for r in srows:
            if not r.get("completion"):
                reasons["no_completion"] += 1
                continue
            if not r.get("guards_ok"):
                reasons["guard_tripped"] += 1
                continue
            turns = r.get("turns")
            if not isinstance(turns, int) or isinstance(turns, bool):
                raise DrillSelectionError(
                    f"stage {sid} rollout {r.get('rollout')}: completing row has "
                    f"no integer `turns` ({turns!r}) — a bug, not data")
            par = r.get("par_turns")
            if par is None:
                stats["par"] = "uncalibrated"
                pending_class[id(r)] = "uncalibrated"
            elif turns <= math.ceil(k_eff * par):
                pending_class[id(r)] = "efficient"
            elif turns <= math.ceil(k_rec * par):
                # Recovery CANDIDATE — confirmed only if the episode carries a
                # setback marker (checked below where the records are read).
                pending_class[id(r)] = "recovery?"
            else:
                reasons["over_par"] += 1
                continue
            ep = r.get("episode")
            if not isinstance(ep, str) or not ep or not os.path.exists(ep) \
                    or not _DRILL_EPISODE_NAME_RE.match(os.path.basename(ep)):
                raise DrillSelectionError(
                    f"stage {sid} rollout {r.get('rollout')}: selected rollout's "
                    f"episode is missing/unreadable ({ep!r}) — the result row "
                    f"promises an episode; a bug, not data")
            cands.append(r)

        # -- gate + setback confirmation + variant-aware dedup ------------------
        cands.sort(key=lambda r: (r["turns"], r.get("rollout") or 0, r["episode"]))
        seen_seqs: set[tuple] = set()
        kept: list[dict] = []
        for r in cands:
            records = _read_jsonl(r["episode"])
            drop = (episode_gate.epoch_drop(_episode_id(r["episode"]), gate)
                    or episode_gate.session_drop(
                        episode_gate.session_of(records), gate))
            if drop:
                # Fine to skip: an EXCLUDED episode renders nothing and could
                # never train; the count keeps the skip visible.
                reasons["gate_excluded"] += 1
                print(f"drills: {sid} r{r.get('rollout')}: episode excluded by "
                      f"the gate ({drop}) — skipped", file=sys.stderr)
                continue
            # Rows without `family` predate the field (pre-v3 runner) and are
            # treated as non-combat; combat selection needs the v3+ runner.
            # A stage may opt out of the engaging-ack requirement via
            # selection.engage_ack_required: false (retreat-shaped completions
            # contain no engagement verb) — see _engage_ack_required.
            if (r.get("family") == "combat" and not _drill_engaged(records)
                    and _engage_ack_required(r["episode"])):
                reasons["no_engagement"] += 1
                print(f"drills: {sid} r{r.get('rollout')}: completion without "
                      f"an engine engagement (incidental/reflex kill) — "
                      f"dropped", file=sys.stderr)
                continue
            klass = pending_class[id(r)]
            marks: list[str] = []
            if klass == "recovery?":
                marks = [m for m in _drill_setbacks(records) if m in markers_enabled]
                if not marks:
                    # Past the efficient budget with nothing going wrong is
                    # just slow — the recovery class exists for trajectories
                    # the world knocked off-script, not for meandering.
                    reasons["no_setback"] += 1
                    continue
                klass = "recovery"
            # Dedup within the kit variant: the same call-name sequence under
            # a different kit is a different solution and both stay.
            vkey = _drill_variant_key(r)
            seq = (vkey, _drill_call_names(records))
            if seq in seen_seqs:
                reasons["dedup"] += 1
                continue
            seen_seqs.add(seq)
            # seed_level rides along (registry v9 seed ladder) so a later cut
            # by scaffold strength needs no re-run; rows from
            # pre-v9 runners carry no field and read as level 0 (unseeded).
            selected_as[os.path.abspath(r["episode"])] = \
                {"class": klass, "setbacks": marks,
                 "seed_level": r.get("seed_level", 0)}
            kept.append(r)

        # -- per-stage cap, round-robin across variants --------------------------
        if len(kept) > max_per_stage:
            groups: dict[str, list[dict]] = {}
            for r in kept:  # kept is already lowest-turns-first within itself
                groups.setdefault(_drill_variant_key(r), []).append(r)
            capped: list[dict] = []
            while len(capped) < max_per_stage:
                took = False
                for vkey in sorted(groups):
                    if groups[vkey] and len(capped) < max_per_stage:
                        capped.append(groups[vkey].pop(0))
                        took = True
                if not took:
                    break
            over = [r for r in kept if r not in capped]
            reasons["per_stage_cap"] = len(over)
            print(f"drills: {sid}: per-stage cap {max_per_stage} trims "
                  f"{len(over)} trajectory(ies) round-robin across variants, "
                  f"turns {[r['turns'] for r in over]}", file=sys.stderr)
            for r in over:
                selected_as.pop(os.path.abspath(r["episode"]), None)
            kept = capped

        stats["selected"] = len(kept)
        by_class: dict[str, int] = {}
        by_variant: dict[str, int] = {}
        for r in kept:
            info = selected_as.get(os.path.abspath(r["episode"])) or {}
            by_class[info.get("class", "?")] = by_class.get(info.get("class", "?"), 0) + 1
            v = _drill_variant_key(r)
            by_variant[v] = by_variant.get(v, 0) + 1
        stats["selected_by_class"] = by_class
        stats["selected_by_variant"] = by_variant
        selected_all.extend(kept)
        stages_meta.append(stats)

    return selected_all, {"k_eff": k_eff, "k_rec": k_rec,
                          "setback_markers": sorted(markers_enabled),
                          "max_per_stage": max_per_stage,
                          "stages": stages_meta, "selected_as": selected_as}


def scrub_drills(selected: list[dict]) -> None:
    """The §7 scrub preflight: every selected drill episode goes through
    train/audit_drill.py's importable API (which renders with THIS builder's own
    build_from_episodes — one renderer, never two) before anything trains. Any
    DIRTY episode fails the build with the auditor's report: quarantine is a
    human decision (train/audit_drill.py --quarantine), never a silent skip."""
    if not selected:
        return
    import audit_drill  # deferred: audit_drill imports this module back (renderer reuse)
    denylist = audit_drill.build_denylist(
        audit_drill.load_stage_ids(audit_drill.DEFAULT_STAGES_FILE))
    bad: list = []
    for r in selected:
        v = audit_drill.audit_episode(r["episode"], denylist)
        if v.status in ("dirty", "error"):
            bad.append(v)
    if bad:
        lines = []
        for v in bad:
            if v.status == "error":
                lines.append(f"{os.path.basename(v.path)}: ERROR — {v.reason}")
            for h in v.hits:
                lines.append(f"{os.path.basename(v.path)} [{h.where}] "
                             f"{h.pattern} | {h.context}")
        raise DrillSelectionError(
            "drill scrub audit failed (STAGE_PLAN.md §7) — a stage leaked into "
            "prompt-visible text; fix the stage or quarantine by hand "
            "(train/audit_drill.py --quarantine), never train it:\n    "
            + "\n    ".join(lines))


def build_from_drills(rows: list[dict], system_prompt: str, min_score: float,
                      min_epoch: int = DEFAULT_EPISODE_MIN_EPOCH,
                      keep_error_context: bool = True,
                      thinks: dict | None = None,
                      harness_min_built: int = DEFAULT_HARNESS_MIN_BUILT,
                      k_eff: float | None = None,
                      max_per_stage: int | None = None,
                      ) -> tuple[list[Example], dict[str, int], dict]:
    """Select (select_drills), scrub (scrub_drills), then render the surviving
    drill episodes through build_from_episodes ITSELF on a tempdir of symlinks —
    the same gates, turn filters, and message assembly as live episodes, because
    a drill trajectory must be indistinguishable from organic play (P1).

    Returns (examples, drops, meta): examples re-tagged source="drills" with
    {stage, rollout, drill_turns} provenance in meta (drill_turns feeds the
    frac-cap trim order); drops is the render's per-turn drop dict; meta is the
    MANIFEST `drills` block (selection stats per stage)."""
    gate = GateConfig.from_env(ACTIVE_TOOL_SURFACE, min_epoch=min_epoch,
                               harness_min_built=harness_min_built)
    selected, meta = select_drills(rows, gate, k_eff=k_eff,
                                   max_per_stage=max_per_stage)
    scrub_drills(selected)
    if not selected:
        return [], {}, meta

    import shutil
    import tempfile
    by_ep_id: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="drill-episodes-") as tmp:
        for r in selected:
            src = os.path.abspath(r["episode"])
            ep_id = _episode_id(src)
            if ep_id in by_ep_id:
                raise DrillSelectionError(
                    f"two selected rollouts share episode id {ep_id} "
                    f"({by_ep_id[ep_id]['episode']} vs {r['episode']}) — result "
                    f"rows must join distinct episodes; a bug, not data")
            by_ep_id[ep_id] = r
            dest = os.path.join(tmp, os.path.basename(src))
            try:
                os.symlink(src, dest)
            except OSError:
                shutil.copy2(src, dest)
        examples, drops = build_from_episodes(
            tmp, system_prompt, min_score, min_epoch,
            keep_error_context=keep_error_context, thinks=thinks,
            harness_min_built=harness_min_built)

    for ex in examples:
        r = by_ep_id.get(ex.ex_id)
        if r is None:  # cannot happen: the tempdir holds only selected episodes
            raise DrillSelectionError(f"rendered example {ex.ex_id} matches no "
                                      f"selected rollout")
        ex.source = "drills"
        sel = meta.get("selected_as", {}).get(os.path.abspath(r["episode"])) or {}
        ex.meta = {**ex.meta, "stage": r["stage_id"],
                   "rollout": r.get("rollout"), "drill_turns": r["turns"],
                   "selected_as": sel.get("class"),
                   "setbacks": sel.get("setbacks", [])}
    return examples, drops, meta


def apply_drill_frac_cap(examples: list[Example], stages_meta: list[dict],
                         max_frac: float | None = None
                         ) -> tuple[list[Example], dict]:
    """DRILL_MAX_FRAC: drills may be at most this fraction of the final example
    count — the goal is a player who lives in a world, not a drill champion (§8).
    Enforced by trimming whole drill trajectories, HIGHEST drill_turns first
    (the least efficient go first), never by trimming live data. main() calls
    this on the post-target-split, post-dedup example list — the closest thing
    to "the final example count" before the train/val split. Trims are logged
    and fed back into the per-stage frac_cap/selected counts (no silent caps)."""
    if max_frac is None:
        max_frac = _drill_env("DRILL_MAX_FRAC", DRILL_MAX_FRAC_DEFAULT, float)
    drills = [ex for ex in examples if ex.source == "drills"]
    others = len(examples) - len(drills)
    stats = {"max_frac": max_frac, "drill_examples": len(drills),
             "other_examples": others, "trimmed_examples": 0,
             "trimmed_trajectories": 0, "trimmed_trajectory_ids": []}
    if not drills:
        return examples, stats
    # D' <= max_frac * (others + D')  <=>  D' <= max_frac/(1-max_frac) * others
    if max_frac >= 1.0:
        allowed = len(drills)
    elif max_frac <= 0.0:
        allowed = 0
    else:
        allowed = int((max_frac * others) / (1.0 - max_frac))
    if len(drills) <= allowed:
        return examples, stats

    by_traj: dict[str, list[Example]] = {}
    for ex in drills:
        by_traj.setdefault(ex.ex_id, []).append(ex)
    order = sorted(by_traj, key=lambda eid: (
        -(by_traj[eid][0].meta.get("drill_turns") or 0), eid))
    doomed: set[str] = set()
    remaining = len(drills)
    for eid in order:
        if remaining <= allowed:
            break
        doomed.add(eid)
        remaining -= len(by_traj[eid])

    stats["trimmed_trajectories"] = len(doomed)
    stats["trimmed_examples"] = len(drills) - remaining
    stats["trimmed_trajectory_ids"] = sorted(doomed)
    per_stage: dict[str, int] = {}
    for eid in doomed:
        sid = by_traj[eid][0].meta.get("stage")
        per_stage[sid] = per_stage.get(sid, 0) + 1
    for st in stages_meta:
        n = per_stage.get(st["stage_id"], 0)
        if n:
            st["dropped_by_reason"]["frac_cap"] += n
            st["selected"] -= n
    print(f"drill frac cap: DRILL_MAX_FRAC={max_frac} trims "
          f"{stats['trimmed_trajectories']} trajectory(ies) / "
          f"{stats['trimmed_examples']} example(s), highest-turns first "
          f"({stats['trimmed_trajectory_ids']}); live data untouched "
          f"({others} example(s))")
    return [ex for ex in examples
            if not (ex.source == "drills" and ex.ex_id in doomed)], stats


# --------------------------------------------------------------------------------------
# Per-target-turn splitting (completion-only masking, builder side)
# --------------------------------------------------------------------------------------
def split_into_target_turns(examples: list[Example]
                            ) -> tuple[list[Example], dict[str, int]]:
    """Split every example into one example per target assistant message.

    The trainer's completion-only masking (train/collation.py) labels exactly the
    LAST message of an example, so the builder must guarantee every emitted example
    ENDS with its target assistant message. A multi-round example [system, obs,
    recall?, asst1, results1, asst2, results2, asst3] becomes three examples, each
    messages[:i+1] up to one assistant message — context is everything before it.
    Trailing non-assistant messages (the final round's tool results, which the model
    had not seen when it produced the target) are excluded from every example by
    construction. Single-target sources (knowledge_qa) pass through as one example.

    ex_id is preserved, so all targets of one episode/scenario stay on one side of
    the id-keyed split; meta gains {"target": k, "targets": n} for provenance.
    Examples with no assistant message at all cannot carry a target and are dropped
    (counted)."""
    out: list[Example] = []
    stats = {"examples_in": 0, "examples_out": 0, "multi_target_split": 0,
             "no_assistant_dropped": 0}
    for ex in examples:
        stats["examples_in"] += 1
        idxs = [i for i, m in enumerate(ex.messages)
                if m.get("role") == "assistant"]
        if not idxs:
            stats["no_assistant_dropped"] += 1
            continue
        if len(idxs) > 1:
            stats["multi_target_split"] += 1
        for k, i in enumerate(idxs):
            out.append(Example(ex_id=ex.ex_id, source=ex.source,
                               messages=ex.messages[:i + 1], score=ex.score,
                               meta={**ex.meta, "target": k,
                                     "targets": len(idxs)}))
        stats["examples_out"] += len(idxs)
    return out, stats


# --------------------------------------------------------------------------------------
# Dedup gate (exact-duplicate collapse)
# --------------------------------------------------------------------------------------
def _normalize_messages(messages: list) -> list:
    """Canonical content form of an example's messages (meta excluded by design).

    Tool-call ids are synthesized (_synth_id hashes the episode/scenario id into them),
    so two examples with IDENTICAL content but different provenance would never collide
    on a naive hash. Normalize: deep-copy the messages, renumber each assistant
    tool_calls[i].id to its 0-based sequence index within the example (as a string), and
    rewrite every tool message's tool_call_id through the same old->new mapping. Two
    passes so a tool message that references a call declared LATER (an ordering a future
    source like replays could emit) still normalizes; unknown ids are left as-is."""
    norm = copy.deepcopy(messages)
    # Pass 1: collect every assistant tool_call id in encounter order.
    id_map: dict = {}
    seq = 0
    for msg in norm:
        for tc in msg.get("tool_calls", []) or []:
            if tc.get("id") is not None and tc["id"] not in id_map:
                id_map[tc["id"]] = str(seq)
            seq += 1
    # Pass 2: rewrite tool_calls[].id and tool message tool_call_id through the map.
    seq = 0
    for msg in norm:
        for tc in msg.get("tool_calls", []) or []:
            tc["id"] = str(seq)
            seq += 1
        if msg.get("role") == "tool" and "tool_call_id" in msg:
            msg["tool_call_id"] = id_map.get(msg["tool_call_id"], msg["tool_call_id"])
    return norm


def _dedup_key(messages: list) -> str:
    """sha256 of the normalized message JSON — the exact-duplicate key."""
    raw = json.dumps(_normalize_messages(messages), sort_keys=True,
                     ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def dedup_examples(examples: list[Example]) -> tuple[list[Example], dict[str, int]]:
    """Drop exact-duplicate examples (same canonical message content per _dedup_key),
    keeping the FIRST occurrence in stable input order. Two copies of the same scenario
    file, or the same episode turn reaching the list twice, collapse to one example.
    Returns (kept, drops_by_source)."""
    seen: set[str] = set()
    kept: list[Example] = []
    drops: dict[str, int] = {}
    for ex in examples:
        key = _dedup_key(ex.messages)
        if key in seen:
            drops[ex.source] = drops.get(ex.source, 0) + 1
            continue
        seen.add(key)
        kept.append(ex)
    return kept, drops


# --------------------------------------------------------------------------------------
# Near-duplicate clustering (split-leakage guard, T10)
# --------------------------------------------------------------------------------------
# Exact-hash dedup catches byte-identical content only; a scenario variant one
# coordinate apart sails through and can land on the OTHER side of the id-keyed
# split — val then scores the model on a paraphrase of a training row. Minhash
# over word shingles finds those near-dups; their ex_ids are unioned and the
# split keys on the cluster representative, so near-dups always share a split
# bucket (grouped exactly like turns of one episode). Over-grouping merely
# coarsens the split; under-grouping leaks — the threshold errs toward grouping.
NEARDUP_NUM_HASHES = 64          # minhash signature length
NEARDUP_BAND_ROWS = 4            # 16 bands x 4 rows: candidate recall ~0.99 at J=0.7
NEARDUP_THRESHOLD = 0.7          # estimated Jaccard to union a candidate pair
_NEARDUP_SHINGLE_K = 5           # word-shingle width
_NEARDUP_MAX_SHINGLES = 512      # bottom-k cap keeps signatures O(1) per example
_MERSENNE61 = (1 << 61) - 1


def _shingle_hashes(messages: list) -> list[int]:
    """Deterministic 64-bit hashes of the example's word shingles, over the
    same normalized content the exact-dedup key uses (synthesized call ids
    normalized away). Bottom-k capped: the smallest `_NEARDUP_MAX_SHINGLES`
    survive, a min-wise sample that keeps Jaccard estimable.

    System messages are EXCLUDED: the persona prompt is identical by
    construction across every example, so it can only inflate Jaccard, never
    distinguish. With it included, a 26-id all-episode build chained into 2
    clusters (measured 18/325 cross-id pairs >= 0.7 vs 1/325 without) — the
    split degenerated to 2 keys and val came out empty."""
    raw = json.dumps(_normalize_messages(
        [m for m in messages if m.get("role") != "system"]),
        sort_keys=True, ensure_ascii=False)
    tokens = re.findall(r"[A-Za-z0-9_#-]+", raw)
    if not tokens:
        return []
    k = _NEARDUP_SHINGLE_K
    grams = ([" ".join(tokens)] if len(tokens) < k
             else [" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)])
    hashes = {int.from_bytes(hashlib.blake2b(g.encode("utf-8"),
                                             digest_size=8).digest(), "big")
              for g in grams}
    return sorted(hashes)[:_NEARDUP_MAX_SHINGLES]


def _minhash_params() -> list[tuple[int, int]]:
    import random
    rng = random.Random("emil-neardup-v1")  # fixed seed: signatures reproducible
    return [(rng.randrange(1, _MERSENNE61), rng.randrange(0, _MERSENNE61))
            for _ in range(NEARDUP_NUM_HASHES)]


def near_dup_clusters(examples: list[Example]
                      ) -> tuple[dict[str, str], dict]:
    """Union near-duplicate examples' ex_ids; return (key_map, stats).

    key_map maps every ex_id in a multi-id cluster to its representative (the
    lexicographically smallest member) — split_examples keys on it. stats land
    in the MANIFEST (`near_dup`)."""
    params = _minhash_params()
    sigs: list[tuple[str, tuple[int, ...]]] = []  # (ex_id, signature)
    for ex in examples:
        sh = _shingle_hashes(ex.messages)
        if not sh:
            continue
        sigs.append((ex.ex_id, tuple(
            min(((a * x + b) % _MERSENNE61) for x in sh) for a, b in params)))

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            # min-root so the representative is stable across input order
            lo, hi = sorted((rx, ry))
            parent[hi] = lo

    # LSH banding proposes candidates; the full-signature agreement fraction
    # (an unbiased Jaccard estimate) decides.
    checked: set[tuple[int, int]] = set()
    n_bands = NEARDUP_NUM_HASHES // NEARDUP_BAND_ROWS
    for band in range(n_bands):
        lo, hi = band * NEARDUP_BAND_ROWS, (band + 1) * NEARDUP_BAND_ROWS
        buckets: dict[tuple, list[int]] = {}
        for i, (_ex_id, sig) in enumerate(sigs):
            buckets.setdefault(sig[lo:hi], []).append(i)
        for members in buckets.values():
            for ai in range(len(members)):
                for bi in range(ai + 1, len(members)):
                    i, j = members[ai], members[bi]
                    if sigs[i][0] == sigs[j][0] or (i, j) in checked:
                        continue  # same episode/scenario id is already grouped
                    checked.add((i, j))
                    est = sum(a == b for a, b in zip(sigs[i][1], sigs[j][1])) \
                        / NEARDUP_NUM_HASHES
                    if est >= NEARDUP_THRESHOLD:
                        union(sigs[i][0], sigs[j][0])

    clusters: dict[str, set[str]] = {}
    for ex_id, _sig in sigs:
        clusters.setdefault(find(ex_id), set()).add(ex_id)
    multi = {rep: ids for rep, ids in clusters.items() if len(ids) > 1}
    key_map = {ex_id: rep for rep, ids in multi.items() for ex_id in ids}
    stats = {"threshold": NEARDUP_THRESHOLD,
             "num_hashes": NEARDUP_NUM_HASHES,
             "band_rows": NEARDUP_BAND_ROWS,
             "clusters": len(multi),
             "ids_in_clusters": sum(len(ids) for ids in multi.values()),
             "largest_cluster": max((len(ids) for ids in multi.values()),
                                    default=0)}
    return key_map, stats


# --------------------------------------------------------------------------------------
# Real-data floor (train-side episode repetition)
# --------------------------------------------------------------------------------------
# Curated scenarios now outnumber real episode turns; without a floor the adapter can
# drift toward scenario-only style. The floor repeats REAL (episode-sourced) train
# examples until they make up at least --real-floor of the train split. Each example
# may appear at most 2x total (the original + REAL_FLOOR_MAX_REPEATS copies): the old
# 10x cap multiplied memorization of individual turns (T13) — completion masking and
# per-source weighting are the balance levers, not repetition.
REAL_FLOOR_MAX_REPEATS = 1


def apply_real_floor(train: list[Example],
                     real_floor: float) -> tuple[list[Example], dict]:
    """Enforce a minimum fraction of episode-sourced examples in the TRAIN split by
    appending repeated copies round-robin. Runs AFTER the split, on train only — val is
    never touched — and a real_floor of 0 disables it entirely (the split itself is
    unchanged either way). Copies carry meta {"repeat": k} for auditing.

    Returns (train, stats); stats land in the MANIFEST (`real_floor_repetition`)
    so a checkpoint's repetition factor is auditable months later."""
    stats = {"floor": real_floor, "real_examples": 0, "repeats_added": 0,
             "max_copies_per_example": 1, "capped": False}
    if real_floor <= 0 or not train:
        return train, stats
    real = [ex for ex in train if ex.source == "episodes"]
    n_real, n_train = len(real), len(train)
    stats["real_examples"] = n_real
    if not real:
        print(f"real-data floor: 0 episode examples in train — floor {real_floor} "
              f"unreachable, 0 repeats added")
        return train, stats

    def frac(r: int) -> float:
        return (n_real + r) / (n_train + r)

    repeats: list[Example] = []
    cap = REAL_FLOOR_MAX_REPEATS * len(real)
    while frac(len(repeats)) < real_floor and len(repeats) < cap:
        i = len(repeats)
        src = real[i % len(real)]          # round-robin over the real examples
        k = i // len(real) + 1             # k-th repeat of this example
        repeats.append(Example(ex_id=src.ex_id, source=src.source,
                               messages=src.messages, score=src.score,
                               meta={"repeat": k}))
    stats["repeats_added"] = len(repeats)
    stats["max_copies_per_example"] = \
        1 + ((len(repeats) - 1) // len(real) + 1 if repeats else 0)
    stats["capped"] = bool(repeats and len(repeats) == cap
                           and frac(cap) < real_floor)
    capped = " [2x repetition cap hit]" if stats["capped"] else ""
    print(f"real-data floor: floor={real_floor} real={n_real}/{n_train} "
          f"(frac {frac(0):.3f}) -> repeats_added={len(repeats)}, final "
          f"{n_real + len(repeats)}/{n_train + len(repeats)} "
          f"(frac {frac(len(repeats)):.3f}){capped}")
    return train + repeats, stats


# --------------------------------------------------------------------------------------
# Deterministic split
# --------------------------------------------------------------------------------------
def split_examples(examples: list[Example], val_frac: float, seed: str,
                   key_map: dict[str, str] | None = None
                   ) -> tuple[list[Example], list[Example]]:
    """Deterministic split keyed by ex_id (episode/scenario id) so every turn from one
    episode lands entirely in train OR entirely in val — no leakage. `key_map`
    (near_dup_clusters) redirects near-duplicate ids to one cluster representative,
    so paraphrase variants share a split bucket the same way. Uses a stable hash
    (hashlib, NOT Python's salted hash()) so re-runs reproduce the exact same split."""
    train, val = [], []
    for ex in examples:
        key = (key_map or {}).get(ex.ex_id, ex.ex_id)
        h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
        bucket = int(h[:8], 16) / 0xFFFFFFFF  # in [0,1]
        (val if bucket < val_frac else train).append(ex)
    return train, val


# --------------------------------------------------------------------------------------
# IO helpers
# --------------------------------------------------------------------------------------
# Episode open/id are the shared module's (one definition — the sidecar keys
# depend on _episode_id matching episode_turns.episode_id exactly).
_open_episode = episode_turns.open_episode
_episode_id = episode_turns.episode_id


def _episode_glob(episodes_dir: str, pattern: str = "ep-*.jsonl") -> list[str]:
    """Episode files matching `pattern`, plus their rotated `.gz` counterparts.

    A `.gz` whose uncompressed twin still exists is SKIPPED: rotate_logs.sh's
    gzip removes the original only on success, so a surviving twin means the
    compression was interrupted (SIGKILL/power loss) and the `.gz` may be
    truncated — the uncompressed original is the complete copy, and keeping
    both would double-process one episode id anyway."""
    plain = glob.glob(os.path.join(episodes_dir, pattern))
    plain_set = set(plain)
    gz = [g for g in glob.glob(os.path.join(episodes_dir, pattern + ".gz"))
          if g[:-len(".gz")] not in plain_set]
    return plain + gz


# Tolerant JSONL read (also the shared module's; scenario/QA/converted files
# ride the same reader — a damaged file degrades to a warning + partial read).
_read_jsonl = episode_turns.read_records


def _read_scenario_objects(path: str):
    if path.endswith(".jsonl"):
        yield from _read_jsonl(path)
        return
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARN: {path}: unreadable scenario file ({exc})", file=sys.stderr)
        return
    if isinstance(data, list):
        yield from data
    elif isinstance(data, dict):
        yield data


def _synth_id(*parts) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return "call-" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def _write_jsonl(path: str, examples: list[Example]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # META IS A JSON STRING, not an object: HF datasets' JSON loader infers its arrow
    # schema from the first block of rows, so a meta struct whose keys/types vary by
    # source (url/bucket on qa rows, curation_tags on reviewed rows) fails the cast
    # and kills the trainer load (null-filling doesn't fix
    # it — an all-null key in block 1 gets arrow type `null` and a later string still
    # fails). A single string column always loads; consumers json.loads it. The
    # trainer reads only example["messages"].
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            meta = {"id": ex.ex_id, "source": ex.source,
                    "score": round(ex.score, 3), **ex.meta}
            rec = {"messages": ex.messages,
                   "meta": json.dumps(meta, ensure_ascii=False, sort_keys=True)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# Review-queue sampling + curation verdicts (T15)
# --------------------------------------------------------------------------------------
def review_sample(exs: list[Example], budget: int = 6000,
                  max_turns: int = 5) -> str:
    """Reviewer sample for one id: turns spread evenly across the id's
    examples — first, last, and evenly between — never just the head. A flail
    episode's repeated errors live in its LATER turns, which head-only
    sampling kept off the reviewer's desk entirely (T15). System messages are
    dropped from each pick (identical across picks; the rubric doesn't need
    the persona prompt five times)."""
    if len(exs) <= max_turns:
        picks = list(enumerate(exs))
    else:
        idxs = sorted({round(i * (len(exs) - 1) / (max_turns - 1))
                       for i in range(max_turns)})
        picks = [(i, exs[i]) for i in idxs]
    per = max(1, budget // len(picks))

    def _clip(text: str, cap: int) -> str:
        if len(text) <= cap:
            return text
        return text[:cap] + f"…[+{len(text) - cap} chars]"

    parts = []
    for i, ex in picks:
        msgs = [m for m in ex.messages if m.get("role") != "system"]
        # The assistant rows are the object under review — they must survive the
        # budget whole. Head-truncating the serialized pick fed the reviewer
        # nothing but the leading observation once obs_v2 pushed a single user
        # message past `per` (~2.8 KB/obs vs 1.2 KB/pick): a real completion was
        # dropped as "no assistant tool calls visible". Clip the non-assistant
        # bulk instead; assistant content gets a loose cap only so a chat wall
        # can't blow the sample.
        assistants = [m for m in msgs if m.get("role") == "assistant"]
        others = max(len(msgs) - len(assistants), 1)
        a_len = len(json.dumps(assistants, ensure_ascii=False, default=str))
        cap = max(120, (per - min(a_len, per // 2)) // others)
        rendered = []
        for m in msgs:
            m2 = dict(m)
            c = m2.get("content")
            if isinstance(c, str):
                m2["content"] = _clip(c, 1500 if m.get("role") == "assistant"
                                      else cap)
            rendered.append(m2)
        parts.append(f"[turn {i + 1}/{len(exs)}] "
                     + json.dumps(rendered, ensure_ascii=False, default=str))
    return "\n".join(parts)


def load_curation_verdicts(path: str) -> dict[str, dict]:
    """id -> verdict row. The curation file is append-only across review runs,
    so repeated identical verdicts are normal; a keep AND a drop for one id is
    corrupted review state and fails the build loudly — the old last-writer-
    wins load silently resolved it (T15)."""
    verdicts: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
                vid, verdict = v["id"], v["verdict"]
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{path}:{ln}: bad verdict line ({exc})") from exc
            prev = verdicts.get(vid)
            if prev is not None and prev["verdict"] != verdict:
                raise ValueError(
                    f"{path}:{ln}: conflicting verdicts for id {vid!r}: "
                    f"{prev['verdict']!r} vs {verdict!r}")
            verdicts[vid] = v
    return verdicts


# --------------------------------------------------------------------------------------
# Validation gate over ALL assembled examples (refuse to emit on any failure)
# --------------------------------------------------------------------------------------
def validate_all(examples: list[Example]) -> list[str]:
    errors: list[str] = []
    for ex in examples:
        for mi, msg in enumerate(ex.messages):
            for tc in msg.get("tool_calls", []) or []:
                try:
                    validate_tool_call(tc.get("name"), tc.get("arguments"),
                                       where=f"{ex.source}:{ex.ex_id}:msg{mi}")
                except ValidationError as exc:
                    errors.append(str(exc))
    return errors


# --------------------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------------------
def print_stats(train: list[Example], val: list[Example]) -> None:
    def summarize(name: str, rows: list[Example]) -> None:
        by_source: dict[str, int] = {}
        tool_uses: dict[str, int] = {}
        n_asst = 0
        for ex in rows:
            by_source[ex.source] = by_source.get(ex.source, 0) + 1
            for msg in ex.messages:
                for tc in msg.get("tool_calls", []) or []:
                    tool_uses[tc["name"]] = tool_uses.get(tc["name"], 0) + 1
                    n_asst += 1
        print(f"  {name}: {len(rows)} examples, {n_asst} tool calls")
        print(f"    by source: {dict(sorted(by_source.items()))}")
        print(f"    tool mix : {dict(sorted(tool_uses.items(), key=lambda kv: -kv[1]))}")

    print("=" * 70)
    print("SFT dataset stats")
    print("=" * 70)
    summarize("train", train)
    summarize("val  ", val)
    print("=" * 70)


# --------------------------------------------------------------------------------------
# Lineage manifest
# --------------------------------------------------------------------------------------
def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(args, train_path: str, val_path: str,
                   train: list[Example], val: list[Example],
                   drops: dict[str, dict],
                   floor_stats: dict | None = None,
                   near_dup: dict | None = None) -> dict:
    """Everything needed to say, months later, WHAT a checkpoint was trained on.

    dataset_id is derived purely from the emitted file contents, so rebuilding the
    same data (any path, any machine) yields the same id, and any content change —
    one row, one score — yields a new one."""
    import subprocess
    import time

    train_sha, val_sha = _sha256_file(train_path), _sha256_file(val_path)
    dataset_id = "ds-" + hashlib.sha256(
        (train_sha + val_sha).encode()).hexdigest()[:12]

    def by_source(rows: list[Example]) -> dict[str, int]:
        out: dict[str, int] = {}
        for ex in rows:
            out[ex.source] = out.get(ex.source, 0) + 1
        return dict(sorted(out.items()))

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def git(*cmd):
        try:
            return subprocess.run(["git", "-C", repo_root, *cmd],
                                  capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    builder_dirty = bool(git("status", "--porcelain"))
    manifest = {
        "dataset_id": dataset_id,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "builder_rev": git("rev-parse", "--short", "HEAD") or "unknown",
        "builder_dirty": builder_dirty,
        "tool_surface": ACTIVE_TOOL_SURFACE,
        "args": {
            "sources": args.sources, "min_score": args.min_score,
            "episode_min_epoch": args.episode_min_epoch,
            "harness_min_built": args.harness_min_built,
            "keep_error_context": args.keep_error_context,
            "val_frac": args.val_frac,
            "include_knowledge_qa": bool(args.include_knowledge_qa),
            "max_knowledge_qa": args.max_knowledge_qa,
            "max_converted": args.max_converted, "real_floor": args.real_floor,
            "split_seed": args.split_seed,
        },
        # D-qa (T12): knowledge-QA rows train a channel shape serve never
        # produces (bare-English user turn, tool-free assistant prose); the
        # corpus is RAG-first. The manifest states the cut explicitly so a
        # mix without qa rows reads as a decision, not a missing dir.
        "knowledge_qa": {
            "included": bool(args.include_knowledge_qa),
            "note": ("included via --include-knowledge-qa (experiment build)"
                     if args.include_knowledge_qa else
                     "cut from the default SFT mix (D-qa 2026-07-26); "
                     "the corpus stays in RAG"),
        },
        "files": {
            "train": {"sha256": train_sha, "examples": len(train)},
            "val": {"sha256": val_sha, "examples": len(val)},
        },
        "mix": {"train": by_source(train), "val": by_source(val)},
        "drops": drops,
    }
    if builder_dirty:
        # A dirty build's rev alone cannot reproduce it (a dirty dataset's
        # builder_rev plus uncommitted code means the rev can't rebuild that
        # data). The diff hash lets a future rebuild
        # at least VERIFY whether the same dirty state is present. Untracked
        # files stay uncovered — `git diff HEAD` does not see them.
        manifest["builder_diff_sha256"] = hashlib.sha256(
            git("diff", "HEAD").encode("utf-8")).hexdigest()
    if floor_stats is not None:
        manifest["real_floor_repetition"] = floor_stats
    if near_dup is not None:
        manifest["near_dup"] = near_dup
    return manifest


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def _fallback_think(m: dict) -> str:
    """Short grounded think for an assistant message with no distilled one.

    Composed ONLY from the message's own tool calls / content — never invents
    world facts (the v8 traces showed fabricated state is the failure mode we
    must not teach). One sentence, always closable by the template.
    """
    calls = m.get("tool_calls") or []
    if calls:
        parts = []
        for tc in calls[:2]:
            args = tc.get("arguments") or {}
            obj = args.get("item") or args.get("kind") or args.get("name") or ""
            cnt = args.get("count")
            bits = [str(b) for b in (tc.get("name"), cnt, obj) if b not in (None, "")]
            parts.append(" ".join(bits))
        s = ", then ".join(parts)
        extra = len(calls) - 2
        if extra > 0:
            s += f", then {extra} more"
        return f"Next: {s}."
    if str(m.get("content") or "").strip():
        return "I know this — answer directly."
    return "Nothing more needed this turn."


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes-dir", default=os.path.join(repo_root, "data", "episodes"))
    ap.add_argument("--scenarios-dir",
                    default=os.path.join(repo_root, "data", "datasets", "scenarios"))
    ap.add_argument("--replays-dir",
                    default=os.path.join(repo_root, "data", "datasets", "replays"))
    ap.add_argument("--qa-dir",
                    default=os.path.join(repo_root, "data", "datasets", "qa"),
                    help="knowledge Q/A pairs dir (*.jsonl of {question,answer,source,"
                         "bucket}); absent dir is quietly zero examples")
    ap.add_argument("--conv-dir",
                    default=os.path.join(repo_root, "data", "datasets", "converted"),
                    help="converted-corpora dir (**/*.jsonl already in the served "
                         "{messages,meta} format); absent dir is quietly zero examples")
    ap.add_argument("--out-dir", default=os.path.join(repo_root, "train", "data"))
    ap.add_argument("--min-score", type=float, default=1.0,
                    help="minimum per-turn progress score to keep an episode turn "
                         "(one successful high-value action = 1.0)")
    # npc-v1 regression fix: exclude the goto-only era by default. Env override:
    # EPISODE_MIN_EPOCH. Set to 0 to disable the cutoff and include ALL episodes.
    ap.add_argument("--episode-min-epoch", type=int,
                    default=int(os.environ.get("EPISODE_MIN_EPOCH",
                                               DEFAULT_EPISODE_MIN_EPOCH)),
                    help="drop episodes whose ep-<epoch>- filename stamp is below this "
                         "unix-second cutoff (default: first skill-body episode "
                         f"{DEFAULT_EPISODE_MIN_EPOCH}; 0 disables the cutoff)")
    # HARNESS FLOOR: an episode records a model AND a harness. Below this floor the
    # tool results in the recording are things the current harness no longer says —
    # notably the turn-outliving `repeated_call` breaker and the wood-not-station
    # crafting table, both since fixed. Env override: HARNESS_MIN_BUILT; 0
    # disables. See train/episode_gate.py for when to raise it.
    ap.add_argument("--harness-min-built", type=int,
                    default=int(os.environ.get("HARNESS_MIN_BUILT",
                                               DEFAULT_HARNESS_MIN_BUILT)),
                    help="drop episodes whose session config.bot_built (the unix second "
                         "the recording binary was compiled) is below this, or missing "
                         f"entirely (default: {DEFAULT_HARNESS_MIN_BUILT}, the first run "
                         "after the death-spiral fixes; 0 disables the floor)")
    # round-3 (bootstrap-from-base): retain errored (action,result) pairs inside a
    # QUALIFYING turn so the example teaches error -> corrected call -> success. On by
    # default; env KEEP_ERROR_CONTEXT=0 (or --no-keep-error-context) reverts to the legacy
    # success-only rendering. Note: argparse maps this to args.keep_error_context.
    ap.add_argument("--keep-error-context", dest="keep_error_context",
                    action="store_true", default=None,
                    help="retain errored (action,result) pairs within qualifying episode "
                         "turns so examples teach error->recovery (default: on)")
    ap.add_argument("--no-keep-error-context", dest="keep_error_context",
                    action="store_false",
                    help="revert to success-only rendering (legacy behavior)")
    # (--multicall/--no-multicall retired with the _merge_runs heuristic (T6):
    # multi-call rounds now come only from the episode's recorded `round` markers —
    # structural truth, not an opt-in rendering choice.)
    ap.add_argument("--thinks", default=None,
                    help="distilled-thinks sidecar (train/distill_thinks.py output); "
                         "default: train/data/thinks.jsonl when it exists. Attaches "
                         "short reasoning_content to episode assistant messages")
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="fraction of ids routed to the validation split")
    # D-qa (T12): knowledge-QA leaves the default mix — its system+question+
    # answer shape (bare-English user row, tool-free assistant prose) is a
    # channel the serve loop never produces, and the corpus is RAG-first.
    ap.add_argument("--include-knowledge-qa", action="store_true", default=False,
                    help="EXPERIMENT opt-in: put knowledge-Q/A rows back into the "
                         "SFT mix (cut by default — D-qa; the corpus stays in RAG)")
    ap.add_argument("--max-knowledge-qa", type=int, default=2000,
                    help="cap on knowledge-Q/A examples when --include-knowledge-qa "
                         "is set, taken stratified round-robin across `bucket` "
                         "values so no topic swamps the mix")
    ap.add_argument("--max-converted", type=int, default=4000,
                    help="cap on converted-corpus examples (deterministic take in "
                         "sorted-path/line order)")
    ap.add_argument("--real-floor", type=float, default=0.15,
                    help="minimum fraction of real (episode-sourced) examples in the "
                         "TRAIN split, enforced after the split by repeating episode "
                         "examples round-robin (each example appears at most "
                         f"{REAL_FLOOR_MAX_REPEATS + 1}x total: the original + "
                         f"{REAL_FLOOR_MAX_REPEATS} repeat(s); 0 disables; val is "
                         "never touched)")
    ap.add_argument("--split-seed", default="emil-sft-v1",
                    help="stable seed string for the deterministic id-keyed split")
    # ABLATION KNOB: restrict the build to a subset of sources so that per-source
    # checkpoints can be trained and benched against each other. Tokens are the five
    # top-level buckets (episodes, scenarios, replays, knowledge_qa, converted) or a
    # converted corpus's own meta.source name (andy4 was one, before its deletion —
    # see data/ingest/STAGED.md §5). The id-keyed split is
    # untouched by filtering: every surviving example lands in the same train/val
    # half it would in the full build, so ablation scores stay comparable.
    ap.add_argument("--sources", default="all",
                    help="comma-separated source subset for ablation builds "
                         "(default: all). e.g. --sources scenarios,episodes")
    # CURATION VERDICTS: reviewed keep/drop decisions keyed by example id
    # (episode id / scenario id / qa-… / conv-… — the same id written to each row's
    # meta.id). Lines: {"id","verdict":"keep"|"drop","tags":[...],"reason":...}.
    # drop removes ALL rows with that id (id-level, so the split stays untouched);
    # tags are merged into the row meta as curation_tags. Absent file = no curation.
    ap.add_argument("--curation", default=None,
                    help="reviewed-verdicts JSONL (id/verdict/tags); drop verdicts "
                         "remove the example, tags land in meta.curation_tags")
    # REVIEW QUEUE: the pipeline half of curation. Writes every assembled example
    # id NOT covered by the --curation file (with a content sample) so
    # train/review_dataset.py can pass them to a reviewer model and append fresh
    # verdicts. The build itself proceeds normally — prepare_data.sh rebuilds
    # after the queue is reviewed.
    ap.add_argument("--emit-review-queue", default=None,
                    help="write unreviewed example ids (id/source/sample) to this "
                         "JSONL for train/review_dataset.py, then continue the build")
    args = ap.parse_args()

    # Resolve keep_error_context: an explicit flag wins; otherwise env KEEP_ERROR_CONTEXT
    # (default 1). "0"/"false"/"no"/"off" (any case) disable it.
    if args.keep_error_context is None:
        env = os.environ.get("KEEP_ERROR_CONTEXT", "1").strip().lower()
        args.keep_error_context = env not in ("0", "false", "no", "off", "")

    system_prompt = get_system_prompt(args.episodes_dir)

    thinks: dict = {}
    thinks_path = args.thinks or os.path.join(repo_root, "train", "data", "thinks.jsonl")
    if os.path.exists(thinks_path):
        with open(thinks_path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    thinks[(row["ep_id"], row["turn"])] = row["think"]
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"thinks sidecar: {len(thinks)} distilled thinks from {thinks_path}")

    scenario_thinks: dict = {}
    scn_thinks_path = os.path.join(repo_root, "train", "data", "scenario_thinks.jsonl")
    if os.path.exists(scn_thinks_path):
        with open(scn_thinks_path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    scenario_thinks[row["scn_id"]] = row["think"]
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"scenario thinks sidecar: {len(scenario_thinks)} from {scn_thinks_path}")

    # DRILL SELECTION: resolve the result rows FIRST, so the
    # normal episodes dir can defer its result-carrying drills to the selection
    # path — and so an admissible drill with NO row fails before anything renders.
    drill_rows: list | None = None
    drill_files: list[str] = []
    drill_skip: frozenset = frozenset()
    try:
        spec = drill_results_spec()
        if spec:
            drill_files = resolve_drill_results(spec)
            drill_rows = load_drill_results(drill_files)
            drill_gate = GateConfig.from_env(
                ACTIVE_TOOL_SURFACE, min_epoch=args.episode_min_epoch,
                harness_min_built=args.harness_min_built)
            drill_skip = drill_skip_ids(args.episodes_dir, drill_rows, drill_gate)
    except DrillSelectionError as exc:
        print("ERROR: drill selection failed; refusing to emit.", file=sys.stderr)
        print("  - " + str(exc), file=sys.stderr)
        return 1

    try:
        episodes, ep_drops = build_from_episodes(
            args.episodes_dir, system_prompt, args.min_score, args.episode_min_epoch,
            keep_error_context=args.keep_error_context, thinks=thinks,
            harness_min_built=args.harness_min_built, skip_ids=drill_skip)
        scenarios, scn_drops = build_from_scenarios(args.scenarios_dir, system_prompt,
                                                    scenario_thinks=scenario_thinks)
        replays = build_from_replays(args.replays_dir, system_prompt)
    except ObsSchemaError as exc:
        # Observation-schema gate — the obs-side sibling of the tool-name gate below.
        print("ERROR: observation schema gate failed; refusing to emit.", file=sys.stderr)
        print("  - " + str(exc), file=sys.stderr)
        return 1
    if args.include_knowledge_qa:
        knowledge, qa_drops = build_from_knowledge_qa(args.qa_dir, system_prompt,
                                                      args.max_knowledge_qa)
    else:
        # D-qa (T12): the default mix carries zero bare-English user rows.
        knowledge, qa_drops = [], {}
        print("knowledge_qa: cut from the default mix (D-qa; "
              "--include-knowledge-qa is the experiment opt-in)")
    converted, conv_drops = build_from_converted(args.conv_dir, args.max_converted)

    # Source (f): drill episodes, selected against the runner's result rows.
    drills: list[Example] = []
    drill_drops: dict[str, int] = {}
    drill_meta: dict | None = None
    if drill_rows is not None:
        try:
            drills, drill_drops, drill_meta = build_from_drills(
                drill_rows, system_prompt, args.min_score, args.episode_min_epoch,
                keep_error_context=args.keep_error_context, thinks=thinks,
                harness_min_built=args.harness_min_built)
        except DrillSelectionError as exc:
            print("ERROR: drill selection failed; refusing to emit.",
                  file=sys.stderr)
            print("  - " + str(exc), file=sys.stderr)
            return 1
        drill_meta["results_files"] = drill_files
        for st in drill_meta["stages"]:
            par = " par=UNCALIBRATED" if st.get("par") == "uncalibrated" else ""
            # v1,2 = one spec_key whose rows span two registry_versions —
            # legal since B5, and printed so the mixing stays visible.
            vers = ",".join("?" if v is None else str(v)
                            for v in st.get("registry_versions") or [None])
            print(f"drills: {st['stage_id']} v{vers}: "
                  f"{st['selected']}/{st['rollouts_seen']} rollout(s) "
                  f"selected{par}; dropped "
                  + " ".join(f"{k}={v}" for k, v
                             in sorted(st["dropped_by_reason"].items())))

    # --sources ablation filter. A token keeps a whole bucket; for `converted` it may
    # also name an individual corpus (Example.source carries the corpus's own name).
    # Filtering happens BEFORE dedup/floor/split, but the split is id-keyed so the
    # surviving examples land in the same halves as in the full build.
    sources_filter = None
    if args.sources.strip().lower() not in ("", "all"):
        sources_filter = {t.strip() for t in args.sources.split(",") if t.strip()}
        if "knowledge_qa" in sources_filter and not args.include_knowledge_qa:
            print("ERROR: --sources knowledge_qa without --include-knowledge-qa: "
                  "knowledge-QA is cut from the default mix (D-qa).",
                  file=sys.stderr)
            return 1
        buckets = {"episodes": episodes, "scenarios": scenarios, "replays": replays,
                   "knowledge_qa": knowledge, "converted": converted,
                   "drills": drills}
        known = set(buckets) | {ex.source for ex in converted}
        unknown = sources_filter - known
        if unknown:
            print(f"ERROR: --sources token(s) match nothing: {sorted(unknown)} "
                  f"(known: {sorted(known)})", file=sys.stderr)
            return 1
        for bname in buckets:
            kept = buckets[bname] if bname in sources_filter else \
                [ex for ex in buckets[bname] if ex.source in sources_filter]
            print(f"sources filter: {bname} {len(buckets[bname])} -> {len(kept)}")
            buckets[bname] = kept
        episodes, scenarios, replays = (buckets["episodes"], buckets["scenarios"],
                                        buckets["replays"])
        knowledge, converted = buckets["knowledge_qa"], buckets["converted"]
        drills = buckets["drills"]

    all_examples = episodes + scenarios + replays + knowledge + converted + drills

    # Curation verdicts (reviewed keep/drop + tags), applied before dedup/split.
    # Conflicting verdicts for one id are an ERROR (T15), never last-writer-wins.
    curation_stats = None
    verdicts: dict[str, dict] = {}
    if args.curation:
        try:
            verdicts = load_curation_verdicts(args.curation)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    # Review queue: ids with no verdict yet, one line each with a content sample
    # for the reviewer model — turns spread across the id (review_sample), not
    # the episode head. Emitted BEFORE drops are applied so a re-run after
    # review sees full coverage and emits an empty queue (the pipeline's
    # convergence signal).
    if args.emit_review_queue:
        by_id: dict[str, list] = {}
        for ex in all_examples:
            by_id.setdefault(ex.ex_id, []).append(ex)
        pending = sorted(set(by_id) - set(verdicts))
        with open(args.emit_review_queue, "w", encoding="utf-8") as fh:
            for ex_id in pending:
                exs = by_id[ex_id]
                fh.write(json.dumps({"id": ex_id, "source": exs[0].source,
                                     "n_examples": len(exs),
                                     "sample": review_sample(exs)},
                                    ensure_ascii=False) + "\n")
        print(f"review queue: {len(pending)} unreviewed id(s) "
              f"-> {args.emit_review_queue}")

    if args.curation:
        kept, dropped_by_source = [], {}
        for ex in all_examples:
            v = verdicts.get(ex.ex_id)
            if v and v.get("verdict") == "drop":
                dropped_by_source[ex.source] = dropped_by_source.get(ex.source, 0) + 1
                continue
            if v and v.get("tags"):
                ex.meta = {**ex.meta, "curation_tags": v["tags"]}
            kept.append(ex)
        covered = {ex.ex_id for ex in all_examples} & set(verdicts)
        curation_stats = {"file": os.path.basename(args.curation),
                          "sha256": _sha256_file(args.curation),
                          "verdicts": len(verdicts), "ids_matched": len(covered),
                          "examples_dropped": dict(sorted(dropped_by_source.items()))}
        print(f"curation: {len(verdicts)} verdicts, {len(covered)} ids matched, "
              f"dropped {sum(dropped_by_source.values())} example(s) "
              f"{curation_stats['examples_dropped']}")
        all_examples = kept

    # THINK COVERAGE GATE (the empty-think lobotomy fix — see
    # emil-empty-think-lobotomy): the Nemotron chat template renders any
    # assistant message WITHOUT reasoning_content as a literal empty
    # "<think></think>" — so every reasoning-less row silently became an
    # empty-think training target, which is what lobotomized v6/v7/v8
    # (destroyed think-closing AND replaced judgment with pattern-matching).
    # Every assistant message now gets a think: the distilled sidecar where
    # available, else a short grounded fallback composed from the message's
    # own tool calls. Emission REFUSES if any assistant message still lacks
    # one (checked again token-level by sft_lora.py's <think></think> tripwire).
    synth_count = 0
    for ex in all_examples:
        for m in ex.messages:
            if m.get("role") != "assistant":
                continue
            if str(m.get("reasoning_content") or "").strip():
                continue
            m["reasoning_content"] = _fallback_think(m)
            synth_count += 1
    print(f"think coverage: {synth_count} fallback think(s) synthesized "
          f"(distilled thinks take precedence)")
    missing = sum(1 for ex in all_examples for m in ex.messages
                  if m.get("role") == "assistant"
                  and not str(m.get("reasoning_content") or "").strip())
    if missing:
        print(f"ERROR: {missing} assistant message(s) still lack "
              f"reasoning_content — refusing to emit empty-think targets.",
              file=sys.stderr)
        return 1

    # PER-TARGET-TURN SPLIT: after the coverage gate (every target must carry its
    # think), before dedup (prefix examples of duplicate sources still collapse).
    # From here on, "example" means ONE target assistant message + its context.
    all_examples, target_split = split_into_target_turns(all_examples)
    print("target-turn split: "
          + " ".join(f"{k}={v}" for k, v in sorted(target_split.items())))

    # DEDUP GATE: collapse exact duplicates (same canonical message content, tool-call
    # ids normalized away) before the split, keeping the first occurrence in input order.
    all_examples, dup_drops = dedup_examples(all_examples)
    print(f"dedup: dropped {sum(dup_drops.values())} exact duplicate(s) "
          f"(by source: {dict(sorted(dup_drops.items()))}); "
          f"kept {len(all_examples)}", file=sys.stderr)

    # DRILL_MAX_FRAC (§8): enforced on the post-split, post-dedup example count —
    # the closest thing to "final" before the train/val split — by trimming whole
    # drill trajectories (highest-turns first), never live data.
    drill_frac_stats = None
    if drill_meta is not None:
        try:
            all_examples, drill_frac_stats = apply_drill_frac_cap(
                all_examples, drill_meta["stages"])
        except DrillSelectionError as exc:
            print("ERROR: drill selection failed; refusing to emit.",
                  file=sys.stderr)
            print("  - " + str(exc), file=sys.stderr)
            return 1

    print(f"assembled: episodes={len(episodes)} scenarios={len(scenarios)} "
          f"replays={len(replays)} knowledge_qa={len(knowledge)} "
          f"converted={len(converted)}"
          + (f" drills={len(drills)}" if drill_meta is not None else "")
          + f" total={len(all_examples)}")
    print(f"episode era cutoff: EPISODE_MIN_EPOCH={args.episode_min_epoch}")
    print(f"harness floor: HARNESS_MIN_BUILT={args.harness_min_built}")
    print(f"keep_error_context: {args.keep_error_context}")
    # every counter, dynamically — a counter that exists but never prints can't
    # be verified (diary_recall_turns was invisible here from 07-19 to 07-20)
    print("dropped (episodes): "
          + " ".join(f"{k}={v}" for k, v in sorted(ep_drops.items())))
    print("dropped (scenarios): "
          + " ".join(f"{k}={v}" for k, v in sorted(scn_drops.items())))
    print("dropped (knowledge_qa): "
          + " ".join(f"{k}={v}" for k, v in sorted(qa_drops.items())))
    print("dropped (converted): "
          + " ".join(f"{k}={v}" for k, v in sorted(conv_drops.items())))
    if drill_meta is not None:
        print("dropped (drills): "
              + " ".join(f"{k}={v}" for k, v in sorted(drill_drops.items())))
    if not all_examples:
        print("ERROR: no examples assembled — nothing to write.", file=sys.stderr)
        return 2

    # Refuse to emit if ANY tool call violates the bot/TOOLS.md contract.
    errors = validate_all(all_examples)
    if errors:
        print(f"ERROR: {len(errors)} tool-call validation failure(s); refusing to emit.",
              file=sys.stderr)
        for e in errors[:50]:
            print("  - " + e, file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more", file=sys.stderr)
        return 1

    # NEAR-DUP SPLIT GUARD (T10): union near-duplicate ex_ids so paraphrase
    # variants land on one side of the split (exact-dedup above only catches
    # byte-identical content).
    key_map, near_stats = near_dup_clusters(all_examples)
    print(f"near-dup: {near_stats['clusters']} cluster(s), "
          f"{near_stats['ids_in_clusters']} id(s) sharing split buckets, "
          f"largest {near_stats['largest_cluster']}")

    # DRILLS ALWAYS TRAIN: the val split measures held-out ORGANIC play; drill
    # trajectories are already selection-gated (select_drills) and their real
    # eval is bench v5 + the next rollout batch, not val loss. With ~6 drill
    # ids an id-hash split can strand most of a family in val (e.g. 3 of 4
    # recovery completions), leaving too few of that family to train.
    organic = [ex for ex in all_examples if ex.source != "drills"]
    drill_exs = [ex for ex in all_examples if ex.source == "drills"]
    # A drill's near-dup twin trains too: key_map spans ALL examples, but drills
    # bypass the split — so an organic example sharing a cluster with a drill
    # would otherwise land in val while its near-twin (the drill) trains, the
    # exact leakage the cluster keys exist to prevent. Pin those organics to
    # train BEFORE the split; everything else splits as before.
    drill_keys = {key_map.get(ex.ex_id, ex.ex_id) for ex in drill_exs}
    pinned = [ex for ex in organic
              if key_map.get(ex.ex_id, ex.ex_id) in drill_keys]
    if pinned:
        organic = [ex for ex in organic
                   if key_map.get(ex.ex_id, ex.ex_id) not in drill_keys]
        print(f"near-dup: {len(pinned)} organic example(s) share a cluster "
              f"with a drill -> pinned to train")
    train, val = split_examples(organic, args.val_frac, args.split_seed,
                                key_map=key_map)
    train += pinned + drill_exs
    # REAL-DATA FLOOR: train-side only, after the deterministic split (which is
    # untouched); val never sees a repeated copy.
    train, floor_stats = apply_real_floor(train, args.real_floor)
    print_stats(train, val)

    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")
    _write_jsonl(train_path, train)
    _write_jsonl(val_path, val)
    print(f"wrote {len(train)} -> {train_path}")
    print(f"wrote {len(val)} -> {val_path}")

    # LINEAGE MANIFEST — "backtrack what data actually helped" starts here. The
    # dataset_id (content hash of both splits) is the join key that travels
    # dataset -> checkpoint (sft_lora.sh) -> merged/quantized model (lineage.json)
    # -> bench meta.json, so a scoreboard row can name its training mix.
    drops_all = {"episodes": ep_drops, "scenarios": scn_drops,
                 "knowledge_qa": dict(qa_drops),
                 "converted": dict(conv_drops), "dedup": dup_drops,
                 "target_split": target_split}
    if drill_meta is not None:
        drops_all["drills"] = dict(drill_drops)
    manifest = build_manifest(args, train_path, val_path, train, val, drops_all,
                              floor_stats=floor_stats, near_dup=near_stats)
    if curation_stats:
        manifest["curation"] = curation_stats
    if drill_meta is not None:
        # Drill provenance (§8): per stage_id, everything eval/attribution.py
        # needs to answer "did the combat drills move s-combat" — plus the
        # resolved knobs and the frac-cap trim, so no cap is silent.
        manifest["drills"] = {**drill_meta, "frac_cap": drill_frac_stats}
    manifest_path = os.path.join(args.out_dir, "MANIFEST.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    print(f"wrote manifest {manifest['dataset_id']} -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
