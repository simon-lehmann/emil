#!/usr/bin/env python3
"""Anthropic Batch API driver for the scenario factory (Stream E, funnel stage 2+3a).

Consumes prompts.jsonl from sampler.py ({"card_id","leaf","prompt"} per line) and runs
the mass-generation leg of the funnel: submit -> poll -> gate-a. Everything before an
actual submit is free and offline; gate-a is the cheap mechanical gate (funnel 3a) that
runs before validate_scenarios.py and the LLM judge ever see a candidate.

Modes:
  submit  build one batch request per prompt, chunked into batches, write state.json.
          REFUSES to touch the network unless --confirm-spend is passed AND credentials
          (ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / an `ant auth login` profile) exist.
          --dry-run prints the first request JSON + the batch plan + cost, no network.
  poll    retrieve each batch until processing_status=="ended", then stream results
          matched by custom_id (never order): raw/<card_id>.txt + candidates.jsonl.
  gate-a  local mechanical gate over candidates.jsonl -> gated-a.jsonl + per-rule counts.
  cost    estimate spend for a prompts.jsonl (tokens ~= chars/4, Haiku 4.5 batch rates).

Usage:
  python3 generate.py cost   --prompts prompts.jsonl
  python3 generate.py submit --prompts prompts.jsonl --state state.json --dry-run
  python3 generate.py submit --prompts prompts.jsonl --state state.json --confirm-spend
  python3 generate.py poll   --state state.json --out-dir run1/
  python3 generate.py gate-a --candidates candidates.jsonl --out gated-a.jsonl

Stdlib only except the lazily-imported `anthropic` SDK (needed for real submit/poll,
never for --dry-run / cost / gate-a).
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
ITEM_NAMES = REPO_ROOT / "data" / "ingest" / "item_names.json"
SKILLS_RS = REPO_ROOT / "bot" / "src" / "skills.rs"

DEFAULT_MODEL = "claude-haiku-4-5"
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TEMPERATURE = 0.9
DEFAULT_BATCH_SIZE = 500  # requests per batch — far under the 100k/256MB API limits

# Kept short and byte-stable across every request: it sits first in the prompt prefix
# (tools -> system -> messages) so the cache_control breakpoint below it is coherent.
# The per-leaf rules/rubric/exemplars live in the user prompt (sampler renders them).
SHORT_SYSTEM = (
    "You write training scenarios for emil, a Minecraft survival NPC driven by tool "
    "calls. Output raw JSONL only: one complete JSON scenario object per line, no "
    "markdown fences, no commentary, no blank lines."
)

# Haiku 4.5 list price per MTok; Batch API is 50% off both directions.
PRICE_IN_PER_MTOK = 1.00
PRICE_OUT_PER_MTOK = 5.00
BATCH_DISCOUNT = 0.5
CHARS_PER_TOKEN = 4  # rough planning estimate; re-baseline with count_tokens if it matters

# The 11 keys the frozen scenario contract requires on `situation` (DESIGN.md).
SITUATION_KEYS = frozenset([
    "health", "hunger", "inventory", "holding", "position", "time_of_day",
    "nearby_blocks", "nearby_mobs", "items_on_ground", "recent_chat", "events",
])

# Fallback craft whitelist if bot/src/skills.rs cannot be parsed at runtime.
# DESIGN.md says regenerate from skills.rs — the regex path below does exactly that;
# this list is only the parachute and was transcribed from RECIPES on 2026-07-18.
CRAFT_WHITELIST_FALLBACK = frozenset([
    "OakPlanks", "Stick", "CraftingTable", "Torch", "Furnace", "Chest", "Bread",
    "Shield", "WoodenPickaxe", "StonePickaxe", "IronPickaxe", "WoodenAxe", "StoneAxe",
    "IronAxe", "WoodenSword", "StoneSword", "IronSword", "IronIngot", "CookedBeef",
    "CookedPorkchop",
])

# Fallback tool-arg schemas if train/build_dataset.py is not importable. Kept in
# lockstep with its TOOL_SCHEMAS (the frozen 12-tool contract from bot/TOOLS.md).
TOOL_SCHEMAS_FALLBACK = {
    "chat":          {"required": ["message"], "optional": [], "types": {"message": str}},
    "follow_player": {"required": ["name"], "optional": [], "types": {"name": str}},
    "wait":          {"required": ["seconds"], "optional": [],
                      "types": {"seconds": int}, "ranges": {"seconds": (1, 60)}},
    "hunt_player":   {"required": ["name"], "optional": [], "types": {"name": str}},
    "goto":          {"required": ["x", "y", "z"], "optional": ["allow_break"],
                      "types": {"x": int, "y": int, "z": int, "allow_break": bool}},
    "mine_block":    {"required": [], "optional": ["x", "y", "z", "kind", "count", "radius"],
                      "types": {"x": int, "y": int, "z": int, "kind": str,
                                "count": int, "radius": int},
                      "ranges": {"count": (1, 16), "radius": (1, 32)}},
    "place_block":   {"required": ["item"],
                      "optional": ["x", "y", "z", "under_self", "count"],
                      "types": {"item": str, "x": int, "y": int, "z": int,
                                "under_self": bool, "count": int},
                      "ranges": {"count": (1, 4)}},
    "craft":         {"required": ["item"], "optional": ["count"],
                      "types": {"item": str, "count": int}, "ranges": {"count": (1, 64)}},
    "equip":         {"required": [], "optional": ["item"], "types": {"item": str}},
    "eat":           {"required": [], "optional": ["item"], "types": {"item": str}},
    "hunt_mob":      {"required": ["kind"], "optional": ["radius"],
                      "types": {"kind": str, "radius": int}, "ranges": {"radius": (1, 32)}},
    "remember":      {"required": ["name", "body"], "optional": [],
                      "types": {"name": str, "body": str}},
}

COORD_RADIUS = 48       # max |delta| per axis between an action coordinate and position
GOTO_RADIUS = 512       # looser horizontal bound for goto (travel is legitimate)
COORD_TOLERANCE = 1     # slack when matching a coordinate against a compass derivation
DIRECTIONS = {"E": (1, 0, 0), "W": (-1, 0, 0), "S": (0, 0, 1), "N": (0, 0, -1),
              "U": (0, 1, 0), "D": (0, -1, 0)}


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def read_jsonl(path):
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            sys.exit(f"error: {path}:{i} is not valid JSON: {e}")
    return out


def load_state(path):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def save_state(path, state):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def has_credentials():
    """True if the SDK's zero-arg client would find something to authenticate with:
    an env key/token, or an `ant auth login` profile on disk."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    cfg = Path(os.environ.get("ANTHROPIC_CONFIG_DIR",
                              Path.home() / ".config" / "anthropic"))
    creds = cfg / "credentials"
    return creds.is_dir() and any(creds.glob("*.json"))


def build_request_dict(row, model, max_tokens, temperature):
    """The exact JSON shape of one Batch API request, as a plain dict (dry-run safe)."""
    return {
        "custom_id": row["card_id"],
        "params": {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": [{"type": "text", "text": SHORT_SYSTEM,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": row["prompt"]}],
        },
    }


def estimate_cost(rows, max_tokens, est_output_tokens):
    in_tok = sum((len(SHORT_SYSTEM) + len(r["prompt"])) / CHARS_PER_TOKEN for r in rows)
    out_tok = est_output_tokens * len(rows)
    out_tok_max = max_tokens * len(rows)
    rate_in = PRICE_IN_PER_MTOK * BATCH_DISCOUNT / 1e6
    rate_out = PRICE_OUT_PER_MTOK * BATCH_DISCOUNT / 1e6
    return {
        "requests": len(rows),
        "input_tokens": int(in_tok),
        "output_tokens_est": out_tok,
        "output_tokens_max": out_tok_max,
        "input_usd": in_tok * rate_in,
        "output_usd_est": out_tok * rate_out,
        "output_usd_max": out_tok_max * rate_out,
        "total_usd_est": in_tok * rate_in + out_tok * rate_out,
        "total_usd_max": in_tok * rate_in + out_tok_max * rate_out,
    }


def print_cost(c):
    print(f"requests:            {c['requests']}")
    print(f"input tokens (~):    {c['input_tokens']:,}  -> ${c['input_usd']:.2f} "
          f"(${PRICE_IN_PER_MTOK}/MTok x {BATCH_DISCOUNT} batch)")
    print(f"output tokens (est): {c['output_tokens_est']:,}  -> ${c['output_usd_est']:.2f} "
          f"(${PRICE_OUT_PER_MTOK}/MTok x {BATCH_DISCOUNT} batch)")
    print(f"output tokens (max): {c['output_tokens_max']:,}  -> ${c['output_usd_max']:.2f} "
          f"(every request hitting max_tokens)")
    print(f"TOTAL estimate:      ${c['total_usd_est']:.2f}   (worst case "
          f"${c['total_usd_max']:.2f})")
    print("note: tokens ~= chars/4; prompt-cache reads would only lower this")


# --------------------------------------------------------------------------------------
# submit
# --------------------------------------------------------------------------------------
def cmd_submit(args):
    rows = read_jsonl(args.prompts)
    if not rows:
        sys.exit("error: no prompts found")
    seen = set()
    for r in rows:
        if not all(k in r for k in ("card_id", "leaf", "prompt")):
            sys.exit(f"error: prompt row missing card_id/leaf/prompt: {list(r)}")
        if r["card_id"] in seen:
            sys.exit(f"error: duplicate card_id {r['card_id']!r} — custom_id must be unique")
        seen.add(r["card_id"])

    chunks = [rows[i:i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
    cost = estimate_cost(rows, args.max_tokens, args.est_output_tokens)

    if args.dry_run:
        print("== DRY RUN — no network calls ==")
        print("-- first request (full JSON) --")
        print(json.dumps(build_request_dict(rows[0], args.model, args.max_tokens,
                                            args.temperature), indent=2))
        print("-- batch plan --")
        print(f"{len(rows)} requests -> {len(chunks)} batch(es) of <= {args.batch_size} "
              f"(model {args.model}, max_tokens {args.max_tokens}, "
              f"temperature {args.temperature})")
        print("-- cost --")
        print_cost(cost)
        return 0

    # ---- hard spend gate: both conditions, or we never import the SDK ----
    if not args.confirm_spend:
        sys.exit(f"refusing to submit: pass --confirm-spend to spend real money "
                 f"(estimate ${cost['total_usd_est']:.2f}, worst case "
                 f"${cost['total_usd_max']:.2f}). Use --dry-run to preview.")
    if not has_credentials():
        sys.exit("refusing to submit: no credentials found (set ANTHROPIC_API_KEY / "
                 "ANTHROPIC_AUTH_TOKEN or run `ant auth login`).")

    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    state = load_state(args.state)
    state.setdefault("model", args.model)
    state.setdefault("prompts_file", str(args.prompts))
    state.setdefault("batches", [])
    state.setdefault("leaf_by_custom_id", {})
    for r in rows:
        state["leaf_by_custom_id"][r["card_id"]] = r["leaf"]
    done_chunks = {b["chunk_index"] for b in state["batches"]}

    client = anthropic.Anthropic()
    for ci, chunk in enumerate(chunks):
        if ci in done_chunks:
            print(f"chunk {ci}: already submitted as "
                  f"{next(b['batch_id'] for b in state['batches'] if b['chunk_index'] == ci)}"
                  f" — skipping (resume)")
            continue
        requests = [
            Request(
                custom_id=r["card_id"],
                params=MessageCreateParamsNonStreaming(
                    model=args.model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    system=[{"type": "text", "text": SHORT_SYSTEM,
                             "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": r["prompt"]}],
                ),
            )
            for r in chunk
        ]
        batch = client.messages.batches.create(requests=requests)
        state["batches"].append({
            "chunk_index": ci,
            "batch_id": batch.id,
            "custom_ids": [r["card_id"] for r in chunk],
            "processing_status": batch.processing_status,
            "results_written": False,
        })
        save_state(args.state, state)  # persist after every chunk for resumability
        print(f"chunk {ci}: submitted {len(chunk)} requests as {batch.id} "
              f"({batch.processing_status})")
    print(f"state -> {args.state} ({len(state['batches'])}/{len(chunks)} chunks submitted)")
    return 0


# --------------------------------------------------------------------------------------
# poll
# --------------------------------------------------------------------------------------
FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*$")


def parse_candidate_lines(text):
    """Model output -> (list of parsed dicts, n_parse_failures). One JSON object per
    non-empty line; markdown fence lines are stripped rather than counted as failures."""
    good, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line or FENCE_RE.match(line):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(obj, dict):
            good.append(obj)
        else:
            bad += 1
    return good, bad


def cmd_poll(args):
    state = load_state(args.state)
    if not state.get("batches"):
        sys.exit(f"error: no batches recorded in {args.state} — run submit first")

    import anthropic
    client = anthropic.Anthropic()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = out_dir / "candidates.jsonl"
    leaf_by_id = state.get("leaf_by_custom_id", {})

    pending = [b for b in state["batches"] if not b["results_written"]]
    if not pending:
        print("all batches already collected — nothing to do")
        return 0

    # 1) wait until every pending batch has ended
    while True:
        unfinished = 0
        for b in pending:
            if b.get("processing_status") == "ended":
                continue
            batch = client.messages.batches.retrieve(b["batch_id"])
            b["processing_status"] = batch.processing_status
            if batch.processing_status != "ended":
                unfinished += 1
                print(f"{b['batch_id']}: {batch.processing_status} "
                      f"(processing {batch.request_counts.processing}, "
                      f"succeeded {batch.request_counts.succeeded}, "
                      f"errored {batch.request_counts.errored})")
        save_state(args.state, state)
        if unfinished == 0:
            break
        if args.once:
            print(f"{unfinished} batch(es) still processing — re-run poll later (--once)")
            return 0
        time.sleep(args.interval)

    # 2) stream results, keyed strictly by custom_id (results arrive in ANY order)
    parse_failures = {}
    totals = {"succeeded": 0, "errored": 0, "canceled": 0, "expired": 0, "candidates": 0}
    with open(candidates_path, "a", encoding="utf-8") as cf:
        for b in pending:
            expected = set(b["custom_ids"])
            for result in client.messages.batches.results(b["batch_id"]):
                cid = result.custom_id
                if cid not in expected:
                    print(f"warn: {b['batch_id']} returned unknown custom_id {cid!r}")
                rtype = result.result.type
                totals[rtype] = totals.get(rtype, 0) + 1
                if rtype != "succeeded":
                    print(f"{cid}: {rtype}")
                    continue
                msg = result.result.message
                text = "".join(blk.text for blk in msg.content if blk.type == "text")
                (raw_dir / f"{cid}.txt").write_text(text, encoding="utf-8")
                cands, bad = parse_candidate_lines(text)
                if bad:
                    parse_failures[cid] = bad
                for cand in cands:
                    cand["card_id"] = cid
                    cand["leaf"] = leaf_by_id.get(cid, "")
                    cf.write(json.dumps(cand, sort_keys=True) + "\n")
                totals["candidates"] += len(cands)
            b["results_written"] = True
            save_state(args.state, state)
            print(f"{b['batch_id']}: results collected")

    state["parse_failures"] = {**state.get("parse_failures", {}), **parse_failures}
    save_state(args.state, state)

    print(f"\nresults: {totals['succeeded']} succeeded, {totals['errored']} errored, "
          f"{totals['canceled']} canceled, {totals['expired']} expired")
    print(f"candidates: {totals['candidates']} -> {candidates_path}")
    print(f"raw outputs -> {raw_dir}/<card_id>.txt")
    if parse_failures:
        print(f"parse failures ({sum(parse_failures.values())} lines across "
              f"{len(parse_failures)} cards):")
        for cid, n in sorted(parse_failures.items()):
            print(f"  {cid}: {n}")
    return 0


# --------------------------------------------------------------------------------------
# gate-a — mechanical gate (funnel stage 3a), fully local
# --------------------------------------------------------------------------------------
def load_validator():
    """Prefer the real frozen-contract validator from train/build_dataset.py; fall back
    to the local transcription if the import breaks."""
    try:
        sys.path.insert(0, str(REPO_ROOT / "train"))
        import build_dataset  # noqa: F401
        return ("build_dataset", build_dataset.validate_tool_call,
                build_dataset._normalize_args, build_dataset.ValidationError)
    except Exception as e:  # pragma: no cover — parachute path
        print(f"warn: train/build_dataset.py not importable ({e}); "
              f"using local schema fallback", file=sys.stderr)

        class ValidationError(Exception):
            pass

        def validate_tool_call(name, arguments, where):
            if name not in TOOL_SCHEMAS_FALLBACK:
                raise ValidationError(f"{where}: unknown tool name {name!r}")
            if not isinstance(arguments, dict):
                raise ValidationError(f"{where}: tool {name!r} arguments must be an object")
            schema = TOOL_SCHEMAS_FALLBACK[name]
            allowed = set(schema["required"]) | set(schema["optional"])
            for key in arguments:
                if key not in allowed:
                    raise ValidationError(f"{where}: tool {name!r} has unknown arg {key!r}")
            for key in schema["required"]:
                if key not in arguments:
                    raise ValidationError(f"{where}: tool {name!r} missing required "
                                          f"arg {key!r}")
            for key, want in schema.get("types", {}).items():
                if key in arguments and arguments[key] is not None:
                    val = arguments[key]
                    if want is int and isinstance(val, bool):
                        raise ValidationError(f"{where}: tool {name!r} arg {key!r} "
                                              f"should be int, got bool")
                    if not isinstance(val, want):
                        raise ValidationError(f"{where}: tool {name!r} arg {key!r} should "
                                              f"be {want.__name__}")
            for key, (lo, hi) in schema.get("ranges", {}).items():
                if key in arguments and arguments[key] is not None:
                    v = arguments[key]
                    if isinstance(v, (int, float)) and not (lo <= v <= hi):
                        raise ValidationError(f"{where}: tool {name!r} arg {key!r}={v} "
                                              f"out of range [{lo},{hi}]")

        def normalize_args(name, arguments):
            if not isinstance(arguments, dict):
                return arguments
            types = TOOL_SCHEMAS_FALLBACK.get(name, {}).get("types", {})
            out = {}
            for key, val in arguments.items():
                if (types.get(key) is int and isinstance(val, float)
                        and not isinstance(val, bool) and val.is_integer()):
                    val = int(val)
                out[key] = val
            return out

        return ("local-fallback", validate_tool_call, normalize_args, ValidationError)


def fold_name(name):
    """PascalCase/snake_case/mixed -> snake_case; same fold as schematic_to_buildplan.py
    (which mirrors bot/src/skills.rs fold_name)."""
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return re.sub(r"__+", "_", s).strip("_")


def load_name_allowlist():
    d = json.loads(ITEM_NAMES.read_text(encoding="utf-8"))
    return (set(d.get("items", [])) | set(d.get("blocks", []))
            | set(d.get("entities", [])) | set(d.get("placeable", [])))


def load_craft_whitelist():
    """Regenerate the craft whitelist from bot/src/skills.rs RECIPES at runtime
    (DESIGN.md: 'do not trust this prose'); hardcoded fallback if the parse fails."""
    try:
        src = SKILLS_RS.read_text(encoding="utf-8")
        table = src.split("const RECIPES", 1)[1].split("];", 1)[0]
        outputs = set(re.findall(r"output:\s*(?:I|ItemKind)::(\w+)", table))
        if outputs:
            return outputs, "skills.rs"
    except Exception:
        pass
    print("warn: could not parse RECIPES from bot/src/skills.rs; using hardcoded "
          "fallback whitelist", file=sys.stderr)
    return set(CRAFT_WHITELIST_FALLBACK), "fallback"


PERCEPT_RE = re.compile(r"^(\S+)(?:\s+x?\d+)?\s+([NSEWUD])(\d+)$")


def parse_percepts(situation):
    """nearby_blocks/nearby_mobs entries 'Kind DIR n' (items_on_ground 'Kind xN DIR n')
    -> list of (kind, derived (x,y,z)). Unparsable entries are skipped here; their kind
    token still goes through the name gate."""
    pos = situation.get("position", {})
    px, py, pz = pos.get("x"), pos.get("y"), pos.get("z")
    out = []
    if not all(isinstance(v, int) for v in (px, py, pz)):
        return out
    for key in ("nearby_blocks", "nearby_mobs"):
        for entry in situation.get(key) or []:
            if not isinstance(entry, str):
                continue
            m = PERCEPT_RE.match(entry.strip())
            if not m:
                continue
            kind, d, dist = m.group(1), m.group(2), int(m.group(3))
            dx, dy, dz = DIRECTIONS[d]
            out.append((kind, (px + dx * dist, py + dy * dist, pz + dz * dist)))
    return out


def collect_names(scenario):
    """Every item/block/mob name a scenario mentions, with a locator for messages."""
    sit = scenario.get("situation", {})
    names = []
    for k in (sit.get("inventory") or {}):
        names.append((k, "situation.inventory"))
    if sit.get("holding"):
        names.append((sit["holding"], "situation.holding"))
    for key in ("nearby_blocks", "nearby_mobs", "items_on_ground"):
        for entry in sit.get(key) or []:
            if isinstance(entry, str) and entry.strip():
                names.append((entry.split()[0], f"situation.{key}"))
    for i, act in enumerate(scenario.get("ideal_actions") or []):
        args = act.get("args") or {}
        for arg in ("item", "kind"):
            v = args.get(arg)
            if isinstance(v, str) and v:
                names.append((v, f"ideal_actions[{i}].{arg}"))
    return names


def _close(a, b, tol=COORD_TOLERANCE):
    return abs(a - b) <= tol


def check_coords(action, situation, percepts):
    """Returns (rule, message) on violation, else None.
    rule 'coords_radius':    an explicit x/y/z further than 48 from situation.position.
    rule 'coords_direction': coords that contradict the compass math of a matching
                             nearby entry (E=+x, W=-x, S=+z, N=-z, tolerance 1)."""
    args = action.get("args") or {}
    coords = {ax: args[ax] for ax in ("x", "y", "z")
              if isinstance(args.get(ax), int) and not isinstance(args.get(ax), bool)}
    if not coords:
        return None
    pos = situation.get("position", {})
    if not all(isinstance(pos.get(ax), int) for ax in ("x", "y", "z")):
        return ("coords_radius", "situation.position is not integer x/y/z")
    # goto is travel: descents (y) and cross-map trips are legitimate, so it gets a
    # loose horizontal bound and only a world-bounds check on y. Block-acting tools
    # (mine_block/place_block) stay tightly bounded — they target observed blocks.
    if action.get("tool") == "goto":
        for ax in ("x", "z"):
            if ax in coords and abs(coords[ax] - pos[ax]) > GOTO_RADIUS:
                return ("coords_radius",
                        f"goto {ax}={coords[ax]} is {abs(coords[ax] - pos[ax])} from "
                        f"position.{ax}={pos[ax]} (max {GOTO_RADIUS} for goto)")
        if "y" in coords and not (-64 <= coords["y"] <= 320):
            return ("coords_radius", f"goto y={coords['y']} outside world bounds [-64, 320]")
        return None
    for ax, v in coords.items():
        if abs(v - pos[ax]) > COORD_RADIUS:
            return ("coords_radius",
                    f"{action.get('tool')} {ax}={v} is {abs(v - pos[ax])} from "
                    f"position.{ax}={pos[ax]} (max {COORD_RADIUS})")

    def matches(derived):
        dx, dy, dz = derived
        return (_close(coords.get("x", dx), dx) and _close(coords.get("y", dy), dy)
                and _close(coords.get("z", dz), dz))

    tool = action.get("tool")
    if tool == "mine_block":
        # xyz-mode mines an observed block: the target must derive from some
        # nearby_blocks/nearby_mobs compass entry when any are parseable.
        if percepts and not any(matches(d) for _k, d in percepts):
            return ("coords_direction",
                    f"mine_block at {coords} matches no compass entry "
                    f"(derived: {[(k, d) for k, d in percepts]})")
    elif tool == "place_block":
        item = args.get("item")
        matching = [d for k, d in percepts if k == item]
        if matching and not any(matches(d) for d in matching):
            return ("coords_direction",
                    f"place_block {item} at {coords} contradicts the {item} "
                    f"compass entry (derived: {matching})")
    # goto: radius-only — a movement target need not be a percept.
    return None


def cmd_gate_a(args):
    validator_src, validate_tool_call, normalize_args, ValidationError = load_validator()
    allow = load_name_allowlist()
    craft_ok, craft_src = load_craft_whitelist()
    print(f"tool validator: {validator_src}; craft whitelist: {len(craft_ok)} outputs "
          f"from {craft_src}; name allowlist: {len(allow)} folded names")

    rules = ["shape", "situation_keys", "tool_call", "name_fold", "craft_whitelist",
             "coords_radius", "coords_direction"]
    rejects = {r: 0 for r in rules}
    kept = 0
    total = 0
    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as out:
        for n, cand in enumerate(read_jsonl(args.candidates), 1):
            total += 1
            where = f"line {n} ({cand.get('id', '?')})"
            fail = None  # (rule, message)

            # 1. shape: the frozen output contract's top-level structure
            sit = cand.get("situation")
            acts = cand.get("ideal_actions")
            if not isinstance(sit, dict) or not isinstance(acts, list) or not acts \
                    or not all(isinstance(a, dict) for a in acts):
                fail = ("shape", "missing/invalid situation or ideal_actions")

            # 2. situation keys exactly the 11 required
            if not fail:
                keys = set(sit)
                if keys != SITUATION_KEYS:
                    fail = ("situation_keys",
                            f"missing {sorted(SITUATION_KEYS - keys)}, "
                            f"extra {sorted(keys - SITUATION_KEYS)}")

            # 3. tools within the frozen 12 with schema-shaped args
            if not fail:
                for i, act in enumerate(acts):
                    name = act.get("tool")
                    try:
                        validate_tool_call(name, normalize_args(name, act.get("args", {})),
                                           f"{where} ideal_actions[{i}]")
                    except ValidationError as e:
                        fail = ("tool_call", str(e))
                        break

            # 4. every name folds against item_names.json
            if not fail:
                for nm, loc in collect_names(cand):
                    if fold_name(nm) not in allow:
                        fail = ("name_fold", f"{loc}: {nm!r} does not fold-resolve")
                        break

            # 5. craft outputs within the skills.rs RECIPES whitelist
            if not fail:
                for i, act in enumerate(acts):
                    if act.get("tool") == "craft":
                        item = (act.get("args") or {}).get("item")
                        if item not in craft_ok:
                            fail = ("craft_whitelist",
                                    f"ideal_actions[{i}]: craft {item!r} is not a known "
                                    f"recipe output")
                            break

            # 6. compass/coordinate consistency
            if not fail:
                percepts = parse_percepts(sit)
                for act in acts:
                    v = check_coords(act, sit, percepts)
                    if v:
                        fail = v
                        break

            if fail:
                rejects[fail[0]] += 1
                if args.verbose:
                    print(f"REJECT [{fail[0]}] {where}: {fail[1]}")
            else:
                out.write(json.dumps(cand, sort_keys=True) + "\n")
                kept += 1

    print(f"\ngate-a: {kept}/{total} kept -> {out_path}")
    print("rejections by rule:")
    for r in rules:
        print(f"  {r:16s} {rejects[r]}")
    return 0


# --------------------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------------------
def cmd_cost(args):
    rows = read_jsonl(args.prompts)
    print_cost(estimate_cost(rows, args.max_tokens, args.est_output_tokens))
    return 0


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_gen_flags(p):
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
        p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
        p.add_argument("--est-output-tokens", type=int, default=1600,
                       help="assumed output tokens per request for cost estimates")

    p = sub.add_parser("submit", help="build + submit batches (needs --confirm-spend)")
    p.add_argument("--prompts", required=True, help="prompts.jsonl from sampler.py")
    p.add_argument("--state", default="state.json")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--dry-run", action="store_true",
                   help="print first request + batch plan + cost; no network")
    p.add_argument("--confirm-spend", action="store_true",
                   help="required for a real submit — this spends money")
    add_gen_flags(p)
    p.set_defaults(fn=cmd_submit)

    p = sub.add_parser("poll", help="wait for batches, collect results by custom_id")
    p.add_argument("--state", default="state.json")
    p.add_argument("--out-dir", default=".", help="writes raw/ and candidates.jsonl here")
    p.add_argument("--interval", type=int, default=60, help="poll interval seconds")
    p.add_argument("--once", action="store_true", help="check once instead of blocking")
    p.set_defaults(fn=cmd_poll)

    p = sub.add_parser("gate-a", help="local mechanical gate over candidates.jsonl")
    p.add_argument("--candidates", required=True)
    p.add_argument("--out", default="gated-a.jsonl")
    p.add_argument("--verbose", action="store_true", help="print each rejection")
    p.set_defaults(fn=cmd_gate_a)

    p = sub.add_parser("cost", help="estimate spend for a prompts.jsonl")
    p.add_argument("--prompts", required=True)
    add_gen_flags(p)
    p.set_defaults(fn=cmd_cost)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
