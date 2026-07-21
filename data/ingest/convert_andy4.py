#!/usr/bin/env python3
"""
convert_andy4.py — SCOPING converter: Andy-4 (Mindcraft) corpus -> emil served-format SFT.

Source: data/ingest/staged/andy4/Dataset-base-1.parquet — 47,437 ShareGPT conversations
(`conversations: list<struct<from,value>>`) where a Mindcraft bot receives observations
(persona system prompt + STATS/INVENTORY blocks + "SYSTEM:"/"Code output:" turns + player
chat) and emits `!command(...)` decisions over mineflayer. See STAGED.md §5 (Andy 1.0
license: credit @Sweaterdog before shipping a checkpoint trained on this).

This is a FEASIBILITY-PASS converter, not a complete one. Unit of admission is the whole
conversation: every executed `!command` across all its gpt turns must be in COMMAND_MAP
(and its args must translate), else the conversation is dropped and the first offending
command is counted. Mindcraft executes only the FIRST command per message ("Only use one
command in each response" — its own COMMAND DOCS), so the executed command of a gpt turn
is the first `!command` outside <think> blocks; trailing extra commands are ignored.

FORMAT DIFFERENCES vs the served emil format (deliberate, documented):
  * USER TURN IS PLAIN TEXT, NOT emil's observation JSON. Andy's context (STATS/
    INVENTORY/goal/memory/chat) cannot be honestly projected onto observe.rs fields
    (no hostile_mobs distances, no "Kind xN" casing ground truth, no events array), so
    we emit a COMPACT plain-text observation summary instead of fabricating obs JSON.
  * TOOL RESULTS are compacted Mindcraft "Code output" text, not emil's terse lowercase
    result register ("arrived" / "crafted 4x Stick ..."). Trainers mask loss on
    non-assistant turns, but the register difference sits in trained context.
  * The Andy persona bot name is rewritten to "Emil" in emitted text.
  * `!collectBlocks`/`!craftRecipe` counts are clamped to mine_block/craft ranges
    (1..16 / 1..64); `!smeltItem` names the smelt INPUT while emil `craft` names the
    OUTPUT, so a SMELT_OUTPUT table translates (unknown inputs drop the conversation).
  * `!goToPlayer(name, closeness)` (one-shot approach) -> `follow_player {name}` — emil's
    follow_player is also a one-shot approach (TOOLS.md §2), so this is close, but the
    closeness arg is dropped.

Tool-call validation is IMPORTED from train/build_dataset.py (validate_tool_call /
validate_all over the frozen bot/TOOLS.md vocabulary) — never duplicated here.

Usage:
  python3 data/ingest/convert_andy4.py --stats-only          # feasibility numbers only
  python3 data/ingest/convert_andy4.py                       # write batch-001.jsonl
  python3 data/ingest/convert_andy4.py --out /tmp/x.jsonl    # test run elsewhere
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "train"))
import build_dataset as bd  # noqa: E402  (validate_*, Example, message helpers)

DEFAULT_PARQUET = os.path.join(_HERE, "staged", "andy4", "Dataset-base-1.parquet")
DEFAULT_OUT = os.path.join(REPO_ROOT, "data", "datasets", "converted", "andy4",
                           "batch-001.jsonl")
ITEM_NAMES_PATH = os.path.join(_HERE, "item_names.json")

# --------------------------------------------------------------------------------------
# Canonical name sets (PrismarineJS minecraft-data snake_case, see item_names.json)
# --------------------------------------------------------------------------------------
with open(ITEM_NAMES_PATH, encoding="utf-8") as _fh:
    _NAMES = json.load(_fh)
ITEMS: frozenset = frozenset(_NAMES["items"])
BLOCKS: frozenset = frozenset(_NAMES["blocks"])
ENTITIES: frozenset = frozenset(_NAMES["entities"])
MINEABLE = ITEMS | BLOCKS  # collectBlocks targets are block kinds; be permissive on drops


def _fold(name: str) -> str:
    """Fold an Andy arg to minecraft-data snake_case (the bot normalizer's home form)."""
    return str(name).strip().strip("'\"").lower().replace(" ", "_")


# --------------------------------------------------------------------------------------
# Command parsing (Mindcraft syntax: !name or !name("arg", 1.2, ...); first cmd executes)
# --------------------------------------------------------------------------------------
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
CMD_RE = re.compile(r"!(\w+)(\([^)]*\))?")
_ARG_TOKEN_RE = re.compile(r'''"([^"]*)"|'([^']*)'|(-?\d+\.?\d*)|([A-Za-z_]\w*)''')


class MapError(Exception):
    """A command that COMMAND_MAP cannot translate cleanly. .reason is the drop counter."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def parse_args_str(argstr: str | None) -> list:
    """Parse the inside of a Mindcraft command's parens into python values."""
    if not argstr:
        return []
    inner = argstr[1:-1] if argstr.startswith("(") else argstr
    out = []
    for m in _ARG_TOKEN_RE.finditer(inner):
        dq, sq, num, bare = m.groups()
        if dq is not None:
            out.append(dq)
        elif sq is not None:
            out.append(sq)
        elif num is not None:
            out.append(float(num) if "." in num else int(num))
        else:
            out.append(bare)  # unquoted string arg (e.g. !equip(stone_pickaxe))
    return out


def executed_command(gpt_text: str) -> tuple[str, list] | None:
    """(name, args) of the FIRST command outside <think> blocks, or None (pure chat)."""
    text = THINK_RE.sub("", gpt_text)
    m = CMD_RE.search(text)
    if not m:
        return None
    return m.group(1), parse_args_str(m.group(2))


# --------------------------------------------------------------------------------------
# COMMAND_MAP — clean 1:1 mappings onto the frozen emil vocabulary ONLY.
# Verified against the corpus (real names: collectBlocks/craftRecipe/smeltItem/
# goToCoordinates/goToPlayer/followPlayer/attack/attackPlayer/equip/consume/stay —
# there is no !eat / !placeBlock / !goTo in executed position at meaningful volume)
# and against bot/TOOLS.md semantics. Deliberately NOT mapped:
#   searchForBlock/searchForEntity/nearbyBlocks/entities/inventory/stats/craftable/
#   getCraftingPlan — Mindcraft query commands; emil perceives passively (no tool).
#   newAction     — freeform JS codegen; no emil equivalent at all.
#   placeHere     — place_block has NO bare-item mode (targeted x/y/z or pillar
#                   under_self only, TOOLS.md); inventing coords would be fabrication.
#   moveAway      — goto needs absolute coords; direction would be fabricated.
#   startConversation/endConversation/givePlayer/putInChest/takeFromChest/viewChest/
#   discard/rememberHere/goToRememberedPlace/goal/setMode/stop/restart/searchWiki/
#   activate/stay(-1)/... — no emil tool covers them.
# --------------------------------------------------------------------------------------

# !smeltItem names the smelt INPUT; emil `craft` names the OUTPUT (grid+smelt unified,
# TOOLS.md §craft). Common survival smelts only; unknown inputs -> MapError.
SMELT_OUTPUT: dict[str, str] = {
    "raw_iron": "iron_ingot", "raw_copper": "copper_ingot", "raw_gold": "gold_ingot",
    "iron_ore": "iron_ingot", "gold_ore": "gold_ingot", "copper_ore": "copper_ingot",
    "ancient_debris": "netherite_scrap", "nether_gold_ore": "gold_ingot",
    "beef": "cooked_beef", "porkchop": "cooked_porkchop", "chicken": "cooked_chicken",
    "mutton": "cooked_mutton", "rabbit": "cooked_rabbit", "cod": "cooked_cod",
    "salmon": "cooked_salmon", "potato": "baked_potato", "kelp": "dried_kelp",
    "sand": "glass", "red_sand": "glass", "cobblestone": "stone",
    "stone": "smooth_stone", "netherrack": "nether_brick", "clay_ball": "brick",
    "clay": "terracotta", "cactus": "green_dye", "wet_sponge": "sponge",
}


def _as_count(val, default: int = 1) -> int:
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        raise MapError("args:bad_count")
    return n if n >= 1 else default


def _as_coord(val) -> int:
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        raise MapError("args:bad_coord")


def _as_name(args: list, what: str) -> str:
    if not args or not isinstance(args[0], (str, int, float)) or not str(args[0]).strip():
        raise MapError(f"args:missing_{what}")
    return str(args[0]).strip()


def _map_collect_blocks(args: list) -> tuple[str, dict]:
    kind = _fold(_as_name(args, "kind"))
    if kind not in MINEABLE:
        raise MapError("args:unknown_block_kind")
    count = min(_as_count(args[1]) if len(args) > 1 else 1, 16)  # mine_block cap
    return "mine_block", {"kind": kind, "count": count}


def _map_craft_recipe(args: list) -> tuple[str, dict]:
    item = _fold(_as_name(args, "item"))
    if item not in ITEMS:
        raise MapError("args:unknown_item")
    count = min(_as_count(args[1]) if len(args) > 1 else 1, 64)  # craft cap
    return "craft", {"item": item, "count": count}


def _map_smelt_item(args: list) -> tuple[str, dict]:
    src = _fold(_as_name(args, "item"))
    out = SMELT_OUTPUT.get(src)
    if out is None:
        raise MapError("args:smelt_unknown_input")
    count = min(_as_count(args[1]) if len(args) > 1 else 1, 64)
    return "craft", {"item": out, "count": count}


def _map_goto_coords(args: list) -> tuple[str, dict]:
    if len(args) < 3:
        raise MapError("args:missing_coords")
    x, y, z = (_as_coord(a) for a in args[:3])  # 4th Mindcraft arg (closeness) dropped
    return "goto", {"x": x, "y": y, "z": z}


def _map_go_to_player(args: list) -> tuple[str, dict]:
    return "follow_player", {"name": _as_name(args, "player")}  # closeness dropped


def _map_attack(args: list) -> tuple[str, dict]:
    kind = _fold(_as_name(args, "mob"))
    if kind not in ENTITIES:
        raise MapError("args:unknown_mob_kind")
    return "hunt_mob", {"kind": kind}


def _map_attack_player(args: list) -> tuple[str, dict]:
    return "hunt_player", {"name": _as_name(args, "player")}


def _map_equip(args: list) -> tuple[str, dict]:
    item = _fold(_as_name(args, "item"))
    if item not in ITEMS:
        raise MapError("args:unknown_item")
    return "equip", {"item": item}


def _map_consume(args: list) -> tuple[str, dict]:
    item = _fold(_as_name(args, "item"))
    if item not in ITEMS:
        raise MapError("args:unknown_item")
    return "eat", {"item": item}


def _map_stay(args: list) -> tuple[str, dict]:
    secs = args[0] if args else -1  # Mindcraft default: stay indefinitely
    try:
        secs = int(round(float(secs)))
    except (TypeError, ValueError):
        raise MapError("args:bad_seconds")
    if not 1 <= secs <= 60:  # wait range; -1 (indefinite) has no emil equivalent
        raise MapError("args:stay_out_of_range")
    return "wait", {"seconds": secs}


COMMAND_MAP = {
    "collectBlocks": _map_collect_blocks,
    "craftRecipe": _map_craft_recipe,
    "smeltItem": _map_smelt_item,
    "goToCoordinates": _map_goto_coords,
    "goToPlayer": _map_go_to_player,       # one-shot approach == follow_player
    "followPlayer": _map_go_to_player,     # continuous follow ~= follow_player
    "attack": _map_attack,
    "attackPlayer": _map_attack_player,
    "equip": _map_equip,
    "consume": _map_consume,
    "stay": _map_stay,
}


# --------------------------------------------------------------------------------------
# Andy context -> compact plain-text observation summary (the documented format gap)
# --------------------------------------------------------------------------------------
NAME_RE = re.compile(r"You are (?:a[n]? )?[\w\- ]*?(?:bot|player)? named (\w+)")
POS_RE = re.compile(r"Position: x: (-?[\d.]+), y: (-?[\d.]+), z: (-?[\d.]+)")
HEALTH_RE = re.compile(r"Health: ([\d.]+) / 20")
HUNGER_RE = re.compile(r"Hunger: ([\d.]+) / 20")
BIOME_RE = re.compile(r"Biome: (\w+)")
TIME_RE = re.compile(r"- Time: (\w+)")
GOAL_RE = re.compile(r'CURRENT ASSIGNED GOAL:\s*"([^"\n]{1,300})"')
MEMORY_RE = re.compile(r"Summarized memory:\s*'([^']{1,500})'")
INV_LINE_RE = re.compile(r"^- ([a-z_0-9]+): (\d+)$", re.M)
PLAYERS_RE = re.compile(r"Nearby (?:Human|Bot) Players: ([A-Za-z0-9_,. ]+)")
PLAYER_NAME_RE = re.compile(r"^[A-Za-z0-9_]{2,24}$")


def _context_blob(first_value: str) -> str:
    """First human message as clean text. 8,800 convs embed a serialized JSON message
    list ('[{"role":...}]'); parse it so \\n escapes become real newlines."""
    s = first_value.strip()
    if s.startswith("[{"):
        try:
            msgs = json.loads(s)
            if isinstance(msgs, list):
                return "\n".join(str(m.get("content", "")) for m in msgs
                                 if isinstance(m, dict))
        except (json.JSONDecodeError, ValueError):
            pass
    # Many raw values carry LITERAL backslash-n sequences (unparsed embedded JSON);
    # normalize them so the line-anchored regexes below see real newlines.
    return first_value.replace("\\n", "\n")


def _last(rx: re.Pattern, blob: str):
    hits = rx.findall(blob)
    return hits[-1] if hits else None


def render_user_obs(blob: str, recent: list[str], bot_name: str | None) -> str:
    """Compact plain-text observation summary. NOT emil obs JSON — see module docstring;
    fields we cannot derive are omitted, never fabricated."""
    lines = ["[observation]"]
    pos = _last(POS_RE, blob)
    hp, hu = _last(HEALTH_RE, blob), _last(HUNGER_RE, blob)
    biome, tim = _last(BIOME_RE, blob), _last(TIME_RE, blob)
    stat_bits = []
    if pos:
        stat_bits.append(f"pos ({int(float(pos[0]))},{int(float(pos[1]))},"
                         f"{int(float(pos[2]))})")
    if hp:
        stat_bits.append(f"health {hp}/20")
    if hu:
        stat_bits.append(f"hunger {hu}/20")
    if biome:
        stat_bits.append(f"biome {biome}")
    if tim:
        stat_bits.append(f"time {tim.lower()}")
    if stat_bits:
        lines.append("you: " + ", ".join(stat_bits))
    inv = INV_LINE_RE.findall(blob)
    if inv:
        shown = ", ".join(f"{k} x{v}" for k, v in inv[:12])
        more = f" (+{len(inv) - 12} more)" if len(inv) > 12 else ""
        lines.append("inventory: " + shown + more)
    players = PLAYERS_RE.findall(blob)
    names = sorted({p.strip().rstrip(".") for line in players for p in line.split(",")
                    if PLAYER_NAME_RE.match(p.strip().rstrip("."))
                    and p.strip().rstrip(".").lower() != "none"})
    if names:
        lines.append("players nearby: " + ", ".join(names[:8]))
    goal = _last(GOAL_RE, blob)
    if goal:
        lines.append("goal: " + goal)
    mem = _last(MEMORY_RE, blob)
    if mem:
        lines.append("memory: " + mem[:300])
    for r in recent[-3:]:
        r = re.sub(r"\s+", " ", r).strip()[:220]
        if r:
            lines.append("recent: " + r)
    text = "\n".join(lines)
    if bot_name:
        text = re.sub(rf"\b{re.escape(bot_name)}\b", "Emil", text)
    return text


def _is_system_text(human_value: str) -> bool:
    """True for system/code-output human turns (usable as tool results); False for
    player chat ('Name: msg') which would open a new user turn we don't render."""
    v = human_value.strip()
    if v.startswith("SYSTEM:") or v.lower().startswith("code output"):
        return True
    return not re.match(r"^[A-Za-z0-9_]{1,24}:", v)


# Mindcraft framework nags that appear as SYSTEM turns but are NOT world results —
# never carry them into a tool-result message (emil's serve loop has no such register).
_FRAMEWORK_NOISE = ("you are self-prompting",
                    "your next response must contain a command",
                    "hasn't responded in",
                    "respond with hello world",
                    "agent process restarted")


def _compact_result(text: str) -> str | None:
    """Compact a system/code-output turn into a tool-result string; None if the turn is
    Mindcraft framework chatter rather than a world result."""
    t = re.sub(r"^(SYSTEM:\s*)?(Code output:?\s*)?", "", text.strip())
    t = re.sub(r"\s+", " ", t).strip()
    low = t.lower()
    if any(p in low for p in _FRAMEWORK_NOISE):
        return None
    return t[:280] if t else None


# Mindcraft command name -> emil tool name, for rewriting command MENTIONS inside
# retained reasoning text (the model must never see `!goToCoordinates` as a callable).
_CMD_TOOL_NAME = {"collectBlocks": "mine_block", "craftRecipe": "craft",
                  "smeltItem": "craft", "goToCoordinates": "goto",
                  "goToPlayer": "follow_player", "followPlayer": "follow_player",
                  "attack": "hunt_mob", "attackPlayer": "hunt_player",
                  "equip": "equip", "consume": "eat", "stay": "wait"}


def _clip_sentence(text: str, cap: int) -> str:
    """Cap text, preferring the last sentence boundary over a mid-word cut."""
    if len(text) <= cap:
        return text
    cut = text[:cap]
    dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[:dot + 1] if dot > cap // 2 else cut


def _spoken_text(gpt_text: str, bot_name: str | None) -> tuple[str, str]:
    """(reasoning, chat): <think> content -> reasoning; remaining text minus ALL
    !commands -> spoken chat (Mindcraft speaks non-command text)."""
    thinks = THINK_RE.findall(gpt_text)  # full-match includes tags; strip below
    reasoning = " ".join(re.sub(r"</?think>", "", th).strip() for th in thinks).strip()
    # Command mentions in reasoning: rewrite mapped ones to the emil tool name, drop the
    # rest — Mindcraft syntax must not survive into trained assistant content.
    reasoning = CMD_RE.sub(lambda m: _CMD_TOOL_NAME.get(m.group(1), ""), reasoning)
    reasoning = re.sub(r"[ \t]+", " ", reasoning)
    spoken = CMD_RE.sub("", THINK_RE.sub("", gpt_text))
    spoken = re.sub(r"\s+", " ", spoken).strip(" \t\n.-")
    if bot_name:
        reasoning = re.sub(rf"\b{re.escape(bot_name)}\b", "Emil", reasoning)
        spoken = re.sub(rf"\b{re.escape(bot_name)}\b", "Emil", spoken)
    return _clip_sentence(reasoning, 600), _clip_sentence(spoken, 240)


def get_emil_system_prompt(episodes_dir: str) -> str:
    """Canonical system prompt, preferring an ep-*-Emil.jsonl(.gz) session record: the
    Andy persona is renamed to "Emil" in emitted text, so the prompt must name Emil too
    (bd.get_system_prompt takes the alphabetically-first episode, a 'Hunter' one).
    Reuses bd's glob/open helpers so a rotate_logs.sh-gzipped episode is read the same
    as a live one."""
    for path in sorted(bd._episode_glob(episodes_dir, "ep-*-Emil.jsonl")):
        try:
            records = bd._read_jsonl(path)
        # bd._read_jsonl swallows truncated-gz errors itself now; this catch
        # stays as a belt for direct IO failures (EOFError is NOT an OSError).
        except (OSError, EOFError):
            continue
        for rec in records:
            if rec.get("kind") == "session" and rec.get("system_prompt"):
                return rec["system_prompt"]
    return bd.get_system_prompt(episodes_dir)


# --------------------------------------------------------------------------------------
# Conversation -> Example
# --------------------------------------------------------------------------------------
MAX_ROUNDS = 6  # keep examples turn-sized; emil turns are a handful of rounds at most


def gate_conversation(conv: list[dict]) -> str | None:
    """Return a drop reason, or None if the conversation is cleanly mappable:
    every gpt turn's EXECUTED command is in COMMAND_MAP and its args translate."""
    if "Update your memory by summarizing" in conv[0]["value"]:
        return "task:memory-summarize"
    n_cmds = 0
    for m in conv:
        if m["from"] != "gpt":
            continue
        cmd = executed_command(m["value"])
        if cmd is None:
            continue
        name, args = cmd
        n_cmds += 1
        handler = COMMAND_MAP.get(name)
        if handler is None:
            return f"unmapped:{name}"
        try:
            handler(args)
        except MapError as exc:
            return f"{exc.reason}:{name}"
    if n_cmds == 0:
        return "no_tool_commands"
    return None


def convert_conversation(idx: int, conv: list[dict],
                         system_prompt: str) -> bd.Example | None:
    """Render one cleanly-mappable conversation into ONE served-format example:
    [system, user(plain-text obs summary), assistant(+tool_call), tool, ...].
    One tool call per assistant message (matching build_dataset's rendering); the
    Mindcraft spoken text becomes a `chat` call ('said it' result, TOOLS.md register);
    the next system/code-output human turn becomes the command's tool result ('ok'
    synthesized when the conversation ends first, as build_from_scenarios does).
    Returns None if no command-derived tool call lands inside the rendered window."""
    blob = _context_blob(conv[0]["value"])
    m_name = NAME_RE.search(blob)
    bot_name = m_name.group(1) if m_name else None

    g0 = next((i for i, m in enumerate(conv) if m["from"] == "gpt"), None)
    if g0 is None:
        return None
    recent = [m["value"] for m in conv[1:g0] if m["from"] == "human"]

    user_obs = render_user_obs(blob, recent, bot_name)
    if user_obs.count("\n") < 1:  # nothing parseable beyond the header: too thin to train
        return None

    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_obs}]
    n_cmd_calls = 0
    ci = 0
    j = g0
    rounds = 0
    while j < len(conv) and rounds < MAX_ROUNDS and conv[j]["from"] == "gpt":
        gpt_text = conv[j]["value"]
        reasoning, spoken = _spoken_text(gpt_text, bot_name)
        cmd = executed_command(gpt_text)

        # gather following human turns: system texts join into the result; player chat
        # (a new user input) ends the rendered window after this round.
        k = j + 1
        results: list[str] = []
        hit_chat = False
        while k < len(conv) and conv[k]["from"] == "human":
            if _is_system_text(conv[k]["value"]):
                compacted = _compact_result(conv[k]["value"])
                if compacted:  # framework nags filtered out, never a tool result
                    results.append(compacted)
                k += 1
            else:
                hit_chat = True
                break

        first_of_round = True
        if spoken and not bd._is_meta_notice(spoken):
            call_id = bd._synth_id("andy4", idx, ci)
            ci += 1
            msgs.append(bd._assistant_msg(reasoning if first_of_round else "",
                                          [bd._tool_call("chat", {"message": spoken},
                                                         call_id)]))
            msgs.append(bd._tool_msg("said it", call_id))
            first_of_round = False
        if cmd is not None:
            tool, arguments = COMMAND_MAP[cmd[0]](cmd[1])  # gate guarantees success
            call_id = bd._synth_id("andy4", idx, ci)
            ci += 1
            msgs.append(bd._assistant_msg(reasoning if first_of_round else "",
                                          [bd._tool_call(tool, arguments, call_id)]))
            msgs.append(bd._tool_msg("; ".join(results) if results else "ok", call_id))
            n_cmd_calls += 1
        rounds += 1
        if hit_chat:
            break
        j = k

    if n_cmd_calls == 0:  # chat-only window: below the batch-001 quality bar
        return None
    return bd.Example(ex_id=f"andy4-{idx}", source="andy4", messages=msgs, score=1.0,
                      meta={"orig_id": idx})


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output JSONL path (default: data/datasets/converted/andy4/"
                         "batch-001.jsonl)")
    ap.add_argument("--cap", type=int, default=500,
                    help="max examples to emit (batch-001 quality cap)")
    ap.add_argument("--episodes-dir",
                    default=os.path.join(REPO_ROOT, "data", "episodes"),
                    help="episodes dir for the canonical emil system prompt")
    ap.add_argument("--stats-only", action="store_true",
                    help="print feasibility stats; write nothing")
    args = ap.parse_args()

    import pyarrow.parquet as pq  # deferred: --help must work without pyarrow
    convs = pq.read_table(args.parquet).column("conversations").to_pylist()
    print(f"loaded {len(convs)} conversations from {args.parquet}")

    system_prompt = get_emil_system_prompt(args.episodes_dir)

    drops = collections.Counter()
    mappable: list[int] = []
    for i, conv in enumerate(convs):
        reason = gate_conversation(conv)
        if reason is None:
            mappable.append(i)
        else:
            drops[reason] += 1

    total = len(convs)
    print(f"cleanly mappable conversations: {len(mappable)}/{total} "
          f"({100 * len(mappable) / total:.1f}%)")
    print("drop reasons (top 25):")
    for k, v in drops.most_common(25):
        print(f"  {k:<44}{v}")

    if args.stats_only:
        return 0

    examples: list[bd.Example] = []
    n_window_empty = 0
    for i in mappable:
        ex = convert_conversation(i, convs[i], system_prompt)
        if ex is None:
            n_window_empty += 1
            continue
        examples.append(ex)
        if len(examples) >= args.cap:
            break
    examples, dup_drops = bd.dedup_examples(examples)

    # Validation gate: refuse to emit if ANY call violates the frozen vocabulary.
    errors = bd.validate_all(examples)
    if errors:
        print(f"ERROR: {len(errors)} validation failure(s); refusing to emit.",
              file=sys.stderr)
        for e in errors[:20]:
            print("  - " + e, file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tool_mix = collections.Counter()
    with open(args.out, "w", encoding="utf-8") as fh:
        for ex in examples:
            for msg in ex.messages:
                for tc in msg.get("tool_calls", []) or []:
                    tool_mix[tc["name"]] += 1
            rec = {"messages": ex.messages,
                   "meta": {"source": "andy4", "orig_id": ex.meta["orig_id"]}}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"emitted {len(examples)} examples -> {args.out}")
    print(f"  (chat-only windows skipped: {n_window_empty}; "
          f"exact dupes dropped: {sum(dup_drops.values())})")
    print(f"  tool mix: {dict(tool_mix.most_common())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
