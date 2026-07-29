"""Shared message-list fixtures for the masking/padding/truncation tests.

The *_MARK words are single tokens under the stub tokenizer's word split and
survive real-tokenizer decode as substrings, so span assertions can name exactly
which region (system/obs/recall/results/target) a token came from.
"""

from __future__ import annotations

import build_dataset


def three_round_example() -> list:
    """A 3-round turn: system + obs + recall context, two context rounds
    (assistant tool_calls + tool results), then the target assistant message."""
    return [
        {"role": "system", "content": "You are Emil. SYSPROMPT_MARK"},
        {"role": "user",
         "content": '{"events":[],"you":{"pos":[1,2,3]}} OBS_MARK'},
        {"role": "user",
         "content": build_dataset.render_recall_block(
             [{"source": "diary", "text": "RECALL_MARK"}])},
        {"role": "assistant", "content": "", "reasoning_content": "CTXTHINK_ONE",
         "tool_calls": [{"id": "c0", "name": "craft",
                         "arguments": {"item": "OakPlanks", "count": 4}}]},
        {"role": "tool", "content": "RESULT_MARK_ONE ok", "tool_call_id": "c0"},
        {"role": "assistant", "content": "", "reasoning_content": "CTXTHINK_TWO",
         "tool_calls": [{"id": "c1", "name": "craft",
                         "arguments": {"item": "Stick", "count": 4}}]},
        {"role": "tool", "content": "RESULT_MARK_TWO ok", "tool_call_id": "c1"},
        {"role": "assistant", "content": "TARGETCONTENT_MARK",
         "reasoning_content": "TARGETTHINK_MARK next the pickaxe",
         "tool_calls": [{"id": "c2", "name": "end_turn", "arguments": {}}]},
    ]


CONTEXT_MARKS = ("SYSPROMPT_MARK", "OBS_MARK", "RECALL_MARK",
                 "RESULT_MARK_ONE", "RESULT_MARK_TWO")


def single_round_example() -> list:
    return [
        {"role": "system", "content": "You are Emil."},
        {"role": "user", "content": '{"events":[]} obsmini'},
        {"role": "assistant", "content": "", "reasoning_content": "quick think",
         "tool_calls": [{"id": "c0", "name": "end_turn", "arguments": {}}]},
    ]


# ---------------------------------------------------------------------------------
# Episode-row fixtures (docs/INTERFACES.md §2 shapes) for the T5/T6/T9 builder tests
# ---------------------------------------------------------------------------------
import json
import os

# Above build_dataset.DEFAULT_EPISODE_MIN_EPOCH, so fixtures pass the era cutoff
# without disabling it.
FIXTURE_EPOCH = 1784800000

# The harness build a fixture episode claims to have been recorded by. Tracks the
# floor rather than hardcoding a number, so raising DEFAULT_HARNESS_MIN_BUILT for a
# real harness change does not turn every builder fixture into a stale-harness drop.
FIXTURE_BOT_BUILT = build_dataset.DEFAULT_HARNESS_MIN_BUILT

FIXTURE_OBS = ('{"events":[],"hostile_mobs":[],"players_nearby":[],'
               '"recent_chat":[],"you":{"health":20.0,"holding":null,"hunger":20,'
               '"inventory":["OakLog x3"],"pos":[10.0,64.0,-4.0]}}')


def session_row(tool_surface="controls-1", top_level=False,
                bot_built=FIXTURE_BOT_BUILT, **extra) -> dict:
    """Episode `session` header. tool_surface rides inside `config` (pre-era-cut
    live shape) or top-level (post-cut, docs/INTERFACES.md §3); None omits it
    entirely (a genuine pre-stamp legacy recording). bot_built=None likewise omits
    the harness stamp — an episode from before the field existed, which the harness
    floor treats as ancient.

    `config` merges rather than replaces, so a caller passing config=... in extra
    keeps it alongside the stamps this helper sets."""
    row = {"kind": "session", "ts": FIXTURE_EPOCH, "npc": "Emil",
           "model": "test", "system_prompt": "You are Emil. TESTPROMPT",
           "sandboxed": False, "mc_port": 25565, "config": {}, **extra}
    config = dict(row.get("config") or {})
    if tool_surface is not None:
        if top_level:
            row["tool_surface"] = tool_surface
        else:
            config["tool_surface"] = tool_surface
    if bot_built is not None:
        config["bot_built"] = bot_built
    row["config"] = config
    return row


def write_episode(dir_path: str, rows: list, name: str | None = None) -> str:
    name = name or f"ep-{FIXTURE_EPOCH}-Emil.jsonl"
    path = os.path.join(dir_path, name)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
