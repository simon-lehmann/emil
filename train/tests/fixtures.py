"""Shared message-list fixtures for the masking/padding/truncation tests.

The *_MARK words are single tokens under the stub tokenizer's word split and
survive real-tokenizer decode as substrings, so span assertions can name exactly
which region (system/obs/recall/results/target) a token came from.
"""

from __future__ import annotations


def three_round_example() -> list:
    """A 3-round turn: system + obs + recall context, two context rounds
    (assistant tool_calls + tool results), then the target assistant message."""
    return [
        {"role": "system", "content": "You are Emil. SYSPROMPT_MARK"},
        {"role": "user",
         "content": '{"events":[],"you":{"pos":[1,2,3]}} OBS_MARK'},
        {"role": "user",
         "content": "## Retrieved context\n\n[diary]\nRECALL_MARK\n"},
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
