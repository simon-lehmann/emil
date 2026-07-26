"""Stub tokenizer for span-math unit tests — no transformers required.

Emulates the two chat-template behaviors the completion-masking span math depends
on (train/collation.py), qwen/nemotron-style:

  * truncate_history_thinking — reasoning_content renders inside <think>...</think>
    ONLY for the final message of the list when it is an assistant message and no
    generation prompt is requested; every other assistant message collapses to a
    literal empty "<think></think>" (serve keeps no past reasoning either).
  * the generation prompt opens the assistant turn INCLUDING the think opener
    ("<|im_start|>assistant\\n<think>\\n"), so the labeled completion region starts
    inside the think.

Tokenization: the four special markers are single tokens; everything else splits on
whitespace. Both render boundaries used by encode_example end at a special marker or
newline, so tokens(prompt) is a strict prefix of tokens(full) — the same property
the real template must satisfy (and which encode_example hard-asserts).

pad_token deliberately equals eos (<|im_end|>) — the exact hazard T2 pins.
"""

from __future__ import annotations

import json
import re

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK = "<think>"
THINK_END = "</think>"
_SPECIALS = (IM_START, IM_END, THINK, THINK_END)
_SPLIT_RE = re.compile("(" + "|".join(re.escape(s) for s in _SPECIALS) + ")")


class StubTokenizer:
    def __init__(self):
        self._vocab: dict[str, int] = {}
        self.pad_token = IM_END  # pad == eos, the T2 hazard under test
        self.eos_token = IM_END

    @property
    def pad_token_id(self) -> int:
        return self.token_id(IM_END)

    def token_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    # -- chat template ---------------------------------------------------------------
    def _render_msg(self, m: dict, expand_think: bool) -> str:
        role = m.get("role")
        if role == "assistant":
            think = str(m.get("reasoning_content") or "")
            if expand_think and think.strip():
                body = f"{THINK}\n{think}{THINK_END}\n"
            else:
                body = f"{THINK}{THINK_END}\n"
            body += str(m.get("content") or "")
            for tc in m.get("tool_calls") or []:
                call = {"name": tc.get("name"), "arguments": tc.get("arguments")}
                body += f"\n<tool_call> {json.dumps(call, sort_keys=True)} </tool_call>"
        else:
            body = str(m.get("content") or "")
        return f"{IM_START}{role}\n{body}{IM_END}\n"

    def apply_chat_template(self, messages: list, tokenize: bool = False,
                            add_generation_prompt: bool = False,
                            tools: list | None = None, **_kw) -> str:
        assert not tokenize, "stub renders text only"
        last = len(messages) - 1
        parts = []
        if tools is not None:
            # T4: a tools= argument must CHANGE the rendered bytes (real templates
            # embed the tool specs in the prompt); a stub that swallowed the kwarg
            # would let a dropped tools block pass every render test.
            parts.append(f"{IM_START}tools\n"
                         f"{json.dumps(tools, sort_keys=True)}{IM_END}\n")
        for i, m in enumerate(messages):
            expand = (not add_generation_prompt and i == last
                      and m.get("role") == "assistant")
            parts.append(self._render_msg(m, expand))
        if add_generation_prompt:
            parts.append(f"{IM_START}assistant\n{THINK}\n")
        return "".join(parts)

    # -- tokenization ----------------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        toks: list[str] = []
        for seg in _SPLIT_RE.split(text):
            if seg in _SPECIALS:
                toks.append(seg)
            else:
                toks.extend(seg.split())
        return [self.token_id(t) for t in toks]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        assert add_special_tokens is False, \
            "span math must not let the tokenizer add its own specials"
        return {"input_ids": self.encode(text)}

    def decode_tokens(self, ids: list[int]) -> list[str]:
        rev = {v: k for k, v in self._vocab.items()}
        return [rev[i] for i in ids]
