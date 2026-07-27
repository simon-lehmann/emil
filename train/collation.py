#!/usr/bin/env python3
"""
collation.py — completion-only masking span math, truncation policy, and positional
padding for sft_lora.py (HARNESS_FIXPLAN §1: T1/T2/T3).

Pure Python on purpose: everything here is unit-testable with a stub tokenizer
(train/tests/stub_tokenizer.py) — no transformers/torch import. sft_lora.py wraps
pad_batch output in torch tensors; nothing else needs the heavy stack.

Tokenizer contract (satisfied by transformers tokenizers and the stub):
  * apply_chat_template(messages, tokenize=False, add_generation_prompt=bool) -> str
  * tokenizer(text, add_special_tokens=False)["input_ids"] -> list[int]
add_special_tokens=False because the chat-template output already carries every
special token the serve path sees — a tokenizer-added BOS would shift every span.

FORMAT-VERIFY (from the retired messages_to_text; verified 2026-07-20 against the
Nemotron template): the flat logged tool_call shape {id,name,arguments:<dict>}
renders correctly (including multi-call assistant messages + consecutive tool
responses); nested-with-JSON-STRING args (classic OpenAI wire) CRASHES the template
("Can only get item pairs from a mapping"). Arguments must stay dicts.
"""

from __future__ import annotations

import json
import os

# Label value the CE loss ignores (torch cross_entropy ignore_index). Assigned by
# POSITION only — prompt region, padding — never by comparing token ids.
PROMPT_LABEL = -100

# The serve-time tools block: the exact body["tools"] bytes of a live request
# (docs/INTERFACES.md §1). Every training render passes it to apply_chat_template
# (T4) — the served model NEVER sees a prompt without it, so a render that omits
# it trains on bytes the serve never produces.
DEFAULT_TOOLS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "mc", "tools_controls1.json")


def load_tools(path: str = DEFAULT_TOOLS_PATH) -> list:
    """Parsed tools dump for apply_chat_template(tools=...). A missing or empty
    dump is a hard error: rendering without the tools block is a silent
    train/serve mismatch, never a fallback."""
    with open(path, encoding="utf-8") as fh:
        tools = json.load(fh)
    if not isinstance(tools, list) or not tools:
        raise ValueError(f"{path}: tools dump must be a non-empty JSON array "
                         f"(regenerate: EMIL_DUMP_TOOLS=1 cargo test -p emil-bot "
                         f"dump_tool_schemas)")
    return tools


def _render(tokenizer, messages: list, add_generation_prompt: bool = False,
            tools: list | None = None) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if tools is not None:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def render_ids(tokenizer, messages: list, tools: list | None = None) -> list:
    """Token ids of the full rendered conversation (no generation prompt)."""
    text = _render(tokenizer, messages, add_generation_prompt=False, tools=tools)
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


# --------------------------------------------------------------------------------------
# T1 — completion-only span math
# --------------------------------------------------------------------------------------
def encode_example(tokenizer, messages: list, tools: list | None = None) -> dict:
    """Completion-only labels: PROMPT_LABEL over the prompt region, ids over the target.

    The prompt region is messages[:-1] rendered WITH the generation prompt — exactly
    the bytes the served model has consumed when it starts emitting the target — so
    the loss covers the completion only, INCLUDING its closing <|im_end|>. Past
    assistant messages render with collapsed thinking (template
    truncate_history_thinking) inside the prompt region: context, never target,
    matching serve.

    Raises ValueError on a builder-contract violation (example not ending with an
    assistant message, or an empty-think target) and RuntimeError when the
    template/tokenizer breaks the prompt-prefix assumption the span math needs —
    both must abort a run loudly rather than mislabel silently.
    """
    if not messages:
        raise ValueError("empty example — no messages")
    target = messages[-1]
    if target.get("role") != "assistant":
        raise ValueError(
            "example does not end with its target assistant message — rebuild the "
            "dataset with train/build_dataset.py (split_into_target_turns)")
    # EMPTY-THINK TRIPWIRE (2026-07-24; see emil-empty-think-lobotomy): a target
    # without reasoning_content renders as a literal empty <think></think> and
    # trains the lobotomy. Only the TARGET is checked — history thinks are
    # collapsed by the template and sit inside the masked prompt region anyway.
    if not str(target.get("reasoning_content") or "").strip():
        raise ValueError(
            "empty-think training target — the target assistant message has no "
            "reasoning_content. Rebuild with train/prepare_data.sh (coverage gate).")

    full_text = _render(tokenizer, messages, add_generation_prompt=False, tools=tools)
    prompt_text = _render(tokenizer, messages[:-1], add_generation_prompt=True,
                          tools=tools)
    if not full_text.startswith(prompt_text):
        raise RuntimeError(
            "chat template broke the prompt-prefix assumption: messages[:-1] + "
            "generation prompt is not a string prefix of the full render — span "
            "math would mislabel; refusing to train")
    full_ids = list(tokenizer(full_text, add_special_tokens=False)["input_ids"])
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise RuntimeError(
            "tokenizer merged across the prompt/completion boundary — the token-"
            "level prompt prefix does not hold; refusing to train")
    if len(prompt_ids) >= len(full_ids):
        raise RuntimeError("empty completion span — the target rendered zero tokens")
    labels = [PROMPT_LABEL] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels, "prompt_len": len(prompt_ids)}


# --------------------------------------------------------------------------------------
# T3 — truncation policy: LEFT-compact or drop, never token-truncate
# --------------------------------------------------------------------------------------
# First bytes of lc-agent's recall injection (assemble.rs / build_dataset.py's
# RECALL_FRAMING, which mirrors it verbatim — a lockstep test pins the prefix
# against that constant). Used to recognize recall units: they are the FIRST
# thing compaction sheds, never the observation.
RECALL_PREFIX = "[memory recall — background reference"


def _units(messages: list) -> list:
    """Group messages into droppable units. A round = an assistant message + its
    following tool results, dropped atomically so no orphaned tool_call_id survives
    a compaction; a user message stands alone; system messages are never dropped."""
    units: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "tool" and units and units[-1]["kind"] == "round":
            units[-1]["msgs"].append(m)
        elif role == "assistant":
            units.append({"kind": "round", "msgs": [m]})
        elif role == "system":
            units.append({"kind": "system", "msgs": [m]})
        else:
            units.append({"kind": "context", "msgs": [m]})
    return units


def _is_recall(unit: dict) -> bool:
    m = unit["msgs"][0]
    return (unit["kind"] == "context"
            and str(m.get("content", "")).startswith(RECALL_PREFIX))


def compact_to_budget(messages: list, measure, max_len: int) -> tuple:
    """LEFT-compact an overlong example, shedding the least load-bearing units
    first — in an order the live window backstop could actually have served
    (crates/lc-agent enforce_window):

      1. recall units (stage 4 sheds snippets; re-derived fresh every turn),
      2. the remaining non-system units OLDEST-first (stages 1/3 evict and trim
         from the front) — except the newest observation,
      3. NEVER the newest non-recall user message: even the stage-5 hard reset
         preserves the newest user message and everything after it, so a served
         request never lacks the observation its target answers. A row that
         cannot fit without it is dropped whole.

    The pre-fix order dropped oldest-unit-first flat, which shed the current
    turn's OBSERVATION before any tool round — every compacted row trained
    act-without-observation, a serve-impossible context shape (T3 residue,
    re-review 2026-07-27).

    `measure` is a callable messages -> rendered token count (a closure over the
    tokenizer/template, so this stays stub-testable).

    Returns (messages, "ok") when within budget, (compacted_messages, "compacted")
    when shedding context made it fit, or (None, "dropped") when even the
    system+observation+target floor exceeds max_len — excluded, never truncated.
    """
    if measure(messages) <= max_len:
        return messages, "ok"
    units = _units(messages)
    kept = list(units)
    # The newest non-recall context unit is the observation the target answers.
    protected = next((u for u in reversed(units[:-1])
                      if u["kind"] == "context" and not _is_recall(u)), None)
    recall = [u for u in units[:-1] if _is_recall(u)]
    rest = [u for u in units[:-1]
            if u["kind"] != "system" and u is not protected and not _is_recall(u)]
    for u in recall + rest:
        kept.remove(u)
        msgs = [m for unit in kept for m in unit["msgs"]]
        if measure(msgs) <= max_len:
            return msgs, "compacted"
    return None, "dropped"


def record_truncation_stats(manifest_path: str, run_name: str, max_seq_len: int,
                            stats_by_split: dict) -> dict:
    """Write the truncation-policy counts into the dataset MANIFEST, keyed by run
    name (several runs on one dataset each keep their own entry). Creates the file
    when the builder manifest is absent; existing keys (dataset_id, drops, ...)
    are preserved. Returns the updated manifest dict."""
    try:
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, json.JSONDecodeError):
        manifest = {}
    entry: dict = {"max_seq_len": max_seq_len, "splits": {}}
    for split, s in sorted(stats_by_split.items()):
        row = {"ok": s.get("ok", 0), "compacted": s.get("compacted", 0),
               "dropped": s.get("dropped", 0)}
        if s.get("dropped_ids"):
            row["dropped_ids"] = list(s["dropped_ids"])
        entry["splits"][split] = row
    manifest.setdefault("truncation", {})[run_name] = entry
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    return manifest


# --------------------------------------------------------------------------------------
# T2 — positional padding: attention mask decides, token ids never do
# --------------------------------------------------------------------------------------
def pad_batch(features: list, pad_token_id: int, max_seq_len: int | None = None) -> dict:
    """Pad a batch positionally. attention_mask marks the real tokens; labels at pad
    positions are PROMPT_LABEL because the POSITION is padding — token ids are never
    consulted, so a real eos/<|im_end|> inside a sequence keeps its label even when
    pad_token == eos. Raises on any over-length row (T3: a sequence the truncation
    policy missed must fail loudly, never be truncated here)."""
    if not features:
        raise ValueError("empty batch")
    rows = []
    for f in features:
        ids, labels = list(f["input_ids"]), list(f["labels"])
        if len(ids) != len(labels):
            raise ValueError(
                f"input_ids/labels length mismatch ({len(ids)} vs {len(labels)})")
        if max_seq_len is not None and len(ids) > max_seq_len:
            raise ValueError(
                f"sequence of {len(ids)} tokens exceeds max_seq_len={max_seq_len} — "
                "the truncation policy (compact-or-drop) must run before collation; "
                "refusing to truncate silently")
        rows.append((ids, labels))
    width = max(len(ids) for ids, _ in rows)
    batch: dict = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, labels in rows:
        pad = width - len(ids)
        batch["input_ids"].append(ids + [pad_token_id] * pad)
        batch["attention_mask"].append([1] * len(ids) + [0] * pad)
        batch["labels"].append(labels + [PROMPT_LABEL] * pad)
    return batch
