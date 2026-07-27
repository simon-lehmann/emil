#!/usr/bin/env python3
"""episode_turns.py — THE segmentation of an episode record stream into turns.

`(ep_id, turn)` is defined ONCE, here: `turn` is the 0-based index into the
list `segment()` returns. A new turn opens on every `turn` record AND on every
self-contained `step` record (docs/INTERFACES.md §2 row shapes); `session`
rows are boundaries. Before this module existed the three consumers disagreed
on exactly that: build_dataset enumerated turn+step records while
distill_thinks counted only `turn` rows, so on any episode containing `step`
records the thinks sidecar keyed different turns than the builder attached
them to (T8).

Consumers — all three MUST derive their turn keys from this segmentation and
nothing else:
  * build_dataset.build_from_episodes  (renders SFT examples, attaches thinks)
  * distill_thinks                     (keys the thinks sidecar it writes)
  * synthesize_thinks                  (gap-fills the same sidecar)
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import sys


def open_episode(path: str):
    """Open a `.jsonl` episode, transparently decompressing a rotated
    `.jsonl.gz` twin (scripts/rotate_logs.sh gzips episodes untouched 48h+ in
    place; episodes are never deleted)."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def episode_paths(episodes_dir: str, pattern: str = "ep-*.jsonl") -> list[str]:
    """Episode files matching `pattern`, plus their rotated `.gz` twins.

    A `.gz` whose uncompressed twin still exists is SKIPPED: rotate_logs.sh's
    gzip removes the original only on success, so a surviving twin means the
    compression was interrupted and the `.gz` may be truncated — the
    uncompressed original is the complete copy, and keeping both would
    double-process one episode id."""
    plain = glob.glob(os.path.join(episodes_dir, pattern))
    plain_set = set(plain)
    gz = [g for g in glob.glob(os.path.join(episodes_dir, pattern + ".gz"))
          if g[:-len(".gz")] not in plain_set]
    return sorted(plain + gz)


def episode_id(path: str) -> str:
    """`ep-<epoch>-<name>` id from a `.jsonl` or `.jsonl.gz` episode path."""
    base = os.path.basename(str(path))
    return base[:-len(".jsonl.gz")] if base.endswith(".jsonl.gz") \
        else os.path.splitext(base)[0]


def read_records(path: str) -> list[dict]:
    """Tolerant JSONL read: bad lines are skipped with a warning; a truncated
    `.gz` (interrupted rotation) degrades to the readable prefix, never a
    crash."""
    out: list[dict] = []
    try:
        with open_episode(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    print(f"WARN: {path}: bad json line skipped ({exc})",
                          file=sys.stderr)
    except (EOFError, gzip.BadGzipFile, OSError) as exc:
        print(f"WARN: {path}: unreadable/truncated ({exc}) — keeping the "
              f"{len(out)} record(s) read before the error", file=sys.stderr)
    return out


def segment(records: list[dict]) -> tuple[list[dict], dict]:
    """Split the flat record stream into turns. Returns (turns, meta).

    Each turn dict:
      obs             : str  — the raw served observation JSON string
      text            : str  — first `text` row of the turn ("" if none)
      reasoning       : str  — first `reasoning` block of the turn ("" if
                        none; later rounds' reasoning stays out by the
                        renderer contract)
      recall_snippets : list | None — first round's non-empty snippets
      pairs           : list of {name, arguments, repairs, result, is_error,
                        round} — `round` is the recorded model-round number
                        current when the pair's `action` row was written
                        (None before `round` rows existed); `repairs` are the
                        raw repair rows attached to the action (consumers
                        decide whether to apply them); `result` carries any
                        `injection` row text spliced on byte-for-byte.

    meta:
      sandboxed   : bool — any session header stamped sandboxed
      speculation : list — the raw speculation rows (episode-level telemetry)
      unanchored_injections : int — injection rows whose round contributed no
                    pairs (e.g. its only call arrived truncated, so its error
                    result is unpairable and dropped); the text rode on a
                    message the rebuild drops and is dropped with it, never
                    spliced onto another round's result
    """
    meta = {
        "sandboxed": any(r.get("kind") == "session" and r.get("sandboxed")
                         for r in records),
        "speculation": [r for r in records if r.get("kind") == "speculation"],
        "unanchored_injections": 0,
    }
    turns: list[dict] = []
    cur: dict | None = None

    def new_turn(obs: str, text: str = "") -> dict:
        return {"obs": obs, "text": text, "reasoning": "",
                "recall_snippets": None, "pairs": [],
                "_pending": [], "_round": None, "_saw_reasoning": False}

    def flush():
        nonlocal cur
        if cur is not None:
            for k in ("_pending", "_round", "_saw_reasoning"):
                cur.pop(k, None)
            turns.append(cur)
            cur = None

    for rec in records:
        kind = rec.get("kind")
        if kind == "session":
            flush()
        elif kind == "turn":
            flush()
            cur = new_turn(rec.get("obs", ""))
        elif kind == "step":
            # self-contained obs+action+result: its own single-action turn
            flush()
            act = rec.get("action") or {}
            cur = new_turn(rec.get("obs", ""), rec.get("text", ""))
            cur["pairs"].append({"name": act.get("name"),
                                 "arguments": act.get("arguments") or {},
                                 "repairs": [],
                                 "result": rec.get("result", ""),
                                 "is_error": bool(rec.get("is_error")),
                                 "round": None})
            flush()
        elif kind == "round":
            # Structural round marker: calls logged from here to the next
            # marker were ONE assistant message (1-based, resets per turn).
            if cur is not None:
                cur["_round"] = rec.get("n")
        elif kind == "reasoning":
            if cur is not None and not cur["_saw_reasoning"]:
                cur["_saw_reasoning"] = True
                cur["reasoning"] = rec.get("text", "")
        elif kind == "action":
            if cur is not None:
                # The pair's round is the round current when its ACTION row
                # was written (results always land in the same round).
                cur["_pending"].append({"rec": rec, "round": cur["_round"],
                                        "repairs": []})
        elif kind == "repair":
            # Emitted by the running tool, i.e. after its `action` row and
            # before its `result` row — attach to the most recent action.
            if cur is not None and cur["_pending"]:
                cur["_pending"][-1]["repairs"].append(rec)
        elif kind == "result":
            if cur is not None and cur["_pending"]:
                pend = cur["_pending"].pop(0)
                act = pend["rec"]
                cur["pairs"].append({"name": act.get("name"),
                                     "arguments": act.get("arguments") or {},
                                     "repairs": pend["repairs"],
                                     "result": rec.get("content", ""),
                                     "is_error": bool(rec.get("is_error")),
                                     "round": pend["round"]})
        elif kind == "injection":
            # Mid-turn event text lc-agent appended to the round's last tool
            # message via raw push_str — splice it onto the result the model
            # actually saw it in, byte-for-byte (docs/INTERFACES.md §2). The
            # target is the ROUND's last tool-result in rebuilt-history order
            # (bot/src/episode.rs injection()): truncated-call error results
            # precede executed results in history and are unpairable here (no
            # action row — tool_started never fires for them), so the current
            # round's last PAIR is that message — and it is never an earlier
            # round's. When the round contributed no pairs (its only call(s)
            # arrived truncated), the message the text rode on is one the
            # rebuild drops (A10); the text drops with it, counted — splicing
            # it backwards would fabricate bytes on a message the model saw
            # WITHOUT them.
            if (cur is not None and cur["pairs"]
                    and cur["pairs"][-1]["round"] == cur["_round"]):
                cur["pairs"][-1]["result"] = \
                    (cur["pairs"][-1]["result"] or "") + rec.get("text", "")
            else:
                meta["unanchored_injections"] += 1
        elif kind == "recall":
            # First round's snippets only — the rebuilt example carries the
            # exact retrieved-context block the model saw.
            if cur is not None and cur["recall_snippets"] is None:
                snips = rec.get("snippets", [])
                if snips:
                    cur["recall_snippets"] = snips
        elif kind == "text":
            if cur is not None and not cur["text"]:
                cur["text"] = rec.get("text", "")
        # event/context/window rows are turn-boundary/journal noise here;
        # unknown kinds are ignored by contract (docs/INTERFACES.md §2).
    flush()
    return turns, meta
