#!/usr/bin/env python3
"""distill_thinks.py — compress logged model reasoning into short SFT thinks.

WHY: the base is a reasoning model that thinks ~500 tokens per round (~2.7 min
turns). Training on EMPTY <think> blocks would fix cadence but risks training
the deliberation ability away entirely; training on the raw logged reasoning
would cement the verbosity. Middle path (NEXT_STEPS P0 #2 lever a): distill
each turn's own logged reasoning into 1–2 short first-person sentences and put
THAT in the assistant message's `reasoning_content` — the template renders it
inside <think>, so npc-v6 learns "think briefly, then act".

Uses the locally served model itself as the compressor (OpenAI-compat :8000).
Output sidecar: train/data/thinks.jsonl, one row per (episode, turn):
    {"ep_id": "ep-...-Emil", "turn": 3, "think": "Low on food; birch is closest."}
build_dataset.py --thinks train/data/thinks.jsonl attaches them.
Idempotent: existing (ep_id, turn) rows are kept and skipped, so incremental
runs only pay for new episodes.

  python3 train/distill_thinks.py [--episodes-dir data/episodes] \
      [--out train/data/thinks.jsonl] [--base http://127.0.0.1:8000/v1]
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys
import urllib.request


def _open_episode(path: str):
    """Open a `.jsonl` episode, transparently decompressing a rotated
    `.jsonl.gz` twin (scripts/rotate_logs.sh gzips episodes untouched 48h+ in
    place; episodes are never deleted)."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


PROMPT = (
    "Compress this Minecraft-player reasoning into AT MOST two short first-person "
    "sentences: only the situation fact(s) that matter and the decision. No hedging, "
    "no meta-talk about being an assistant or analyzing context, no repetition of "
    "the observation. Output ONLY the compressed reasoning.\n\nReasoning:\n{r}"
)


def llm(base: str, model: str, text: str) -> str:
    body = {"model": model, "max_tokens": 1024, "temperature": 0.2,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": PROMPT.format(r=text[:4000])}]}
    req = urllib.request.Request(base + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        msg = json.load(resp)["choices"][0]["message"]
    out = (msg.get("content") or "").strip()
    # belt-and-braces: if the server thought anyway, drop any think block
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--episodes-dir", default=os.path.join(repo, "data", "episodes"))
    ap.add_argument("--out", default=os.path.join(repo, "train", "data", "thinks.jsonl"))
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None, help="served model name (default: first at /models)")
    ap.add_argument("--min-chars", type=int, default=120,
                    help="skip reasoning shorter than this (already brief)")
    ap.add_argument("--max-out-chars", type=int, default=300,
                    help="hard cap; longer distillations are re-truncated at sentence end")
    args = ap.parse_args()

    if args.model is None:
        with urllib.request.urlopen(args.base + "/models", timeout=10) as r:
            args.model = json.load(r)["data"][0]["id"]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done.add((row["ep_id"], row["turn"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    n_new = n_skip = 0
    with open(args.out, "a") as out_f:
        plain = glob.glob(os.path.join(args.episodes_dir, "ep-*.jsonl"))
        # Skip a .gz whose uncompressed twin survives (interrupted rotation —
        # the .gz may be truncated; the original is complete and processing
        # both would double-count the episode id).
        plain_set = set(plain)
        episode_paths = sorted(
            plain
            + [g for g in glob.glob(os.path.join(args.episodes_dir, "ep-*.jsonl.gz"))
               if g[:-len(".gz")] not in plain_set]
        )
        for path in episode_paths:
            base = os.path.basename(path)
            ep_id = base[:-len(".jsonl.gz")] if base.endswith(".jsonl.gz") else os.path.splitext(base)[0]
            turn_idx = -1
            got_reasoning = False
            lines = []
            try:
                with _open_episode(path) as fh:
                    for line in fh:
                        lines.append(line)
            except (EOFError, gzip.BadGzipFile, OSError) as exc:
                # Truncated .gz raises mid-iteration — keep the readable prefix.
                print(f"WARN: {path}: unreadable/truncated ({exc}) — using the "
                      f"readable prefix only", file=sys.stderr)
            for line in lines:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = rec.get("kind")
                if kind == "turn":
                    turn_idx += 1
                    got_reasoning = False
                elif kind == "reasoning" and turn_idx >= 0 and not got_reasoning:
                    got_reasoning = True  # first block per turn only (renderer contract)
                    if (ep_id, turn_idx) in done:
                        n_skip += 1
                        continue
                    text = (rec.get("text") or "").strip()
                    if len(text) < args.min_chars:
                        continue
                    try:
                        think = llm(args.base, args.model, text)
                    except Exception as exc:
                        print(f"WARN {ep_id}:t{turn_idx}: {exc}", file=sys.stderr)
                        continue
                    if len(think) > args.max_out_chars:
                        cut = think[:args.max_out_chars]
                        think = cut[:cut.rfind(".") + 1] or cut
                    if not think:
                        continue
                    out_f.write(json.dumps(
                        {"ep_id": ep_id, "turn": turn_idx, "think": think}) + "\n")
                    out_f.flush()
                    n_new += 1
    print(f"distilled {n_new} thinks ({n_skip} already present) -> {args.out}")


if __name__ == "__main__":
    main()
