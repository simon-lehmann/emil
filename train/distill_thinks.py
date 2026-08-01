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
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# THE shared segmentation (T8): the sidecar's (ep_id, turn) keys MUST come
# from episode_turns.segment — this script used to count only `turn` rows, so
# on episodes with `step` records it keyed different turns than
# build_dataset attached the thinks to.
import episode_turns  # noqa: E402


def turn_reasonings(records: list[dict]) -> list[tuple[int, str]]:
    """(turn_index, reasoning_text) for every turn with a logged reasoning
    block, keyed by the shared segmentation. First block per turn only (the
    renderer contract — episode_turns keeps only that one)."""
    turns, _meta = episode_turns.segment(records)
    return [(ti, t["reasoning"]) for ti, t in enumerate(turns)
            if t["reasoning"].strip()]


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
        for path in episode_turns.episode_paths(args.episodes_dir):
            ep_id = episode_turns.episode_id(path)
            records = episode_turns.read_records(path)
            for turn_idx, text in turn_reasonings(records):
                if (ep_id, turn_idx) in done:
                    n_skip += 1
                    continue
                text = text.strip()
                if len(text) < args.min_chars:
                    # Already-brief reasoning IS the short think — pass it
                    # through verbatim. Skipping it handed those turns to the
                    # action-restatement fallback ("Next: hit."), which threw
                    # away the model's own recorded decision (704/853 drill
                    # thinks were fallback in ds-ddc37584a816).
                    if text:
                        out_f.write(json.dumps(
                            {"ep_id": ep_id, "turn": turn_idx,
                             "think": text}) + "\n")
                        out_f.flush()
                        n_new += 1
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
