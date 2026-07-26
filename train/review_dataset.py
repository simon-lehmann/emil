#!/usr/bin/env python3
"""review_dataset.py — LLM curation pass over unreviewed dataset examples.

The pipeline half of the "data tagging before training" step that was done
manually for npc-v8 (12 haiku agents over all 3309 items -> v8-curation.jsonl).
Reads the review queue emitted by `build_dataset.py --emit-review-queue`,
batches items through a reviewer model, and APPENDS keep/drop verdicts to the
cumulative curation file (data/review/curation.jsonl). Idempotent: ids already
in the curation file are skipped, so incremental runs only pay for new items.

The reviewer is invoked through the Claude Code CLI (`claude -p`) because this
box has no standalone API key — Claude Code's own auth is the credential.
Model is haiku (cheap, matches the original v8 review).

  python3 train/review_dataset.py [--queue train/data/review_queue.jsonl] \
      [--curation data/review/curation.jsonl] [--batch-size 12]
"""
import argparse
import json
import os
import re
import subprocess
import sys

RUBRIC = """You are curating SFT training data for a Minecraft-playing NPC \
(tool-calling agent). For each numbered item below, output a verdict.

DROP an item when it would teach bad behavior:
- flail runs: episodes dominated by repeated tool errors (~90%+ error results)
  with no recovery or progress
- off-domain contamination: content not about vanilla Java-edition Minecraft
  gameplay (e.g. Education-Edition chemistry, modded content, real-world topics)
- wrong facts: recipes/mechanics that are incorrect for vanilla Java edition
- incoherent or truncated examples where the assistant's action does not follow
  from the context

KEEP everything else, and give each kept item 1-3 short lowercase topical tags
(e.g. "crafting", "mining", "food", "navigation", "combat", "smelting",
"error-recovery", "chat").

Output ONLY a JSON array, one object per item, in the same order:
[{"id": "<id>", "verdict": "keep"|"drop", "tags": ["..."], "reason": "<short>"}]
No prose before or after the JSON.

Items:
"""


def load_ids(path: str) -> set:
    ids = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return ids


def review_batch(items: list, model: str, timeout: int) -> list:
    prompt = RUBRIC + "\n".join(
        f"### item {i + 1} (id={it['id']}, source={it['source']})\n{it['sample']}"
        for i, it in enumerate(items))
    out = subprocess.run(
        ["claude", "-p", "--model", model, "--max-turns", "1"],
        input=prompt, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"claude -p failed: {out.stderr.strip()[:500]}")
    m = re.search(r"\[.*\]", out.stdout, re.S)
    if not m:
        raise ValueError(f"no JSON array in reviewer output: {out.stdout[:300]!r}")
    verdicts = json.loads(m.group(0))
    want = {it["id"] for it in items}
    got = [v for v in verdicts
           if isinstance(v, dict) and v.get("id") in want
           and v.get("verdict") in ("keep", "drop")]
    missing = want - {v["id"] for v in got}
    if missing:
        raise ValueError(f"reviewer skipped {len(missing)} id(s): "
                         f"{sorted(missing)[:5]}")
    return got


def main() -> int:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue",
                    default=os.path.join(repo, "train", "data", "review_queue.jsonl"))
    ap.add_argument("--curation",
                    default=os.path.join(repo, "data", "review", "curation.jsonl"))
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=300,
                    help="per-batch reviewer timeout (seconds)")
    ap.add_argument("--max-retries", type=int, default=2)
    args = ap.parse_args()

    if not os.path.exists(args.queue):
        print(f"no review queue at {args.queue} — nothing to do")
        return 0
    done = load_ids(args.curation)
    items = []
    with open(args.queue, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            it = json.loads(line)
            if it["id"] not in done:
                items.append(it)
    if not items:
        print("review queue fully covered — nothing to do")
        return 0
    print(f"reviewing {len(items)} item(s) in batches of {args.batch_size} "
          f"({args.model} via claude -p)")

    os.makedirs(os.path.dirname(args.curation), exist_ok=True)
    n_ok = n_fail = 0
    with open(args.curation, "a", encoding="utf-8") as out:
        for i in range(0, len(items), args.batch_size):
            batch = items[i:i + args.batch_size]
            verdicts = None
            for attempt in range(args.max_retries + 1):
                try:
                    verdicts = review_batch(batch, args.model, args.timeout)
                    break
                except Exception as exc:
                    print(f"WARN batch {i // args.batch_size}: attempt "
                          f"{attempt + 1} failed: {exc}", file=sys.stderr)
            if verdicts is None:
                n_fail += len(batch)
                continue
            for v in verdicts:
                out.write(json.dumps(
                    {"id": v["id"], "verdict": v["verdict"],
                     "tags": v.get("tags", []),
                     "reason": v.get("reason", "")},
                    ensure_ascii=False) + "\n")
            out.flush()
            n_ok += len(verdicts)
            print(f"  {n_ok}/{len(items)} reviewed")
    print(f"done: {n_ok} verdict(s) appended -> {args.curation}"
          + (f"; {n_fail} item(s) FAILED review (re-run to retry)" if n_fail else ""))
    # Unreviewed items are not fatal for the build (they simply train untagged),
    # but signal so prepare_data.sh can decide.
    return 3 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
