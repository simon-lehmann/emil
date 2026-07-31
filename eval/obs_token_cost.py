#!/usr/bin/env python3
"""obs_token_cost.py — P1 leg 3: what does an observation COST, v1 vs v2,
measured with the served tokenizer instead of the 4-chars/token estimate.

Collects the `obs` string from every kind:"turn" row in the given bench-run
episode files, tokenizes each against the running vLLM server's /tokenize
endpoint (the same tokenizer the brain pays), and prints per-condition
distributions. Conditions are labeled by the caller — this script does not
guess which sweep was obs_v2=0; it reads the run's meta.json.

    ./eval/obs_token_cost.py eval/results/sweep-A-t1 eval/results/sweep-B-t1 ...
    ./eval/obs_token_cost.py --sample 300 --json eval/results/sweep-*-t*

Why it matters: LLM_CONTEXT_WINDOW budgets in a tokenizer-blind chars/4
estimate. If v2 observations are materially heavier, the same estimated
budget holds fewer real turns — the context horizon shrinks silently. The
memo needs the real chars/token ratio and tokens/observation for both
shapes on the SAME stages and seed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import urllib.request

TOKENIZE_URL = "http://127.0.0.1:8000/tokenize"
MODEL = "emil-base"


def tokenize_count(text: str) -> int:
    req = urllib.request.Request(
        TOKENIZE_URL,
        data=json.dumps({"model": MODEL, "prompt": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["count"]


def run_condition(run_dir: pathlib.Path) -> str:
    meta = json.loads((run_dir / "meta.json").read_text())
    return f"obs_v2={meta.get('obs_v2')}"


def collect_obs(run_dir: pathlib.Path) -> list[str]:
    out = []
    for ep in sorted(run_dir.glob("s*/episodes/ep-*.jsonl")):
        for line in ep.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "turn" and isinstance(rec.get("obs"), str):
                out.append(rec["obs"])
    return out


def stats(counts: list[int]) -> dict:
    xs = sorted(counts)
    n = len(xs)
    pct = lambda p: xs[min(n - 1, int(p / 100 * n))]  # noqa: E731
    return {"n": n, "mean": round(sum(xs) / n, 1), "p50": pct(50),
            "p90": pct(90), "max": xs[-1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="bench run dirs (each has meta.json + s*/episodes)")
    ap.add_argument("--sample", type=int, default=400,
                    help="max observations tokenized per condition (deterministic sample)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    by_cond: dict[str, list[str]] = {}
    for r in args.runs:
        run_dir = pathlib.Path(r)
        if not (run_dir / "meta.json").is_file():
            print(f"skipping {r}: no meta.json", file=sys.stderr)
            continue
        by_cond.setdefault(run_condition(run_dir), []).extend(collect_obs(run_dir))

    report = {}
    for cond, obs in sorted(by_cond.items()):
        if not obs:
            continue
        rng = random.Random(f"obs-token-cost:{cond}")
        sample = obs if len(obs) <= args.sample else rng.sample(obs, args.sample)
        counts, chars = [], 0
        for o in sample:
            counts.append(tokenize_count(o))
            chars += len(o)
        s = stats(counts)
        s["chars_per_token"] = round(chars / sum(counts), 2)
        s["collected"] = len(obs)
        report[cond] = s

    if args.json:
        json.dump(report, sys.stdout, indent=2)
        print()
        return 0
    for cond, s in report.items():
        print(f"{cond}: n={s['n']}/{s['collected']}  mean={s['mean']}  "
              f"p50={s['p50']}  p90={s['p90']}  max={s['max']}  "
              f"chars/token={s['chars_per_token']}")
    if len(report) == 2:
        (ka, va), (kb, vb) = sorted(report.items())
        print(f"\n{kb} costs {vb['mean'] / va['mean']:.2f}x {ka} per observation "
              f"(mean), {vb['p50'] / max(va['p50'], 1):.2f}x at the median.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
