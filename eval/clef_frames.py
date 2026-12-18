#!/usr/bin/env python3
"""Layer 2 — Clef on frozen frames. Seconds per run, deterministic, offline.

Every case in eval/frames/ is one decision Emil really faced: the exact
picture and state text Clef was shown, the menu as sent, and labels.

  human cases  (eval/clef_label.py)  `acceptable` / `wrong` sets a person chose
  auto cases   (seed-auto)           `wrong` = controls that provably do nothing
                                     in that state (attack at nothing, re-select
                                     the selected slot, pillar with an empty hand)

    eval/clef_frames.py seed-auto --n 300      # mechanical cases from episodes
    eval/clef_frames.py run                    # score the served Clef on every case
    eval/clef_frames.py run --menu menu.json   # same, with reworded options
    eval/clef_frames.py compare A.json B.json  # what changed between two runs

`run` also replays each case against its `logged` probabilities — the same
model on the same input should agree with itself; drift there means the serve,
the quant or the request changed, not the policy.

Metrics (per source):
  top1_acceptable  share of cases whose top choice is in `acceptable`
  top1_wrong       share whose top choice is in `wrong`
  mass_acceptable  mean probability on `acceptable`
  mass_wrong       mean probability on `wrong`
  replay_top1      top choice equals the logged top choice
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clef_common import (  # noqa: E402
    CLEF_URL, RESULTS, ask_clef, case_from_step, clef_episodes, clef_health, episode_steps, load_cases,
    facts, noop_controls, save_case, CASES,
)


def seed_auto(n: int, seed: int) -> int:
    """Sample steps where at least one control is a mechanical no-op, spread
    across episodes and across which no-op applies."""
    rng = random.Random(seed)
    existing = {p.parent.name for p in CASES.glob("*/case.json")}
    pool: dict[str, list] = {}
    for ep in clef_episodes():
        for menu, row, frame in episode_steps(ep):
            if frame is None:
                continue
            noops = noop_controls(facts(row), menu["criteria"])
            if not noops:
                continue
            key = ",".join(sorted(noops))
            pool.setdefault(key, []).append((ep, menu, row, frame, noops))
    if not pool:
        print("no candidate steps (need Clef episodes with saved frames)", file=sys.stderr)
        return 0
    # Round-robin across no-op signatures so one common situation can't fill the set.
    for v in pool.values():
        rng.shuffle(v)
    made, keys = 0, sorted(pool)
    while made < n and any(pool[k] for k in keys):
        for k in keys:
            if made >= n or not pool[k]:
                continue
            ep, menu, row, frame, noops = pool[k].pop()
            case = case_from_step(ep, menu, row, "auto")
            if case["id"] in existing:
                continue
            case["wrong"] = sorted(noops)
            case["note"] = "; ".join(f"{c}: {why}" for c, why in sorted(noops.items()))
            save_case(case, frame.read_bytes())
            existing.add(case["id"])
            made += 1
    print(f"seeded {made} auto cases into {CASES}")
    return made


def score(probs: dict, case: dict) -> dict:
    top = max(probs, key=probs.get)
    acc, wrong = set(case.get("acceptable") or []), set(case.get("wrong") or [])
    out = {"top": top, "top_p": round(probs[top], 4),
           "mass_wrong": round(sum(probs.get(c, 0) for c in wrong), 4) if wrong else None,
           "top1_wrong": (top in wrong) if wrong else None,
           "mass_acceptable": round(sum(probs.get(c, 0) for c in acc), 4) if acc else None,
           "top1_acceptable": (top in acc) if acc else None}
    logged = (case.get("logged") or {}).get("probs")
    if logged:
        ltop = max(logged, key=logged.get)
        out["replay_top1"] = top == ltop
        out["replay_max_abs"] = round(max(abs(probs.get(k, 0) - logged.get(k, 0)) for k in logged), 4)
    return out


def summarize(rows: list[dict]) -> dict:
    def mean(key):
        xs = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.mean(xs), 4) if xs else None
    def share(key):
        xs = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(xs) / len(xs), 4) if xs else None
    return {"cases": len(rows), "top1_acceptable": share("top1_acceptable"), "top1_wrong": share("top1_wrong"),
            "mass_acceptable": mean("mass_acceptable"), "mass_wrong": mean("mass_wrong"),
            "replay_top1": share("replay_top1"), "replay_max_abs_mean": mean("replay_max_abs"),
            "latency_ms_p50": round(statistics.median([r["ms"] for r in rows]), 1) if rows else None}


def run(url: str, menu_path: Path | None, source: str | None, out: Path | None, limit: int | None) -> int:
    health = clef_health(url)
    if not health.get("ok"):
        print(f"Clef not serving at {url}: {health}", file=sys.stderr)
        return 1
    cases = load_cases(source)[:limit] if limit else load_cases(source)
    if not cases:
        print(f"no cases in {CASES} — seed-auto, or label some with eval/clef_label.py", file=sys.stderr)
        return 1
    reword = json.loads(menu_path.read_text()) if menu_path else None
    rows = []
    for i, (case, png) in enumerate(cases, 1):
        criteria = case["criteria"]
        if reword:  # same ids, new descriptions; ids missing from the file keep theirs
            criteria = {k: reword.get(k, v) for k, v in criteria.items()}
        probs, ms = ask_clef(case["state"], png, case["instructions"], criteria, url)
        r = {"id": case["id"], "source": case["source"], "ms": ms, **score(probs, case)}
        if reword:
            r.pop("replay_top1", None), r.pop("replay_max_abs", None)  # a reworded menu is not a replay
        rows.append(r)
        if i % 25 == 0:
            print(f"  {i}/{len(cases)}", file=sys.stderr)
    report = {"ts": int(time.time()), "clef": health, "menu": str(menu_path) if menu_path else None,
              "summary": {s: summarize([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})},
              "cases": rows}
    for src, s in report["summary"].items():
        print(f"{src:6} {json.dumps(s)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = out or RESULTS / f"frames-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


def compare(a: Path, b: Path) -> int:
    A, B = json.loads(a.read_text()), json.loads(b.read_text())
    for src in sorted(set(A["summary"]) | set(B["summary"])):
        sa, sb = A["summary"].get(src, {}), B["summary"].get(src, {})
        print(f"[{src}]")
        for k in ("cases", "top1_acceptable", "top1_wrong", "mass_acceptable", "mass_wrong", "latency_ms_p50"):
            va, vb = sa.get(k), sb.get(k)
            d = f"{vb - va:+.4f}" if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else ""
            print(f"  {k:16} {va!s:>8} -> {vb!s:>8} {d}")
    ra = {r["id"]: r for r in A["cases"]}
    flips = [(r["id"], ra[r["id"]]["top"], r["top"]) for r in B["cases"] if r["id"] in ra and ra[r["id"]]["top"] != r["top"]]
    print(f"top choice changed on {len(flips)} of {len(B['cases'])} shared cases")
    for f in flips[:20]:
        print("  ", *f)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed-auto")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--url", default=CLEF_URL)
    r.add_argument("--menu", type=Path, help="JSON {control id: description} overriding the recorded menu wording")
    r.add_argument("--source", choices=["auto", "human"])
    r.add_argument("--limit", type=int)
    r.add_argument("--out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = ap.parse_args()
    if args.cmd == "seed-auto":
        return 0 if seed_auto(args.n, args.seed) else 1
    if args.cmd == "run":
        return run(args.url, args.menu, args.source, args.out, args.limit)
    return compare(args.a, args.b)


if __name__ == "__main__":
    sys.exit(main())
