#!/usr/bin/env python3
"""Show the bench ladder over time from eval/results/history.jsonl.

Progress used to be a manual diff of bench.md files, which is why nobody did
it. Every scored run appends one line to history.jsonl; this prints them as a
table.

Runs are only comparable when **seed, suite_version AND observation shape
match** (`EMIL_OBS_V2` / `EMIL_PROGRESSION_IMPERATIVES` change what the model can
see — OBSERVATION_OVERHAUL.md §7), so the default is to show one group at a
time — the most recent combination —
and to say what it is skipping rather than quietly mixing incomparable rows.

    ./eval/bench_trend.py                  # latest comparable group
    ./eval/bench_trend.py --all            # every group, separately
    ./eval/bench_trend.py --last 10
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys


def load(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def ensure_single_suite_version(rows: list[dict]) -> None:
    """Refuse to trend across suite versions.

    Scores are void across an era cut (HARNESS_FIXPLAN.md §0) — a table
    mixing v2 and v3 points is not a trend but a category error, so any path
    that would print one dies here rather than rendering it. Grouping
    normally keeps versions apart; this is the backstop that makes the
    refusal a property of rendering, not of the grouping that happens to
    precede it.
    """
    versions = {r.get("suite_version") for r in rows}
    if len(versions) > 1:
        raise SystemExit(
            f"refusing to trend across suite versions "
            f"{sorted(str(v) for v in versions)}: scores are only comparable "
            f"within one suite_version (era cuts void older scores)")


def render(group: tuple[str, int, bool, bool], rows: list[dict], last: int) -> None:
    ensure_single_suite_version(rows)
    seed, suite, obs_v2, imperatives = group
    shape = "obs v2" if obs_v2 else "obs v1"
    if not imperatives:
        shape += " no-imperatives"
    print(f"\n=== seed={seed}  suite_version={suite}  {shape}  "
          f"({len(rows)} runs) ===")
    shown = rows[-last:]
    stages: list[str] = []
    for r in shown:
        for k in r.get("per_stage", {}):
            if k not in stages:
                stages.append(k)

    head = f"{'run':<22} {'model':<16} {'rev':<9} {'score':>6} {'stages':>7} {'miles':>8}"
    head += "".join(f" {s.split('_')[0]:>5}" for s in stages)
    print(head)
    print("-" * len(head))
    for r in shown:
        # Stages that died (bot crash or missing result row) score 0 but are
        # not capability measurements — the † keeps such a point from reading
        # as a real regression in the trend.
        died = set(r.get("died_stages") or [])
        sc = f"{r.get('suite_score', 0):.2f}" + ("†" if died else "")
        line = (f"{r['run_id']:<22} {str(r.get('model'))[:16]:<16} "
                f"{str(r.get('bot_rev'))[:7]}{'*' if r.get('bot_dirty') else ' '}"
                f"{'':<1}"
                f"{sc:>6} "
                f"{r.get('stages_passed', 0)}/{r.get('stages_total', 0):<5} "
                f"{r.get('milestones_hit', 0)}/{r.get('milestones_total', 0):<6}")
        for s in stages:
            v = r.get("per_stage", {}).get(s)
            if v is None:
                line += f" {'—':>5}"
            elif s in died:
                line += f" {v:>4.2f}†"
            else:
                line += f" {v:>5.2f}"
        print(line)
    if len(rows) > len(shown):
        print(f"({len(rows) - len(shown)} older runs in this group not shown; --last)")
    print("\n* = bot working tree was dirty at run time")
    if any(r.get("died_stages") for r in shown):
        print("† = stage(s) died (bot crash / no result row) — scored 0, "
              "not a capability result")


def main() -> int:
    here = pathlib.Path(__file__).parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", default=str(here / "results" / "history.jsonl"))
    ap.add_argument("--last", type=int, default=15)
    ap.add_argument("--all", action="store_true",
                    help="show every (seed, suite, obs-shape) group")
    args = ap.parse_args()

    rows = load(pathlib.Path(args.history))
    if not rows:
        print(f"no history at {args.history} — score a run first "
              f"(eval/bench.sh writes it)", file=sys.stderr)
        return 1

    # The observation SHAPE is part of the comparability key, not a footnote:
    # P2/P4 of OBSERVATION_OVERHAUL.md change what the model can see, and P4 is
    # expected to cost score before it gains any. Averaging a hint-free v2 run
    # in with the v1 baseline would read as a regression that never happened.
    groups: dict[tuple[str, int, bool, bool], list[dict]] = {}
    for r in rows:
        key = (r.get("seed", "?"), r.get("suite_version", 0),
               bool(r.get("obs_v2", False)),
               # Default False, matching bench_score.py's history writer and
               # the harness reality (EMIL_PROGRESSION_IMPERATIVES defaults
               # to 0 in config.rs; run/live.sh never sets it).
               bool(r.get("progression_imperatives", False)))
        groups.setdefault(key, []).append(r)

    if args.all:
        for g in sorted(groups):
            render(g, groups[g], args.last)
    else:
        latest = max(groups, key=lambda g: groups[g][-1]["run_id"])
        render(latest, groups[latest], args.last)
        skipped = [g for g in groups if g != latest]
        if skipped:
            # Keys are 4-tuples (seed, suite, obs_v2, imperatives) — the old
            # 2-way unpack here crashed the moment a second group existed.
            print(f"\n{len(skipped)} other (seed, suite, obs-shape) group(s) not comparable "
                  f"with this one: " +
                  ", ".join(f"{s}/v{v}/{'v2' if o else 'v1'}"
                            f"{'' if imp else ' no-imp'}"
                            for s, v, o, imp in sorted(skipped)) +
                  "  — use --all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
