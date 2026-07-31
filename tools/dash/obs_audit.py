#!/usr/bin/env python3
"""obs_audit.py — dump the observation facts-audit state (LOOP_PLAN P1 leg 1).

The dashboard's obs-audit page appends ratings to data/review/obs_audit.jsonl
(append-only: a rate and an unrate are both records). This prints the CURRENT
rated set, which is what the P1 memo reads: how many observations a human
judged, how many were faithful, and the named defects.

    tools/dash/obs_audit.py             # summary + one line per rating
    tools/dash/obs_audit.py --json      # machine-readable, for the memo
    tools/dash/obs_audit.py --verdict false

A rating records the sha1 of the episode row it was raised against and
whether the judge had the camera (src:"live") or only the transcript
(src:"walk"). Ratings whose row no longer matches are reported STALE rather
than silently counted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT_FILE = ROOT / "data" / "review" / "obs_audit.jsonl"
EPISODES = ROOT / "data" / "episodes"
TARGET = 50


def current_ratings() -> list[dict]:
    if not AUDIT_FILE.is_file():
        return []
    state: dict[str, dict] = {}
    for line in AUDIT_FILE.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = f"{rec.get('episode')}:{rec.get('i')}"
        if rec.get("action") == "unrate":
            state.pop(key, None)
        else:
            state[key] = rec
    return sorted(state.values(), key=lambda r: (r["episode"], r["i"]))


def row_sha(episode: str, i: int) -> str | None:
    path = EPISODES / f"{episode}.jsonl"
    if not path.is_file() or path.parent != EPISODES:
        return None
    with path.open("rb") as fh:
        for n, raw in enumerate(fh):
            if n == i:
                return hashlib.sha1(raw).hexdigest()[:16]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verdict", help="only this verdict (faithful/false/missing/misleading)")
    args = ap.parse_args()

    ratings = current_ratings()
    for r in ratings:
        sha = row_sha(r["episode"], r["i"])
        r["stale"] = bool(r.get("sha1")) and sha is not None and sha != r["sha1"]
    if args.verdict:
        ratings = [r for r in ratings if r.get("verdict") == args.verdict]

    if args.json:
        json.dump({"ratings": ratings, "total": len(ratings), "target": TARGET},
                  sys.stdout, indent=2)
        print()
        return 0

    by_v: dict[str, int] = {}
    for r in ratings:
        by_v[r.get("verdict", "?")] = by_v.get(r.get("verdict", "?"), 0) + 1
    counts = "  ".join(f"{v}:{n}" for v, n in sorted(by_v.items()))
    print(f"{len(ratings)}/{TARGET} rated   {counts}")
    for r in ratings:
        stale = "  STALE" if r.get("stale") else ""
        note = f"  — {r['note']}" if r.get("note") else ""
        print(f"  {r['episode']}:{r['i']}  {r.get('verdict','?'):<11} "
              f"({r.get('src','?')}){note}{stale}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
