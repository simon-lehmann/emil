#!/usr/bin/env python3
"""flagged.py — resolve dataset review flags back to the rows they mark.

The dashboard's training-data explorer appends flags to
data/review/dataset_flags.jsonl (append-only: a flag and an unflag are both
records). This prints the CURRENT flagged set with each row's content, which is
what an analysis pass reads.

    tools/dash/flagged.py                 # summary: one line per flagged row
    tools/dash/flagged.py --full          # + the whole row, for analysis
    tools/dash/flagged.py --json          # machine-readable, for piping
    tools/dash/flagged.py --reason wrong-action

A flag records the sha1 of the row it was raised against. If the dataset is
rebuilt, indices move, and a flag whose hash no longer matches is reported as
STALE rather than silently pointing at whatever row landed on that index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLAG_FILE = ROOT / "data" / "review" / "dataset_flags.jsonl"
TRAIN_DIR = ROOT / "train" / "data"


def current_flags() -> list[dict]:
    if not FLAG_FILE.is_file():
        return []
    state: dict[str, dict] = {}
    for line in FLAG_FILE.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = f"{rec.get('file')}:{rec.get('i')}"
        if rec.get("action") == "unflag":
            state.pop(key, None)
        else:
            state[key] = rec
    return sorted(state.values(), key=lambda r: (r["file"], r["i"]))


def row_at(name: str, i: int) -> tuple[dict | None, str | None]:
    path = TRAIN_DIR / name
    if not path.is_file() or path.parent != TRAIN_DIR:
        return None, None
    with path.open("rb") as fh:
        for n, raw in enumerate(fh):
            if n == i:
                sha = hashlib.sha1(raw).hexdigest()[:16]
                try:
                    return json.loads(raw), sha
                except json.JSONDecodeError:
                    return {"_unparsed": raw.decode("utf-8", "replace")}, sha
    return None, None


def summarize(row: dict) -> str:
    """What the row teaches: the last assistant turn's calls, else its text."""
    msgs = row.get("messages") or []
    asst = next((m for m in reversed(msgs) if m.get("role") == "assistant"), None)
    if not asst:
        return "—"
    calls = asst.get("tool_calls") or []
    if calls:
        return " → ".join((c.get("function") or c).get("name", "?") for c in calls)
    return (asst.get("content") or "").replace("\n", " ")[:100]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="print the whole row, not just a summary")
    ap.add_argument("--json", action="store_true", help="emit JSON (flag + row) per line")
    ap.add_argument("--reason", help="only this reason")
    args = ap.parse_args()

    flags = current_flags()
    if args.reason:
        flags = [f for f in flags if f.get("reason") == args.reason]
    if not flags:
        print("no flagged rows", file=sys.stderr)
        return 0

    for f in flags:
        row, sha = row_at(f["file"], f["i"])
        stale = sha is not None and f.get("sha1") and sha != f["sha1"]
        if args.json:
            print(json.dumps({"flag": f, "stale": bool(stale), "row": row}))
            continue
        mark = "  STALE — row changed since flagging" if stale else ""
        print(f"\n{'=' * 78}")
        print(f"{f['file']} #{f['i']}  [{f.get('reason')}]{mark}")
        if f.get("note"):
            print(f"  note: {f['note']}")
        if row is None:
            print("  row not found (file rebuilt or removed)")
            continue
        print(f"  teaches: {summarize(row)}")
        if args.full:
            print(json.dumps(row, indent=1))
    if not args.json:
        print(f"\n{len(flags)} flagged row(s) from {FLAG_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
