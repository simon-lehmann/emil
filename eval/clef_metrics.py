#!/usr/bin/env python3
"""Layer 1 — behaviour metrics from Clef-driven episodes. No GPU, no server.

Reads the `clef` rows the bot writes every step (choice, all probabilities,
outcome, state text, timings) plus `thought`, `clef_type` and `event` rows, and
reports what the policy actually did with its body:

  effect      share of acting steps that changed the world or moved him
  waste       blocked steps, swings at nothing, failed pillars, abandoned
              chat — the action happened and nothing came of it
  stuck       runs of >=3 identical (control, failed outcome) in a row
  dither      a turn immediately undone by the opposite turn of the same
              size, forward/back and left/right ping-pong
  wait        share of steps spent on `wait`
  confidence  top-1 probability and normalised entropy of the full menu
  latency     step / Clef / render milliseconds
  output      blocks broken by kind, blocks placed, metres moved, deaths
  chat        chat sessions opened vs sent; player lines answered (and how
              fast) vs ignored

Numbers describe behaviour; they do not grade it. Whether 40% waiting is
good Minecraft is a judgment this script does not make.

    eval/clef_metrics.py                       # newest Clef episode
    eval/clef_metrics.py --last 5              # newest five, one row each
    eval/clef_metrics.py data/episodes/ep-*-EmilC.jsonl --json out.json
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPISODES = ROOT / "data" / "episodes"

# Outcome text -> class. Order matters: first match wins. Mirrors the strings
# bot/src/clef.rs writes; an unmatched outcome lands in "other" and is listed
# so a new outcome wording shows up instead of silently miscounting.
OUTCOME_CLASSES = [
    ("broke", re.compile(r"^broke the block")),
    ("placed", re.compile(r"^placed .* below you|^\w[\w ]*: \d+ -> \d+|^used up the ")),
    ("hit", re.compile(r"^hit;")),
    ("said", re.compile(r'^said "')),
    ("held", re.compile(r"^holding |^empty hand")),
    ("waited", re.compile(r"^waited")),
    ("looked", re.compile(r"^crosshair on ")),
    ("sneak", re.compile(r"sneaking")),
    ("used", re.compile(r"^right-clicked")),
    # waste: the control ran and nothing came of it
    ("blocked", re.compile(r"^blocked, moved")),
    ("swing_miss", re.compile(r"^swung at nothing")),
    ("dig_abandoned", re.compile(r"^crosshair left the .* before it broke")),
    ("dig_timeout", re.compile(r"still not broken after")),
    ("pillar_fail", re.compile(r"^jumped but rose only|^nothing placed below you")),
    ("chat_abandoned", re.compile(r"^closed chat without sending|^chat closed")),
    ("no_finish", re.compile(r"^the body did not finish")),
    ("moved", re.compile(r"^moved [\d.]+ blocks?|^jumped, now")),
    ("unchanged", re.compile(r"^nothing changed")),
]
WASTE = {"blocked", "swing_miss", "dig_abandoned", "dig_timeout", "pillar_fail", "chat_abandoned", "no_finish", "unchanged"}
EFFECT = {"broke", "placed", "hit", "said", "held", "moved", "used", "sneak"}
# Steps that act on the world or the body (looking and waiting are excluded).
NEUTRAL = {"looked", "waited"}

OPPOSITE = {"left": "right", "right": "left", "forward": "back", "back": "forward"}


def classify(outcome: str) -> str:
    for name, rx in OUTCOME_CLASSES:
        if rx.search(outcome):
            return name
    return "other"


def moved_m(outcome: str) -> float:
    m = re.search(r"moved ([\d.]+) block", outcome)
    return float(m.group(1)) if m else 0.0


def read_rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # half-written last line of a live episode


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def norm_entropy(probs: dict) -> float | None:
    ps = [p for p in probs.values() if p > 0]
    if len(ps) < 2:
        return None
    h = -sum(p * math.log(p) for p in ps)
    return h / math.log(len(probs))


def dither_pair(a: str, b: str) -> bool:
    """`b` immediately undoes `a`."""
    ma = re.match(r"turn_(left|right)_(\d+)$", a)
    mb = re.match(r"turn_(left|right)_(\d+)$", b)
    if ma and mb:
        return ma.group(1) != mb.group(1) and ma.group(2) == mb.group(2)
    ma = re.match(r"look_(up|down)_(\d+)$", a)
    mb = re.match(r"look_(up|down)_(\d+)$", b)
    if ma and mb:
        return ma.group(1) != mb.group(1) and ma.group(2) == mb.group(2)
    return OPPOSITE.get(a) == b


CHAT_LINE = re.compile(r"^- \((\d+)(s|m) ago\) (.+)$")


def chat_lines(state: str) -> list[tuple[str, int]]:
    """Player lines in the state's `Chat:` block: (line, seconds ago)."""
    out, inside = [], False
    for line in state.splitlines():
        if line == "Chat:":
            inside = True
            continue
        if inside:
            m = CHAT_LINE.match(line)
            if not m:
                break
            out.append((m.group(3), int(m.group(1)) * (60 if m.group(2) == "m" else 1)))
    return out


def analyse(path: Path) -> dict | None:
    steps, thoughts, typing, events = [], 0, [], []
    for r in read_rows(path):
        k = r.get("kind")
        if k == "clef":
            steps.append(r)
        elif k == "thought":
            thoughts += 1
        elif k == "clef_type":
            typing.append(r)
        elif k == "event":
            events.append(r)
    if not steps:
        return None

    classes = [classify(s.get("outcome", "")) for s in steps]
    choices = [s.get("choice", "") for s in steps]
    acting = [c for c in classes if c not in NEUTRAL]
    n = len(steps)

    # Stuck: >=3 consecutive identical (choice, outcome class) with a waste class.
    stuck_runs, run = [], 1
    for i in range(1, n + 1):
        same = i < n and choices[i] == choices[i - 1] and classes[i] == classes[i - 1]
        if same:
            run += 1
            continue
        if run >= 3 and classes[i - 1] in WASTE:
            stuck_runs.append(run)
        run = 1

    dithers = sum(1 for a, b in zip(choices, choices[1:]) if dither_pair(a, b))

    top1 = [max(s["probs"].values()) for s in steps if s.get("probs")]
    ents = [e for e in (norm_entropy(s["probs"]) for s in steps if s.get("probs")) if e is not None]

    broke = collections.Counter()
    for s, c in zip(steps, classes):
        if c == "broke":
            # The state is written BEFORE the control runs, so its crosshair
            # line names the block that then broke (logged as `hud` since the
            # line moved into the picture).
            m = re.search(r"^Crosshair: (.+?) \(", f"{s.get('state', '')}\n{s.get('hud', '')}", re.M)
            broke[m.group(1) if m else "?"] += 1
    placed = sum(1 for c in classes if c == "placed")
    metres = sum(moved_m(s.get("outcome", "")) for s in steps)

    # Chat: each new player line -> answered if a `said` lands within 60 s.
    # Heard time = the line's own age stamp, read off the first state (step or
    # typing) that shows it — he may first see a line while already typing.
    heard_at: dict[str, float] = {}
    for s in sorted(steps + typing, key=lambda r: r.get("ts_ms", r.get("ts", 0) * 1000)):
        t = s.get("ts_ms", s.get("ts", 0) * 1000) / 1000
        for line, age in chat_lines(s.get("state", "")):
            heard_at.setdefault(line, t - age)
    said_ts = [s["ts_ms"] / 1000 for s, c in zip(steps, classes) if c == "said"]
    answered, latencies = 0, []
    for line, t in heard_at.items():
        nxt = [x for x in said_ts if x >= t]
        if nxt and nxt[0] - t <= 60:
            answered += 1
            latencies.append(nxt[0] - t)
    chat_open = sum(1 for c in choices if c == "chat")

    dur_s = (steps[-1]["ts_ms"] - steps[0]["ts_ms"]) / 1000
    other = collections.Counter(s["outcome"] for s, c in zip(steps, classes) if c == "other")
    return {
        "episode": path.name.split(".jsonl")[0],
        "steps": n,
        "minutes": round(dur_s / 60, 1),
        "steps_per_min": round(n / (dur_s / 60), 1) if dur_s > 0 else None,
        "wait_share": round(classes.count("waited") / n, 3),
        "look_share": round(classes.count("looked") / n, 3),
        "effect_rate": round(sum(1 for c in acting if c in EFFECT) / len(acting), 3) if acting else None,
        "waste_rate": round(sum(1 for c in acting if c in WASTE) / len(acting), 3) if acting else None,
        "waste_by_kind": dict(collections.Counter(c for c in classes if c in WASTE).most_common()),
        "stuck_runs": len(stuck_runs),
        "stuck_steps": sum(stuck_runs),
        "stuck_longest": max(stuck_runs, default=0),
        "dither_rate": round(dithers / max(1, n - 1), 3),
        "top1_p50": round(statistics.median(top1), 3) if top1 else None,
        "entropy_p50": round(statistics.median(ents), 3) if ents else None,
        "step_ms_p50": pct([s.get("step_ms") for s in steps if s.get("step_ms")], 0.5),
        "step_ms_p90": pct([s.get("step_ms") for s in steps if s.get("step_ms")], 0.9),
        "clef_ms_p50": pct([s.get("clef_ms") for s in steps if s.get("clef_ms")], 0.5),
        "snap_ms_p50": pct([s.get("snap_ms") for s in steps if s.get("snap_ms")], 0.5),
        "blocks_broken": sum(broke.values()),
        "broken_by_kind": dict(broke.most_common(8)),
        "blocks_placed": placed,
        "metres_moved": round(metres, 1),
        "deaths": sum(1 for e in events if e.get("event") == "died"),
        "thoughts_per_min": round(thoughts / (dur_s / 60), 2) if dur_s > 0 else None,
        "chat_opened": chat_open,
        "chat_sent": classes.count("said"),
        "player_lines_heard": len(heard_at),
        "player_lines_answered_60s": answered,
        "answer_latency_s_p50": round(statistics.median(latencies), 1) if latencies else None,
        "choice_top": dict(collections.Counter(choices).most_common(8)),
        "unclassified_outcomes": dict(other.most_common(5)),
    }


def clef_episodes() -> list[Path]:
    out = []
    for p in sorted(EPISODES.glob("ep-*.jsonl*"), key=lambda p: p.stat().st_mtime, reverse=True):
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", errors="replace") as fh:
            head = "".join(fh.readline() for _ in range(5))
        if '"kind":"clef' in head or '"driver":"clef"' in head:
            out.append(p)
    return out


SUMMARY_COLS = [
    ("episode", "episode"), ("steps", "steps"), ("minutes", "min"), ("steps_per_min", "steps/min"),
    ("effect_rate", "effect"), ("waste_rate", "waste"), ("wait_share", "wait"),
    ("stuck_runs", "stuck runs"), ("stuck_longest", "longest"), ("dither_rate", "dither"),
    ("top1_p50", "top1"), ("entropy_p50", "entropy"), ("step_ms_p50", "step ms"),
    ("blocks_broken", "broke"), ("blocks_placed", "placed"), ("metres_moved", "metres"),
    ("deaths", "deaths"), ("player_lines_answered_60s", "answered"), ("player_lines_heard", "heard"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="*", type=Path, help="episode files (default: newest Clef episode)")
    ap.add_argument("--last", type=int, default=1, help="with no files: the newest N Clef episodes")
    ap.add_argument("--min-steps", type=int, default=50, help="skip episodes shorter than this")
    ap.add_argument("--json", type=Path, help="also write the full per-episode metrics here")
    args = ap.parse_args()

    paths = args.episodes or clef_episodes()[: args.last]
    results = [r for r in (analyse(p) for p in paths) if r and r["steps"] >= args.min_steps]
    if not results:
        print("no Clef episodes with enough steps", file=sys.stderr)
        return 1
    print(" | ".join(h for _, h in SUMMARY_COLS))
    print(" | ".join("---" for _ in SUMMARY_COLS))
    for r in results:
        print(" | ".join("" if r[k] is None else str(r[k]) for k, _ in SUMMARY_COLS))
    if len(results) == 1:
        r = results[0]
        print()
        for k in ("waste_by_kind", "broken_by_kind", "choice_top", "unclassified_outcomes"):
            print(f"{k}: {r[k]}")
        print(f"latency ms: step p50 {r['step_ms_p50']} p90 {r['step_ms_p90']}, "
              f"clef p50 {r['clef_ms_p50']}, render p50 {r['snap_ms_p50']}")
        print(f"chat: opened {r['chat_opened']}, sent {r['chat_sent']}, "
              f"answer latency p50 {r['answer_latency_s_p50']} s; thoughts/min {r['thoughts_per_min']}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
