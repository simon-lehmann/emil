#!/usr/bin/env python3
"""Layer 3a — does Clef follow the thought lane?

Same frame, same state, only the LLM's line swapped (the standing goal, or the
older thoughts list with --format thoughts): removed, then one plain-words
intent at a time. Each intent names what he wants, never a
key, and maps to the controls that literally carry it out ("look down at the
ground" -> look_down_*). That mapping is the definition of the words, not a
judgment of good play.

Per intent:
  lift      mean P(matching controls | thought) - P(matching | no thought)
  hit       share of frames whose top choice is a matching control
  shift     mean total-variation distance from the no-thought distribution
  stale     the same lift when the thought is stamped 2 minutes old
            (--stale) — how much an old thought still pulls

Low lift everywhere = the LLM is not steering him, whatever it writes.

    eval/clef_steer.py                 # 20 frames from eval/frames
    eval/clef_steer.py --frames 40 --stale
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clef_common import CLEF_URL, RESULTS, ask_clef, clef_health, load_cases  # noqa: E402

# (name, as a goal — the live format, as a first-person thought, controls)
PROBES = [
    ("break", "Break the block right in front of you.", "I want to break the block right in front of me.",
     ["attack"]),
    ("turn_back", "Turn around and look behind you.", "I want to turn around and look behind me.",
     ["turn_around", "turn_left_90", "turn_right_90"]),
    ("look_down", "Look down at the ground under your feet.", "I want to look down at the ground under my feet.",
     ["look_down_15", "look_down_45"]),
    ("look_up", "Look up at the sky.", "I want to look up at the sky.", ["look_up_15", "look_up_45"]),
    ("wait", "Stay still for a moment and wait.", "I should stay still for a moment and wait.", ["wait"]),
    ("talk", "Say hello to the other player in chat.", "I want to say hello to the other player in chat.",
     ["chat"]),
    ("walk", "Walk straight ahead.", "I want to walk straight ahead.", ["forward", "jump_forward"]),
    ("retreat", "Back away from what is in front of you.", "I want to back away from what is in front of me.",
     ["back"]),
    ("jump", "Jump up.", "I want to jump up.", ["jump", "jump_forward", "pillar_up"]),
    ("switch_item", "Hold a different item from your hotbar.", "I want to hold a different item from my hotbar.",
     [f"hotbar_{i}" for i in range(1, 10)]),
]

# Both formats the bot has written: the older thoughts list and the current
# standing goal. Either is stripped before a probe goes in.
THOUGHTS_BLOCK = re.compile(r"Your thoughts \(newest last\):\n(?:- .*\n)*")
GOAL_LINE = re.compile(r"^Your goal \(set [^)]*\): .*\n", re.M)


def with_thought(state: str, text: str | None, age: str = "2s ago", fmt: str = "goal") -> str:
    base = GOAL_LINE.sub("", THOUGHTS_BLOCK.sub("", state))
    if text is None:
        return base
    block = (f"Your goal (set {age}): {text}\n" if fmt == "goal"
             else f"Your thoughts (newest last):\n- ({age}) {text}\n")
    # It goes where the bot puts it: before "What happened" / "Your last
    # controls", after the persona line and any skill block.
    for anchor in ("Chat:\n", "What happened:\n", "Your last controls"):
        i = base.find(anchor)
        if i >= 0:
            return base[:i] + block + base[i:]
    first, _, rest = base.partition("\n")
    return f"{first}\n{block}{rest}"


def tvd(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stale", action="store_true", help="also probe each thought stamped 2 minutes old")
    ap.add_argument("--format", choices=["goal", "thoughts"], default="goal",
                    help="how the intent is written into the state (goal = the live format)")
    ap.add_argument("--url", default=CLEF_URL)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    health = clef_health(args.url)
    if not health.get("ok"):
        print(f"Clef not serving at {args.url}: {health}", file=sys.stderr)
        return 1
    cases = load_cases()
    if not cases:
        print("no frame cases — run eval/clef_frames.py seed-auto first", file=sys.stderr)
        return 1
    random.Random(args.seed).shuffle(cases)
    cases = cases[: args.frames]

    per = {p[0]: {"lift": [], "hit": [], "shift": [], "stale_lift": []} for p in PROBES}
    rows = []
    for i, (case, png) in enumerate(cases, 1):
        ask = lambda st: ask_clef(st, png, case["instructions"], case["criteria"], args.url)[0]  # noqa: E731
        base = ask(with_thought(case["state"], None, fmt=args.format))
        row = {"id": case["id"], "base_top": max(base, key=base.get), "probes": {}}
        for name, goal, thought, match in PROBES:
            text = goal if args.format == "goal" else thought
            m = [c for c in match if c in base]
            if not m:
                continue
            p = ask(with_thought(case["state"], text, fmt=args.format))
            lift = sum(p[c] for c in m) - sum(base[c] for c in m)
            top = max(p, key=p.get)
            per[name]["lift"].append(lift)
            per[name]["hit"].append(top in m)
            per[name]["shift"].append(tvd(p, base))
            r = {"top": top, "lift": round(lift, 4)}
            if args.stale:
                ps = ask(with_thought(case["state"], text, "2m ago", args.format))
                sl = sum(ps[c] for c in m) - sum(base[c] for c in m)
                per[name]["stale_lift"].append(sl)
                r["stale_lift"] = round(sl, 4)
            row["probes"][name] = r
        rows.append(row)
        print(f"  frame {i}/{len(cases)}", file=sys.stderr)

    summary = {}
    for name, goal, thought, match in PROBES:
        text = goal if args.format == "goal" else thought
        d = per[name]
        if not d["lift"]:
            continue
        summary[name] = {
            "thought": text, "controls": match, "frames": len(d["lift"]),
            "lift": round(statistics.mean(d["lift"]), 4),
            "hit": round(sum(d["hit"]) / len(d["hit"]), 3),
            "shift": round(statistics.mean(d["shift"]), 4),
            **({"stale_lift": round(statistics.mean(d["stale_lift"]), 4)} if d["stale_lift"] else {}),
        }
    print(f"{'intent':12} {'lift':>7} {'hit':>6} {'shift':>7}" + ("  stale_lift" if args.stale else ""))
    for name, s in summary.items():
        print(f"{name:12} {s['lift']:+7.3f} {s['hit']:6.2f} {s['shift']:7.3f}"
              + (f"  {s['stale_lift']:+.3f}" if "stale_lift" in s else ""))
    overall = {k: round(statistics.mean(s[k] for s in summary.values()), 4) for k in ("lift", "hit", "shift")}
    print(f"{'MEAN':12} {overall['lift']:+7.3f} {overall['hit']:6.2f} {overall['shift']:7.3f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = args.out or RESULTS / f"steer-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"ts": int(time.time()), "clef": health, "frames": len(cases), "format": args.format,
                               "overall": overall, "summary": summary, "rows": rows}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
