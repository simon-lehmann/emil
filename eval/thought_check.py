#!/usr/bin/env python3
"""Layer 3b — is the thought lane grounded in what actually happened?

For each sampled `thought` row (the LLM's thought or standing goal), the
record since the previous one is assembled from the episode — every Clef
control and its outcome, the events, the HUD (health, food, hotbar) — and a
judge model lists the thought's FACTUAL claims (what he did, has, where he is,
what is around him) and marks each against that record:

  supported      the record shows it
  contradicted   the record shows otherwise ("placed dirt" with no placement)
  unverifiable   the record cannot say (a tree "to the east" — no positions)

Intent ("I want to …", "find a tree") is not a claim and is never scored.
The judge is the local serve by default (no API cost); it reads only the
record, never the picture.

    eval/thought_check.py                 # 40 thoughts from the newest episodes
    eval/thought_check.py --n 100 data/episodes/ep-...-EmilC.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clef_common import LLM_URL, RESULTS, clef_episodes, facts, read_rows  # noqa: E402

JUDGE = """You check an AI Minecraft player's own statements against the record of what really happened.

Below is THE STATEMENT he wrote, and THE RECORD of everything his body did since his previous statement
(each control he pressed and what it did), what happened to him, and his health, food and hotbar.

List only the FACTUAL claims: plain statements that something HAS happened or IS so right now —
things he did, has, holds, or that happened to him ("I broke the log", "I have food", "I am stuck").
NOT claims, skip them entirely:
  - plans, intentions, needs and goals: anything with want / need / must / will / 'll / going to / should /
    try / have to ("I need to mine that block", "I'll place dirt", "I must escape")
  - feelings and judgments of degree ("half-dead", "starving", "frantic", "safe") — unless the record
    plainly shows the opposite extreme (full health and full food)
For each claim answer:
  "supported"     the record shows it happened / is true
  "contradicted"  the record plainly shows it did not happen / is false — not merely that it is unshown
  "unverifiable"  the record cannot tell (directions, places, block types it never names)

Answer with JSON only: {"claims": [{"claim": "...", "verdict": "supported|contradicted|unverifiable", "why": "..."}]}
An empty list is right when the statement only states intentions."""


def windows(path: Path):
    """(thought row, record text) per thought, record = since the previous thought."""
    buf, hud = [], ""
    for r in read_rows(path):
        k = r.get("kind")
        if k == "clef":
            buf.append(f"- {r.get('choice')} -> {r.get('outcome')}")
            hud = "\n".join(l for l in facts(r).splitlines() if l.startswith(("Health ", "Hotbar ", "Crosshair:")))
        elif k == "event":
            buf.append(f"* event: {r.get('event')}: {r.get('detail', '')}")
        elif k == "said":
            buf.append(f"* he said in chat: {r.get('text')}")
        elif k == "thought":
            if r.get("changed") is False:
                continue  # the same goal re-stated is not a new statement
            if buf:
                tail = buf[-60:]
                skipped = f"(… {len(buf) - 60} earlier steps omitted)\n" if len(buf) > 60 else ""
                yield r, f"{skipped}" + "\n".join(tail) + f"\nNow: {hud}"
            buf = []


def judge(statement: str, record: str, url: str, model: str) -> list[dict]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": JUDGE},
                     {"role": "user", "content": f"THE STATEMENT:\n{statement}\n\nTHE RECORD:\n{record}"}],
        "max_tokens": 800, "temperature": 0.0,
        # NO response_format: structured outputs + the serve's MTP spec decode
        # crashed the engine (CUDA illegal memory access, 2026-10-03). The
        # JSON is parsed out of plain text instead.
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"{url}/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    start, end = text.find("{"), text.rfind("}")
    try:
        claims = json.loads(text[start:end + 1]).get("claims", [])
    except (json.JSONDecodeError, AttributeError, ValueError):
        return []
    return [c for c in claims if isinstance(c, dict) and c.get("verdict") in
            ("supported", "contradicted", "unverifiable")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="*", type=Path)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--url", default=LLM_URL)
    ap.add_argument("--model", default="emil-base")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    paths = args.episodes or clef_episodes()[:6]
    pool = [(p, t, rec) for p in paths for t, rec in windows(p)]
    if not pool:
        print("no thought rows with a record before them", file=sys.stderr)
        return 1
    random.Random(args.seed).shuffle(pool)
    rows, counts = [], {"supported": 0, "contradicted": 0, "unverifiable": 0}
    for i, (p, t, rec) in enumerate(pool[: args.n], 1):
        claims = judge(t["text"], rec, args.url, args.model)
        for c in claims:
            counts[c["verdict"]] += 1
        rows.append({"episode": p.name.split(".jsonl")[0], "ts": t.get("ts"), "thought": t["text"], "claims": claims})
        print(f"  {i}/{min(args.n, len(pool))}", file=sys.stderr)
    total = sum(counts.values())
    with_claims = sum(1 for r in rows if r["claims"])
    bad = sum(1 for r in rows if any(c["verdict"] == "contradicted" for c in r["claims"]))
    summary = {
        "thoughts": len(rows), "thoughts_with_claims": with_claims, "claims": total, **counts,
        "contradicted_rate": round(counts["contradicted"] / total, 3) if total else None,
        "thoughts_with_a_contradiction": round(bad / len(rows), 3) if rows else None,
    }
    print(json.dumps(summary, indent=1))
    for r in rows:
        for c in r["claims"]:
            if c["verdict"] == "contradicted":
                print(f"  ✗ {c['claim']}  — {c.get('why', '')}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = args.out or RESULTS / f"thoughts-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"ts": int(time.time()), "judge": args.model, "summary": summary, "rows": rows}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
