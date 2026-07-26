#!/usr/bin/env python3
"""Turn a bench episode jsonl into transcript JSON for the site's synced player.

Usage: episode_to_transcript.py <episode.jsonl> <video_epoch_ms> [end_s]

Emits [{t, kind, text}] where t is seconds relative to video start.
kinds: obs (harness -> model), reasoning / action (model), result (harness).
Entries before the video (t < 0) are clamped to 0 so the setup context shows
immediately; entries after end_s are dropped.
"""
import json
import sys


def compact_obs(obs_json: str) -> str:
    try:
        o = json.loads(obs_json)
    except json.JSONDecodeError:
        return obs_json[:200]
    parts = []
    if o.get("events"):
        parts.append("; ".join(o["events"])[:220])
    you = o.get("you", {})
    inv = o.get("inventory") or you.get("inventory")
    if inv:
        parts.append("inventory: " + (", ".join(inv) if isinstance(inv, list) else str(inv))[:120])
    if o.get("nearby_blocks"):
        parts.append("nearby: " + ", ".join(dict.fromkeys(o["nearby_blocks"]))[:120])
    if o.get("progression"):
        parts.append("progression: " + o["progression"][:220])
    return " · ".join(parts) or obs_json[:200]


def main():
    ep_path, epoch_ms = sys.argv[1], float(sys.argv[2])
    end_s = float(sys.argv[3]) if len(sys.argv) > 3 else None
    out = []
    for line in open(ep_path):
        d = json.loads(line)
        kind = d.get("kind")
        ts_ms = d.get("ts_ms") or (d.get("ts", 0) * 1000)
        t = max(0.0, round((ts_ms - epoch_ms) / 1000, 1))
        if end_s is not None and t > end_s:
            continue
        if kind == "turn":
            out.append({"t": t, "kind": "obs", "text": compact_obs(d["obs"])})
        elif kind == "reasoning":
            txt = d.get("text", "").strip()
            if txt:
                out.append({"t": t, "kind": "reasoning", "text": txt})
        elif kind == "action":
            args = json.dumps(d.get("arguments", {}), ensure_ascii=False)
            out.append({"t": t, "kind": "action", "text": f"{d.get('name')} {args}"})
        elif kind == "result":
            out.append({
                "t": t, "kind": "error" if d.get("is_error") else "result",
                "text": str(d.get("content", ""))[:400],
            })
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
