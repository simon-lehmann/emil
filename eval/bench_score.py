#!/usr/bin/env python3
"""Aggregate a bench run (eval/bench.sh) into bench.json + bench.md.

Joins the runner's world-truth results (results.jsonl: pass/seconds per
scenario) with per-scenario episode telemetry (turns, tool calls, error rate,
error categories) into one comparable scoreboard. The headline is
`stages_passed` + per-stage seconds; the episode numbers explain *why* a stage
went the way it did, they are never the score.
"""
import argparse
import json
import pathlib
import re
import sys


def episode_stats(path: str) -> dict:
    out = {
        "turns": 0, "tool_calls": 0, "tool_errors": 0,
        "errors_by_tool": {}, "top_errors": {}, "end_turns": 0,
    }
    if not path or not pathlib.Path(path).exists():
        out["missing"] = True
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = r.get("kind")
        if k == "turn":
            out["turns"] += 1
        elif k == "action":
            out["tool_calls"] += 1
            if r.get("name") == "end_turn":
                out["end_turns"] += 1
        elif k == "result" and r.get("is_error"):
            out["tool_errors"] += 1
            name = r.get("name", "?")
            out["errors_by_tool"][name] = out["errors_by_tool"].get(name, 0) + 1
            # digit-stripped so coordinate/count variants collapse
            sig = re.sub(r"\d+", "N", str(r.get("content", "")))[:70]
            out["top_errors"][sig] = out["top_errors"].get(sig, 0) + 1
    out["top_errors"] = dict(
        sorted(out["top_errors"].items(), key=lambda kv: -kv[1])[:5])
    calls = out["tool_calls"]
    out["error_rate"] = round(out["tool_errors"] / calls, 3) if calls else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run = pathlib.Path(args.run_dir)

    meta = json.loads((run / "meta.json").read_text())
    rows = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines() if l.strip()]
    for row in rows:
        row["episode_stats"] = episode_stats(row.get("episode", ""))

    passed = sum(1 for r in rows if r["pass"])
    total_calls = sum(r["episode_stats"]["tool_calls"] for r in rows)
    total_errors = sum(r["episode_stats"]["tool_errors"] for r in rows)
    summary = {
        "stages_passed": passed,
        "stages_total": len(rows),
        "total_seconds": sum(r["seconds"] for r in rows),
        "tool_calls": total_calls,
        "tool_errors": total_errors,
        "error_rate": round(total_errors / total_calls, 3) if total_calls else None,
    }
    bench = {"meta": meta, "summary": summary, "scenarios": rows}
    (run / "bench.json").write_text(json.dumps(bench, indent=2) + "\n")

    md = [f"# Bench — {meta['run_id']}", ""]
    md.append(f"- model: **{meta['model']}**  ·  bot: `{meta['bot_rev']}`"
              f"{' (dirty)' if meta.get('bot_dirty') else ''}  ·  tool_choice: {meta.get('tool_choice')}")
    md.append(f"- seed: `{meta['seed']}`  ·  difficulty: {meta['difficulty']}"
              f"  ·  suite v{meta['suite_version']}")
    md.append("")
    md.append(f"## Headline: **{passed}/{len(rows)} stages**"
              f"  ·  overall tool-error rate {summary['error_rate']:.0%}"
              if summary["error_rate"] is not None else
              f"## Headline: **{passed}/{len(rows)} stages**")
    md.append("")
    md.append("| stage | result | time | turns | calls | err rate |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        es = r["episode_stats"]
        res = "**PASS**" if r["pass"] else f"fail ({r['count']}/{r['target']})"
        rate = f"{es['error_rate']:.0%}" if es["error_rate"] is not None else "—"
        md.append(f"| {r['id']} | {res} | {r['seconds']}s | {es['turns']}"
                  f" | {es['tool_calls']} | {rate} |")
    md.append("")
    for r in rows:
        es = r["episode_stats"]
        if not es["top_errors"]:
            continue
        md.append(f"### {r['id']} — top errors")
        for sig, n in es["top_errors"].items():
            md.append(f"- {n}× `{sig}`")
        md.append("")
    (run / "bench.md").write_text("\n".join(md) + "\n")
    print((run / "bench.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
