#!/usr/bin/env python3
"""Aggregate a bench run (eval/bench.sh) into bench.json + bench.md.

Joins the runner's world-truth results (results.jsonl: milestones and their
hit times per stage) with per-scenario episode telemetry into one comparable
scoreboard, and appends a one-line summary to eval/results/history.jsonl so
progress across checkpoints is a table rather than a manual diff of markdown.

Scoring is deliberately NOT binary. A stage scores

    0.5 * (milestones hit / milestones total) + 0.5 * (completed ? 1 : 0)

which is the standard partial-credit formulation used by agentic benchmarks
that hit the same wall we did: with a pure pass/fail objective, an agent that
gets four of five steps right is indistinguishable from one that stood still,
and for most of this suite's history nearly every stage read 0. Completion
still carries half the weight on its own, so partial credit never adds up to
"as good as finishing".

The episode numbers (turns, calls, error mix, latency) explain *why* a stage
went the way it did. They are never the score.
"""
import argparse
import hashlib
import json
import pathlib
import re
import statistics
import sys

# Error taxonomy. The point is not the label but the axis it implicates: a run
# drowning in `naming` errors needs a different fix from one drowning in
# `precondition` errors, and the old single "error rate" number could not tell
# them apart. Order matters — first match wins.
ERROR_CLASSES = [
    ("harness_refusal", re.compile(
        r"duplicate call|nearly identical|has now failed|truncated or invalid"
        r"|not executed|already made this exact call", re.I)),
    ("naming", re.compile(
        r"don't recognize|did you mean|no recipe known|unknown item", re.I)),
    ("precondition", re.compile(
        r"you don't have any|not enough|get some first|need \d+", re.I)),
    ("world", re.compile(
        r"line of sight|within reach|can't see|can't reach|must be smelted"
        r"|no path|too far", re.I)),
]


# `controls::Cause` → the same axes the regexes above implicate. Since the
# 2026-07-26 controls overhaul a control's result is JSON carrying a machine
# `cause`, so the class is READ rather than guessed from English. The regex path
# survives for the awaited activities that still return prose (craft, smelt,
# equip, chest, place) and for pre-cut episodes.
CAUSE_CLASSES = {
    "bad_call": "harness_refusal",
    "missing_item": "precondition",
    "missing_station": "precondition",
    "wrong_tool_tier": "precondition",
    "unreachable": "world",
    "out_of_reach": "world",
    "no_target": "world",
    "focus_mismatch": "world",
    "screen_closed": "world",
    "no_effect": "world",
    "interrupted": "other",
    "timeout": "other",
}


def cause_of(content: str) -> str | None:
    """The `cause` field of a JSON control result, if this is one.

    Cheap pre-check before parsing: the overwhelming majority of rows are either
    prose or a success, and a scorer runs over every result of every stage.
    """
    c = content or ""
    if not (c.startswith("{") and '"cause"' in c):
        return None
    try:
        v = json.loads(c)
    except (ValueError, TypeError):
        return None
    return v.get("cause") if isinstance(v, dict) else None


def classify(content: str) -> str:
    cause = cause_of(content)
    if cause:
        # An unknown cause is a real signal (the enum grew and this table did
        # not), so it surfaces under its own name rather than as "other".
        return CAUSE_CLASSES.get(cause, f"cause:{cause}")
    for name, rx in ERROR_CLASSES:
        if rx.search(content or ""):
            return name
    return "other"


def episode_stats(path: str) -> dict:
    """Telemetry for one scenario's episode log.

    The error rate is taken over RESULT rows, not action rows. Results and
    actions are not one-to-one: the agent loop reports a result for calls it
    refuses to execute (round-deduped calls, truncated tool arguments) without
    ever starting them, so dividing errors by actions produced rates above
    100% — 128% and 159% appear in real runs under the old scorer.
    """
    out = {
        "turns": 0, "actions": 0, "results": 0, "tool_errors": 0,
        "errors_by_tool": {}, "errors_by_class": {}, "top_errors": {},
        "end_turns": 0, "notices": 0,
        "median_decision_s": None, "median_turn_s": None,
        # Present even on the missing-episode path: a stage whose bot died
        # before writing an episode still has to render in the table.
        "error_rate": None,
    }
    if not path or not pathlib.Path(path).exists():
        out["missing"] = True
        return out

    turn_ts: list[int] = []
    decision_gaps: list[float] = []
    awaiting_decision: int | None = None

    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind, ts_ms = r.get("kind"), r.get("ts_ms")
        if kind == "turn":
            out["turns"] += 1
            if ts_ms:
                turn_ts.append(ts_ms)
                awaiting_decision = ts_ms
        elif kind == "action":
            out["actions"] += 1
            if r.get("name") == "end_turn":
                out["end_turns"] += 1
            # Observation -> first action of that turn: the model's decision
            # latency, the metric that was historically our top blocker and
            # that the old scoreboard never reported at all.
            if awaiting_decision and ts_ms:
                decision_gaps.append((ts_ms - awaiting_decision) / 1000.0)
                awaiting_decision = None
        elif kind == "result":
            out["results"] += 1
            # A CANCELLED row is a consequence, not a failure: the round abort
            # (2026-07-26) stops a response at its first failing call and pairs
            # every later call with a "not executed" error. Counting those makes
            # one real failure look like a dozen, and inflates whichever tool
            # happened to be later in the chain. The failure itself is still
            # counted, one row earlier.
            if r.get("is_error") and not r.get("cancelled"):
                out["tool_errors"] += 1
                name = r.get("name", "?")
                content = str(r.get("content", ""))
                out["errors_by_tool"][name] = out["errors_by_tool"].get(name, 0) + 1
                cls = classify(content)
                out["errors_by_class"][cls] = out["errors_by_class"].get(cls, 0) + 1
                # digit-stripped so coordinate/count variants collapse
                sig = re.sub(r"\d+", "N", content)[:70]
                out["top_errors"][sig] = out["top_errors"].get(sig, 0) + 1
        elif kind == "event" and r.get("event") == "notice":
            out["notices"] += 1

    out["top_errors"] = dict(
        sorted(out["top_errors"].items(), key=lambda kv: -kv[1])[:5])
    out["errors_by_class"] = dict(
        sorted(out["errors_by_class"].items(), key=lambda kv: -kv[1]))
    out["error_rate"] = (round(out["tool_errors"] / out["results"], 3)
                         if out["results"] else None)
    if decision_gaps:
        out["median_decision_s"] = round(statistics.median(decision_gaps), 1)
    if len(turn_ts) > 1:
        periods = [(b - a) / 1000.0 for a, b in zip(turn_ts, turn_ts[1:])]
        out["median_turn_s"] = round(statistics.median(periods), 1)
    return out


def episode_era_stamps(path: str) -> dict:
    """Era stamps from an episode's `session` header (docs/INTERFACES.md §3).

    `prompt_rev` is DERIVED — sha256 over the exact system_prompt string,
    first 12 hex — so pre-A12 headers still yield one; a header that carries
    its own claim is checked against the derivation (the prompt bytes are the
    ground truth, so the derived value wins on mismatch). `harness_rev` /
    `result_shape` are read when the header (or its config) has them.
    """
    out = {"prompt_rev": None, "harness_rev": None, "result_shape": None,
           "prompt_rev_mismatch": False}
    if not path or not pathlib.Path(path).exists():
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict) or r.get("kind") != "session":
            continue
        sp = r.get("system_prompt")
        derived = (hashlib.sha256(sp.encode("utf-8")).hexdigest()[:12]
                   if isinstance(sp, str) else None)
        claimed = r.get("prompt_rev")
        out["prompt_rev"] = derived or claimed
        out["prompt_rev_mismatch"] = bool(claimed and derived
                                          and claimed != derived)
        out["harness_rev"] = r.get("harness_rev")
        cfg = r.get("config") if isinstance(r.get("config"), dict) else {}
        out["result_shape"] = r.get("result_shape") or cfg.get("result_shape")
        return out
    return out


def stage_score(row: dict) -> dict:
    """Partial-credit score plus the progress-shape numbers that explain it."""
    ms = row.get("milestones", [])
    total = len(ms)
    hit = sum(1 for m in ms if m.get("hit"))
    frac = hit / total if total else 0.0
    done = 1.0 if row.get("pass") else 0.0
    hit_times = [m["at_s"] for m in ms if m.get("hit") and m.get("at_s") is not None]
    last = max(hit_times) if hit_times else None
    # A row can arrive without `seconds` (runner killed between the poll loop
    # and the jq append) — everything derived from it goes None, never KeyError.
    sec = row.get("seconds")
    if sec is None:
        stall = None
    elif last is not None:
        stall = sec - last
    else:
        stall = sec
    # Pace against the oracle's par (calibrate.py --write-par): 1.0× is oracle
    # pace, latency-normalized so a slow-but-correct run is distinguishable
    # from a fast one across stages of very different length. Defined only for
    # completed stages — a timed-out stage's seconds measure the timeout, not
    # the agent.
    par = row.get("par_s")
    par_ratio = round(sec / par, 2) if (done and par and sec is not None) else None
    return {
        "score": round(0.5 * frac + 0.5 * done, 3),
        "par_ratio": par_ratio,
        "milestones_hit": hit,
        "milestones_total": total,
        "first_milestone_s": min(hit_times) if hit_times else None,
        "last_milestone_s": last,
        # How long the stage spun after its last bit of progress. A stage that
        # stalls at 30s and one that stalls at 500s fail identically under a
        # binary score but are completely different problems.
        "stall_s": stall,
    }


def bar(hit: int, total: int) -> str:
    return "▰" * hit + "▱" * (total - hit)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--no-history", action="store_true",
                    help="don't append to results/history.jsonl")
    args = ap.parse_args()
    run = pathlib.Path(args.run_dir)

    meta = json.loads((run / "meta.json").read_text())
    # Per-line parse: one truncated line (runner killed mid-append) used to
    # throw the whole scoring run away. Malformed lines are counted, not
    # silently dropped — the count is part of the run's honesty.
    rows, malformed = [], 0
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(r, dict) or "id" not in r:
            malformed += 1
            continue
        rows.append(r)

    # The denominator is what the run PROMISED (meta.stages_expected), not the
    # rows that survived: a runner that crashed after s1 used to score
    # suite=1.0 off a one-row results file. A stage with no row scores 0 and
    # carries died:true — absence of evidence is a zero, not a smaller suite.
    # (Runs from before the field default to the old surviving-rows behavior.)
    expected = list(meta.get("stages_expected") or [r["id"] for r in rows])
    for r in rows:
        if r["id"] not in expected:
            expected.append(r["id"])
    by_id = {r["id"]: r for r in rows}
    rows = []
    for sid in expected:
        rows.append(by_id.get(sid) or {
            "id": sid, "title": "(no result row)", "pass": False,
            "seconds": None, "timeout_s": None, "par_s": None,
            "bot_died": True, "died": True, "missing_row": True,
            "milestones": [], "episode": "", "trace": ""})
    for row in rows:
        row["episode_stats"] = episode_stats(row.get("episode", ""))
        row.update(stage_score(row))

    passed = sum(1 for r in rows if r.get("pass"))
    ms_hit = sum(r["milestones_hit"] for r in rows)
    ms_total = sum(r["milestones_total"] for r in rows)
    results_total = sum(r["episode_stats"]["results"] for r in rows)
    errors_total = sum(r["episode_stats"]["tool_errors"] for r in rows)
    suite = round(sum(r["score"] for r in rows) / len(rows), 3) if rows else 0.0

    by_class: dict[str, int] = {}
    for r in rows:
        for k, v in r["episode_stats"]["errors_by_class"].items():
            by_class[k] = by_class.get(k, 0) + v

    latencies = [r["episode_stats"]["median_decision_s"] for r in rows
                 if r["episode_stats"]["median_decision_s"] is not None]

    died_stages = [r["id"] for r in rows if r.get("bot_died") or r.get("died")]

    # Era stamps (docs/INTERFACES.md §3): prompt_rev/result_shape come from
    # the stage episodes' session headers; harness_rev from bench.sh's meta,
    # falling back to the header's build-time value once A12 stamps it. A run
    # whose stages disagree gets null — one run, one prompt.
    stamp_sets: dict[str, set] = {"prompt_rev": set(), "harness_rev": set(),
                                  "result_shape": set()}
    prompt_rev_mismatches = 0
    for r in rows:
        st = episode_era_stamps(r.get("episode") or "")
        prompt_rev_mismatches += 1 if st.pop("prompt_rev_mismatch") else 0
        for k, v in st.items():
            if v:
                stamp_sets[k].add(v)

    def _sole(vals: set):
        return next(iter(vals)) if len(vals) == 1 else None

    if not meta.get("harness_rev"):
        meta["harness_rev"] = _sole(stamp_sets["harness_rev"])
    meta["prompt_rev"] = _sole(stamp_sets["prompt_rev"])
    meta["result_shape"] = _sole(stamp_sets["result_shape"])

    summary = {
        "suite_score": suite,
        "stages_passed": passed,
        "stages_total": len(rows),
        "milestones_hit": ms_hit,
        "milestones_total": ms_total,
        "malformed_rows": malformed,
        "total_seconds": sum(r.get("seconds") or 0 for r in rows),
        "tool_calls": sum(r["episode_stats"]["actions"] for r in rows),
        "tool_results": results_total,
        "tool_errors": errors_total,
        "error_rate": round(errors_total / results_total, 3) if results_total else None,
        "errors_by_class": dict(sorted(by_class.items(), key=lambda kv: -kv[1])),
        "median_decision_s": (round(statistics.median(latencies), 1)
                              if latencies else None),
        # Surfaced separately from the score: a crashed stage says nothing
        # about capability, and a run with any of these is not a clean result.
        # Covers both bot crashes bench.sh witnessed and stages with no result
        # row at all (runner death).
        "stages_bot_died": len(died_stages),
        "died_stages": died_stages,
    }
    if prompt_rev_mismatches:
        # A header claiming a prompt_rev its own system_prompt doesn't hash to.
        summary["prompt_rev_mismatches"] = prompt_rev_mismatches
    bench = {"meta": meta, "summary": summary, "scenarios": rows}
    (run / "bench.json").write_text(json.dumps(bench, indent=2) + "\n")

    # ---- markdown ----------------------------------------------------------
    md = [f"# Bench — {meta['run_id']}", ""]
    md.append(f"- model: **{meta['model']}**  ·  bot: `{meta['bot_rev']}`"
              f"{' (dirty)' if meta.get('bot_dirty') else ''}"
              f"  ·  tool_choice: {meta.get('tool_choice')}")
    # The observation SHAPE belongs next to suite_version, not buried in
    # meta.json: a v2 run is not comparable to a v1 baseline, and the whole
    # point of printing the version is to stop someone comparing them anyway
    # (OBSERVATION_OVERHAUL.md §7, "suite comparability").
    shape = "obs v2 (4 layers)" if meta.get("obs_v2") else "obs v1 (flat list)"
    # Missing field defaults to False: EMIL_PROGRESSION_IMPERATIVES defaults
    # to 0 in config.rs and run/live.sh never sets it, so a meta that doesn't
    # record the knob is an imperative-free run (the v2 flip retired them).
    if not meta.get("progression_imperatives", False):
        shape += ", no imperatives"
    md.append(f"- seed: `{meta['seed']}`  ·  difficulty: {meta['difficulty']}"
              f"  ·  suite v{meta['suite_version']}  ·  {shape}")
    md.append("")
    md.append(f"## Headline: **{suite:.0%}** suite score"
              f"  ·  {passed}/{len(rows)} stages complete"
              f"  ·  {ms_hit}/{ms_total} milestones")
    md.append("")
    md.append("| stage | score | progress | done at | vs par | stalled | turns "
              "| calls | err | decide |")
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        es = r["episode_stats"]
        rate = f"{es['error_rate']:.0%}" if es["error_rate"] is not None else "—"
        # `is not None`, not truthiness: a scripted stand-in decides in 0.0 s,
        # and 0.0 rendering as "—" reads as "no data" instead of "instant".
        lat = (f"{es['median_decision_s']}s"
               if es["median_decision_s"] is not None else "—")
        stall = f"{r['stall_s']}s" if r.get("stall_s") is not None else "—"
        # A stage the bot crashed out of is not a capability result, and must
        # not read like one in the table.
        done_at = (f"{r.get('seconds')}s" if r.get("pass")
                   else ("**died**" if r.get("bot_died") else "—"))
        par_cell = f"{r['par_ratio']:.1f}×" if r.get("par_ratio") else "—"
        md.append(
            f"| {r['id']} | {r['score']:.2f} "
            f"| {bar(r['milestones_hit'], r['milestones_total'])} "
            f"{r['milestones_hit']}/{r['milestones_total']} "
            f"| {done_at} | {par_cell} | {stall} | {es['turns']} | {es['actions']} "
            f"| {rate} | {lat} |")
    md.append("")
    if died_stages:
        md.append(f"> ⚠ died (bot crash or no result row): "
                  f"{', '.join(died_stages)} — those stages score 0 and are "
                  f"not capability results; treat this run as unclean.")
        md.append("")
    if summary["errors_by_class"]:
        md.append("**Error mix:** " + "  ·  ".join(
            f"{k} {v}" for k, v in summary["errors_by_class"].items()))
        md.append("")

    md.append("## Milestone timelines")
    md.append("")
    for r in rows:
        if r.get("missing_row"):
            md.append(f"- **{r['id']}** — no result row (runner or bot died "
                      f"before this stage finished)")
            continue
        marks = []
        for m in r["milestones"]:
            star = "*" if m.get("completion") else ""
            marks.append(f"`{m['id']}{star}` {m['at_s']}s" if m["hit"]
                         else f"~~{m['id']}{star}~~")
        md.append(f"- **{r['id']}** — " + " → ".join(marks))
    md.append("")
    md.append("<sub>`*` marks the completion milestone. "
              "Stage score = 0.5·(milestones hit) + 0.5·(completed).</sub>")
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

    # ---- cross-run history --------------------------------------------------
    # One append-only line per run. Comparability still depends on seed and
    # suite_version matching, so both are carried on every row rather than
    # assumed.
    if not args.no_history:
        hist = run.parent / "history.jsonl"
        with open(hist, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "run_id": meta["run_id"],
                "seed": meta["seed"],
                "suite_version": meta["suite_version"],
                # Same comparability class as suite_version — bench_trend.py
                # groups on it so a hint-free v2 run can't average in with v1.
                "obs_v2": bool(meta.get("obs_v2")),
                # Default False = the merged-tree reality (config.rs env
                # default 0; live.sh leaves it unset).
                "progression_imperatives": bool(
                    meta.get("progression_imperatives", False)),
                "model": meta["model"],
                "model_path": meta.get("model_path"),
                "dataset_id": meta.get("dataset_id"),
                "bot_rev": meta["bot_rev"],
                "bot_dirty": meta.get("bot_dirty"),
                # Era stamps (docs/INTERFACES.md §3) — what surface produced
                # this point, so a trend row is auditable across the cut.
                "harness_rev": meta.get("harness_rev"),
                "prompt_rev": meta.get("prompt_rev"),
                "result_shape": meta.get("result_shape"),
                "suite_score": suite,
                "stages_passed": passed,
                "stages_total": len(rows),
                "milestones_hit": ms_hit,
                "milestones_total": ms_total,
                "error_rate": summary["error_rate"],
                "median_decision_s": summary["median_decision_s"],
                "per_stage": {r["id"]: r["score"] for r in rows},
                # A trend point with died stages is not a capability
                # measurement — bench_trend.py flags it instead of letting it
                # read as a regression (or hiding an inflated one).
                "died_stages": died_stages,
            }) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
