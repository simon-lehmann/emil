#!/usr/bin/env python3
"""Aggregate a sweep of scored bench runs into per-stage + suite bootstrap
CIs, and compare two sweeps.

Why: the measured no-model noise floor is ~10% (BENCH_PLAN §6C), so a single
run's suite score is a point inside the noise. The sweep is the measurement
unit; this file is where its statistics live, so the verdict rule exists in
exactly one place:

    AGGREGATE   ./eval/bench_ci.py --sweep-id sweep-X --runs eval/results/sweep-X-t1 ...
    COMPARE     ./eval/bench_ci.py --compare eval/results/sweep-A/sweep.json \\
                                             eval/results/sweep-B/sweep.json

Aggregation REFUSES mixed conditions (seed, suite_version, obs_v2, model,
mode, progression_imperatives must match across trials): a sweep is N
repetitions of ONE condition, and averaging across conditions is the exact
mistake the era-fencing rules exist to prevent. Unclean trials (bot deaths,
dirty tree) don't refuse — they mark the whole sweep unclean, loudly, the
same honesty rule bench_score.py applies to a single run.

Comparison requires same seed/suite_version/obs_v2 and prints, per stage and
for the suite, the mean delta and a bootstrap CI on the delta; the verdict
line says SIGNIFICANT only when that CI excludes zero. Honesty note: with 3
trials a side, the bootstrap is a coarse instrument — it answers "is the
delta bigger than run-to-run scatter", nothing grander. More trials narrow
it; nothing here pretends otherwise.

Sweep rows append to eval/results/sweeps.jsonl — a SEPARATE ledger from
history.jsonl, so per-run tooling (bench_trend.py) never has to guess at a
row's shape.

Determinism: the bootstrap RNG is seeded with the sweep id(s), so re-running
the aggregation yields the same intervals.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

BOOTSTRAP_B = 10_000
# The comparability contract: a sweep is N repetitions of ONE condition.
MUST_MATCH = ("seed", "suite_version", "obs_v2", "model", "mode",
              "progression_imperatives")
# Two sweeps may differ in model/mode — that is what a comparison IS — but
# never in world or observation shape.
COMPARE_MATCH = ("seed", "suite_version", "obs_v2")


def load_bench(run_dir: str) -> dict:
    p = pathlib.Path(run_dir) / "bench.json"
    if not p.exists():
        raise SystemExit(f"{p} not found — was the run scored?")
    return json.loads(p.read_text())


def percentile(sorted_xs: list[float], q: float) -> float:
    """Nearest-rank on a pre-sorted list — no numpy on this box."""
    if not sorted_xs:
        raise ValueError("empty sample")
    i = min(len(sorted_xs) - 1, max(0, round(q * (len(sorted_xs) - 1))))
    return sorted_xs[i]


def bootstrap_ci(values: list[float], rng: random.Random,
                 b: int = BOOTSTRAP_B) -> tuple[float, float, float]:
    """(mean, lo95, hi95) — resamples the TRIALS, the unit of noise here."""
    n = len(values)
    mean = sum(values) / n
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return mean, percentile(means, 0.025), percentile(means, 0.975)


def bootstrap_delta_ci(a: list[float], b_vals: list[float],
                       rng: random.Random,
                       b: int = BOOTSTRAP_B) -> tuple[float, float, float]:
    """(mean_delta, lo95, hi95) for mean(b) - mean(a), independent resamples."""
    na, nb = len(a), len(b_vals)
    delta = sum(b_vals) / nb - sum(a) / na
    deltas = sorted(
        (sum(b_vals[rng.randrange(nb)] for _ in range(nb)) / nb
         - sum(a[rng.randrange(na)] for _ in range(na)) / na)
        for _ in range(b))
    return delta, percentile(deltas, 0.025), percentile(deltas, 0.975)


def condition(meta: dict) -> dict:
    return {k: meta.get(k) for k in MUST_MATCH}


def aggregate(sweep_id: str, run_dirs: list[str],
              results_root: pathlib.Path | None = None,
              no_ledger: bool = False) -> dict:
    if len(run_dirs) < 2:
        raise SystemExit("a sweep needs >= 2 scored runs; one run is an anecdote")
    benches = [load_bench(d) for d in run_dirs]
    metas = [b["meta"] for b in benches]

    conds = [condition(m) for m in metas]
    if any(c != conds[0] for c in conds[1:]):
        lines = "\n".join(f"  {m['run_id']}: {c}" for m, c in zip(metas, conds))
        raise SystemExit(
            f"trials are not one condition — refusing to aggregate:\n{lines}")

    expected = metas[0].get("stages_expected") or []
    for m in metas[1:]:
        if (m.get("stages_expected") or []) != expected:
            raise SystemExit("trials promised different stage lists — refusing")

    unclean = []
    for b in benches:
        s = b["summary"]
        if s.get("stages_bot_died"):
            unclean.append(f"{b['meta']['run_id']}: died {s['died_stages']}")
        if b["meta"].get("bot_dirty"):
            unclean.append(f"{b['meta']['run_id']}: dirty tree")

    rng = random.Random(sweep_id)
    by_stage = {}
    for sid in expected:
        rows = []
        for b in benches:
            row = next((r for r in b["scenarios"] if r["id"] == sid), None)
            # A missing row scored 0 upstream (denominator rule); mirror it.
            rows.append(row or {"score": 0.0, "pass": False, "seconds": None})
        scores = [float(r.get("score") or 0.0) for r in rows]
        mean, lo, hi = bootstrap_ci(scores, rng)
        by_stage[sid] = {
            "scores": scores,
            "mean": round(mean, 4), "lo95": round(lo, 4), "hi95": round(hi, 4),
            "passes": sum(1 for r in rows if r.get("pass")),
            "seconds": [r.get("seconds") for r in rows],
        }

    suite_scores = [float(b["summary"]["suite_score"]) for b in benches]
    s_mean, s_lo, s_hi = bootstrap_ci(suite_scores, rng)

    sweep = {
        "sweep_id": sweep_id,
        "trials": [m["run_id"] for m in metas],
        "condition": conds[0],
        "stages_expected": expected,
        "suite": {"scores": suite_scores, "mean": round(s_mean, 4),
                  "lo95": round(s_lo, 4), "hi95": round(s_hi, 4)},
        "stages": by_stage,
        "unclean": unclean,
    }

    root = results_root or (pathlib.Path(run_dirs[0]).parent)
    out_dir = root / sweep_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")

    if not no_ledger:
        with open(root / "sweeps.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "sweep_id": sweep_id, "trials": sweep["trials"],
                **conds[0],
                "suite_mean": sweep["suite"]["mean"],
                "suite_lo95": sweep["suite"]["lo95"],
                "suite_hi95": sweep["suite"]["hi95"],
                "unclean": bool(unclean),
            }) + "\n")

    print(f"# sweep {sweep_id} — {len(benches)} trials, "
          f"model {conds[0]['model']!r}, mode {conds[0]['mode']!r}, "
          f"seed {conds[0]['seed']!r}, suite v{conds[0]['suite_version']}")
    if unclean:
        print("UNCLEAN — not a capability result:")
        for u in unclean:
            print(f"  ! {u}")
    print(f"suite: {s_mean:.3f}  [{s_lo:.3f}, {s_hi:.3f}]  "
          f"trials={[round(x, 3) for x in suite_scores]}")
    for sid, st in by_stage.items():
        print(f"  {sid}: {st['mean']:.3f}  [{st['lo95']:.3f}, {st['hi95']:.3f}]"
              f"  passes {st['passes']}/{len(benches)}")
    print(f"artifacts: {out_dir / 'sweep.json'}")
    return sweep


def compare(path_a: str, path_b: str, allow_differ: tuple[str, ...] = ()) -> int:
    a = json.loads(pathlib.Path(path_a).read_text())
    b = json.loads(pathlib.Path(path_b).read_text())
    for k in COMPARE_MATCH:
        if k in allow_differ:
            # The ONE sanctioned way to compare across a condition: named on
            # the command line, so a cross-condition verdict is always a
            # deliberate experiment (e.g. the P1 obs_v2 A/B compares
            # obs_v2:false+imperatives against obs_v2:true — that PAIR is the
            # v1 condition as it actually ran), never an accident.
            if a["condition"].get(k) != b["condition"].get(k):
                print(f"DELIBERATE cross-condition compare on {k!r}: "
                      f"{a['condition'].get(k)!r} vs {b['condition'].get(k)!r}")
            continue
        if a["condition"].get(k) != b["condition"].get(k):
            raise SystemExit(
                f"sweeps differ on {k!r} ({a['condition'].get(k)!r} vs "
                f"{b['condition'].get(k)!r}) — comparing across worlds or "
                f"observation shapes is not a comparison (pass "
                f"--allow-differ {k} if this A/B is the experiment)")
    if a["stages_expected"] != b["stages_expected"]:
        raise SystemExit("sweeps promised different stage lists — refusing")
    for s in (a, b):
        if s.get("unclean"):
            print(f"UNCLEAN side {s['sweep_id']}: {s['unclean']} — verdicts "
                  f"below are not capability results")

    rng = random.Random(a["sweep_id"] + b["sweep_id"])
    print(f"# {a['sweep_id']} ({a['condition']['model']}) vs "
          f"{b['sweep_id']} ({b['condition']['model']}) — "
          f"delta = B - A, 95% bootstrap CI")
    exit_code = 0

    def line(label: str, xs_a: list[float], xs_b: list[float]) -> None:
        d, lo, hi = bootstrap_delta_ci(xs_a, xs_b, rng)
        sig = lo > 0 or hi < 0
        verdict = "SIGNIFICANT" if sig else "within noise"
        print(f"  {label}: {sum(xs_a)/len(xs_a):.3f} -> "
              f"{sum(xs_b)/len(xs_b):.3f}  delta {d:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]  {verdict}")

    line("suite", a["suite"]["scores"], b["suite"]["scores"])
    for sid in a["stages_expected"]:
        line(sid, a["stages"][sid]["scores"], b["stages"][sid]["scores"])
    return exit_code


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-id")
    ap.add_argument("--runs", nargs="+", help="scored run dirs of one sweep")
    ap.add_argument("--compare", nargs=2, metavar=("A_SWEEP", "B_SWEEP"),
                    help="two sweep.json paths; delta verdict = B - A")
    ap.add_argument("--allow-differ", action="append", metavar="KEY",
                    choices=list(COMPARE_MATCH),
                    help="let --compare cross ONE named condition (repeatable) "
                         "— for deliberate A/Bs like the P1 obs_v2 judgment; "
                         "everything not named must still match")
    ap.add_argument("--no-ledger", action="store_true",
                    help="don't append to results/sweeps.jsonl")
    args = ap.parse_args()

    if args.compare:
        return compare(*args.compare, allow_differ=tuple(args.allow_differ or ()))
    if not (args.sweep_id and args.runs):
        ap.error("either --compare A B, or --sweep-id and --runs")
    aggregate(args.sweep_id, args.runs, no_ledger=args.no_ledger)
    return 0


if __name__ == "__main__":
    sys.exit(main())
