#!/usr/bin/env python3
"""attribution.py — join bench runs to the training data behind the served weights.

The question this answers: "which dataset mix actually helps Emil play?" Every bench
run's meta.json now carries the served model's dataset_id (bench.sh reads it from the
model dir's lineage.json); every training run dir carries dataset_manifest.json
(stamped by sft_lora.sh from the builder's MANIFEST.json). This script walks both and
prints:

  1. the dataset roster — every dataset_id ever trained on, with its source mix and
     builder args (the ablation axis), and
  2. the bench ledger — one row per bench run: suite_score (the partial-credit
     metric bench_score.py computes — pass counts stay as secondary detail, since
     they cannot tell 'did nothing' from 'four of five milestones'), per-stage
     scores, dataset_id + train_run of the served weights.

Rows are only comparable within the same (seed, suite_version) — the script groups by
that and says so. Runs with no lineage print as "-" rather than being hidden: an
unattributable score is a finding, not a formatting problem.

Usage:  python3 eval/attribution.py           # human tables
        python3 eval/attribution.py --json    # machine-readable dump
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARN: {path}: {exc}", file=sys.stderr)
        return None


def collect_datasets(root: str = REPO) -> dict[str, dict]:
    """dataset_id -> {manifest, train_runs:[...]} from stamped checkpoint dirs and the
    current train/data build."""
    out: dict[str, dict] = {}
    stamped = glob.glob(os.path.join(root, "train", "checkpoints", "*",
                                     "dataset_manifest.json"))
    current = os.path.join(root, "train", "data", "MANIFEST.json")
    for path in stamped + ([current] if os.path.isfile(current) else []):
        man = _load_json(path)
        if not man or "dataset_id" not in man:
            continue
        entry = out.setdefault(man["dataset_id"], {"manifest": man, "train_runs": []})
        if "checkpoints" in path:
            entry["train_runs"].append(os.path.basename(os.path.dirname(path)))
    return out


def collect_bench_runs(root: str = REPO) -> list[dict]:
    runs = []
    for meta_path in sorted(glob.glob(os.path.join(root, "eval", "results",
                                                   "bench-*", "meta.json"))):
        meta = _load_json(meta_path)
        if not meta:
            continue
        run_dir = os.path.dirname(meta_path)
        stages = []
        results_path = os.path.join(run_dir, "results.jsonl")
        if os.path.isfile(results_path):
            with open(results_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            stages.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        # bench_score.py's verdict, when the run was scored. suite_score is
        # the comparable metric (v2+ partial credit); an unscored run keeps
        # None and renders as "-" — unscored is data too.
        suite_score, stage_scores = None, {}
        bench = _load_json(os.path.join(run_dir, "bench.json")) \
            if os.path.isfile(os.path.join(run_dir, "bench.json")) else None
        if bench:
            suite_score = (bench.get("summary") or {}).get("suite_score")
            stage_scores = {s["id"]: s.get("score")
                            for s in bench.get("scenarios", []) if s.get("id")}
        runs.append({"meta": meta, "stages": stages,
                     "suite_score": suite_score, "stage_scores": stage_scores})
    return runs


def _mix_str(mix: dict[str, int]) -> str:
    total = sum(mix.values()) or 1
    return " ".join(f"{k}:{v}({100 * v // total}%)" for k, v in sorted(mix.items()))


# Preferred display order — the args build_dataset.py::build_manifest writes to the
# MANIFEST today. The roster renders whatever a manifest actually RECORDED: known
# keys in this order, then any unknown/retired key it carries (e.g. the
# pre-_merge_runs `multicall`), so old manifests stay faithful and new ones never
# render keys the builder no longer writes.
_ARG_ORDER = ("sources", "min_score", "episode_min_epoch", "keep_error_context",
              "include_knowledge_qa", "max_knowledge_qa", "max_converted",
              "real_floor", "val_frac", "split_seed")


def _args_str(a: dict) -> str:
    if not a:
        return "(none recorded)"
    keys = [k for k in _ARG_ORDER if k in a] + \
        sorted(k for k in a if k not in _ARG_ORDER)
    return " ".join(f"{k}={a[k]}" for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="machine-readable dump")
    ap.add_argument("--root", default=REPO,
                    help="repo root to scan (default: this checkout)")
    args = ap.parse_args()

    datasets = collect_datasets(args.root)
    runs = collect_bench_runs(args.root)

    if args.json:
        json.dump({"datasets": datasets, "bench_runs": runs}, sys.stdout, indent=2)
        print()
        return 0

    print("=" * 78)
    print("DATASET ROSTER (from stamped checkpoints + current train/data build)")
    print("=" * 78)
    if not datasets:
        print("  none — no manifests found (pre-lineage builds only)")
    for ds_id, entry in sorted(datasets.items()):
        man = entry["manifest"]
        note = " [RECONSTRUCTED]" if man.get("reconstructed") else ""
        print(f"\n  {ds_id}{note}  built {man.get('built_at', '?')}  "
              f"rev {man.get('builder_rev', '?')}"
              f"{' (dirty)' if man.get('builder_dirty') else ''}")
        print(f"    train mix: {_mix_str(man.get('mix', {}).get('train', {}))}")
        a = man.get("args") or {}  # null in reconstructed manifests
        print(f"    args: {_args_str(a)}")
        print(f"    trained runs: {', '.join(sorted(entry['train_runs'])) or '(none)'}")

    print()
    print("=" * 78)
    print("BENCH LEDGER (comparable only within the same seed + suite_version group)")
    print("=" * 78)
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        m = run["meta"]
        groups.setdefault((m.get("seed", "?"), m.get("suite_version", "?")),
                          []).append(run)
    for (seed, suite), grp in sorted(groups.items(), key=lambda kv: str(kv[0])):
        print(f"\n  seed={seed} suite_version={suite}")
        hdr = (f"    {'run_id':<22} {'score':>6} {'pass':>5} {'train_run':<14} "
               f"{'dataset_id':<16} {'bot_rev':<9} stages")
        print(hdr)
        for run in grp:
            m, stages = run["meta"], run["stages"]
            passed = sum(1 for s in stages if s.get("pass"))
            sc = run.get("suite_score")
            score = f"{sc:.2f}" if sc is not None else "-"

            # Per-stage scores when the run was scored; the pass/fail form
            # only for unscored runs.
            def _stage(s, run=run):
                sid = s.get("id", "?")
                v = run["stage_scores"].get(sid)
                if v is not None:
                    return f"{sid}={v:.2f}"
                return (f"{sid}={'ok' if s.get('pass') else 'FAIL'}"
                        f"@{s.get('seconds', '?')}s")

            detail = " ".join(_stage(s) for s in stages) or "(no results)"
            rev = m.get("bot_rev", "?") + ("*" if m.get("bot_dirty") else "")
            print(f"    {m.get('run_id', '?'):<22} {score:>6} {passed}/{len(stages):<3} "
                  f"{m.get('train_run') or '-'!s:<14} "
                  f"{m.get('dataset_id') or '-'!s:<16} {rev:<9} {detail}")
    print()
    unattr = sum(1 for r in runs if not r["meta"].get("dataset_id"))
    if unattr:
        print(f"  NOTE: {unattr}/{len(runs)} bench run(s) have no dataset lineage "
              "(base model, pre-lineage checkpoint, or serve dir without lineage.json).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
