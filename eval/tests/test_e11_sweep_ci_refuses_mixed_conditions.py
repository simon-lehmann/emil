#!/usr/bin/env python3
"""E11: a sweep is N repetitions of ONE condition — bench_ci.py refuses to
aggregate trials whose seed/suite/model/mode/obs shape differ, mirrors the
missing-row-scores-zero denominator rule, marks died/dirty trials as an
unclean sweep instead of hiding them, and a comparison's SIGNIFICANT verdict
appears only when the bootstrap delta CI excludes zero.
"""
import json
import pathlib
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import bench_ci  # noqa: E402

STAGES = ["s1_wood", "s2_wooden_pickaxe"]


def _write_run(root, run_id, scores, *, model="emil-base", seed="emil-bench-1",
               suite=4, mode="model", died=False, dirty=False, drop_stage=None,
               obs_v2=True):
    meta = {"run_id": run_id, "seed": seed, "suite_version": suite,
            "obs_v2": obs_v2, "model": model, "mode": mode,
            "progression_imperatives": False, "bot_dirty": dirty,
            "stages_expected": list(STAGES)}
    rows = [{"id": sid, "score": sc, "pass": sc >= 1.0, "seconds": 100}
            for sid, sc in zip(STAGES, scores) if sid != drop_stage]
    summary = {"suite_score": sum(s for _, s in zip(STAGES, scores)) / len(STAGES),
               "stages_bot_died": 1 if died else 0,
               "died_stages": ["s1_wood"] if died else []}
    d = root / run_id
    d.mkdir(parents=True)
    (d / "bench.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "scenarios": rows}))
    return str(d)


def test_mixed_conditions_refuse():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        a = _write_run(root, "t1", [1.0, 0.5])
        b = _write_run(root, "t2", [1.0, 0.5], seed="emil-bench-2")
        try:
            bench_ci.aggregate("sweep-x", [a, b], no_ledger=True)
        except SystemExit as e:
            assert "one condition" in str(e), e
        else:
            raise AssertionError("mixed seeds must refuse to aggregate")


def test_aggregate_ci_and_missing_row_scores_zero():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        runs = [_write_run(root, "t1", [1.0, 0.5]),
                _write_run(root, "t2", [0.8, 0.5]),
                # t3 has NO s1 row at all — the denominator rule says 0.
                _write_run(root, "t3", [0.0, 0.5], drop_stage="s1_wood")]
        sweep = bench_ci.aggregate("sweep-y", runs, no_ledger=True)
        s1 = sweep["stages"]["s1_wood"]
        assert s1["scores"] == [1.0, 0.8, 0.0], s1
        assert s1["lo95"] <= s1["mean"] <= s1["hi95"]
        # A constant stage has a degenerate (but honest) interval.
        s2 = sweep["stages"]["s2_wooden_pickaxe"]
        assert s2["lo95"] == s2["mean"] == s2["hi95"] == 0.5
        assert not sweep["unclean"]
        # Determinism: same sweep id, same intervals.
        again = bench_ci.aggregate("sweep-y", runs, no_ledger=True)
        assert again["stages"] == sweep["stages"]


def test_unclean_trials_mark_the_sweep_not_hide_it():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        runs = [_write_run(root, "t1", [1.0, 0.5], died=True),
                _write_run(root, "t2", [1.0, 0.5], dirty=True)]
        sweep = bench_ci.aggregate("sweep-z", runs, no_ledger=True)
        assert len(sweep["unclean"]) == 2, sweep["unclean"]


def _sweep(root, sid, trial_scores, model, obs_v2=True):
    runs = [_write_run(root, f"{sid}-t{i}", s, model=model, obs_v2=obs_v2)
            for i, s in enumerate(trial_scores, 1)]
    return bench_ci.aggregate(sid, runs, no_ledger=True)


def test_compare_verdict_tracks_the_delta_ci():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        a = _sweep(root / "a", "sweep-a", [[0.5, 0.5]] * 3, "base")
        b_far = _sweep(root / "b", "sweep-b", [[1.0, 1.0]] * 3, "tuned")
        # Zero within-sweep variance, large delta: CI excludes zero.
        d, lo, hi = bench_ci.bootstrap_delta_ci(
            a["suite"]["scores"], b_far["suite"]["scores"],
            __import__("random").Random("t"))
        assert lo > 0, (d, lo, hi)
        # Identical sweeps: delta CI must straddle zero.
        b_same = _sweep(root / "c", "sweep-c", [[0.5, 0.5]] * 3, "tuned")
        d2, lo2, hi2 = bench_ci.bootstrap_delta_ci(
            a["suite"]["scores"], b_same["suite"]["scores"],
            __import__("random").Random("t"))
        assert lo2 <= 0 <= hi2, (d2, lo2, hi2)


def test_compare_crosses_obs_v2_only_when_named():
    """The P1 obs_v2 A/B is the one sanctioned cross-condition compare — it
    must be spelled out with --allow-differ, never happen by accident."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        _sweep(root / "a", "sweep-v2on", [[0.5, 0.5]] * 3, "base")
        _sweep(root / "b", "sweep-v2off", [[0.5, 0.5]] * 3, "base", obs_v2=False)
        pa = str(root / "a" / "sweep-v2on" / "sweep.json")
        pb = str(root / "b" / "sweep-v2off" / "sweep.json")
        try:
            bench_ci.compare(pa, pb)
            raise AssertionError("cross-obs_v2 compare must refuse without --allow-differ")
        except SystemExit as e:
            assert "obs_v2" in str(e)
        assert bench_ci.compare(pa, pb, allow_differ=("obs_v2",)) == 0


if __name__ == "__main__":
    test_mixed_conditions_refuse()
    test_aggregate_ci_and_missing_row_scores_zero()
    test_unclean_trials_mark_the_sweep_not_hide_it()
    test_compare_verdict_tracks_the_delta_ci()
    test_compare_crosses_obs_v2_only_when_named()
    print("test_e11_sweep_ci_refuses_mixed_conditions: OK")
