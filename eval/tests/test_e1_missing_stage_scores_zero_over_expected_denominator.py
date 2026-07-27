#!/usr/bin/env python3
"""E1: the suite denominator is meta.stages_expected, not surviving rows.

A runner that crashed after four perfect stages used to score suite=1.0 —
the missing stage simply shrank the denominator. Now the missing stage
scores 0 with died:true, history.jsonl carries died_stages, and
bench_trend.py flags the point instead of rendering it as a clean result.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]
EXPECTED = ["s1", "s2", "s3", "s4", "s5"]


def _perfect_row(sid):
    ms = [{"id": "done", "desc": "", "target": 1, "hit": True, "at_s": 10,
           "completion": True}]
    return json.dumps({"id": sid, "title": sid, "pass": True, "seconds": 30,
                       "timeout_s": 360, "par_s": None, "bot_died": False,
                       "milestones": ms, "episode": "", "trace": ""})


def _score(run_dir: pathlib.Path, no_history: bool = False) -> dict:
    cmd = [sys.executable, str(EVAL / "bench_score.py"), "--run-dir", str(run_dir)]
    if no_history:
        cmd.append("--no-history")
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads((run_dir / "bench.json").read_text())


def _fixture(run: pathlib.Path, run_id: str, stage_ids) -> None:
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({
        "run_id": run_id, "seed": "emil-bench-1", "difficulty": "peaceful",
        "model": "mock", "base_url": "", "bot_rev": "abc1234",
        "bot_dirty": False, "suite_version": 2, "tool_choice": "required",
        "obs_v2": True, "progression_imperatives": False,
        "stages_expected": EXPECTED,
    }))
    (run / "results.jsonl").write_text(
        "\n".join(_perfect_row(s) for s in stage_ids) + "\n")


def test_crashed_stage_lowers_suite_score_and_flags_the_trend_point():
    with tempfile.TemporaryDirectory() as td:
        results = pathlib.Path(td) / "results"

        complete = results / "bench-20260101-000000"
        _fixture(complete, "bench-20260101-000000", EXPECTED)
        full = _score(complete)
        assert full["summary"]["suite_score"] == 1.0
        assert full["summary"]["died_stages"] == []

        crashed = results / "bench-20260101-000100"
        _fixture(crashed, "bench-20260101-000100", ["s1", "s2", "s4", "s5"])
        part = _score(crashed)

        # 4 perfect stages over a 5-stage promise: 0.8, not 1.0.
        assert part["summary"]["suite_score"] == 0.8
        assert part["summary"]["stages_total"] == 5
        assert part["summary"]["died_stages"] == ["s3"]
        s3 = next(s for s in part["scenarios"] if s["id"] == "s3")
        assert s3["died"] and s3["score"] == 0.0 and not s3["pass"]

        hist = results / "history.jsonl"
        hrows = [json.loads(l) for l in hist.read_text().splitlines()]
        assert hrows[-1]["run_id"] == "bench-20260101-000100"
        assert hrows[-1]["died_stages"] == ["s3"]
        assert hrows[-1]["per_stage"]["s3"] == 0.0

        trend = subprocess.run(
            [sys.executable, str(EVAL / "bench_trend.py"),
             "--history", str(hist)],
            capture_output=True, text=True, check=True).stdout
        crashed_line = next(l for l in trend.splitlines()
                            if l.startswith("bench-20260101-000100"))
        assert "†" in crashed_line, crashed_line
        complete_line = next(l for l in trend.splitlines()
                             if l.startswith("bench-20260101-000000"))
        assert "†" not in complete_line, complete_line


def test_legacy_meta_without_stages_expected_scores_surviving_rows():
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "results" / "bench-legacy"
        _fixture(run, "bench-legacy", ["s1", "s2"])
        meta = json.loads((run / "meta.json").read_text())
        del meta["stages_expected"]
        (run / "meta.json").write_text(json.dumps(meta))
        bench = _score(run, no_history=True)
        assert bench["summary"]["stages_total"] == 2
        assert bench["summary"]["suite_score"] == 1.0


if __name__ == "__main__":
    test_crashed_stage_lowers_suite_score_and_flags_the_trend_point()
    test_legacy_meta_without_stages_expected_scores_surviving_rows()
    print("test_e1_missing_stage_scores_zero_over_expected_denominator: OK")
