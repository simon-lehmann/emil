#!/usr/bin/env python3
"""E4: bench_score survives rows without `seconds` (counted, not KeyError),
and a 0.0 s decision median renders as "0.0s", not "—".

The old scorer did `row["seconds"]` (one truncated/partial line killed the
whole scoring run) and rendered latency with a truthiness check, so the
scripted stand-in's instant decisions read as missing data.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]


def _write_fixture(run: pathlib.Path) -> None:
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({
        "run_id": "bench-e4-fixture", "seed": "emil-bench-1",
        "difficulty": "peaceful", "model": "mock", "base_url": "",
        "bot_rev": "abc1234", "bot_dirty": False, "suite_version": 2,
        "tool_choice": "required", "obs_v2": True,
        "progression_imperatives": False,
    }))
    ep = run / "ep-1.jsonl"
    ep.write_text("\n".join(json.dumps(r) for r in [
        {"kind": "turn", "ts_ms": 1000},
        {"kind": "action", "name": "end_turn", "ts_ms": 1000},  # 0.0 s decision
        {"kind": "result", "name": "end_turn", "content": "ok",
         "is_error": False, "ts_ms": 1000},
    ]) + "\n")
    ms = [{"id": "done", "desc": "", "target": 1, "hit": True, "at_s": 10,
           "completion": True}]
    rows = [
        json.dumps({"garbage": True}),          # dict without "id" → malformed
        '{"id": "s1", "pa',                     # truncated line → malformed
        json.dumps({"id": "s1", "title": "no seconds", "pass": False,
                    "timeout_s": 360, "par_s": None, "bot_died": False,
                    "milestones": [], "episode": "", "trace": ""}),
        json.dumps({"id": "s2", "title": "instant decider", "pass": True,
                    "seconds": 30, "timeout_s": 360, "par_s": None,
                    "bot_died": False, "milestones": ms,
                    "episode": str(ep), "trace": ""}),
    ]
    (run / "results.jsonl").write_text("\n".join(rows) + "\n")


def test_missing_seconds_and_malformed_lines_do_not_crash_scoring():
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "results" / "bench-e4"
        _write_fixture(run)
        proc = subprocess.run(
            [sys.executable, str(EVAL / "bench_score.py"),
             "--run-dir", str(run), "--no-history"],
            capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        bench = json.loads((run / "bench.json").read_text())
        assert bench["summary"]["malformed_rows"] == 2
        s1 = next(s for s in bench["scenarios"] if s["id"] == "s1")
        assert s1.get("seconds") is None and s1["stall_s"] is None
        md = (run / "bench.md").read_text()
        s1_line = next(l for l in md.splitlines() if l.startswith("| s1 "))
        assert "None" not in s1_line


def test_zero_decision_median_renders_as_seconds_not_dash():
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "results" / "bench-e4"
        _write_fixture(run)
        subprocess.run(
            [sys.executable, str(EVAL / "bench_score.py"),
             "--run-dir", str(run), "--no-history"],
            capture_output=True, text=True, check=True)
        bench = json.loads((run / "bench.json").read_text())
        s2 = next(s for s in bench["scenarios"] if s["id"] == "s2")
        assert s2["episode_stats"]["median_decision_s"] == 0.0
        md = (run / "bench.md").read_text()
        s2_line = next(l for l in md.splitlines() if l.startswith("| s2 "))
        assert "0.0s" in s2_line, s2_line


if __name__ == "__main__":
    test_missing_seconds_and_malformed_lines_do_not_crash_scoring()
    test_zero_decision_median_renders_as_seconds_not_dash()
    print("test_e4_malformed_rows_counted_and_zero_seconds_render: OK")
