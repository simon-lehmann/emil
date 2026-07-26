#!/usr/bin/env python3
"""E6: par_s is consumed — a completed stage reports seconds/par_s as
`par_ratio` in bench.json and a "vs par" cell in bench.md.

par_s used to ride through results.jsonl into nothing: calibrate.py recorded
it and no consumer ever read it back.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]


def _row(sid, par_s, seconds, passed):
    ms = [{"id": "done", "desc": "", "target": 1, "hit": passed,
           "at_s": 10 if passed else None, "completion": True}]
    return json.dumps({"id": sid, "title": sid, "pass": passed,
                       "seconds": seconds, "timeout_s": 360, "par_s": par_s,
                       "bot_died": False, "milestones": ms,
                       "episode": "", "trace": ""})


def test_par_ratio_in_json_and_md():
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "results" / "bench-e6"
        run.mkdir(parents=True)
        (run / "meta.json").write_text(json.dumps({
            "run_id": "bench-e6-fixture", "seed": "emil-bench-1",
            "difficulty": "peaceful", "model": "mock", "base_url": "",
            "bot_rev": "abc1234", "bot_dirty": False, "suite_version": 2,
            "tool_choice": "required", "obs_v2": True,
            "progression_imperatives": False,
        }))
        (run / "results.jsonl").write_text("\n".join([
            _row("s1", 100, 150, True),    # 1.5× par
            _row("s2", 100, 360, False),   # timed out — par ratio undefined
            _row("s3", None, 80, True),    # no par recorded yet
        ]) + "\n")
        subprocess.run(
            [sys.executable, str(EVAL / "bench_score.py"),
             "--run-dir", str(run), "--no-history"],
            capture_output=True, text=True, check=True)
        bench = json.loads((run / "bench.json").read_text())
        by_id = {s["id"]: s for s in bench["scenarios"]}
        assert by_id["s1"]["par_ratio"] == 1.5
        assert by_id["s2"]["par_ratio"] is None
        assert by_id["s3"]["par_ratio"] is None
        md = (run / "bench.md").read_text()
        assert "vs par" in md
        s1_line = next(l for l in md.splitlines() if l.startswith("| s1 "))
        assert "1.5×" in s1_line, s1_line
        s2_line = next(l for l in md.splitlines() if l.startswith("| s2 "))
        assert "×" not in s2_line, s2_line


if __name__ == "__main__":
    test_par_ratio_in_json_and_md()
    print("test_e6_par_ratio_is_a_report_column: OK")
