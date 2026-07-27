#!/usr/bin/env python3
"""E5: the attribution ledger compares suite_score (the v2+ partial-credit
metric), with pass counts as secondary detail.

The ledger had regressed to pass/fail counts, which cannot tell 'did
nothing' from 'four of five milestones' — the exact blindness suite v2's
scoring was built to remove.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]


def _fixture_root(td: pathlib.Path) -> pathlib.Path:
    run = td / "eval" / "results" / "bench-20260101-000000"
    run.mkdir(parents=True)
    (td / "train" / "data").mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({
        "run_id": "bench-20260101-000000", "seed": "emil-bench-1",
        "suite_version": 2, "model": "mock", "bot_rev": "abc1234",
        "bot_dirty": False, "dataset_id": "ds-test", "train_run": "run-1",
    }))
    (run / "results.jsonl").write_text(json.dumps(
        {"id": "s1", "pass": False, "seconds": 360}) + "\n")
    (run / "bench.json").write_text(json.dumps({
        "meta": {"run_id": "bench-20260101-000000"},
        "summary": {"suite_score": 0.62},
        "scenarios": [{"id": "s1", "score": 0.62}],
    }))
    # A second, unscored run must render "-" rather than vanish.
    run2 = td / "eval" / "results" / "bench-20260101-000100"
    run2.mkdir(parents=True)
    (run2 / "meta.json").write_text(json.dumps({
        "run_id": "bench-20260101-000100", "seed": "emil-bench-1",
        "suite_version": 2, "model": "mock", "bot_rev": "abc1234",
    }))
    (run2 / "results.jsonl").write_text(json.dumps(
        {"id": "s1", "pass": True, "seconds": 100}) + "\n")
    return td


def test_ledger_renders_scores_with_pass_counts_secondary():
    with tempfile.TemporaryDirectory() as td:
        root = _fixture_root(pathlib.Path(td))
        out = subprocess.run(
            [sys.executable, str(EVAL / "attribution.py"), "--root", str(root)],
            capture_output=True, text=True, check=True).stdout
        scored = next(l for l in out.splitlines()
                      if "bench-20260101-000000" in l)
        assert "0.62" in scored, scored          # suite_score column
        assert "s1=0.62" in scored, scored       # per-stage score detail
        assert "0/1" in scored, scored           # pass count stays, secondary
        unscored = next(l for l in out.splitlines()
                        if "bench-20260101-000100" in l)
        assert " - " in unscored or unscored.split()[1] == "-", unscored
        assert "s1=ok@100s" in unscored, unscored
        hdr = next(l for l in out.splitlines()
                   if "run_id" in l and "score" in l)
        assert hdr.index("score") < hdr.index("pass"), hdr


if __name__ == "__main__":
    test_ledger_renders_scores_with_pass_counts_secondary()
    print("test_e5_attribution_ledger_renders_suite_score: OK")
