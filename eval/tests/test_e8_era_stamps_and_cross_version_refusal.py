#!/usr/bin/env python3
"""E8: suite v3 era scaffolding — meta/history carry harness_rev and
prompt_rev (names + derivations per docs/INTERFACES.md §3), and the scorer
refuses cross-version trends: bench_trend dies on a mixed-version table,
calibrate dies on cross-version calibration and --write-par.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

EVAL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import bench_trend  # noqa: E402

SYSTEM_PROMPT = "You are Emil, a Minecraft villager."
PROMPT_REV = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]


def test_scenario_file_is_suite_version_5():
    spec = json.loads((EVAL / "bench_scenarios.json").read_text())
    # v5 = fresh world per STAGE (v4's per-run world let s3's shaft leak into
    # s4 — oracle 0/3) + s5_torches parked on the furnace-fuel harness bug.
    # Bump this pin WITH the file — its job is to catch a content edit that
    # forgot the version bump.
    assert spec["suite_version"] == 5
    # s5 sits in `parked`, not `scenarios`, until the smelt fuel path is
    # fixed: an uncompletable stage scores identical noise for every subject.
    assert [s["id"] for s in spec["scenarios"]] == [
        "s1_wood", "s2_wooden_pickaxe", "s3_stone_pickaxe", "s4_furnace"]
    assert spec["parked"][0]["scenario"]["id"] == "s5_torches"
    # v5 pars were written 2026-07-31 by calibrate.py --write-par from the
    # perfect 3-trial oracle sweep (sweep-20260731-083459: suite CI
    # [1.0, 1.0], floor CI [0.0, 0.0]). A missing par would mean someone
    # edited the file without re-calibrating.
    assert all(isinstance(s.get("par_s"), int) for s in spec["scenarios"])


def test_trend_refuses_mixed_suite_versions():
    mixed = [{"run_id": "bench-a", "suite_version": 2},
             {"run_id": "bench-b", "suite_version": 3}]
    try:
        bench_trend.ensure_single_suite_version(mixed)
    except SystemExit as e:
        assert "suite version" in str(e)
    else:
        raise AssertionError("mixed-version trend did not error")
    # A clean single-version set passes.
    bench_trend.ensure_single_suite_version(
        [{"run_id": "bench-a", "suite_version": 3}])


def test_bench_score_stamps_meta_and_history():
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "results" / "bench-e8"
        run.mkdir(parents=True)
        ep = run / "ep-1.jsonl"
        ep.write_text(json.dumps({
            "kind": "session", "ts": 1, "npc": "Emil", "model": "m",
            "system_prompt": SYSTEM_PROMPT,
            "config": {"result_shape": "json-1"},
        }) + "\n")
        (run / "meta.json").write_text(json.dumps({
            "run_id": "bench-e8", "seed": "emil-bench-1",
            "difficulty": "peaceful", "model": "mock", "base_url": "",
            "bot_rev": "abc1234", "bot_dirty": False,
            "harness_rev": "v0-42-gdeadbee-dirty", "suite_version": 3,
            "tool_choice": "required", "obs_v2": True,
            "progression_imperatives": False, "stages_expected": ["s1"],
        }))
        ms = [{"id": "done", "desc": "", "target": 1, "hit": True, "at_s": 10,
               "completion": True}]
        (run / "results.jsonl").write_text(json.dumps(
            {"id": "s1", "title": "s1", "pass": True, "seconds": 30,
             "timeout_s": 360, "par_s": None, "bot_died": False,
             "milestones": ms, "episode": str(ep), "trace": ""}) + "\n")
        subprocess.run(
            [sys.executable, str(EVAL / "bench_score.py"),
             "--run-dir", str(run)],
            capture_output=True, text=True, check=True)
        bench = json.loads((run / "bench.json").read_text())
        assert bench["meta"]["harness_rev"] == "v0-42-gdeadbee-dirty"
        assert bench["meta"]["prompt_rev"] == PROMPT_REV
        assert bench["meta"]["result_shape"] == "json-1"
        hist = [json.loads(l) for l in
                (run.parent / "history.jsonl").read_text().splitlines()]
        assert hist[-1]["harness_rev"] == "v0-42-gdeadbee-dirty"
        assert hist[-1]["prompt_rev"] == PROMPT_REV
        assert hist[-1]["result_shape"] == "json-1"


def test_prompt_rev_claim_is_verified_against_derivation():
    with tempfile.TemporaryDirectory() as td:
        run = pathlib.Path(td) / "results" / "bench-e8b"
        run.mkdir(parents=True)
        ep = run / "ep-1.jsonl"
        ep.write_text(json.dumps({
            "kind": "session", "system_prompt": SYSTEM_PROMPT,
            "prompt_rev": "000000000000",       # lies about its own prompt
        }) + "\n")
        (run / "meta.json").write_text(json.dumps({
            "run_id": "bench-e8b", "seed": "s", "difficulty": "peaceful",
            "model": "mock", "base_url": "", "bot_rev": "abc1234",
            "bot_dirty": False, "suite_version": 3,
            "tool_choice": "required", "obs_v2": True,
            "progression_imperatives": False, "stages_expected": ["s1"],
        }))
        (run / "results.jsonl").write_text(json.dumps(
            {"id": "s1", "title": "s1", "pass": False, "seconds": 10,
             "timeout_s": 360, "par_s": None, "bot_died": False,
             "milestones": [], "episode": str(ep), "trace": ""}) + "\n")
        subprocess.run(
            [sys.executable, str(EVAL / "bench_score.py"),
             "--run-dir", str(run), "--no-history"],
            capture_output=True, text=True, check=True)
        bench = json.loads((run / "bench.json").read_text())
        assert bench["meta"]["prompt_rev"] == PROMPT_REV  # derivation wins
        assert bench["summary"]["prompt_rev_mismatches"] == 1


def _calib_run(td: pathlib.Path, name: str, suite_version: int) -> pathlib.Path:
    run = td / name
    run.mkdir(parents=True)
    (run / "bench.json").write_text(json.dumps({
        "meta": {"run_id": name, "suite_version": suite_version},
        "summary": {},
        "scenarios": [{"id": "s1", "pass": True, "seconds": 100,
                       "timeout_s": 360, "milestones_hit": 1,
                       "milestones_total": 1, "stall_s": 0,
                       "milestones": [{"id": "done", "hit": True}]}],
    }))
    return run


def test_calibrate_refuses_cross_version_runs_and_write_par():
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        oracle_v2 = _calib_run(tdp, "oracle-v2", 2)
        floor_v3 = _calib_run(tdp, "floor-v3", 3)
        spec = tdp / "scenarios.json"
        spec_text = json.dumps({"suite_version": 3, "scenarios": [
            {"id": "s1", "timeout_s": 360, "par_s": None}]}, indent=2) + "\n"
        spec.write_text(spec_text)

        crossed = subprocess.run(
            [sys.executable, str(EVAL / "calibrate.py"),
             "--oracle", str(oracle_v2), "--floor", str(floor_v3),
             "--scenarios", str(spec)],
            capture_output=True, text=True)
        assert crossed.returncode != 0
        assert "suite v" in crossed.stderr, crossed.stderr

        wrote = subprocess.run(
            [sys.executable, str(EVAL / "calibrate.py"),
             "--oracle", str(oracle_v2), "--scenarios", str(spec),
             "--write-par"],
            capture_output=True, text=True)
        assert wrote.returncode != 0
        assert "refusing --write-par" in wrote.stderr, wrote.stderr
        assert spec.read_text() == spec_text  # the file was not touched


if __name__ == "__main__":
    test_scenario_file_is_suite_version_5()
    test_trend_refuses_mixed_suite_versions()
    test_bench_score_stamps_meta_and_history()
    test_prompt_rev_claim_is_verified_against_derivation()
    test_calibrate_refuses_cross_version_runs_and_write_par()
    print("test_e8_era_stamps_and_cross_version_refusal: OK")
