"""T13 — the real-data floor repeats an example at most ONCE (2x total copies):
the old 10x cap multiplied memorization of individual episode turns. The
MANIFEST records the repetition factor (`real_floor_repetition`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402


def _ex(i, source):
    return bd.Example(ex_id=f"{source}-{i}", source=source,
                      messages=[{"role": "assistant", "content": str(i)}],
                      score=1.0)


def _copies(train):
    return Counter((ex.ex_id, ex.source) for ex in train)


def test_no_example_exceeds_two_copies_even_when_the_floor_is_unreachable():
    train = [_ex(0, "episodes")] + [_ex(i, "scenarios") for i in range(9)]
    out, stats = bd.apply_real_floor(train, 0.5)
    assert max(_copies(out).values()) <= 2
    assert stats["repeats_added"] == 1, "cap = 1 repeat per real example"
    assert stats["capped"] is True
    assert stats["max_copies_per_example"] == 2


def test_reachable_floor_stays_under_the_cap_and_reports_the_factor():
    train = [_ex(0, "episodes"), _ex(1, "episodes"),
             _ex(0, "scenarios"), _ex(1, "scenarios")]
    out, stats = bd.apply_real_floor(train, 0.6)
    assert max(_copies(out).values()) <= 2
    assert stats == {"floor": 0.6, "real_examples": 2, "repeats_added": 1,
                     "max_copies_per_example": 2, "capped": False}


def test_disabled_floor_and_no_real_examples_report_factor_one():
    train = [_ex(0, "scenarios")]
    out, stats = bd.apply_real_floor(train, 0.0)
    assert out == train and stats["max_copies_per_example"] == 1
    out, stats = bd.apply_real_floor(train, 0.5)
    assert out == train and stats["repeats_added"] == 0


def test_help_text_states_the_actual_cap_not_the_old_10x():
    # The --real-floor help kept claiming "10x cap per example" after T13 cut
    # the cap to REAL_FLOOR_MAX_REPEATS=1 (<=2x total). The help now derives
    # from the constant; this pins both the derivation and the stale claim.
    out = subprocess.run(
        [sys.executable, bd.__file__, "--help"],
        capture_output=True, text=True, check=True).stdout
    blob = " ".join(out.split())
    assert "10x" not in blob, "help still claims the pre-T13 cap"
    assert f"{bd.REAL_FLOOR_MAX_REPEATS + 1}x total" in blob, blob


def test_manifest_records_the_repetition_stats():
    ns = argparse.Namespace(
        sources="all", min_score=1.0, episode_min_epoch=0, harness_min_built=0,
        keep_error_context=True, val_frac=0.1, include_knowledge_qa=False,
        max_knowledge_qa=2000, max_converted=4000, real_floor=0.5,
        split_seed="s")
    train = [_ex(0, "episodes")] + [_ex(i, "scenarios") for i in range(3)]
    train, stats = bd.apply_real_floor(train, 0.5)
    with tempfile.TemporaryDirectory() as d:
        tp, vp = os.path.join(d, "t.jsonl"), os.path.join(d, "v.jsonl")
        bd._write_jsonl(tp, train)
        bd._write_jsonl(vp, [])
        manifest = bd.build_manifest(ns, tp, vp, train, [], {},
                                     floor_stats=stats)
    assert manifest["real_floor_repetition"] == stats
    assert manifest["real_floor_repetition"]["max_copies_per_example"] <= 2


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
