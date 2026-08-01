#!/usr/bin/env python3
"""The runner⇄selector results.jsonl contract, pinned three ways (LOOP_PLAN P3).

The producer is bash (train/stages/run_stages.sh, a jq template) and the
consumer is python (train/build_dataset.py drill selection). Nothing type-checks
across that boundary, so a renamed or dropped field would surface as silently
empty selection — the quiet undercount §8 forbids. This test holds the three
statements of the row shape to each other:

  1. the jq template's keys in run_stages.sh          (what the runner WRITES)
  2. build_dataset.DRILL_RESULT_FIELDS                (what the code PROMISES)
  3. a golden row captured verbatim from a real run   (what a runner actually WROTE
     — stages-20260730-160743-combat_zombie_1v1, registry v4)

plus: the golden row must load through load_drill_results, and every field the
selection code reads off a result row must be in the contract.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO / "train" / "stages" / "run_stages.sh"

# Captured verbatim from train/stages/results/stages-20260730-160743-*/results.jsonl
# (rollout 1). If the contract changes deliberately, re-capture from a real run —
# never hand-edit this into agreement.
# 2026-08-01 (registry v9, DOJO_PLAN.md §5): the contract gained `seed_level`;
# the field below is spliced onto the v4 capture and MUST be replaced by a
# verbatim row from the first night_wait_t1 batch.
# 2026-08-01 fixwave (registry v10): the contract gained `env_fail` (null =
# scaffolding healthy; "companion_died"/"mock_died" = the rollout ended on a
# scaffolding failure, not Emil's). Spliced like seed_level — the golden row
# still awaits verbatim re-capture from the first real post-v10 batch.
GOLDEN = json.loads(
    '{"stage_id":"combat_zombie_1v1","family":"combat","registry_version":4,'
    '"spec_hash":"cc1df06bd8cb752ec28cda433a6fb4c7eeb9e03d913494001f3ea79ff6512d1e",'
    '"rollout":1,"seed":"emil-stage-combat_zombie_1v1-1785420463-r1",'
    '"variant":{"idx":0,"inventory":["wooden_sword:1"],"scaffold":[]},'
    '"seed_level":0,'
    '"completion":true,"guards_ok":true,"turns":3,"par_turns":null,"wall_s":11,'
    '"env_fail":null,'
    '"episode":"/x/rollout-001/episodes/ep-1785420494-Emil.jsonl"}'
)


def runner_template_keys() -> frozenset:
    """The keys of the jq object template that appends to results.jsonl."""
    script = RUNNER.read_text()
    seg = script[: script.index('>> "$RESULTS_JSON"')]
    tpl = seg[seg.rindex("'{") + 1:]
    keys = frozenset(re.findall(r"([a-z_]+):\s", tpl))
    assert keys, "could not parse the jq template out of run_stages.sh"
    return keys


def selector_read_fields() -> frozenset:
    """Every field the drill-selection section reads off a result row `r`."""
    src = pathlib.Path(bd.__file__).read_text()
    drill = src[src.index("def load_drill_results"):]
    pairs = re.findall(r'\br\[[\'"](\w+)[\'"]\]|\br\.get\([\'"](\w+)[\'"]', drill)
    return frozenset(m for pair in pairs for m in pair if m)


def test_three_statements_agree():
    assert runner_template_keys() == bd.DRILL_RESULT_FIELDS, (
        "run_stages.sh writes a different row shape than "
        "build_dataset.DRILL_RESULT_FIELDS promises")
    assert frozenset(GOLDEN) == bd.DRILL_RESULT_FIELDS, (
        "the golden captured row does not match DRILL_RESULT_FIELDS — "
        "if the contract changed deliberately, re-capture the golden row")


def test_selector_reads_only_contract_fields():
    read = selector_read_fields()
    unknown = read - bd.DRILL_RESULT_FIELDS
    assert not unknown, (
        f"drill selection reads fields no runner writes: {sorted(unknown)}")


def test_golden_row_loads():
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "results.jsonl"
        p.write_text(json.dumps(GOLDEN) + "\n")
        rows = bd.load_drill_results([str(p)])
        assert rows == [GOLDEN]


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
