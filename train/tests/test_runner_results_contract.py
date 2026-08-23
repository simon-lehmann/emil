#!/usr/bin/env python3
"""The runner⇄selector results.jsonl contract, pinned three ways.

The producer is bash (train/stages/run_stages.sh, a jq template) and the
consumer is python (train/build_dataset.py drill selection). Nothing type-checks
across that boundary, so a renamed or dropped field would surface as silently
empty selection. This test holds the three statements of the row shape to
each other:

  1. the jq template's keys in run_stages.sh          (what the runner WRITES)
  2. build_dataset.DRILL_RESULT_FIELDS                (what the code PROMISES)
  3. a golden row captured verbatim from a real run   (what a runner actually WROTE
     — stages-20260803-171152-instruction_craft, registry v24)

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
import build_dataset as bd
from _util import run_standalone

REPO = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO / "train" / "stages" / "run_stages.sh"

# Captured VERBATIM from train/stages/results/stages-20260803-171152-
# instruction_craft-p4022116/results.jsonl (rollout 1, registry v24) — the
# first post-spec_key batch (SPEC_HASH_DECISION.md §5 step 3). That capture
# also paid the splice debt the previous golden carried: `seed_level` (v9) and
# `env_fail` (v10) had been hand-spliced onto a v4 row awaiting exactly this
# re-capture; every field below was written by the runner in one piece. The
# row is a completion:false rollout on a dirty registry
# (STAGE_ALLOW_DIRTY_REGISTRY=1, hence registry_dirty:true) — the contract
# pins the SHAPE, and a failing rollout's row is as shaped as a passing one's.
# If the contract changes deliberately, re-capture from a real run — never
# hand-edit this into agreement.
GOLDEN = json.loads(
    '{"stage_id":"instruction_craft","family":"social","registry_version":24,'
    '"spec_hash":"534dcbf6aa28c7fcda8bcfc1edb254dc786d999c0ce0058240a01e66ab54f799",'
    '"spec_key":"6c6ed0b09455202d3b2281f3b0e51b298af0b17129e267442d096ea67797eb17",'
    '"registry_dirty":true,"rollout":1,'
    '"seed":"emil-stage-instruction_craft-1785769912-p4022116-r1",'
    '"variant":{"idx":0,"inventory":["oak_log:3"],"scaffold":[]},'
    '"seed_level":0,"completion":false,"guards_ok":true,"turns":7,'
    '"par_turns":2,"wall_s":304,"env_fail":null,'
    '"episode":"/home/simon/repo/emil/train/stages/results/'
    'stages-20260803-171152-instruction_craft-p4022116/rollout-001/episodes/'
    'ep-1785769938-Emil_g.jsonl"}'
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
