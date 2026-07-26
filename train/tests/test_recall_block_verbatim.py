"""T9 (D-recall) — the retrieval block stays IN the rebuilt example with the EXACT
live injection framing bytes (crates/lc-agent/src/assemble.rs), positioned where
assemble() put it (the user message after the observation), and no recall-based
turn exclusion remains — completion masking keeps the block loss-free instead.

The finding: episode.rs promised recall-fed turns were "excluded from SFT" while
378/400 rows contained the block — under a DIFFERENT framing than serve.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
from fixtures import FIXTURE_OBS, session_row, write_episode  # noqa: E402

# sha256 of the Rust literal in assemble.rs (compiled and hashed 2026-07-26; the
# string-continuation rules make the byte layout easy to get subtly wrong, so the
# constant is pinned by digest, not eyeball).
_ASSEMBLE_RS_FRAMING_SHA256 = \
    "9c5c9a3b9d70590372e5dabd6d6144609af425abb33c97a7f7de7fffea3fee23"


def test_recall_framing_bytes_match_the_assemble_rs_literal():
    got = hashlib.sha256(bd.RECALL_FRAMING.encode("utf-8")).hexdigest()
    assert got == _ASSEMBLE_RS_FRAMING_SHA256, \
        "RECALL_FRAMING drifted from lc-agent's assemble() injection bytes"
    # the per-snippet framing is assemble()'s format string exactly
    assert bd.render_recall_block(
        [{"source": "diary/base", "text": "tower at (10,64,10)"}]) == \
        bd.RECALL_FRAMING + "\n[diary/base]\ntower at (10,64,10)\n"


def test_recall_fed_turn_keeps_the_block_verbatim_and_is_not_excluded():
    rows = [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "recall", "ts": 1, "snippets": [
            {"source": "diary/base", "text": "tower at (10,64,10)"},
            {"source": "wiki/oak", "text": "logs craft into planks"}]},
        {"kind": "round", "ts": 1, "n": 1},
        {"kind": "action", "ts": 1, "name": "hit", "arguments": {"target": "#3"}},
        {"kind": "result", "ts": 1, "name": "hit",
         "content": '{"broke":"OakLog","got":1}', "is_error": False},
    ]
    bd.set_tool_surface("controls-1")
    with tempfile.TemporaryDirectory() as d:
        write_episode(d, rows)
        examples, drops = bd.build_from_episodes(d, "SYS", min_score=1.0)
    assert len(examples) == 1, "a recall-fed turn must never be dropped for it"
    msgs = examples[0].messages
    # the block rides where assemble() appends it for the turn's first request:
    # the user message directly after the observation
    assert msgs[1]["content"] == FIXTURE_OBS
    assert msgs[2] == {
        "role": "user",
        "content": bd.RECALL_FRAMING
        + "\n[diary/base]\ntower at (10,64,10)\n"
        + "\n[wiki/oak]\nlogs craft into planks\n"}
    assert msgs[3]["role"] == "assistant"
    assert drops["recall_blocks_attached"] == 1


def test_no_recall_based_turn_exclusion_remains_in_the_builder():
    src = open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "build_dataset.py"), encoding="utf-8").read()
    # no drop counter keyed on recall — the only recall counter is the attach one
    for line in src.splitlines():
        if "drops[" in line and "recall" in line:
            assert "recall_blocks_attached" in line, \
                f"recall-based drop path is back: {line.strip()}"


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
