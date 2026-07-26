"""V2 (starting version) — train/verify_render.py rebuilds request bodies from
episode rows (docs/INTERFACES.md §2: round/injection/window/context rows) and
byte-diffs them against captured request bodies; --self-check proves the replay
against independently hand-built expected bodies and that a one-byte mutation is
caught.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import verify_render as vr  # noqa: E402


def _write_fixture(d: str):
    rows, expected = vr._fixture()
    ep = os.path.join(d, "ep-1784800000-Emil.jsonl")
    with open(ep, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return ep, expected


def _run(argv) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = vr.main(argv)
    return rc, buf.getvalue()


def test_self_check_replays_the_interfaces_fixture_with_zero_diffs():
    rc, out = _run(["--self-check"])
    assert rc == 0, out
    assert "0 failure(s)" in out


def test_recorded_context_hashes_verify_against_the_rebuild():
    with tempfile.TemporaryDirectory() as d:
        ep, _ = _write_fixture(d)
        rc, out = _run(["--episode", ep])
    assert rc == 0, out
    assert "3 verified, 0 mismatched" in out


def test_captured_request_body_matches_a_rebuilt_turn_byte_for_byte():
    with tempfile.TemporaryDirectory() as d:
        ep, expected = _write_fixture(d)
        with open(vr.TOOLS_DUMP_PATH, encoding="utf-8") as fh:
            tools = json.load(fh)
        body = os.path.join(d, "request.json")
        with open(body, "w", encoding="utf-8") as fh:
            json.dump({"messages": expected[1], "tools": tools}, fh,
                      ensure_ascii=False)
        rc, out = _run(["--episode", ep, "--request", body])
        assert rc == 0, out
        assert "byte-identical" in out

        # one flipped byte in the captured body must fail the gate
        tampered = json.loads(json.dumps({"messages": expected[1],
                                          "tools": tools}))
        tampered["messages"][1]["content"] += " "
        with open(body, "w", encoding="utf-8") as fh:
            json.dump(tampered, fh, ensure_ascii=False)
        rc, out = _run(["--episode", ep, "--request", body])
        assert rc == 1, "a mutated request body must not verify"
        assert "DIFF" in out


def test_hash_mismatch_is_reported_not_patched():
    with tempfile.TemporaryDirectory() as d:
        ep, _ = _write_fixture(d)
        rows = [json.loads(l) for l in open(ep, encoding="utf-8")]
        for r in rows:
            if r.get("kind") == "context":
                r["hash"] = "0" * 64  # a hash the rebuild can never reproduce
                break
        with open(ep, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        rc, out = _run(["--episode", ep])
    assert rc == 1
    assert "1 mismatched" in out and "MISMATCH turn 0" in out


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
