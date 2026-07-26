"""T12 (D-qa) — knowledge-QA rows are OUT of the default SFT mix: their
system+question+answer shape (bare-English user row, tool-free assistant
prose) is a channel the serve loop never produces, and the corpus is
RAG-first. `--include-knowledge-qa` is the experiment opt-in; the MANIFEST
states the cut either way.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import TRAIN_DIR, run_standalone  # noqa: E402

import build_dataset as bd  # noqa: E402
from fixtures import FIXTURE_OBS, session_row, write_episode  # noqa: E402

QA_ROW = {"question": "What do you smelt iron ore in?",
          "answer": "A furnace, with fuel under it.",
          "source": "https://example.test/furnace", "bucket": "smelting",
          "tool_surface": "controls-1"}

SCENARIO = {"id": "craft-planks-1", "tool_surface": "controls-1",
            "situation": {"health": 20, "hunger": 20,
                          "position": {"x": 0, "y": 64, "z": 0},
                          "inventory": {"OakLog": 3}},
            "ideal_actions": [{"tool": "craft", "args": {"item": "OakPlanks"},
                               "why": "planks first"}]}


def _run_build(tmp, *extra_args):
    ep_dir = os.path.join(tmp, "episodes")
    scn_dir = os.path.join(tmp, "scenarios")
    qa_dir = os.path.join(tmp, "qa")
    out_dir = os.path.join(tmp, "out")
    for d in (ep_dir, scn_dir, qa_dir, out_dir):
        os.makedirs(d, exist_ok=True)
    write_episode(ep_dir, [
        session_row("controls-1"),
        {"kind": "turn", "ts": 1, "obs": FIXTURE_OBS},
        {"kind": "action", "ts": 1, "name": "craft",
         "arguments": {"item": "OakPlanks"}},
        {"kind": "result", "ts": 1, "name": "craft",
         "content": '{"crafted":"OakPlanks","count":4}', "is_error": False},
    ])
    with open(os.path.join(scn_dir, "s.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(SCENARIO) + "\n")
    with open(os.path.join(qa_dir, "qa.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(QA_ROW) + "\n")
    proc = subprocess.run(
        [sys.executable, os.path.join(TRAIN_DIR, "build_dataset.py"),
         "--episodes-dir", ep_dir, "--scenarios-dir", scn_dir,
         "--qa-dir", qa_dir, "--conv-dir", os.path.join(tmp, "none"),
         "--replays-dir", os.path.join(tmp, "none"),
         "--out-dir", out_dir, *extra_args],
        capture_output=True, text=True, timeout=120)
    return proc, out_dir


def _rows(out_dir):
    rows = []
    for name in ("train.jsonl", "val.jsonl"):
        with open(os.path.join(out_dir, name), encoding="utf-8") as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    return rows


def test_default_build_has_zero_bare_english_user_rows_and_manifest_notes_the_cut():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out_dir = _run_build(tmp)
        assert proc.returncode == 0, proc.stderr[-2000:]
        rows = _rows(out_dir)
        assert rows, "fixture build emitted examples"
        for row in rows:
            meta = json.loads(row["meta"])
            assert meta["source"] != "knowledge_qa"
            for m in row["messages"]:
                if m.get("role") != "user":
                    continue
                content = m.get("content") or ""
                if content.startswith(bd.RECALL_FRAMING):
                    continue  # the recall block is the one non-obs user message
                json.loads(content)  # every other user row is a served obs JSON
        manifest = json.load(open(os.path.join(out_dir, "MANIFEST.json")))
        assert manifest["knowledge_qa"]["included"] is False
        assert "cut from the default SFT mix" in manifest["knowledge_qa"]["note"]
        assert manifest["args"]["include_knowledge_qa"] is False
        assert "knowledge_qa" not in manifest["mix"]["train"]
        assert "knowledge_qa" not in manifest["mix"]["val"]


def test_include_knowledge_qa_flag_puts_qa_rows_back_for_experiments():
    with tempfile.TemporaryDirectory() as tmp:
        proc, out_dir = _run_build(tmp, "--include-knowledge-qa")
        assert proc.returncode == 0, proc.stderr[-2000:]
        sources = {json.loads(r["meta"])["source"] for r in _rows(out_dir)}
        assert "knowledge_qa" in sources
        manifest = json.load(open(os.path.join(out_dir, "MANIFEST.json")))
        assert manifest["knowledge_qa"]["included"] is True


def test_sources_knowledge_qa_without_the_flag_is_an_error_not_a_silent_zero():
    with tempfile.TemporaryDirectory() as tmp:
        proc, _ = _run_build(tmp, "--sources", "knowledge_qa")
        assert proc.returncode == 1
        assert "--include-knowledge-qa" in proc.stderr


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
