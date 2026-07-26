"""T4 — every training render carries the serve-time tools block:
apply_chat_template(..., tools=json.load(data/mc/tools_controls1.json)).

The finding: the trainer rendered WITHOUT the tools block the served model sees
in every request, so the loss fell on prompts whose bytes serve never produces.
Pins: load_tools hard-fails rather than falling back, encode_example/render_ids
thread tools into the template (and the bytes actually change), the masked
prompt region covers the block, and the trainer wires it into BOTH the
measurement and encoding paths.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import TRAIN_DIR, run_standalone  # noqa: E402

import collation  # noqa: E402
from fixtures import single_round_example  # noqa: E402
from stub_tokenizer import StubTokenizer  # noqa: E402


def _tools():
    return collation.load_tools()  # data/mc/tools_controls1.json


def test_load_tools_reads_the_dump_and_hard_fails_on_a_bad_file():
    tools = _tools()
    assert isinstance(tools, list) and tools
    assert all(t.get("type") == "function" for t in tools)
    assert any(t["function"]["name"] == "hit" for t in tools)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        fh.write("[]")
        empty = fh.name
    try:
        try:
            collation.load_tools(empty)
            raise AssertionError("empty tools dump must be a hard error")
        except ValueError:
            pass
    finally:
        os.unlink(empty)
    try:
        collation.load_tools("/nonexistent/tools.json")
        raise AssertionError("missing tools dump must be a hard error")
    except OSError:
        pass


def test_tools_block_renders_into_the_masked_prompt_region():
    tok = StubTokenizer()
    tools = _tools()
    msgs = single_round_example()
    with_tools = collation.encode_example(tok, msgs, tools=tools)
    without = collation.encode_example(tok, msgs)
    # tools= must CHANGE the rendered bytes — a template (or stub) that swallows
    # the kwarg is exactly the silent omission this task fixes
    assert len(with_tools["input_ids"]) > len(without["input_ids"])
    assert with_tools["prompt_len"] - without["prompt_len"] == \
        len(with_tools["input_ids"]) - len(without["input_ids"]), \
        "the tools block must sit entirely inside the masked prompt region"
    # the block is context, never target: every extra token is labeled -100
    n_masked = sum(1 for l in with_tools["labels"] if l == collation.PROMPT_LABEL)
    assert n_masked == with_tools["prompt_len"]
    # and the completion span is unchanged by the tools block
    assert (with_tools["input_ids"][with_tools["prompt_len"]:]
            == without["input_ids"][without["prompt_len"]:])
    # byte-level: the render really contains the dump's content
    text = tok.apply_chat_template(msgs, tokenize=False, tools=tools)
    assert json.dumps(tools, sort_keys=True) in text


def test_trainer_threads_tools_through_measure_and_encode():
    src = open(os.path.join(TRAIN_DIR, "sft_lora.py"), encoding="utf-8").read()
    assert "load_tools" in src, "trainer no longer loads the tools dump"
    assert "render_ids(tokenizer, msgs, tools=tools)" in src, \
        "truncation measurement renders without the tools block"
    assert "encode_example(tokenizer, kept, tools=tools)" in src, \
        "loss encoding renders without the tools block"
    assert "tools_controls1" in open(
        os.path.join(TRAIN_DIR, "collation.py"), encoding="utf-8").read()


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
