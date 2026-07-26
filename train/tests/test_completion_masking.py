"""T1 — completion-only masking (HARNESS_FIXPLAN §1, Stage T-1).

Pins the span math of train/collation.py::encode_example against a stub tokenizer
(train/tests/stub_tokenizer.py) and the builder-side per-target-turn splitting in
train/build_dataset.py::split_into_target_turns."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402  (also puts train/ on sys.path)

import build_dataset as bd  # noqa: E402
import collation  # noqa: E402
from fixtures import CONTEXT_MARKS, three_round_example  # noqa: E402
from stub_tokenizer import IM_END, THINK, THINK_END, StubTokenizer  # noqa: E402


def _labeled_tokens(tok: StubTokenizer, enc: dict) -> list:
    return tok.decode_tokens([t for t, l in zip(enc["input_ids"], enc["labels"])
                              if l != collation.PROMPT_LABEL])


def test_completion_masking_zero_labels_on_system_obs_results_and_recall():
    tok = StubTokenizer()
    enc = collation.encode_example(tok, three_round_example())
    all_toks = tok.decode_tokens(enc["input_ids"])
    labeled = _labeled_tokens(tok, enc)
    for mark in CONTEXT_MARKS:
        # context is IN the rendered sequence (D-recall: include the recall block
        # verbatim) but carries ZERO labels (masking keeps it out of the loss).
        assert mark in all_toks, f"{mark} missing from the rendered context"
        assert mark not in labeled, f"{mark} leaked into the loss region"
    # the prompt region is one contiguous -100 block; the completion labels are
    # exactly the completion's own token ids.
    pl = enc["prompt_len"]
    assert all(l == collation.PROMPT_LABEL for l in enc["labels"][:pl])
    assert enc["labels"][pl:] == enc["input_ids"][pl:]
    assert all(l != collation.PROMPT_LABEL for l in enc["labels"][pl:])


def test_completion_masking_labels_target_im_end():
    tok = StubTokenizer()
    enc = collation.encode_example(tok, three_round_example())
    labeled = _labeled_tokens(tok, enc)
    # exactly ONE <|im_end|> earns loss: the target's own terminator. The context
    # rounds' terminators sit inside the masked prompt region.
    assert labeled.count(IM_END) == 1
    assert enc["labels"][-1] == tok.token_id(IM_END)


def test_completion_masking_labels_target_think_region():
    tok = StubTokenizer()
    enc = collation.encode_example(tok, three_round_example())
    all_toks = tok.decode_tokens(enc["input_ids"])
    labeled = _labeled_tokens(tok, enc)
    # the target's think body and closer are trained ...
    assert "TARGETTHINK_MARK" in labeled
    assert THINK_END in labeled
    assert "TARGETCONTENT_MARK" in labeled
    # ... while the opener belongs to the generation prompt (prompt region) and
    # the CONTEXT rounds' thinks never render at all (truncate_history_thinking
    # collapses them — serve keeps no past reasoning either).
    assert THINK not in labeled
    assert "CTXTHINK_ONE" not in all_toks and "CTXTHINK_TWO" not in all_toks


def test_completion_masking_rejects_empty_think_target():
    tok = StubTokenizer()
    msgs = three_round_example()
    msgs[-1] = dict(msgs[-1])
    msgs[-1].pop("reasoning_content")
    try:
        collation.encode_example(tok, msgs)
    except ValueError as exc:
        assert "empty-think" in str(exc)
    else:
        raise AssertionError("empty-think target was accepted")


def test_completion_masking_rejects_example_not_ending_with_assistant():
    tok = StubTokenizer()
    msgs = three_round_example() + [
        {"role": "tool", "content": "trailing result", "tool_call_id": "c2"}]
    try:
        collation.encode_example(tok, msgs)
    except ValueError as exc:
        assert "target assistant message" in str(exc)
    else:
        raise AssertionError("example ending in a tool result was accepted")


def test_split_into_target_turns_one_example_per_assistant_message():
    # episode-shaped: the source render ends with the last round's tool results,
    # which the model never saw while producing the target — the split drops them.
    msgs = three_round_example() + [
        {"role": "tool", "content": "trailing result", "tool_call_id": "c2"}]
    ex = bd.Example(ex_id="ep-1784722100-Emil", source="episodes",
                    messages=msgs, score=1.0)
    out, stats = bd.split_into_target_turns([ex])
    asst_idxs = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    assert len(out) == len(asst_idxs) == 3
    assert stats == {"examples_in": 1, "examples_out": 3,
                     "multi_target_split": 1, "no_assistant_dropped": 0}
    for k, (split_ex, i) in enumerate(zip(out, asst_idxs)):
        assert split_ex.messages == msgs[:i + 1]  # context = everything before
        assert split_ex.messages[-1]["role"] == "assistant"
        assert split_ex.ex_id == ex.ex_id  # same side of the id-keyed split
        assert split_ex.meta["target"] == k and split_ex.meta["targets"] == 3
    # the trailing tool result is in NO emitted example
    assert all(m.get("content") != "trailing result"
               for split_ex in out for m in split_ex.messages)


def test_split_into_target_turns_drops_examples_without_an_assistant_message():
    ex = bd.Example(ex_id="x", source="episodes", messages=[
        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        score=1.0)
    out, stats = bd.split_into_target_turns([ex])
    assert out == [] and stats["no_assistant_dropped"] == 1


def test_scenario_with_followup_splits_into_single_target_examples_with_thinks():
    # A movement then a quick action makes build_from_scenarios emit TWO turns
    # separated by a synthesized follow-up observation; the split must turn that
    # into one example per target with no empty-think target anywhere.
    scenario = {
        "id": "scn-followup-1",
        "tool_surface": "controls-1",  # T5: unstamped synthetic rows are rejected
        "situation": {"health": 20.0, "hunger": 20,
                      "inventory": {"OakLog": 3},
                      "position": {"x": 10, "y": 64, "z": -5}},
        "ideal_actions": [
            {"tool": "goto", "args": {"x": 20, "y": 64, "z": -5}},
            {"tool": "craft", "args": {"item": "OakPlanks", "count": 4}},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "scn.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(scenario) + "\n")
        examples, _drops = bd.build_from_scenarios(td, "You are Emil.")
    assert len(examples) == 1
    n_asst = sum(1 for m in examples[0].messages if m["role"] == "assistant")
    assert n_asst == 2, "fixture no longer produces a follow-up turn"
    # the coverage gate (main()) fills thinks before the split — mimic it.
    for m in examples[0].messages:
        if (m.get("role") == "assistant"
                and not str(m.get("reasoning_content") or "").strip()):
            m["reasoning_content"] = bd._fallback_think(m)
    out, _stats = bd.split_into_target_turns(examples)
    assert len(out) == n_asst
    tok = StubTokenizer()
    for split_ex in out:
        target = split_ex.messages[-1]
        assert target["role"] == "assistant"
        assert str(target.get("reasoning_content") or "").strip(), \
            "empty-think target after split"
        # encode_example is the token-level tripwire: it raises on any
        # empty-think target and on an example not ending with its target.
        enc = collation.encode_example(tok, split_ex.messages)
        assert enc["prompt_len"] < len(enc["input_ids"])


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
