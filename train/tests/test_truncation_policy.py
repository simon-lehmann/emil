"""T3 — truncation policy (HARNESS_FIXPLAN §1, Stage T-1).

The finding: 15% of rows were silently right-truncated straight through the label
region. Pins train/collation.py::compact_to_budget (LEFT-compact or drop, never
token-truncate), the over-length hard assert in pad_batch, the MANIFEST counts,
and the deletion of tokenizer truncation from train/sft_lora.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import TRAIN_DIR, run_standalone  # noqa: E402

import collation  # noqa: E402
from fixtures import three_round_example  # noqa: E402
from stub_tokenizer import StubTokenizer  # noqa: E402


def _measure(tok: StubTokenizer):
    return lambda msgs: len(collation.render_ids(tok, msgs))


def test_truncation_policy_sheds_recall_then_oldest_rounds_never_the_obs():
    # T3 residue (re-review 2026-07-27): the old flat oldest-first order shed
    # the current turn's OBSERVATION before anything else, so every compacted
    # row trained act-without-observation — a context shape the live backstop
    # never serves (enforce_window stage 5 preserves the newest user message).
    # Order now: recall first, then oldest rounds; the obs is untouchable.
    tok = StubTokenizer()
    measure = _measure(tok)
    msgs = three_round_example()
    # units, oldest first: [system][obs][recall][round1][round2][target].
    # Budget = exactly the length after shedding recall+round1, so the
    # compactor must walk two drops — recall, then the oldest round — to fit.
    expected = [msgs[0], msgs[1], msgs[5], msgs[6], msgs[7]]
    budget = measure(expected)
    assert measure(msgs) > budget

    kept, status = collation.compact_to_budget(msgs, measure, budget)
    assert status == "compacted"
    assert kept == expected
    assert kept[0]["role"] == "system"          # system survives every compaction
    assert kept[1] is msgs[1]                   # the OBSERVATION survives
    assert kept[-1] is msgs[-1]                 # the target is untouched
    assert measure(kept) <= budget
    # and the compacted list still encodes within budget with the same span math
    enc = collation.encode_example(tok, kept)
    assert len(enc["input_ids"]) <= budget


def test_truncation_policy_sheds_recall_before_any_round():
    tok = StubTokenizer()
    measure = _measure(tok)
    msgs = three_round_example()
    # Budget = everything minus the recall block: ONE shed must suffice, and it
    # must be the recall unit (live stage 4: re-derived fresh next turn), not a
    # round of executed calls.
    no_recall = [m for m in msgs if m is not msgs[2]]
    kept, status = collation.compact_to_budget(msgs, measure, measure(no_recall))
    assert status == "compacted"
    assert kept == no_recall
    assert all("memory recall" not in str(m.get("content", "")) for m in kept)


def test_truncation_policy_keeps_tool_results_attached_to_their_round():
    tok = StubTokenizer()
    measure = _measure(tok)
    msgs = three_round_example()
    budget = measure([msgs[0], msgs[1], msgs[5], msgs[6], msgs[7]])
    kept, status = collation.compact_to_budget(msgs, measure, budget)
    assert status == "compacted"
    # round1 (assistant c0 + its result) dropped ATOMICALLY: no orphaned result
    kept_call_ids = {tc["id"] for m in kept for tc in m.get("tool_calls") or []}
    for m in kept:
        if m["role"] == "tool":
            assert m["tool_call_id"] in kept_call_ids, \
                f"orphaned tool result {m['tool_call_id']!r} after compaction"
    assert not any(m.get("tool_call_id") == "c0" for m in kept)


def test_truncation_policy_drops_row_rather_than_the_observation():
    # A budget that WOULD fit if the obs were droppable (system+target alone)
    # must drop the row instead: act-without-observation is never emitted.
    tok = StubTokenizer()
    measure = _measure(tok)
    msgs = three_round_example()
    floor = measure([msgs[0], msgs[1], msgs[-1]])  # system + obs + target
    assert measure([msgs[0], msgs[-1]]) < floor
    kept, status = collation.compact_to_budget(msgs, measure, floor - 1)
    assert status == "dropped"
    assert kept is None


def test_truncation_policy_drops_row_when_target_alone_exceeds_cap():
    tok = StubTokenizer()
    measure = _measure(tok)
    msgs = three_round_example()
    floor = measure([msgs[0], msgs[-1]])  # below even the system+target floor
    kept, status = collation.compact_to_budget(msgs, measure, floor - 1)
    assert status == "dropped"
    assert kept is None


def test_recall_prefix_stays_in_lockstep_with_the_framing_bytes():
    # _is_recall keys on the injection's first bytes; if the lc-agent framing
    # (mirrored verbatim in build_dataset.RECALL_FRAMING) ever moves, this must
    # fail rather than silently stop recognizing recall units.
    import build_dataset
    assert build_dataset.RECALL_FRAMING.startswith(collation.RECALL_PREFIX)


def test_truncation_policy_leaves_within_budget_rows_untouched():
    tok = StubTokenizer()
    measure = _measure(tok)
    msgs = three_round_example()
    kept, status = collation.compact_to_budget(msgs, measure, measure(msgs))
    assert status == "ok"
    assert kept is msgs


def test_truncation_policy_counts_reported_in_manifest():
    stats = {"train": {"ok": 40, "compacted": 2, "dropped": 1,
                       "dropped_ids": ["ep-1784722100-Emil"]},
             "validation": {"ok": 5, "compacted": 0, "dropped": 0,
                            "dropped_ids": []}}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "MANIFEST.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"dataset_id": "ds-test"}, fh)
        collation.record_truncation_stats(path, "npc-test", 4096, stats)
        manifest = json.load(open(path, encoding="utf-8"))
    assert manifest["dataset_id"] == "ds-test"  # builder keys preserved
    entry = manifest["truncation"]["npc-test"]
    assert entry["max_seq_len"] == 4096
    assert entry["splits"]["train"] == {"ok": 40, "compacted": 2, "dropped": 1,
                                        "dropped_ids": ["ep-1784722100-Emil"]}
    # zero drops -> no dropped_ids key, but the counts always appear
    assert entry["splits"]["validation"] == {"ok": 5, "compacted": 0, "dropped": 0}


def test_pad_batch_hard_asserts_on_over_length_sequence():
    tok = StubTokenizer()
    enc = collation.encode_example(tok, three_round_example())
    try:
        collation.pad_batch([enc], pad_token_id=tok.pad_token_id,
                            max_seq_len=len(enc["input_ids"]) - 1)
    except ValueError as exc:
        assert "refusing to truncate silently" in str(exc)
    else:
        raise AssertionError("over-length sequence passed collation silently")


def test_trainer_never_calls_tokenizer_with_truncation_enabled():
    src = open(os.path.join(TRAIN_DIR, "sft_lora.py"), encoding="utf-8").read()
    assert "truncation=True" not in src, \
        "tokenizer truncation is back — rows can silently lose their label region"
    assert "compact_to_budget" in src, \
        "the trainer no longer routes rows through the compact-or-drop policy"


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
