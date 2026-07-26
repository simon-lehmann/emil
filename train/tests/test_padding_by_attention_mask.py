"""T2 — pad by attention mask, not token id (HARNESS_FIXPLAN §1, Stage T-1).

The finding: pad=eos + token-id label masking wiped every <|im_end|> from the
loss. Pins train/collation.py::pad_batch (positional padding) and the deletion of
the token-id LM collator from train/sft_lora.py."""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import TRAIN_DIR, run_standalone  # noqa: E402

import collation  # noqa: E402
from fixtures import single_round_example, three_round_example  # noqa: E402
from stub_tokenizer import IM_END, StubTokenizer  # noqa: E402


def test_padding_by_attention_mask_keeps_mid_sequence_im_end_labels():
    tok = StubTokenizer()
    assert tok.pad_token == tok.eos_token == IM_END  # the hazard under test
    short = collation.encode_example(tok, single_round_example())
    long_ = collation.encode_example(tok, three_round_example())
    n = len(short["input_ids"])
    width = len(long_["input_ids"])
    assert n < width, "fixture must force real padding on the short row"

    batch = collation.pad_batch([short, long_], pad_token_id=tok.pad_token_id)

    im_end = tok.token_id(IM_END)
    # the short row's REAL final <|im_end|> sits mid-sequence in the padded batch;
    # its token id equals the pad id, and its label must survive anyway.
    assert batch["input_ids"][0][n - 1] == im_end
    assert batch["labels"][0][n - 1] == im_end
    # real positions keep their labels bit-for-bit ...
    assert batch["labels"][0][:n] == short["labels"]
    assert batch["labels"][1] == long_["labels"]
    # ... and only the PAD POSITIONS (attention 0) are label-free, even though
    # their token id is the very same <|im_end|> id.
    assert batch["attention_mask"][0] == [1] * n + [0] * (width - n)
    assert all(t == im_end for t in batch["input_ids"][0][n:])
    assert all(l == collation.PROMPT_LABEL for l in batch["labels"][0][n:])
    assert batch["attention_mask"][1] == [1] * width


def test_trainer_no_longer_uses_token_id_lm_collator():
    src = open(os.path.join(TRAIN_DIR, "sft_lora.py"), encoding="utf-8").read()
    assert "DataCollatorForLanguageModeling" not in src, \
        "the token-id LM collator is back in the trainer"
    # no label decision may key on a token id (the labels[labels==pad_id] pattern)
    assert not re.search(r"labels\s*\[\s*labels", src)
    assert "collation.pad_batch" in src, \
        "the trainer no longer routes batches through the positional padder"


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
