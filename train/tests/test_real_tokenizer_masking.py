"""Real-tokenizer confirmation of the completion-masking span math (T1/T3).

The stub tests pin the algorithm; this file pins the one thing a stub cannot —
that the BASE tokenizer's actual chat template satisfies the prompt-prefix
assumption encode_example asserts, and that the spans land where the stub says.

Skips cleanly (unittest.SkipTest — pytest-native) when transformers or the local
tokenizer files are unavailable: the training stack lives in a container, and the
host must still be able to run the suite. Override the checkpoint with
SFT_MASKING_TOKENIZER=<hf id or local path>.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone, skip  # noqa: E402

import collation  # noqa: E402
from fixtures import CONTEXT_MARKS, three_round_example  # noqa: E402

_DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"


def _load_real_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None, "transformers not installed on this interpreter"
    model = os.environ.get("SFT_MASKING_TOKENIZER", _DEFAULT_MODEL)
    try:
        # local_files_only: a test run must never hit the network.
        return AutoTokenizer.from_pretrained(
            model, trust_remote_code=True, local_files_only=True), None
    except Exception as exc:  # missing cache, gated repo, template error, ...
        return None, f"tokenizer {model} not available locally ({exc})"


def test_completion_masking_spans_hold_on_the_real_tokenizer():
    tok, why = _load_real_tokenizer()
    if tok is None:
        skip(why)
    enc = collation.encode_example(tok, three_round_example())
    labeled_ids = [t for t, l in zip(enc["input_ids"], enc["labels"])
                   if l != collation.PROMPT_LABEL]
    labeled_text = tok.decode(labeled_ids)
    full_text = tok.decode(enc["input_ids"])
    for mark in CONTEXT_MARKS:
        assert mark in full_text, f"{mark} missing from the rendered context"
        assert mark not in labeled_text, f"{mark} leaked into the loss region"
    assert "TARGETTHINK_MARK" in labeled_text  # target think region labeled
    assert "TARGETCONTENT_MARK" in labeled_text
    # the completion span runs to the end of the render: the target's terminator
    # (eos/<|im_end|>) is labeled, not masked.
    assert enc["labels"][-1] != collation.PROMPT_LABEL
    assert tok.eos_token in labeled_text or enc["input_ids"][-1] in \
        tok.convert_tokens_to_ids([tok.eos_token])


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
