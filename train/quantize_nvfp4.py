#!/usr/bin/env python3
"""NVFP4-quantize Ornith-1.0-9B for the DGX Spark (runs INSIDE the cu130 container).

NVFP4 is this box's optimal serving format (dgx-spark runbook). Ornith is a hybrid
Qwen3_5ForConditionalGeneration (8/32 full-attention + 24/32 linear-attention layers,
plus a vision tower): we quantize only the text backbone's Linear leaves and ignore
the vision tower + lm_head, mirroring the target-resolution logic in sft_lora.py.
Calibration uses our own served-format training data — the distribution the NPC
actually runs on — rather than generic web text.
"""
import json
import os
import sys

MODEL = os.environ.get("MODEL", "deepreinforce-ai/Ornith-1.0-9B")
OUT_DIR = os.environ.get("OUT_DIR", "/root/.cache/huggingface/ornith-9b-nvfp4")
CALIB_FILE = os.environ.get("CALIB_FILE", "/data/train.jsonl")
NUM_SAMPLES = int(os.environ.get("CALIB_SAMPLES", "128"))
MAX_SEQ_LEN = int(os.environ.get("CALIB_SEQ_LEN", "2048"))


def resolve_model_class(config):
    """Same resolution rule as sft_lora.py: honor config.architectures, then fallbacks."""
    import transformers
    for arch in getattr(config, "architectures", None) or []:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise RuntimeError("no loadable model class found")


def calib_texts(tokenizer):
    """Render calibration prompts from our served-format SFT data via the chat template."""
    texts = []
    with open(CALIB_FILE) as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex.get("messages", [])
            if not msgs:
                continue
            try:
                texts.append(tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False))
            except Exception:
                # tool-call shapes the template rejects still calibrate fine as JSON text
                texts.append(json.dumps(msgs))
            if len(texts) >= NUM_SAMPLES:
                break
    if not texts:
        raise RuntimeError(f"no calibration samples read from {CALIB_FILE}")
    return texts


def main():
    from transformers import AutoConfig, AutoTokenizer
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    config = AutoConfig.from_pretrained(MODEL)
    cls = resolve_model_class(config)
    print(f"[quant] loading {MODEL} via {cls.__name__}", flush=True)
    model = cls.from_pretrained(MODEL, torch_dtype="bfloat16", device_map="cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    texts = calib_texts(tokenizer)
    print(f"[quant] {len(texts)} calibration samples (seq_len {MAX_SEQ_LEN})", flush=True)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="NVFP4",
        # vision tower + lm_head stay bf16; conv/norm layers are not Linear and are
        # skipped automatically. Path prefixes cover both qwen3_5 naming variants.
        ignore=["lm_head", "re:.*visual.*", "re:.*vision_tower.*", "re:.*vision_model.*"],
    )

    from datasets import Dataset
    ds = Dataset.from_dict({"text": texts})

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQ_LEN,
        num_calibration_samples=len(texts),
        output_dir=OUT_DIR,
    )
    tokenizer.save_pretrained(OUT_DIR)
    print(f"[quant] done -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
