#!/usr/bin/env python3
"""NVFP4-quantize the emil base model for the DGX Spark (runs INSIDE the container).

NVFP4 is this box's optimal serving format (dgx-spark runbook). We quantize only the
backbone's Linear leaves; the BF16 keep-list is model-aware (build_ignore): for the
Nemotron base it mirrors NVIDIA's own recipe (attention layers + their feeder Mamba
layers + routers stay BF16). Default scheme is weight-only NVFP4A16 — Marlin, the
serving kernel on sm_121, is W4A16, and weight-only needs no calibration data.
W4A4 ("NVFP4") remains available via QUANT_SCHEME for native-FP4 paths; it calibrates
on our own served-format training data rather than generic web text.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collation   # noqa: E402  (load_tools: the serve-time tools block, T4)
import merge_lora  # noqa: E402  (delta-verified ADAPTER path + lineage, T14)

MODEL = os.environ.get("MODEL", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
# Optional LoRA adapter to merge into the base weights BEFORE quantization.
# Merging first means the quantizer calibrates against the weights we actually
# serve — and the served model needs no runtime LoRA (its per-token overhead
# and its quantized-base compatibility questions disappear).
ADAPTER = os.environ.get("ADAPTER", "")
OUT_DIR = os.environ.get("OUT_DIR", "/root/.cache/huggingface/nemotron-nvfp4")
CALIB_FILE = os.environ.get("CALIB_FILE", "/data/train.jsonl")
NUM_SAMPLES = int(os.environ.get("CALIB_SAMPLES", "128"))
MAX_SEQ_LEN = int(os.environ.get("CALIB_SEQ_LEN", "2048"))
# The served format always carries the tools block (T4): serve sends body["tools"]
# on every request, so calibration must render with it too. quantize_nvfp4.sh
# mounts the dump and sets this; outside the container the repo default resolves.
CALIB_TOOLS = os.environ.get("CALIB_TOOLS", collation.DEFAULT_TOOLS_PATH)


def resolve_model_class(config):
    """Same resolution rule as sft_lora.py: honor config.architectures, then fallbacks."""
    import transformers
    # Remote-code checkpoints must go through the Auto class (same WHY as
    # sft_lora.py: a native class of the same name can be a different arch).
    if "AutoModelForCausalLM" in (getattr(config, "auto_map", None) or {}):
        return transformers.AutoModelForCausalLM
    for arch in getattr(config, "architectures", None) or []:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise RuntimeError("no loadable model class found")


def calib_texts(tokenizer, path: str | None = None, max_n: int | None = None,
                tools: list | None = None):
    """Render calibration prompts from our served-format SFT data via the chat
    template, WITH the serve-time tools block (T4: serve sends body["tools"] on
    every request, so the served format always carries it — a tools-free render
    calibrates activation scales on bytes serve never produces). tools=None
    loads the dump from CALIB_TOOLS; load_tools hard-fails on a missing/empty
    dump, never a tools-free fallback. A row the template rejects HARD-FAILS
    the quant (T14): the old json.dumps fallback calibrated activation scales
    on raw JSON bytes the served renderer never produces — a silent
    distribution shift in exactly the samples that exist to match serving."""
    path = CALIB_FILE if path is None else path
    max_n = NUM_SAMPLES if max_n is None else max_n
    if tools is None:
        tools = collation.load_tools(CALIB_TOOLS)
    texts = []
    with open(path) as f:
        for li, line in enumerate(f):
            ex = json.loads(line)
            msgs = ex.get("messages", [])
            if not msgs:
                continue
            try:
                texts.append(tokenizer.apply_chat_template(
                    msgs, tools=tools, tokenize=False,
                    add_generation_prompt=False))
            except Exception as exc:
                raise RuntimeError(
                    f"{path}:line{li}: chat template rejected a training row "
                    f"({exc}); calibration must render the served format") from exc
            if len(texts) >= max_n:
                break
    if not texts:
        raise RuntimeError(f"no calibration samples read from {path}")
    return texts


def build_lineage(scheme: str, model_path: str, parent: dict | None = None,
                  adapter: str = "", adapter_lin: dict | None = None) -> dict:
    """Quantized-dir lineage. On the ADAPTER path the adapter dir's recorded
    lineage (merge_lora.adapter_lineage) is the source of every train field —
    no mixing with the source model's lineage.json, which describes weights
    the adapter just replaced. Without an adapter, the source model's own
    lineage carries through; a plain hub base has none and stays null."""
    src = (adapter_lin if adapter else parent) or {}
    lineage = {
        "stage": "quantized",
        "quant_scheme": scheme,
        "source_model": model_path,
        "train_run": src.get("train_run"),
        "dataset_id": src.get("dataset_id"),
        "dataset_manifest": src.get("dataset_manifest"),
    }
    if adapter:
        lineage["adapter"] = adapter
    return lineage


def build_ignore(config):
    """Model-aware BF16 keep-list.

    Default: vision tower + lm_head.
    NemotronH (Nemotron 3 Nano): mirror NVIDIA's own NVFP4 recipe — the
    attention layers ('*' in hybrid_override_pattern) AND the Mamba layer
    feeding each one stay BF16; routers too (never quantize routing). Experts
    here are individual nn.Linear modules, so targets="Linear" reaches them
    without the fused-tensor unfusing Gemma needs.
    """
    ignore = ["lm_head", "re:.*visual.*", "re:.*vision_tower.*", "re:.*vision_model.*",
              "re:.*router.*",
              # MTP speculative-decode draft head (Qwen3.6 ships one; 1.55x of
              # the -Fast serving speed). It stays BF16: vLLM's mtp draft path
              # does not run quantized weights on this box, and unsloth's -Fast
              # NVFP4 build keeps it unquantized too. No-op for Nemotron.
              "re:mtp\\..*"]
    pattern = getattr(config, "hybrid_override_pattern", None) or ""
    keep = set()
    for i, ch in enumerate(pattern):
        if ch == "*":
            keep.add(i)
            if i > 0 and pattern[i - 1] == "M":
                keep.add(i - 1)
    for i in sorted(keep):
        ignore.append(rf"re:backbone\.layers\.{i}\..*")
    if keep:
        print(f"[quant] NemotronH selective recipe: layers kept BF16: {sorted(keep)}",
              flush=True)
    return ignore


def main():
    from transformers import AutoConfig, AutoTokenizer
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    config = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    cls = resolve_model_class(config)
    # WHY device_map=cpu on big models: device_map="cuda" holds shard buffers in
    # host RAM while materializing on GPU — on the unified pool that's transient
    # double-residency (59 GB model -> ~9.8% free -> earlyoom SIGTERM, seen
    # 2026-07-20). On CPU, llm-compressor's sequential pipeline onloads one layer
    # at a time to the GPU for calibration. Small dense models are fine either way;
    # QUANT_DEVICE_MAP=cuda restores the old behavior.
    device_map = os.environ.get("QUANT_DEVICE_MAP", "cpu")
    print(f"[quant] loading {MODEL} via {cls.__name__} (device_map={device_map})",
          flush=True)
    model = cls.from_pretrained(MODEL, torch_dtype="bfloat16", device_map=device_map,
                                trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

    if ADAPTER:
        # T14: the ADAPTER path goes through merge_lora's delta verification —
        # a silent no-op merge (unsloth #3810 class) would quantize and serve
        # BASE weights labeled as tuned. attach_and_merge_verified raises on
        # any unmoved/mismatched sampled module, aborting the quant.
        print(f"[quant] merging adapter {ADAPTER} (delta-verified)", flush=True)
        model = merge_lora.attach_and_merge_verified(model, ADAPTER)

    # Same fix as merge_lora.py: NemotronH remote code declares _tied_weights_keys
    # as a LIST (v4 convention); transformers 5.6.0's save path calls .keys() on
    # it. tie_word_embeddings=False, so the attribute is vestigial — null it.
    for m in model.modules():
        if isinstance(getattr(m, "_tied_weights_keys", None), list):
            m._tied_weights_keys = None

    # NVFP4A16 (weight-only) is the default: on this box vLLM serves NVFP4
    # through Marlin, a W4A16 dequant kernel — W4A4 activation scales are dead
    # weight here. Weight-only is also DATA-FREE, which matters at 30B: full
    # NVFP4 calibration grew to 77 GB RSS by layer 45/53 and earlyoom killed it
    # twice (2026-07-20). QUANT_SCHEME=NVFP4 restores W4A4 for native-FP4 paths.
    scheme = os.environ.get("QUANT_SCHEME", "NVFP4A16")
    recipe = QuantizationModifier(
        targets="Linear",
        scheme=scheme,
        # conv/norm layers are not Linear and are skipped automatically;
        # the rest of the keep-list is model-aware (see build_ignore).
        ignore=build_ignore(config),
    )

    if scheme.endswith("A16"):
        print(f"[quant] {scheme}: weight-only, data-free oneshot", flush=True)
        oneshot(model=model, recipe=recipe, output_dir=OUT_DIR)
    else:
        from datasets import Dataset
        texts = calib_texts(tokenizer)
        print(f"[quant] {len(texts)} calibration samples (seq_len {MAX_SEQ_LEN})",
              flush=True)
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

    # Lineage: wrap the merged model's lineage.json (written by merge_lora.py) so the
    # served dir still knows its training run + dataset_id. On the ADAPTER path the
    # adapter dir's recorded lineage wins wholesale (T14) — the quantized weights
    # ARE that training run, whatever the source model dir says. A hub-id MODEL
    # (plain base quant) has no lineage — recorded explicitly rather than omitted.
    parent = None
    parent_path = os.path.join(MODEL, "lineage.json")
    if os.path.isdir(MODEL) and os.path.isfile(parent_path):
        with open(parent_path, encoding="utf-8") as fh:
            parent = json.load(fh)
    lineage = build_lineage(
        scheme, MODEL, parent=parent, adapter=ADAPTER,
        adapter_lin=merge_lora.adapter_lineage(ADAPTER) if ADAPTER else None)
    with open(os.path.join(OUT_DIR, "lineage.json"), "w", encoding="utf-8") as fh:
        json.dump(lineage, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"[quant] lineage: train_run={lineage['train_run']} "
          f"dataset_id={lineage['dataset_id']}", flush=True)
    print(f"[quant] done -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
