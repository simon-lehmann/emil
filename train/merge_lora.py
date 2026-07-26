#!/usr/bin/env python3
"""merge_lora.py — merge a LoRA adapter into its base and PROVE the merge landed.

Why the paranoia: on expert-parallel MoE archs, merge_and_unload has been seen to
silently skip expert modules (unsloth #3810 class of bug) — the output looks like
a merged model but the expert weights are untouched base weights. For the emil
flywheel (merge -> NVFP4 -> serve) a silent no-op would train npc behavior and
then serve none of it. So after merging we recompute B@A*scale for sampled
adapter modules — including EXPERT modules specifically — and require the merged
weight to differ from base by exactly that delta.

Runs INSIDE the emil-train container (needs mamba_ssm for the remote code):
  python3 merge_lora.py --base <hf-id-or-path> --adapter <checkpoint dir> --out <dir>
"""
import argparse
import json
import os
import random

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=12,
                    help="adapter modules to verify (plus ALL name-distinct kinds)")
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # WHY: peft 0.19.1's transformers-v5 weight-conversion shim passes kwargs
    # (e.g. distributed_operation) that transformers 5.6.0's WeightConverter
    # doesn't accept -> TypeError on EVERY adapter load in the emil-train image.
    # Our adapters are saved and loaded by the SAME peft+transformers in the same
    # container, so key names already match and conversion is a no-op by
    # construction — bypass it. Remove once peft/transformers agree again.
    import peft.utils.transformers_weight_conversion as _twc
    # (peft from-imports this symbol INSIDE the calling function, so patching the
    # module attribute takes effect on every subsequent load)
    _twc.convert_peft_adapter_state_dict_for_transformers = (
        lambda model, peft_config, adapter_state_dict, adapter_name: adapter_state_dict)

    print(f"loading base {args.base} (bf16)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, trust_remote_code=True)

    print(f"attaching adapter {args.adapter}...")
    model = PeftModel.from_pretrained(model, args.adapter)

    # Snapshot pre-merge weights + adapter factors for the verification sample.
    lora_mods = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            lora_mods.append((name, mod))
    if not lora_mods:
        raise SystemExit("FATAL: no LoRA modules found on the loaded model")
    print(f"adapter modules: {len(lora_mods)}")

    rng = random.Random(0)
    sample = rng.sample(lora_mods, min(args.sample, len(lora_mods)))
    # make sure expert modules are represented — they're the known-risky ones
    experts = [t for t in lora_mods if ".experts." in t[0]]
    if experts and not any(".experts." in n for n, _ in sample):
        sample[0] = rng.choice(experts)
    print(f"verify sample: {sum('.experts.' in n for n, _ in sample)} expert / "
          f"{len(sample)} total")

    snap = []
    for name, mod in sample:
        a = mod.lora_A["default"].weight.detach().float()
        b = mod.lora_B["default"].weight.detach().float()
        scale = mod.scaling["default"]
        snap.append((name, mod.base_layer.weight.detach().float().clone(),
                     (b @ a) * scale))

    print("merging...")
    model = model.merge_and_unload()

    print("verifying merge deltas...")
    merged_w = dict(model.named_parameters())
    failures = 0
    for name, pre_w, delta in snap:
        # peft strips its wrapper prefixes on unload
        key = name.replace("base_model.model.", "") + ".weight"
        if key not in merged_w:
            print(f"  MISSING {key}")
            failures += 1
            continue
        post = merged_w[key].detach().float()
        want = pre_w + delta
        err = (post - want).abs().max().item()
        moved = (post - pre_w).abs().max().item()
        tag = "expert" if ".experts." in name else "dense "
        ok = err < 5e-2 and moved > 0
        print(f"  [{tag}] {key}: moved {moved:.2e}, err vs expected {err:.2e} "
              f"{'OK' if ok else 'FAIL'}")
        failures += (not ok)

    if failures:
        raise SystemExit(f"MERGE VERIFICATION FAILED on {failures}/{len(snap)} modules "
                         "— do NOT quantize/serve this output")

    print(f"saving merged model to {args.out} ...")
    # WHY: NemotronH remote code declares _tied_weights_keys as a LIST (v4
    # convention); transformers 5.6.0's save path calls .keys() on it and dies.
    # tie_word_embeddings=False for this model, so the attribute is vestigial —
    # null it out everywhere instead of translating it.
    for m in model.modules():
        if isinstance(getattr(m, "_tied_weights_keys", None), list):
            m._tied_weights_keys = None
    os.makedirs(args.out, exist_ok=True)
    # Unified-memory OOM guard (npc-v9, 2026-07-25): this box shares 121 GB across
    # CPU+GPU, and save_pretrained's default (a few huge shards) spiked the
    # safetensors serialization buffer past earlyoom's 10%-avail SIGTERM limit and
    # killed the save mid-write (only config.json landed). Drop the pre-merge
    # garbage and cap shards at 4 GB so the transient clone stays small.
    import gc
    gc.collect()
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(args.out)
    # remote-code py files must travel with the merged weights or vLLM/quantizers
    # can't load the arch. Resolve the real snapshot dir via hf_hub_download —
    # config._name_or_path can be a hub id, not a local path (bit us: the first
    # merged export was missing modeling_nemotron_h.py).
    import glob
    import shutil
    src_dir = args.base
    if not os.path.isdir(src_dir):
        from huggingface_hub import snapshot_download
        src_dir = snapshot_download(args.base, allow_patterns=["*.py"])
    for py in glob.glob(os.path.join(src_dir, "*.py")):
        shutil.copy(py, args.out)

    # Lineage: carry the training run's dataset manifest into the merged model dir so
    # the quantize step (and ultimately the bench scoreboard) can name the data this
    # model was trained on. The adapter arg is usually <run>/checkpoint-<N>; the
    # manifest sits at the run-dir level (stamped there by sft_lora.sh).
    manifest = None
    for d in (args.adapter, os.path.dirname(os.path.normpath(args.adapter))):
        p = os.path.join(d, "dataset_manifest.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                manifest = json.load(fh)
            break
    train_run = os.path.basename(os.path.dirname(os.path.normpath(args.adapter))) \
        if os.path.basename(os.path.normpath(args.adapter)).startswith("checkpoint-") \
        else os.path.basename(os.path.normpath(args.adapter))
    lineage = {
        "stage": "merged",
        "base": args.base,
        "adapter": args.adapter,
        "train_run": train_run,
        "dataset_id": (manifest or {}).get("dataset_id"),
        "dataset_manifest": manifest,
    }
    with open(os.path.join(args.out, "lineage.json"), "w", encoding="utf-8") as fh:
        json.dump(lineage, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    if manifest is None:
        print("WARN: no dataset_manifest.json next to the adapter — lineage.json has "
              "dataset_id=null (pre-lineage run?)")
    else:
        print(f"lineage: {train_run} <- {manifest['dataset_id']}")
    print("done: merge verified on all sampled modules (experts included)")


if __name__ == "__main__":
    main()
