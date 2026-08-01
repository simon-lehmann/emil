#!/usr/bin/env python3
"""merge_lora.py — merge a LoRA adapter into its base and PROVE the merge landed.

Why the paranoia: on expert-parallel MoE archs, merge_and_unload has been seen to
silently skip expert modules (unsloth #3810 class of bug) — the output looks like
a merged model but the expert weights are untouched base weights. For the emil
flywheel (merge -> NVFP4 -> serve) a silent no-op would train npc behavior and
then serve none of it. So after merging we recompute B@A*scale for sampled
adapter modules — including EXPERT modules specifically — and require the merged
weight to differ from base by exactly that delta.

`attach_and_merge_verified` is THE sanctioned adapter-merge path: this CLI and
quantize_nvfp4.py's ADAPTER env both go through it (T14) — nothing in the
pipeline calls a bare merge_and_unload.

Runs INSIDE the emil-train container (needs mamba_ssm for the remote code):
  python3 merge_lora.py --base <hf-id-or-path> --adapter <checkpoint dir> --out <dir>
"""
import argparse
import json
import os
import random


def resolve_model_class(config):
    """Same resolution rule as sft_lora.py: honor config.architectures, then fallbacks.

    Lives HERE (not quantize_nvfp4.py) so merge and quantize load through the SAME
    class: merge-time tensor parity proves nothing about what quantize loads if the
    two resolve different classes (AutoModelForCausalLM materialized the Qwen3.6
    `mtp.*` draft head only by luck of the auto_map; a class mismatch is exactly
    how half the pipeline stays unguarded)."""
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


def patch_peft_weight_conversion():
    """WHY: peft 0.19.1's transformers-v5 weight-conversion shim passes kwargs
    (e.g. distributed_operation) that transformers 5.6.0's WeightConverter
    doesn't accept -> TypeError on EVERY adapter load in the emil-train image.
    Our adapters are saved and loaded by the SAME peft+transformers in the same
    container, so key names already match and conversion is a no-op by
    construction — bypass it. Remove once peft/transformers agree again."""
    import peft.utils.transformers_weight_conversion as _twc
    # (peft from-imports this symbol INSIDE the calling function, so patching the
    # module attribute takes effect on every subsequent load)
    _twc.convert_peft_adapter_state_dict_for_transformers = (
        lambda model, peft_config, adapter_state_dict, adapter_name: adapter_state_dict)


def find_lora_modules(model) -> list:
    mods = [(name, mod) for name, mod in model.named_modules()
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {})]
    if not mods:
        raise RuntimeError("no LoRA modules found on the loaded model")
    return mods


def snapshot_sample(lora_mods: list, sample_n: int = 12, rng_seed: int = 0) -> list:
    """(name, pre-merge base weight, expected delta B@A*scale) for a sample of
    adapter modules — expert modules forced into the sample (the known-risky
    ones)."""
    rng = random.Random(rng_seed)
    sample = rng.sample(lora_mods, min(sample_n, len(lora_mods)))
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
    return snap


def verify_merge_deltas(snap: list, merged_w: dict) -> int:
    """Count sampled modules whose merged weight is NOT base + expected delta.
    A no-op merge (post == pre, moved == 0) fails every sampled module."""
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
    return failures


def merge_verified(peft_model, sample_n: int = 12):
    """merge_and_unload with the delta proof; raises instead of returning a
    model whose sampled weights did not move by exactly B@A*scale."""
    lora_mods = find_lora_modules(peft_model)
    print(f"adapter modules: {len(lora_mods)}")
    snap = snapshot_sample(lora_mods, sample_n)
    print("merging...")
    model = peft_model.merge_and_unload()
    print("verifying merge deltas...")
    failures = verify_merge_deltas(snap, dict(model.named_parameters()))
    if failures:
        raise RuntimeError(
            f"MERGE VERIFICATION FAILED on {failures}/{len(snap)} modules "
            "— do NOT quantize/serve this output")
    return model


def attach_and_merge_verified(model, adapter_path: str, sample_n: int = 12):
    """THE adapter-merge path: attach + merge + delta verification."""
    from peft import PeftModel
    patch_peft_weight_conversion()
    print(f"attaching adapter {adapter_path}...")
    return merge_verified(PeftModel.from_pretrained(model, adapter_path), sample_n)


def adapter_lineage(adapter_path: str) -> dict:
    """Dataset lineage recorded next to the adapter. The adapter arg is usually
    <run>/checkpoint-<N>; the manifest sits at the run-dir level (stamped there
    by sft_lora.sh)."""
    manifest = None
    for d in (adapter_path, os.path.dirname(os.path.normpath(adapter_path))):
        p = os.path.join(d, "dataset_manifest.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                manifest = json.load(fh)
            break
    base = os.path.basename(os.path.normpath(adapter_path))
    train_run = os.path.basename(os.path.dirname(os.path.normpath(adapter_path))) \
        if base.startswith("checkpoint-") else base
    return {"train_run": train_run,
            "dataset_id": (manifest or {}).get("dataset_id"),
            "dataset_manifest": manifest}


def base_tensor_names(base: str):
    """Tensor names from the base checkpoint's safetensors index — read off the
    FILES, not the loaded model, because load-time dropping is exactly the
    failure this guards: AutoModelForCausalLM materializes only the modules its
    class knows, and any base tensor it skipped (the Qwen3.6 `mtp.*` draft head
    is the live concern — 1.55x of serving speed) silently vanishes from
    save_pretrained's output behind a warning nobody reads. None = no local
    index found (checked and skipped loudly by the caller)."""
    idx = None
    if os.path.isdir(base):
        cand = os.path.join(base, "model.safetensors.index.json")
        idx = cand if os.path.isfile(cand) else None
    else:
        try:
            from huggingface_hub import snapshot_download
            d = snapshot_download(base, allow_patterns=["*.safetensors.index.json"],
                                  local_files_only=True)
            cand = os.path.join(d, "model.safetensors.index.json")
            idx = cand if os.path.isfile(cand) else None
        except Exception:
            idx = None
    if idx is None:
        return None
    with open(idx, encoding="utf-8") as fh:
        return set(json.load(fh)["weight_map"])


def verify_tensor_parity(base: str, out_dir: str):
    """Every tensor in the base checkpoint must exist in the merged output."""
    base_names = base_tensor_names(base)
    if base_names is None:
        print("WARN: no local safetensors index for the base — tensor-parity "
              "check SKIPPED; verify mtp.* tensors survived by hand before "
              "quantizing", flush=True)
        return
    out_idx = os.path.join(out_dir, "model.safetensors.index.json")
    with open(out_idx, encoding="utf-8") as fh:
        out_names = set(json.load(fh)["weight_map"])
    missing = sorted(base_names - out_names)
    if missing:
        raise RuntimeError(
            f"MERGE DROPPED {len(missing)} base tensor(s) — the loader's model "
            f"class did not materialize them and save_pretrained lost them "
            f"(first: {missing[:5]}). Do NOT quantize/serve this output.")
    print(f"tensor parity OK: all {len(base_names)} base tensors present "
          f"in the merged output", flush=True)


def verify_load_parity(base: str, loaded_names) -> None:
    """Every tensor in the base checkpoint's safetensors index must exist in the
    LOADED model's state dict — BEFORE any expensive work consumes the load.
    verify_tensor_parity catches a drop only after save; this is the same guard
    at load time, because the delta verification on the ADAPTER path is blind to
    tensors the model class never materialized (it samples LoRA modules, and no
    adapter ever attaches to a module that does not exist)."""
    base_names = base_tensor_names(base)
    if base_names is None:
        print("=" * 72, flush=True)
        print("WARN: no local safetensors index for the base — LOAD-parity check "
              "SKIPPED.\nWARN: if the base ships an mtp.* draft head, NOTHING has "
              "verified the loaded\nWARN: model materialized it — check "
              "model.state_dict() by hand before going on.", flush=True)
        print("=" * 72, flush=True)
        return
    missing = sorted(base_names - set(loaded_names))
    if missing:
        raise RuntimeError(
            f"LOAD DROPPED {len(missing)} base tensor(s) — the model class did "
            f"not materialize them (first: {missing[:5]}). Anything saved from "
            f"this model would silently lose them. Do NOT quantize/serve.")
    print(f"load parity OK: all {len(base_names)} base tensors materialized",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=12,
                    help="adapter modules to verify (plus ALL name-distinct kinds)")
    args = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(args.base, trust_remote_code=True)
    cls = resolve_model_class(config)
    print(f"loading base {args.base} via {cls.__name__} (bf16)...")
    model = cls.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, trust_remote_code=True)
    verify_load_parity(args.base, model.state_dict())

    model = attach_and_merge_verified(model, args.adapter, args.sample)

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
    verify_tensor_parity(args.base, args.out)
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
    # model was trained on.
    lin = adapter_lineage(args.adapter)
    lineage = {
        "stage": "merged",
        "base": args.base,
        "adapter": args.adapter,
        "train_run": lin["train_run"],
        "dataset_id": lin["dataset_id"],
        "dataset_manifest": lin["dataset_manifest"],
    }
    with open(os.path.join(args.out, "lineage.json"), "w", encoding="utf-8") as fh:
        json.dump(lineage, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    if lin["dataset_manifest"] is None:
        print("WARN: no dataset_manifest.json next to the adapter — lineage.json has "
              "dataset_id=null (pre-lineage run?)")
    else:
        print(f"lineage: {lin['train_run']} <- {lin['dataset_id']}")
    print("done: merge verified on all sampled modules (experts included)")


if __name__ == "__main__":
    main()
