#!/usr/bin/env python3
"""
sft_lora.py — PEFT LoRA SFT of the emil NPC's base model, DGX-Spark-correct.

This runs INSIDE the training container (see sft_lora.sh, TRAIN_IMAGE=emil-train); it is
never launched on the host directly. It does plain bf16 LoRA (NOT QLoRA/4-bit):
bitsandbytes is not a reliable arm64/sm_121 target on this box, and 4-bit interacts
poorly with MoE routing anyway. Target discovery is arch-agnostic (meta-device walk);
MoE routers are excluded; remote-code checkpoints resolve through auto_map.

Chat rendering: examples are served-format {"messages":[...]} with tool_calls on the
assistant turns and `tool`-role results. Each example ENDS with its target assistant
message (build_dataset.py split_into_target_turns); the loss is completion-only —
labels cover the target message alone, including its <|im_end|> (see collation.py).
  FORMAT-VERIFY: whether the base tokenizer's chat template renders our flat
  {"id","name","arguments":<dict>} tool_calls + `tool` role the way vLLM's tool parser
  serves them is the one thing only a live serve can confirm (verified for Nemotron 3
  Nano + qwen3_coder 2026-07-20). If the template rejects the flat shape, convert in
  `collation.py` BEFORE training — otherwise the model learns a tool-call surface
  the serve-time parser can't read and eval will regress. Verify by diffing one
  rendered training string against a real data/sessions/*.jsonl exchange.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import collation


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                    help="base model (BF16 — LoRA trains on full-precision weights)")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", default=None)
    ap.add_argument("--run-name", required=True,
                    help="run id; checkpoints go to train/checkpoints/<run-name>/")
    ap.add_argument("--output-dir", required=True,
                    help="checkpoint dir (train/checkpoints/<run> inside the container)")
    ap.add_argument("--adapter-export-dir", required=True,
                    help="final adapter dir on the HF cache volume "
                         "(merge_lora.py reads it from there)")
    # LoRA rank: 16 is the working default; the adapter is merged into the base
    # (merge_lora.py) rather than runtime-loaded, so serve-side rank caps don't apply.
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    # Conservative unified-memory settings (see WHY comments in main()).
    # EPOCHS / LEARNING_RATE env overrides (defaults unchanged): tiny SFT sets (<200
    # examples) want fewer epochs — see train/README.md — so a run is tunable without a
    # code edit or extra launch flags. An explicit --epochs/--lr flag still wins.
    ap.add_argument("--epochs", type=float,
                    default=float(os.environ.get("EPOCHS", 3.0)))
    ap.add_argument("--lr", type=float,
                    default=float(os.environ.get("LEARNING_RATE", 2e-4)))
    ap.add_argument("--max-seq-len", type=int, default=4096)
    # T4: the serve-time tools block rides in EVERY training render — the served
    # model never sees a prompt without it. Loading is a hard requirement; there
    # is no render-without-tools fallback (that was the finding).
    ap.add_argument("--tools-file", default=collation.DEFAULT_TOOLS_PATH,
                    help="tools dump passed to apply_chat_template(tools=...) "
                         "(default: data/mc/tools_controls1.json — the exact "
                         "body['tools'] bytes of a live request)")
    # batch 2 x accum 4 keeps the effective batch at 8 (unchanged training dynamics vs
    # the old 1x8) while halving optimizer-step count per sample pass.
    # Gradient checkpointing is ON by default: GRAD_CHECKPOINT=0 earlyoom'd a 9B run at
    # step 149 (2026-07-19) — without checkpointing, a batch pairing two long ~4k-token
    # sequences spikes activations far past the average step, and headroom alongside the
    # live Minecraft containers dropped below earlyoom's 10% floor. The "~85 GB free"
    # estimate that justified turning it off measured steady state, not the spikes.
    # GRAD_CHECKPOINT=0 remains available for a box with nothing else running.
    ap.add_argument("--batch-size", type=int,
                    default=int(os.environ.get("BATCH_SIZE", 2)))
    ap.add_argument("--grad-accum", type=int,
                    default=int(os.environ.get("GRAD_ACCUM", 4)))
    ap.add_argument("--grad-checkpoint", type=int,
                    default=int(os.environ.get("GRAD_CHECKPOINT", 1)))
    # Resume from the newest checkpoint-* in --output-dir (transformers'
    # native resume: optimizer/scheduler/RNG/step all restored). The box's
    # earlyoom can SIGTERM a run mid-flight (npc-v7 died at step 137,
    # 2026-07-22, even WITH grad checkpointing — two MC JVMs shared the pool);
    # without this, every kill costs the whole run so far.
    # BROKEN on the image's default pair (peft 0.19.1 + transformers 5.6.0):
    # _load_from_checkpoint → peft transformers_weight_conversion crashes
    # (TypeError: WeightConverter 'distributed_operation' — peft 0.19 expects
    # a newer transformers). WORKAROUND, verified 2026-07-22 resuming npc-v7
    # from checkpoint-150: peft 0.18.1 predates the conversion module and
    # takes the legacy load path. Launch with
    #   EXTRA_PIP='pip install --no-cache-dir peft==0.18.1' RESUME=1 ...
    # (a 0.19-saved adapter loads fine under 0.18.1).
    ap.add_argument("--resume", type=int,
                    default=int(os.environ.get("RESUME", 0)))
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--save-steps", type=int, default=50)
    # Early stop after N evals without eval_loss improvement; 0 disables. Only active
    # when a val set exists (eval runs every --save-steps).
    ap.add_argument("--early-stop-patience", type=int,
                    default=int(os.environ.get("EARLY_STOP_PATIENCE", 3)))
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


# LoRA target modules are DISCOVERED AT RUNTIME, not hardcoded — see resolve_lora_targets().
#
# WHY (critical): hybrid backbones mix layer types with DIFFERENT projection sets. The
# current base (NemotronH: Mamba-2 in_proj/out_proj + MoE expert up/down_proj + a few
# attention q/k/v/o layers) is one example; the previous 9B (24/32 linear-attention
# layers) burned us first: a hardcoded ["q_proj","k_proj",...] list SILENTLY skipped
# every non-attention mixer — those layers got LoRA on their MLP only, never on their
# token-mixing projections. Discovery walks the real module tree on the meta device and
# adapts to whatever this exact build names them (MoE routers excluded).
#
# Manual override: set LORA_TARGET_REGEX to a Python regex; modules whose fully-qualified
# name re.fullmatch()es it (restricted to the text backbone) become the targets instead.
LORA_TARGET_REGEX_ENV = "LORA_TARGET_REGEX"

# Minimum fraction of text-backbone decoder layers that must receive at least one LoRA
# target before we allow training. A degenerate resolution (bad regex, arch surprise) that
# covers fewer layers than this hard-aborts rather than silently under-adapting the model.
MIN_LAYER_COVERAGE = 0.5


# Rendering + span math live in collation.py (encode_example): the prompt region is
# messages[:-1] + generation prompt, labeled -100; loss falls on the target completion
# only, including its <|im_end|>. The EMPTY-THINK TRIPWIRE (2026-07-24; see
# emil-empty-think-lobotomy) moved there too, scoped to the TARGET message — with
# completion-only masking, a history turn's collapsed "<think></think>" (template
# truncate_history_thinking) is masked context, exactly what serve shows, and only an
# empty-think TARGET can train the lobotomy.


def _meta_id(meta) -> str:
    """Example id out of the meta column (a JSON *string* — see build_dataset.py
    _write_jsonl WHY) for truncation-drop logging."""
    try:
        return str(json.loads(meta).get("id"))
    except (TypeError, ValueError, AttributeError):
        return "<unknown>"


def _to_openai_toolcalls(messages: list) -> list:
    """FORMAT-VERIFY seam: convert flat {id,name,arguments-dict} -> nested OpenAI shape
    {id,type:function,function:{name,arguments:<json string>}}. Not applied by default."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m = dict(m)
            m["tool_calls"] = [
                {"id": tc["id"], "type": "function",
                 "function": {"name": tc["name"],
                              "arguments": json.dumps(tc["arguments"])}}
                for tc in m["tool_calls"]
            ]
        out.append(m)
    return out


def resolve_model_class(config, transformers_mod):
    """Resolve the concrete model class to load, from config.architectures.

    Two rules, in priority order:
    1. Remote-code checkpoints (config.auto_map) load through AutoModelForCausalLM so
       transformers pulls the repo's own modeling_*.py — a native class of the same
       name can be a DIFFERENT architecture (NemotronHForCausalLM exists natively as
       dense Nemotron-H; the MoE variant lives only in the checkpoint's remote code).
    2. Otherwise honor the exact class config.architectures names (getattr on
       transformers) — blind AutoModelForCausalLM would build a text-only head for a
       *ForConditionalGeneration multimodal arch and silently drop the wrapper.
       (Multimodal classes still train TEXT-ONLY: vision tower frozen + excluded from
       LoRA; loading the full class keeps discovery + weights lined up.)

    Returns (model_cls, resolved_name).
    """
    archs = list(getattr(config, "architectures", None) or [])
    # Remote-code checkpoints (config.auto_map) MUST go through the Auto class so
    # transformers loads the repo's own modeling_*.py. getattr(transformers, name)
    # can resolve to a NATIVE class with the same name but a different architecture:
    # NemotronHForCausalLM exists natively as dense Nemotron-H, while the Nemotron 3
    # Nano MoE variant lives only in the checkpoint's modeling_nemotron_h.py.
    auto_map = getattr(config, "auto_map", None) or {}
    if "AutoModelForCausalLM" in auto_map:
        return (transformers_mod.AutoModelForCausalLM,
                "AutoModelForCausalLM (remote code via auto_map)")
    for name in archs:
        cls = getattr(transformers_mod, name, None)
        if cls is not None:
            return cls, name
    # Fallbacks, most-specific first, for a vision+text ("ForConditionalGeneration") arch.
    for auto_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
        auto = getattr(transformers_mod, auto_name, None)
        if auto is not None:
            print(f"WARN: config.architectures {archs} not found on transformers; "
                  f"falling back to {auto_name}", file=sys.stderr)
            return auto, auto_name
    raise RuntimeError(
        f"could not resolve a model class from architectures={archs!r} and no "
        f"AutoModelForImageTextToText/Vision2Seq/AutoModel fallback is available")


def _under_any(name: str, prefixes) -> bool:
    """True if `name` is one of `prefixes` or nested beneath one (dotted path)."""
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def resolve_lora_targets(args, config, transformers_mod, torch_mod):
    """Discover LoRA target modules at runtime on the META device (no weights, no GPU).

    Instantiates the model empty (init_empty_weights + from_config), walks named_modules(),
    and selects nn.Linear LEAVES in the TEXT backbone — explicitly EXCLUDING the vision
    tower (fix #2: text-only training) and the output head(s). Derives target-module
    suffixes, logs the resolved list + per-layer coverage, and HARD-ABORTS if coverage is
    degenerate (< MIN_LAYER_COVERAGE of decoder layers matched).

    Returns a dict:
        {"target_modules": <list[str]>,   # suffixes, or explicit full names if needed
         "vision_prefixes": <list[str]>,  # module subtrees to freeze in main()
         "resolved_class": <str>}
    """
    import re
    import torch.nn as nn
    try:
        from accelerate import init_empty_weights
    except ImportError as exc:  # accelerate is a trainer dep (installed by sft_lora.sh)
        raise RuntimeError("accelerate is required for meta-device target discovery") from exc

    model_cls, resolved_name = resolve_model_class(config, transformers_mod)
    print(f"resolved model class: {resolved_name} (from config.architectures)")

    with init_empty_weights():
        if hasattr(model_cls, "from_config"):  # Auto* classes
            try:  # remote-code archs need the flag; native classes reject the kwarg
                meta = model_cls.from_config(config, trust_remote_code=True)
            except TypeError:
                meta = model_cls.from_config(config)
        else:  # concrete classes (e.g. Qwen3_5ForConditionalGeneration) construct directly
            meta = model_cls(config)

    # 1) Identify the vision-tower subtree(s) by module CLASS name — derived, not hardcoded
    #    to "visual", so a rename in a future transformers build still gets caught.
    vision_prefixes: list[str] = []
    for name, mod in meta.named_modules():
        cname = type(mod).__name__.lower()
        if ("vision" in cname or "visual" in cname) and not _under_any(name, vision_prefixes):
            vision_prefixes.append(name)

    # 2) All nn.Linear leaves, partitioned into text-backbone vs vision vs head.
    _HEAD_SUFFIXES = ("lm_head",)  # output projection(s): not a decoder-layer target
    # MoE routers stay LoRA-free: adapting the routing Linear destabilizes expert
    # selection and is exactly where LoRA-merge breaks on expert-parallel archs.
    # Whole path SEGMENTS only, so a dense MLP's 'gate_proj' is NOT excluded.
    _ROUTER_SEGMENTS = {"router", "gate"}
    text_linears: list[str] = []
    vision_linears: list[str] = []
    router_linears: list[str] = []
    for name, mod in meta.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if _under_any(name, vision_prefixes):
            vision_linears.append(name)
        elif leaf in _HEAD_SUFFIXES:
            continue  # skip output head(s)
        elif any(seg in _ROUTER_SEGMENTS for seg in name.split(".")):
            router_linears.append(name)
        else:
            text_linears.append(name)
    if router_linears:
        print(f"MoE router Linears excluded from LoRA ({len(router_linears)}): "
              f"e.g. {router_linears[0]}")

    if not text_linears:
        raise RuntimeError("target discovery found NO text-backbone nn.Linear modules — "
                           "arch/mismatch; refusing to train")

    # 3) Select targets: manual regex override, else every text-backbone Linear.
    override = os.environ.get(LORA_TARGET_REGEX_ENV, "").strip()
    if override:
        pat = re.compile(override)
        matched = [n for n in text_linears if pat.fullmatch(n)]
        print(f"{LORA_TARGET_REGEX_ENV}={override!r} -> {len(matched)} text-backbone "
              f"modules matched")
        if not matched:
            raise RuntimeError(f"{LORA_TARGET_REGEX_ENV} matched no text-backbone modules")
    else:
        matched = list(text_linears)

    matched_suffixes = sorted({n.rsplit(".", 1)[-1] for n in matched})
    vision_suffixes = {n.rsplit(".", 1)[-1] for n in vision_linears}

    # If any target suffix ALSO appears in the vision tower, a bare suffix list would leak
    # LoRA into the (frozen) vision tower via PEFT's suffix matching — so pass explicit
    # full module names in that case. Otherwise the portable suffix list is safe.
    suffix_collision = bool(set(matched_suffixes) & vision_suffixes)
    if suffix_collision:
        target_modules = sorted(matched)  # explicit full names -> exact PEFT match
        print("NOTE: target/vision suffix collision -> using explicit full module names "
              f"({sorted(set(matched_suffixes) & vision_suffixes)} shared) to keep the "
              "vision tower LoRA-free")
    else:
        target_modules = matched_suffixes

    # 4) Per-layer coverage over the text decoder stack.
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
    all_layers, covered_layers = set(), set()
    per_layer_suffix: dict[int, set] = {}
    for n in text_linears:
        m = layer_re.search(n)
        if m:
            all_layers.add(int(m.group(1)))
    for n in matched:
        m = layer_re.search(n)
        if m:
            li = int(m.group(1))
            covered_layers.add(li)
            per_layer_suffix.setdefault(li, set()).add(n.rsplit(".", 1)[-1])

    total = len(all_layers)
    coverage = (len(covered_layers) / total) if total else 0.0

    # Suffix histogram: how many modules of each suffix matched (reveals the full-vs-linear
    # attention split, e.g. q_proj x8 alongside in_proj_* x24).
    hist: dict[str, int] = {}
    for n in matched:
        s = n.rsplit(".", 1)[-1]
        hist[s] = hist.get(s, 0) + 1

    print("=" * 70)
    print("LoRA target discovery")
    print("=" * 70)
    print(f"  vision tower subtrees (frozen, LoRA-free): {vision_prefixes or '<none>'}")
    print(f"  text-backbone Linear leaves: {len(text_linears)}  "
          f"(matched {len(matched)})")
    print(f"  target suffixes: {matched_suffixes}")
    print(f"  suffix histogram: {dict(sorted(hist.items(), key=lambda kv: -kv[1]))}")
    print(f"  decoder-layer coverage: {len(covered_layers)}/{total} "
          f"= {coverage:.0%} (min {MIN_LAYER_COVERAGE:.0%})")
    uncovered = sorted(all_layers - covered_layers)
    if uncovered:
        print(f"  UNCOVERED layers: {uncovered}")
    print("=" * 70)

    if total == 0 or coverage < MIN_LAYER_COVERAGE:
        raise RuntimeError(
            f"degenerate LoRA coverage: {len(covered_layers)}/{total} decoder layers "
            f"({coverage:.0%}) < required {MIN_LAYER_COVERAGE:.0%}. Refusing to train — "
            f"the resolved targets {target_modules} would leave most layers un-adapted. "
            f"Check the arch / {LORA_TARGET_REGEX_ENV}.")

    return {"target_modules": target_modules,
            "vision_prefixes": vision_prefixes,
            "resolved_class": resolved_name}


def main() -> int:
    args = parse_args()

    # Imports deferred so `python3 -m py_compile` / --help work without the heavy stack.
    import torch
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoConfig, AutoTokenizer, Trainer,
                              TrainingArguments)

    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        # pad==eos is safe here: the pad id only fills attention-masked positions
        # (collation.pad_batch); labels are assigned by position, never by token id,
        # so a real <|im_end|> inside a sequence is never mistaken for padding.
        tokenizer.pad_token = tokenizer.eos_token

    # Resolve the arch from config (fix #2: AutoModelForCausalLM is wrong for this
    # *ForConditionalGeneration multimodal class) and DISCOVER LoRA targets on the meta
    # device (fix #1: the hardcoded q/k/v/o list skipped the 24 linear-attention layers)
    # BEFORE we touch the GPU — a degenerate resolution hard-aborts here, cheaply.
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model_cls, resolved_name = resolve_model_class(config, transformers)
    discovery = resolve_lora_targets(args, config, transformers, torch)
    target_modules = discovery["target_modules"]
    vision_prefixes = discovery["vision_prefixes"]

    # bf16 on the unified pool. NO device_map="auto" sharding games — single GB10 GPU,
    # load straight to cuda:0. bf16 is native on Blackwell; fp16 would need a grad scaler.
    # Load the RESOLVED class (not AutoModelForCausalLM) so the vision+text module tree is
    # faithful and the discovered target names line up with the real weights.
    model = model_cls.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    # Text-only training: freeze the vision tower explicitly. LoRA already freezes the base
    # weights, and the vision subtree is excluded from target_modules, so it receives NO
    # adapter and NO gradient — this makes the intent (and the frozen state) unambiguous and
    # keeps the multimodal projector/vision params out of the optimizer entirely.
    n_frozen = 0
    for name, p in model.named_parameters():
        if _under_any(name, vision_prefixes):
            p.requires_grad_(False)
            n_frozen += 1
    print(f"vision tower frozen: {n_frozen} param tensors under {vision_prefixes or '<none>'}")

    # WHY (dgx-spark runbook — unified memory): 128 GB is SHARED CPU+GPU with no separate
    # VRAM, and the OOM-killer takes the whole box down on overshoot. Checkpointing is on
    # by default (see parse_args WHY: activation spikes on long-sequence batches earlyoom'd
    # a run); GRAD_CHECKPOINT=0 trades that safety for speed on an otherwise-idle box.
    # use_cache stays off for training either way.
    model.config.use_cache = False
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    data_files = {"train": args.train_file}
    if args.val_file and os.path.exists(args.val_file):
        data_files["validation"] = args.val_file
    raw = load_dataset("json", data_files=data_files)

    # COMPLETION-ONLY MASKING (T1): every example ends with its target assistant
    # message (builder guarantee, hard-checked by collation.encode_example); the
    # prompt region — everything the served model had consumed when it started
    # emitting the target, i.e. messages[:-1] + generation prompt — is labeled -100
    # and the loss falls on the completion alone, INCLUDING its <|im_end|>. History
    # thinks collapse to "<think></think>" inside the masked prompt (template
    # truncate_history_thinking): context, never target, matching serve. eval_loss
    # therefore moves on assistant target tokens only, never on obs JSON.
    #
    # TRUNCATION POLICY (T3): no tokenizer truncation anywhere. Overlong rows are
    # LEFT-compacted — oldest non-system context units dropped first, system + the
    # target kept (the live window backstop's shape) — or excluded entirely when
    # even that floor exceeds --max-seq-len. Counts land in the dataset MANIFEST.
    trunc_stats: dict[str, dict] = {}

    # T4: the tools block in every render — measurement AND encoding, so the
    # truncation budget counts the same bytes the loss render carries.
    tools = collation.load_tools(args.tools_file)
    print(f"tools block: {len(tools)} tool(s) from {args.tools_file}")

    def measure(msgs: list) -> int:
        return len(collation.render_ids(tokenizer, msgs, tools=tools))

    def make_prepare(split: str):
        stats = trunc_stats.setdefault(
            split, {"ok": 0, "compacted": 0, "dropped": 0, "dropped_ids": []})

        def prepare(batch: dict) -> dict:
            out: dict = {"input_ids": [], "labels": []}
            metas = batch.get("meta") or [None] * len(batch["messages"])
            for msgs, meta in zip(batch["messages"], metas):
                kept, status = collation.compact_to_budget(
                    msgs, measure, args.max_seq_len)
                if status == "dropped":
                    stats["dropped"] += 1
                    stats["dropped_ids"].append(_meta_id(meta))
                    print(f"WARN: {split} example {_meta_id(meta)}: system+target "
                          f"alone exceed --max-seq-len={args.max_seq_len}; "
                          f"row excluded", file=sys.stderr)
                    continue
                stats[status] += 1
                enc = collation.encode_example(tokenizer, kept, tools=tools)
                # Belt over the policy: nothing over-length may leave this function.
                # (compact_to_budget measured the same render encode_example uses.)
                assert len(enc["input_ids"]) <= args.max_seq_len, \
                    f"{split} example {_meta_id(meta)}: encoded past max_seq_len"
                out["input_ids"].append(enc["input_ids"])
                out["labels"].append(enc["labels"])
            return out

        return prepare

    tokenized: dict = {}
    for split in raw:
        # load_from_cache_file=False: a cache replay would skip prepare() and leave
        # the truncation counters (written to the MANIFEST below) silently zero.
        ds = raw[split].map(make_prepare(split), batched=True,
                            remove_columns=raw[split].column_names,
                            load_from_cache_file=False)
        if len(ds) == 0:
            raise RuntimeError(
                f"{split} split is empty after the truncation policy — every row "
                f"exceeded --max-seq-len={args.max_seq_len}")
        tokenized[split] = ds

    manifest_path = os.path.join(os.path.dirname(os.path.abspath(args.train_file)),
                                 "MANIFEST.json")
    collation.record_truncation_stats(manifest_path, args.run_name,
                                      args.max_seq_len, trunc_stats)
    for split, s in sorted(trunc_stats.items()):
        print(f"truncation policy [{split}]: ok={s['ok']} "
              f"compacted={s['compacted']} dropped={s['dropped']}"
              + (f" dropped_ids={s['dropped_ids']}" if s["dropped_ids"] else ""))
    print(f"truncation counts recorded -> {manifest_path}")

    # PAD BY ATTENTION MASK, NOT TOKEN ID (T2): pad_batch assigns pad labels
    # positionally, so a real <|im_end|> mid-sequence keeps its label even with
    # pad==eos, and raises on any over-length row instead of truncating (T3).
    pad_id = tokenizer.pad_token_id

    def collator(features: list) -> dict:
        batch = collation.pad_batch(features, pad_token_id=pad_id,
                                    max_seq_len=args.max_seq_len)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

    # WHY (dgx-spark runbook — bandwidth ceiling 273 GB/s): this is a single-user,
    # small-batch box; throughput saturates fast. batch_size=1 + grad_accum keeps the
    # activation/memory footprint low and effective batch reasonable; do not chase big
    # per-device batches here.
    targs = TrainingArguments(
        output_dir=args.output_dir,
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        # Eval must stay lean: the transformers default of eval-batch 8 spiked ~18 GiB
        # at the first val pass and got the run earlyoom-SIGTERM'd (2026-07-19).
        # Loss-only prediction also keeps logits off the accumulation path.
        per_device_eval_batch_size=1,
        prediction_loss_only=True,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        gradient_checkpointing=bool(args.grad_checkpoint),
        # (group_by_length was removed in the container's transformers v5 — batches of 2
        # just pad to the longer of the pair.)
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=3,
        eval_strategy=("steps" if "validation" in tokenized else "no"),
        eval_steps=args.save_steps,
        # Export the checkpoint with the best eval_loss, not the last one — with a val
        # set present, save_model()/save_pretrained() below then write the best-val
        # adapter. save_total_limit=3 never evicts the best checkpoint while
        # load_best_model_at_end is set.
        # LOAD_BEST=0 escape hatch: on transformers-v5 nightlies the end-of-train
        # best-model reload crashes in peft's WeightConverter shim
        # ("unexpected keyword argument 'distributed_operation'", seen 2026-07-20
        # on the Nemotron spike) AFTER all steps + checkpoints are complete —
        # the final adapter is fine, only the reload/export path dies.
        load_best_model_at_end=("validation" in tokenized
                                and os.environ.get("LOAD_BEST", "1") != "0"),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=args.seed,
        optim="adamw_torch",
    )

    callbacks = []
    if "validation" in tokenized and args.early_stop_patience > 0:
        from transformers import EarlyStoppingCallback
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience))

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation"),
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=bool(args.resume) or None)

    # Save the LoRA adapter twice:
    #  1) into the run checkpoint dir (audit / resume),
    #  2) into the HF-cache export dir, where merge_lora.py picks it up for the
    #     merge -> quantize -> serve chain (train/README.md steps 4-6).
    trainer.save_model(args.output_dir)
    os.makedirs(args.adapter_export_dir, exist_ok=True)
    model.save_pretrained(args.adapter_export_dir)
    tokenizer.save_pretrained(args.adapter_export_dir)
    print(f"adapter exported -> {args.adapter_export_dir}")
    print("next: merge_lora.py -> quantize_nvfp4.sh (NVFP4A16) -> serve/nemotron.sh "
          "(train/README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
