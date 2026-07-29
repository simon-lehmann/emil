# emil training — the flywheel

Turn emil's own play into a better emil. Real episodes + curated scenarios become SFT
data; we LoRA-tune **Nemotron 3 Nano 30B-A3B** on this DGX Spark, **merge** the adapter
into the base, **NVFP4-quantize** the merged weights, serve them, and re-run the eval to
see if the scoreboard moved. Then repeat.

Merged-then-quantized (not runtime LoRA hot-swap): ~3× decode on this bandwidth-bound
box, no per-token adapter overhead, and the quantizer operates on the weights actually
served. Each cycle produces a fresh merged+quantized checkpoint.

This directory is **scaffolding only**. Nothing here touches the GPU on import; you run
the steps below by hand, one at a time, and you decide when to tear down the serving
container.

## The loop

```
  data/episodes/*.jsonl  ─┐
  data/datasets/scenarios ├─▶ build_dataset.py ─▶ train/data/{train,val}.jsonl
  data/datasets/…        ─┘                              │
                                                         ▼
                              (YOU tear down the serving container:
                               docker rm -f nemotron-npc)
                                                         │
                                                         ▼
                              TRAIN_IMAGE=emil-train sft_lora.sh ─▶ sft_lora.py
                                       train/checkpoints/<run>/
                                                         │
                                                         ▼
                              merge_lora.py  (adapter → base, expert-exact verify)
                                 ~/.cache/huggingface/<run>-merged
                                                         │
                                                         ▼
                              quantize_nvfp4.sh  (QUANT_SCHEME=NVFP4A16)
                                 ~/.cache/huggingface/<run>-nvfp4
                                                         │
                                                         ▼
                              MODEL=…/<run>-nvfp4 serve/nemotron.sh
                                                         │
                                                         ▼
                              eval/run_eval.sh  ─▶  eval/scoreboard.py
                                                         │
                                          compare scoreboards (base vs tuned)
                                                         └────────── repeat ──────────▶
```

### 0. The training image (once per base-image bump)

```bash
docker build -t emil-train -f train/Dockerfile train/
```

`train/Dockerfile` = cu130-nightly + trainer deps + **compiled Mamba kernels**
(the base's remote code hard-requires `mamba_ssm`). The two build landmines are
documented in the Dockerfile: causal-conv1d needs its hardcoded Jetson arch list
patched to sm_120, and mamba-ssm must be ≥2.3.2 (2.2.5 cannot compile on CUDA 13).

### 1. Prepare the dataset (distill thinks → curation review → build)

```bash
./train/prepare_data.sh                   # the whole step-1 pipeline in one command
```

Runs `distill_thinks.py` against the **current** episode pool (needs a model on
:8000 — the era-mismatch that silently trained npc-v8 on empty-think targets is
a hard abort now), reviews never-seen example ids with a haiku pass
(`train/review_dataset.py` via `claude -p`, appending to the cumulative
`data/review/curation.jsonl` store seeded from the manual v8 review), rebuilds
with the fresh verdicts, and hard-fails if episodes are in the mix with
`short_thinks_attached=0`. Knobs: `SKIP_THINKS=1`, `SKIP_REVIEW=1`,
`ALLOW_UNREVIEWED=1`; extra args pass through to `build_dataset.py`.

**Think-coverage gate (v9+, non-negotiable):** the chat template renders any
assistant message without `reasoning_content` as a literal empty
`<think></think>` — training on that lobotomized v6/v7/v8 (broken think-closing
+ prior-locked no-think behavior). The builder now attaches a think to EVERY
assistant message (distilled sidecar first, grounded one-line fallback
otherwise) and refuses to emit gaps; `train/collation.py` additionally raises
on an empty-think **target** (scoped to the target message since the T1
masking rework: a history turn's collapsed `<think></think>` — template
`truncate_history_thinking` — is masked context, exactly what serve shows, and
only an empty-think target can train the lobotomy). Datasets are
thinking-native; serve-time speed comes from the bot's two-speed profile (plan
turns think explicitly, act turns don't), never from `NO_THINK`.

The underlying builder is still callable directly:

```bash
python3 train/build_dataset.py            # defaults read data/, write train/data/
# knobs:
#   --min-score 1.0            keep only episode turns with >=1 successful high-value action
#   --val-frac 0.1             fraction of episode/scenario IDs held out for val
#   --split-seed ...           stable seed for the deterministic, id-keyed split
#   --episode-min-epoch N      drop episodes recorded below epoch N
#                              (env EPISODE_MIN_EPOCH; default 1784722062; 0 disables)
#   --harness-min-built N      drop episodes recorded by a binary built before N
#                              (env HARNESS_MIN_BUILT; default 1785249717; 0 disables)
```

Sanitization gates (all counted in the build's `dropped (...)` line — verify it):
- **sandboxed_episodes** — eval/smoke/training-run episodes (stamped by the bot for any
  non-live port) never train; world facts belong to throwaway worlds.
- **recall_blocks_attached** (was diary_recall_turns, changed 2026-07-21) — turns
  fed by RAG recall are no longer dropped: the builder renders the episode's logged
  first-round snippets byte-for-byte as lc-agent's recall injection (the
  `[memory recall — …]` user message; D-recall, HARNESS_FIXPLAN T9), so the
  rebuilt turn equals the served turn, and completion-only masking keeps the
  retrieval block out of the loss. The old drop starved the flywheel (a
  diary-using NPC taints every turn → episodes=0, the v6.0 failure) and was
  itself a train/serve mismatch.
- Era cutoff, tool-diversity, meta-chat, score filters (see script docstrings).
- Suspect episodes: quarantine to `data/episodes/quarantine/` (+ MANIFEST.md entry);
  `eval/audit_episodes.py` flags stated-but-never-observed facts.

**Dataset lineage (2026-07-23, the "which data actually helps" chain).** Every build
writes `train/data/MANIFEST.json`: a content-derived `dataset_id`, per-source mix,
builder args/rev, and drop counters. The id then travels the whole flywheel —
`sft_lora.sh` stamps it into the run dir as `dataset_manifest.json` (and REFUSES on a
manifest that doesn't match `train.jsonl`), `merge_lora.py` and `quantize_nvfp4.py`
carry it forward as `lineage.json` in the model dirs, and `eval/bench.sh` records
`dataset_id` + `train_run` in each bench run's `meta.json` (auto-read from the serving
container's model dir; `MODEL_PATH=` overrides). `python3 eval/attribution.py` joins
it all: dataset roster (id → mix → which runs trained on it) + bench ledger (run →
stages passed → dataset behind the weights).

**Ablation builds**: `--sources episodes,scenarios` (tokens: the five buckets or a
converted corpus's own name, e.g. `andy4`) restricts the mix; the id-keyed split is
untouched, so per-source checkpoints bench against each other on identical val
membership. Each ablation gets its own `dataset_id` for the scoreboard.

**Era cutoff**: `DEFAULT_EPISODE_MIN_EPOCH = 1784722062` — the first
honest-harness episode (TOOLS.md amendment 2026-07-22: live clock, result
deltas, plan markers/provenance, horizon, refutations). Everything earlier was
recorded against a lying world and/or the retired obs contract, and is also
quarantined outright (see `data/episodes/quarantine/MANIFEST.md`, clean-start
purge). Prior floors: 1784568188 (Phase-6 async movement), 1784292620
(goto-only). Raise the floor again at the next contract change.

**Harness floor**: `DEFAULT_HARNESS_MIN_BUILT = 1785249717` — the build stamp
(`session.config.bot_built`, the unix second the recording binary was compiled)
of the first run after the death-spiral fixes landed on 2026-07-28. An episode
records a MODEL AND A HARNESS: every tool result in it is something the harness
said, so when the harness was wrong the recording teaches the model to work
around a bug that is already fixed. Measured on the 2026-07-26..28 corpus, 44%
of 11,939 tool results were errors and the largest harness-authored class was
the `repeated_call` breaker (14% of all errors) — a within-turn streak that was
outliving its turn, which `2159d1e` fixed. Raise this floor whenever a change
alters what Emil is TOLD (tool results, observation fields, refusals, error
text); not for changes he cannot observe. An episode with no `bot_built` stamp
predates the field and counts as ancient.

Both floors, the sandbox/obs_v2/tool-surface guards, and the reasoning for each
live in **`train/episode_gate.py`** — one definition, imported by the builder and
by `tools/dash` so the dashboard's training-data page shows exactly the corpus a
rebuild would pick up.

**Clean-start cycle (npc-v7, 2026-07-22)**: trained episode-FREE by design —
the only clean-era episodes available were generated by pre-v7 weights still
exercising habits learned against the lying harness (place_block spam). The
affordance scenario bank (`honest-world-affordances.jsonl`) substitutes as the
teaching signal for the new surface; v8 returns to real-episode anchoring on
whatever npc-v7 records.

Rendering shape (all knobs verified against the base's chat template 2026-07-20):
- **Async movement contract** (Phase 6, TOOLS.md amendment 2026-07-20): episode
  acks pass through as ordinary results; scenario-authored movement outcomes are
  still rewritten to the exact serve-time ack strings (`scenario_ack_rewrites`).
  The follow-up-observation synthesis is **retired** (D-followup, T11): it
  fabricated state — a stale inventory pasted onto the wrong base observation —
  so scenarios are single-target-turn examples now; `scenario_followup_turns`
  and the `_bodydone_obs` path are gone.
- **Multi-call rounds are structural, not heuristic** (T6): an assistant message
  carries several `tool_calls` exactly when the episode's recorded round
  markers say it did, cancelled/errored results intact — a mid-chain abort
  rebuilds to ONE assistant message + its N results, never re-split into fresh
  assistant messages. The `_merge_runs` substring heuristic (with its
  `"100" in "1000"` false positives) is retired, and the
  `--multicall`/`--no-multicall` flags went with it.
- **One segmentation** (T8): `train/episode_turns.py` defines `(ep_id, turn)`
  once; build_dataset, distill_thinks and synthesize_thinks all import it, so
  `step` records key identically through every consumer.
- **Short thinks**: `train/distill_thinks.py` compresses each turn's own logged
  reasoning to 1–2 sentences via the local server (idempotent sidecar
  `train/data/thinks.jsonl`); the builder attaches them as `reasoning_content`
  on the turn's first assistant message (`short_thinks_attached` stat) so
  npc-v6 learns think-briefly-then-act instead of 500-token deliberations.
  Run the distiller whenever new episodes accumulate, before building.
  NOTE: thinks attach to EPISODE examples only — a build with `episodes=0`
  (like v6.0's, all post-era episodes filtered) trains empty-think targets;
  check `short_thinks_attached` in the build output.
- Tool-call args stay **flat dicts** — the template crashes on OpenAI's
  nested-JSON-string form (see FORMAT-VERIFY in `sft_lora.py`).
- Each episode example uses its OWN episode's system prompt; synthetic sources
  use the newest episode's (the alphabetically-first pick had been serving
  Hunter's persona to everything).

The script **refuses to write anything** if any assembled tool call fails
validation against the active tool table — **generated from
`data/mc/tools_controls1.json`**, the bot's own `skills::dump_tool_schemas`
export of the exact `body["tools"]` array a live request carries (T0/T5; a
lockstep test pins table == dump, so the builder can never trail the bot by an
era again). `TOOL_SURFACE=controls-1` is the default; every synthetic source
(scenarios, QA, converted corpora) must carry an explicit `tool_surface` stamp
— unstamped lines are rejected with a counted reason, never defaulted — and
unstamped/legacy episodes are dropped from a controls-1 build
(`tool_surface_mismatch`). `TOOL_SURFACE=legacy` swaps in the frozen
pre-controls-1 table for archaeology builds only. Output:
`train/data/{train,val}.jsonl` — served-format `{"messages":[...]}` lines the
tokenizer's chat template renders at train time (model-agnostic; a base swap
needs no data rewrite). `split_into_target_turns` guarantees every emitted
example ENDS with its target assistant message (a multi-round example becomes
one example per assistant turn, context = everything before it) — the
precondition the trainer's masking relies on.

**The loss layer (post-fixplan, T1–T4 — `train/collation.py`):**

- **Completion-only masking.** The trainer renders `messages[:-1]` + generation
  prompt to find `prompt_len`, labels `[0..prompt_len)` as −100, and computes
  loss on the target completion alone **including its `<|im_end|>`**. Obs JSON,
  tool results, recall blocks and history thinks are context, never targets;
  `eval_loss` moves on assistant target tokens only.
- **Pad by attention mask, not token id.** `pad_batch` assigns pad labels
  positionally — no `labels[labels==pad_id]` anywhere — so `pad==eos` can never
  strip the label off a real mid-sequence `<|im_end|>`.
- **Truncation policy: compact-or-drop, zero silent truncation.** No tokenizer
  truncation anywhere; overlong rows are LEFT-compacted (oldest non-system
  context units dropped first, system + target always kept — the live window
  backstop's shape) or excluded entirely when system+target alone exceed
  `--max-seq-len` (WARN with the row id). Per-split `ok`/`compacted`/`dropped`
  counts land in `train/data/MANIFEST.json` under the run name.
- **The tools block is in every render** (`apply_chat_template(..., tools=…)`
  from the same `tools_controls1.json`), for measurement and encoding alike —
  the serve-time request has it, so the training render must too.
- **`train/verify_render.py`** (V2 gate) rebuilds live turns from episode rows
  and byte-diffs them against captured vLLM request bodies, tools array
  included. Zero diffs = recorded=served is a CI check, not a hope.

MANIFEST additions from the same rework: `near_dup` (minhash/shingle clustering
stats — near-duplicates share a split bucket via a cluster representative, so
one-coordinate-apart scenario variants can never straddle train/val) and
`real_floor_repetition` (the real-episode floor now caps repetition at **≤2×
total** per example — `REAL_FLOOR_MAX_REPEATS = 1` extra copy — replacing the
old 10× memorization multiplier; masking and per-source weights are the balance
levers, not repetition).

### 2. Tear down the serving container (YOUR call)

Training and serving share the **128 GB unified memory pool** — running both risks an
OOM-killer box crash. `sft_lora.sh` refuses to start while any GPU container/process is
up. Free the GPU yourself:

```bash
docker rm -f nemotron-npc
```

### 3. Train

```bash
TRAIN_IMAGE=emil-train LOAD_BEST=0 ./train/sft_lora.sh
# env knobs: RUN_NAME=my-run  MODEL=...  EPOCHS=2  LEARNING_RATE=2e-4
#            TRAIN_FILE/VAL_FILE (spike slices)  GRAD_CHECKPOINT=0  BATCH_SIZE/GRAD_ACCUM
```

Plain **bf16 LoRA** (no QLoRA — unreliable on arm64/sm_121, and 4-bit + MoE routing
interact poorly). Target discovery is automatic (meta-device walk of all text-backbone
Linears; MoE **routers excluded**; degenerate coverage hard-aborts). `LOAD_BEST=0`
skips the end-of-train best-model reload — it crashes on current peft↔transformers-v5
version skew *after* all checkpoints are safely written.

> **Tiny sets (<200 examples): use `EPOCHS=2`.** The 3-epoch default overfits a small
> set; spike slices live in `train/data/*spike*.jsonl`.

### 4. Merge (with proof)

```bash
docker run --rm --entrypoint bash --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v "$PWD":/workspace/emil \
  -e HF_HUB_OFFLINE=1 emil-train -lc \
  "python3 /workspace/emil/train/merge_lora.py \
     --base nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
     --adapter /workspace/emil/train/checkpoints/<run>/checkpoint-<N> \
     --out /root/.cache/huggingface/<run>-merged"
```

`merge_lora.py` recomputes B·A·scale for sampled adapter modules — **expert modules
specifically** — and hard-fails unless every merged weight moved by exactly that delta.
A silently half-merged MoE must never reach quantization.

### 5. Quantize

```bash
QUANT_IMAGE=emil-train QUANT_SCHEME=NVFP4A16 \
  MODEL=/root/.cache/huggingface/<run>-merged OUT_NAME=<run>-nvfp4 \
  ./train/quantize_nvfp4.sh
```

Weight-only NVFP4 (`NVFP4A16`), calibration-free: vLLM serves NVFP4 through the
**Marlin** W4A16 kernel on this box, so W4A4 activation scales are dead weight — and
full-NVFP4 calibration of a 30B model OOMs the unified pool. The keep-list is
config-derived (attention layers + their feeder Mamba layers + routers stay BF16,
mirroring NVIDIA's own recipe). **Sanity check: output ≈ 19 GB** — much larger means
the experts didn't quantize.

### 6. Serve + eval + compare

```bash
MODEL=/root/.cache/huggingface/<run>-nvfp4 ./serve/nemotron.sh
python3 eval/bench_tps.py                      # quick gate: decode tok/s + tool-call wire
EVAL_MINUTES=30 LLM_MODEL=nemotron-nano ./eval/run_eval.sh
# baseline for comparison: same seed, MODEL=nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
```

Compare the tuned run's scoreboard against a base-model run at the **same seed** — that
delta is the flywheel signal. Keep the checkpoint if it wins; feed its new episodes back
into step 1.

## Env vars

| var | where | meaning |
|-----|-------|---------|
| `RUN_NAME` | sft_lora.sh | run id. Default `npc-<timestamp>`. |
| `MODEL` | sft_lora.sh / quantize | base (default Nemotron BF16) / model to quantize. |
| `TRAIN_IMAGE` / `QUANT_IMAGE` | sft_lora.sh / quantize_nvfp4.sh | container image — use `emil-train`. |
| `TRAIN_FILE` / `VAL_FILE` | sft_lora.sh | dataset overrides (spike slices). |
| `LOAD_BEST` | sft_lora.py | `0` skips the crash-prone end-of-train best-model reload. |
| `EPOCHS` / `LEARNING_RATE` | sft_lora.sh / .py | training length / LR. Default 3 / 2e-4. |
| `QUANT_SCHEME` | quantize_nvfp4.py | `NVFP4A16` (weight-only, use this) or `NVFP4` (W4A4). |
| `QUANT_DEVICE_MAP` | quantize_nvfp4.py | default `cpu` — a `cuda` load of a big model double-resides and trips earlyoom. |
| `CALIB_SAMPLES` / `CALIB_SEQ_LEN` | quantize_nvfp4.py | W4A4 calibration knobs (unused by A16). |
| `EPISODE_MIN_EPOCH` | build_dataset.py | era cutoff. Default `1784722062`; `0` disables. |
| `HARNESS_MIN_BUILT` | build_dataset.py, tools/dash | harness floor on `config.bot_built`. Default `1785249717`; `0` disables. |
| `TOOL_SURFACE` | build_dataset.py | tool table + stamp filter. Default `controls-1`; `legacy` for archaeology builds only. |
| `LLM_MODEL` | eval/run_eval.sh | served model name the bot requests (`nemotron-nano`). |

## Expected durations (rough, this box)

| step | time |
|------|------|
| build_dataset.py | seconds |
| LoRA SFT | ~20 s/step (bf16, grad ckpt, batch 2×4) — a few hundred steps for the full set |
| merge + verify + save | ~10 min (CPU) |
| NVFP4A16 quantize | ~15 min (data-free) + save |
| serve cold start | ~2 min |
| eval window | `EVAL_MINUTES` (default 30) + world spin-up |

## FORMAT-VERIFY markers

Format details that can only be pinned against a **live serve** are tagged
`FORMAT-VERIFY` (`grep -rn FORMAT-VERIFY train/`). The important one: training examples
render through the base tokenizer's chat template into the same tool-call surface vLLM's
`qwen3_coder` parser emits at serve time (verified for the current base 2026-07-20:
`<tool_call><function=…><parameter=…>` XML, tool results as `<tool_response>` user
turns, empty `<think></think>` on non-reasoning examples). Re-verify after any base or
parser change: render one training example and diff against a served exchange.
