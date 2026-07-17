# emil training — the LoRA flywheel

Turn emil's own play into a better emil. Real episodes + curated scenarios become SFT
data, we LoRA-tune Ornith-1.0-9B on this DGX Spark, hot-swap the adapter into the running
vLLM server, and re-run the eval to see if the scoreboard moved. Then repeat.

This directory is **scaffolding only**. Nothing here touches the GPU on import; you run the
steps below by hand, one at a time, and you decide when to tear down the serving container.

## The loop

```
  data/episodes/*.jsonl  ─┐
  data/datasets/scenarios ├─▶ build_dataset.py ─▶ train/data/{train,val}.jsonl
  data/datasets/replays  ─┘                              │
                                                         ▼
                              (YOU tear down serve/ornith.sh: docker rm -f ornith-npc)
                                                         │
                                                         ▼
                              sft_lora.sh ─▶ container ─▶ sft_lora.py
                                                         │
                                       train/checkpoints/<run>/  +  adapter export
                                       (~/.cache/huggingface/emil-lora-<run>)
                                                         │
                                                         ▼
                              serve/ornith.sh  (re-serve base + --enable-lora)
                                POST /v1/load_lora_adapter  {lora_name, lora_path}
                                                         │
                                                         ▼
                              LLM_MODEL=<run> eval/run_eval.sh  ─▶ eval/scoreboard.py
                                                         │
                                          compare scoreboards (base vs adapter)
                                                         └────────── repeat ──────────▶
```

### 1. Build the dataset

```bash
python3 train/build_dataset.py            # defaults read data/, write train/data/
# knobs:
#   --min-score 1.0            keep only episode turns with >=1 successful high-value action
#   --val-frac 0.1             fraction of episode/scenario IDs held out for val
#   --split-seed ...           stable seed for the deterministic, id-keyed split
#   --episode-min-epoch N      drop pre-skill-body (goto-only) episodes below epoch N
#                              (env EPISODE_MIN_EPOCH; default 1784292620; 0 disables)
```

> **npc-v1 regression fix:** episodes below `--episode-min-epoch` are the goto-only era and
> are excluded by default; episode turns are further filtered for tool diversity (a real
> non-goto/wait success, or a chat that answers a player), and any chat whose message reads
> as an internal notice ("idle wake", "movement budget", "tool rounds", …) is dropped from
> both episodes and scenarios. The build's `dropped (...)` line reports each reason's count.

Three sources, each a function in `build_dataset.py`:
- **episodes** (`data/episodes/ep-*.jsonl`) — real play, **filtered + scored**. SFT is a
  filter: only turns whose actions returned `is_error:false` and cleared `--min-score`
  survive; errored (action,result) pairs are dropped so the model never imitates a call
  the game rejected.
- **scenarios** (`data/datasets/scenarios/`) — curated `ideal_actions` rendered to
  system+observation → assistant tool calls. Optional; skipped cleanly if the dir is empty
  (it was still generating at scaffold time).
- **replays** (`data/datasets/replays/`) — corrected episodes. **Stubbed** (`TODO`);
  returns nothing until the replay-correction tool exists.

The script **refuses to write anything** if any assembled tool call fails validation
against the frozen vocabulary in `bot/TOOLS.md` (unknown tool name, unknown/missing arg,
out-of-range value). It prints train/val counts and a per-split tool mix.

Output: `train/data/train.jsonl`, `train/data/val.jsonl` — served-format
`{"messages":[...]}` lines (system / user-observation / assistant-with-tool_calls / tool),
plus a `meta` block (id, source, score) the trainer ignores.

### 2. Tear down the serving container (YOUR call)

Training and serving share the **128 GB unified memory pool** — running both risks an
OOM-killer box crash. `sft_lora.sh` will **refuse to start** while `ornith-npc` (or any
other GPU job) is up. Free the GPU yourself:

```bash
docker rm -f ornith-npc
```

### 3. Train

```bash
./train/sft_lora.sh
# env knobs: RUN_NAME=my-run  MODEL=...  TRAIN_IMAGE=...  HF_HUB_OFFLINE=1
#            EPOCHS=2  LEARNING_RATE=2e-4      (override training length / LR)
```

> **Tiny sets (<200 examples): use `EPOCHS=2`.** The 3-epoch default overfits a small set
> (the npc-v1 failure mode); drop to `EPOCHS=2` when the built dataset is under ~200 rows.

Runs an arm64 **cu130** container (the runbook's proven `vllm/vllm-openai:cu130-nightly`,
which already ships torch cu130 + transformers for sm_121), pip-adds the pure-python
trainer deps, and runs `sft_lora.py`: plain **bf16 LoRA** (not QLoRA — bitsandbytes is not
a reliable arm64/sm_121 target and a 9B fits bf16 fine), gradient checkpointing + batch
size 1 for unified-memory headroom. LoRA rank defaults to 16 and **must stay ≤ 32** because
`serve/ornith.sh` runs vLLM with `--max-lora-rank 32`.

Outputs:
- `train/checkpoints/<run>/` — checkpoints + final adapter (audit/resume).
- `~/.cache/huggingface/emil-lora-<run>/` — adapter export named for vLLM hot-swap. This
  dir is on the volume `serve/ornith.sh` mounts, so the serving container can load it.

### 4. Re-serve with the adapter

```bash
./serve/ornith.sh                          # base model, --enable-lora already wired
curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name":"<run>","lora_path":"/root/.cache/huggingface/emil-lora-<run>"}'
```

### 5. Eval + compare

```bash
LLM_MODEL=<run> EVAL_MINUTES=30 EVAL_SEED=emil-baseline-1 ./eval/run_eval.sh
# baseline for comparison: same seed, LLM_MODEL=ornith-9b (the un-tuned base)
```

`eval/run_eval.sh` runs the bot on the disposable `mc-training` server (:25566) for a fixed
window, then `eval/scoreboard.py` scores it into `eval/results/<id>/`. Compare the tuned
run's scoreboard against a base-model run at the **same seed** — that delta is the flywheel
signal. Keep the adapter if it wins; feed its new episodes back into step 1.

## Env vars

| var | where | meaning |
|-----|-------|---------|
| `RUN_NAME` | sft_lora.sh | run id; also the vLLM `lora_name`. Default `npc-<timestamp>`. |
| `MODEL` | sft_lora.sh / .py | base model. Default `deepreinforce-ai/Ornith-1.0-9B`. |
| `TRAIN_IMAGE` | sft_lora.sh | training container image (arm64 cu130). |
| `TRAIN_DATA_DIR` | sft_lora.sh | dir holding `train.jsonl`/`val.jsonl`. |
| `HF_CACHE` | sft_lora.sh | HF cache mount; adapter export lands here. |
| `HF_HUB_OFFLINE` | sft_lora.sh | `1` once weights are cached (flaky-network safe). |
| `EPOCHS` | sft_lora.sh / .py | training epochs. Default `3`; use `2` for tiny sets (<200 ex). |
| `LEARNING_RATE` | sft_lora.sh / .py | LoRA LR. Default `2e-4`. |
| `EPISODE_MIN_EPOCH` | build_dataset.py | drop goto-only episodes below this epoch. Default `1784292620`; `0` disables. |
| `--min-score`,`--val-frac`,`--split-seed` | build_dataset.py | filter + split control. |
| `LLM_MODEL` | eval/run_eval.sh | model/adapter name the bot requests. |

## Expected durations (rough, this box)

| step | time |
|------|------|
| build_dataset.py | seconds (few hundred episode turns) |
| container cold start + dep install | ~2–5 min |
| LoRA SFT (a few hundred turns, 3 epochs, 9B bf16) | ~tens of min; bandwidth-bound (273 GB/s), not compute — scales with dataset size |
| re-serve cold start | ~105 s (runbook) + adapter load a few s |
| eval window | `EVAL_MINUTES` (default 30) + world spin-up |

## FORMAT-VERIFY markers

A few format details can only be pinned against a **live serve**; they are tagged with a
single `FORMAT-VERIFY` token so a verify pass can grep them:

```bash
grep -rn FORMAT-VERIFY train/
```

The important one: tool_calls are emitted in the **flat logged shape**
(`{"id","name","arguments":<dict>}`) that `data/sessions/*.jsonl` records. Whether the
Ornith (qwen3) tokenizer chat template — and vLLM's `qwen3_xml` tool parser at serve time —
want that flat shape or the nested OpenAI `function` shape must be confirmed by diffing one
rendered training string against a real served exchange. The conversion seam lives in one
place: `messages_to_text` / `_to_openai_toolcalls` in `sft_lora.py`.
