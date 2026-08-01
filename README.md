# emil

AI research project: a **local model** playing Minecraft as a player-like NPC on
Simon's server. Body written in Rust (azalea); brain is any OpenAI-compatible
endpoint — **Qwen3.6-35B-A3B** (MoE, ~3B active params, hybrid linear attention)
served NVFP4 by vLLM on the DGX Spark at ~110 tok/s (the `-Fast` mixed-precision
build with its MTP draft head, spec-decode on), fine-tuned on logged gameplay
through the train → merge → quantize → serve → eval flywheel. (Nemotron 3 Nano
was the base until 2026-08-01; retired — see `serve/qwen.sh`'s header for the
like-for-like numbers.)

## The goal

A **fully autonomous AI agent living in a Minecraft world**: it interacts with
people naturally, has its own goals, plans, and memories, and lives its own
life on the server — a neighbor, not a chatbot with legs. Every decision is
the model's, made through the **lc-agent** loop (vendored in `crates/`).

**Intermediate goal: beat the game.** Survive the first night → tools → iron →
diamonds → the Nether → blaze rods → eyes of ender → the End → dragon down.
It's the perfect forcing function: it demands the *complete* survival skill
set (food, mining, crafting, smelting, building, combat, navigation), long-
horizon planning across sessions, and it's objectively measurable (the
advancement log is the eval). Other players beating the dragon first is not a
failure state: advancements are per-player, so the NPC must still earn the
whole ladder itself — and a dead dragon just adds the respawn ritual (four end
crystals on the exit portal, each needing a ghast tear + eye of ender + glass),
which is arguably the richer capability test. Progress toward it comes from **optimizing the
model** — Minecraft knowledge, better decisions, memory — not from scripting
behaviors.

**The one rule: no scripts.** Skills stay thin body-level primitives (walk
here, mine that, say this); reflexes stay a spinal cord. Everything above
that — what to do, when, why — must come from the model. If the bot can't
beat the game, we train the model until it can; we don't write the plan into
Rust. (The retired warm-up milestone — a scripted PvP hunter — proved the
body end to end, then was deleted.)

## Three-layer control stack (why an LLM can drive a real-time game)

The model is never in the fast path. Latency is handled by *not making the LLM
responsible for fast things* — the split a nervous system uses.

| Layer | Rate | Who | Job |
|-------|------|-----|-----|
| **Reflexes** (`reflexes.rs`) | 20 Hz | pure code | melee mobs in range, retreat at low health, damage→wake. Preempts skills. |
| **Skills / activities** (`skills.rs`, `activity.rs`) | seconds | classical code | the 18-tool vocabulary (`bot/TOOLS.md`) as `lc_core::Tool`s — movement, combat, mining, crafting, containers, chat, memory. Pathfinding & combat timing are code. Movement ENQUEUES (Phase 6): the tool returns an ack, the body works the plan on the tick thread, completion arrives as a wake event — cognition and locomotion run concurrently. |
| **Deliberation** (`brain.rs`) | ~1 s, event-driven | the model | each wake is one **lc-agent turn**: observation in, the model chains tool calls (quick ones resolve in-turn, movement queues), then yields. |

The brain wakes on events (chat, damage, reflex fired, a queued body action
finishing, lost sight of a tracked
mob/player) plus a 45 s idle self-wake — an NPC living its own life
re-evaluates even when nothing happens to it. History, session persistence
(`data/sessions/<npc>.jsonl`, reloaded on restart), context-window compaction,
and the tool loop all come from `lc-agent`; the bot only supplies tools, the
observation, and a compactor.

A turn is not a blind spot: events that arrive while tools run are **injected
mid-turn** — drained between tool rounds and appended to the last tool result
as `[meanwhile]` lines (`Agent::set_midturn_injector`, TOOLS.md amendment
2026-07-19 #3). Reaction latency is per tool round, not per turn; only
preempting an in-flight round remains future work (interruptible turns).

### Concurrency model (learned the hard way)
azalea is Bevy-ECS. Querying the ECS from the brain/skill tasks while the client
ticks **deadlocks**. So: the tick handler is the *only* place that touches the
ECS — it rebuilds a cheap `Snapshot` (self, players, monsters) each tick and
steps the one active `ActivityRun`. Skills install an activity and `await` a
oneshot; the brain and observation read the snapshot, never the ECS.

**Honest perception**: everything in the snapshot — and every block a tool can
target — passes a line-of-sight raycast from the eye (`bot/src/visibility.rs`).
No x-ray, no through-wall targeting; what walls hide, Emil doesn't know
(TOOLS.md amendment 2026-07-19).

## Layout

- `bot/` — the Rust agent (nightly; azalea pinned to a git rev for MC 26.2).
- `crates/` — `lc-agent` (the agent loop), `lc-core` (trait vocabulary),
  `lc-provider` (streaming OpenAI client), and `lc-rag`, **vendored from
  lehmann-code** (2026-07-19, v0.2.13) so emil is self-contained and owns
  their evolution. The repo root is the cargo workspace.
- `server/` — offline-mode **training/eval** server plus the four stage-drill
  sides `mc-stage-a…d` (one compose file; all `127.0.0.1`-only: `:25566` eval,
  `:25567–25569`/`:25571` drills).
- `serve/` — vLLM serve scripts: `qwen.sh` (the base; MTP spec decode on, MoE
  backend on auto — see its header for the dead-ends), `nemotron.sh` and
  `ornith.sh` (previous eras, kept for reproducing old checkpoints),
  `gemma.sh` (evaluated alternate).
- `run/` — `npc.sh` (launch one NPC; env-driven), `live.sh` (supervised
  continuous run — the data-collection mode).
- `eval/` — the measuring stick: `bench.sh` (the 5-stage world-truth capability
  ladder, suite-versioned) + controlled runs on :25566 + `scoreboard.py`;
  `bench_tps.py` (serve-side decode + tool-call gate for model candidates),
  `audit_episodes.py` (memory-leak audit for the training pool).
  **All checkpoint metrics come from here, never from the real-server run.**
- `train/` — the flywheel: `build_dataset.py` (episodes + drills + scenarios +
  QA + converted sources), `sft_lora.py` (LoRA), `merge_lora.py` (merge with
  expert-exact + tensor-parity verification), `quantize_nvfp4.py`, `Dockerfile`
  (the `emil-train` image with compiled Mamba kernels).
- `train/stages/` — the **drill factory** (see `train/stages/README.md`):
  scripted sandbox worlds on the stage sides that manufacture targeted
  trajectories (shelter, recovery, social follow/instruction drills) for the
  dataset; selection is turns-to-outcome, and stage references never enter
  training data.
- `tools/dash/` — the ops dashboard (episodes, flags, obs findings, dojo tab
  for drill runs).
- `data/episodes/` — append-only JSONL gameplay logs (gitignored) — the flywheel's fuel.
- `data/sessions/` — per-NPC agent history (its memory across restarts).
- `data/ingest/` — staged external sources (wiki, QA, Voyager, CraftAssist …),
  converters, QA curation, and the verified scenario **factory**.
- `data/datasets/` — curated corpora consumed by `build_dataset.py`
  (scenarios, qa, knowledge for RAG, converted).
- `data/diary/` — the NPC's RAG memory store (written via the `remember` tool).

## Running an NPC

One-time data setup: `data/mc/` holds game data (recipes, loot tables, block
tags) extracted from the Minecraft server jar. It is not shipped in the repo —
run `scripts/extract_mc_data.py` against your server jar once, then
`scripts/check_data_version.py` to confirm the extract matches the server
version. The dump-dependent unit tests need the same extract in place.

```bash
./serve/qwen.sh                                  # vLLM on :8000 (see dgx-spark runbook)
docker compose -f server/compose.yml up -d       # training server on :25566
run/npc.sh                                       # joins as Emil, model-driven
```

Everything is an env var (`run/npc.sh` header lists them): `MC_USERNAME`,
`MC_HOST`/`MC_PORT`, `MC_AUTH` (`offline` | `microsoft`), `LLM_BASE_URL`,
`LLM_MODEL`, `LLM_CONTEXT_WINDOW`. Any OpenAI-compatible endpoint works as the
brain. Joining a real server (`MC_PORT=25565`) needs the bot's name
whitelisted — an admin action on the server, never the bot's.

For a continuous presence use `run/live.sh` (start/stop/status): a
supervisor that preflights the model + server, restarts the bot on crash with
backoff, and logs to `run/logs/live/`. This is the flywheel's data-collection
mode — episodes accumulate in `data/episodes/` for the next
sanitization/retraining cycle. **Live episodes are training data only; all
metrics come from controlled eval runs** (`eval/README.md`), because the live
world's uncertainties (other players, persistent world, restarts) make live
numbers incomparable across checkpoints.

## Research roadmap

1. **Harness + body** ✅ — three-layer stack, real-server deployment, episode
   logging, multi-bot concurrency (scripted-hunter phase; see `FINDINGS.md`).
2. **LLM brain online** ✅ — the lc-agent loop drives the skills; the NPC
   interacts, remembers across restarts, logs every turn (first live session
   2026-07-17: it died to slimes, was asked later what killed it, and answered
   "Slimes!" from reloaded memory).
3. **The skill body for survival** ✅ — the tool vocabulary (`bot/TOOLS.md`;
   frozen core + logged amendments; 18 tools as of 2026-08-01, reshaped by the
   2026-07-26 controls overhaul into player controls — one shape per verb):
   chat, craft, drop, end_turn, equip, follow, goto, hit, hunt, ping,
   plan_step_done, remember, set_plan, smelt, sneak, transfer, use, wait.
   Primitives only; ordering and goals stay in the model.
4. **The model program** (the actual research — see below, in progress):
   Minecraft knowledge, synthetic + drill training data, RAG for knowledge +
   memories, SFT flywheel on the Spark. Base model is **Qwen3.6-35B-A3B**
   (`-Fast` NVFP4 build; ~1.7× Nemotron's decode like-for-like, MTP draft head
   validated for tool calls). The full LoRA → merge → NVFP4 → serve cycle was
   verified end-to-end on the Nemotron era; the first Qwen cycle (npc-v11,
   `train/README.md`) is in progress. Continuous real-server data collection
   via `run/live.sh`.
5. **Beat the game** — dragon down, measured by the advancement log; then the
   NPC retires to its real job: living on the server with people.
6. **Stretch** — multi-NPC society (the runtime is cheap).

## The model program

A small local model needs help to *know* Minecraft and to *remember* its life.
The lanes and where they stand:

- **Version-current game knowledge** — *RAG-first, corpus built.* Any base
  model's pretraining is stale relative to the server (MC 26.2), so
  current-version knowledge (wiki, recipes, progression) lives in the RAG corpus
  (`data/datasets/knowledge/`, built by `data/ingest/`) and is retrieved on
  demand. Continued-training/knowledge-SFT sources are staged
  (`data/ingest/STAGED.md`) for a later cycle.
- **Synthetic training data** — *pipeline shipped.* The scenario **factory**
  (`data/ingest/factory/`) mass-generates decision traces in the exact served
  format and promotes only what passes mechanical gates + LLM judge + refute.
  Plus curated QA, converted external sets (CraftAssist dialogue …), drill
  trajectories from the stage worlds (`train/stages/`), and filtered/scored
  real episodes from `data/episodes/` (SFT is a filter, not a reformat).
  Corrected replays of the bot's own mistakes are the remaining stub
  (`build_from_replays`).
- **RAG, two stores** — *live.* `lc_rag::KnowledgeStore` (game knowledge) +
  `DiaryStore` (its own life — places, people, promises, deaths — written via
  the `remember` tool into `data/diary/`), combined into the agent's memory.
- **Train → merge → quantize → serve → eval flywheel** — *verified end-to-end
  on the current base.* `build_dataset.py` → `sft_lora.sh` (LoRA in the
  `emil-train` image) → `merge_lora.py` (merge into the base, with expert-exact
  verification — a silently half-merged MoE must never reach serving) →
  `quantize_nvfp4.py` (weight-only NVFP4, calibration-free; the serving
  kernels are W4A16 so activation scales would be dead weight) →
  `serve/qwen.sh` → controlled eval (`eval/run_eval.sh`, `eval/bench.sh`) vs.
  the previous checkpoint.
  Merged-then-quantized replaces runtime LoRA hot-swap: ~3× decode on this
  bandwidth-bound box and the quantizer calibrates the weights actually
  served. Real-world interactions stream in via `run/live.sh` (data only —
  see the metrics rule above).
- **Perception & attention** — *phase 2 of the design shipped.* Salience
  ledger ranks percepts by novelty/recency/inhibition-of-return before they
  spend prompt tokens (`bot/src/observe.rs`; design in
  `PERCEPTION_ATTENTION.md`).

## Known gaps (the next eval/training targets)
- **Pathfinding in obstructed terrain**: proven in the open; gets stuck in
  caves/ravines/walls (target 2 blocks away, no path). Terrain-survival (fall
  damage) kills the unwary. Real worlds need path-recovery + fall avoidance.
  Softened 2026-07-22: a 20 s no-progress detector ends stuck walks with a
  classified world-sampled reason (wall/cliff/water) instead of a multi-minute
  timeout — the model learns *why*, but true path-recovery remains unbuilt.
- ~~Movement blocks the turn~~ **fixed 2026-07-20 (Phase 6, the body action
  queue)**: movement tools enqueue and return acks; the body executes the plan
  on the tick thread and completion arrives as a wake event; the movement
  budget is deleted. Eval confirms its error class is extinct (33% vs 78%
  tool-error rate on the untuned base). See TOOLS.md amendment 2026-07-20.
- ~~Goal persistence~~ **fixed 2026-07-21/22**: the standing plan (`set_plan`)
  persists across restarts with per-step `[done]`/`[next]` status
  (`plan_step_done`) and a provenance stamp (age, where written, disconnects
  since); spatial memory (explored ledger + block sightings) persists too.
  See TOOLS.md amendment 2026-07-22.
- **Turn cadence**: the base is a reasoning model; the output budget
  (`LLM_MAX_TOKENS`, now 6144) must cover its thinking or turns truncate into
  no-ops. Two-speed turns (thinking off on act turns) hold live cadence at
  ~1.5 min/turn; reasoning-only plan-turn retries get a corrective nudge and a
  window-clamped token boost. Fine-tuning on short-deliberation data remains
  the lever.

## Box constraints (DGX Spark)
vLLM: `cu130-nightly` only; pin `--max-model-len` and the KV budget
(`serve/qwen.sh` pins KV bytes directly — the unified-memory pool is shared
with the OS, and the 0.9 default has taken the box down). MoE backend stays on
auto for the Qwen base (Marlin — the Nemotron-era default — is illegal with
the unquantized MTP head; see `serve/qwen.sh`). **Ngram** speculative decoding
corrupts tool calls and stays off; **MTP** spec decode is validated and on.
Tear down other GPU jobs before a training run. See `~/.claude/skills/dgx-spark`.

## Related work
- **Voyager** (GPT-4 + Mineflayer): our lane, but frontier-API prompting; we swap
  in a *trained local* model.
- **Mindcraft / "Andy" models**: closest prior — SFT'd small models driving bots.
- **MineStudio / VPT / STEVE-1** ([arXiv:2412.18293](https://arxiv.org/abs/2412.18293)):
  vision-based, 20 Hz pixel policies + RL — different lane; not applicable to a
  text-model-over-a-protocol-client design.
