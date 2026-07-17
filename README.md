# craftnpc

AI research project: a **local model** playing Minecraft as a player-like NPC on
Simon's server. Body written in Rust (azalea); brain is any OpenAI-compatible
endpoint — baseline Ornith-1.0-9B served by vLLM on the DGX Spark, later the same
model fine-tuned (LoRA) on logged gameplay.

## The goal

A **fully autonomous AI agent living in a Minecraft world**: it interacts with
people naturally, has its own goals, plans, and memories, and lives its own
life on the server — a neighbor, not a chatbot with legs. Every decision is
the model's, made through the reused **lc-agent** loop from lehmann-code.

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
body on a live server, then was deleted; see `FINDINGS.md`.)

## Three-layer control stack (why an LLM can drive a real-time game)

The model is never in the fast path. Latency is handled by *not making the LLM
responsible for fast things* — the split a nervous system uses.

| Layer | Rate | Who | Job |
|-------|------|-----|-----|
| **Reflexes** (`reflexes.rs`) | 20 Hz | pure code | melee mobs in range, retreat at low health, damage→wake. Preempts skills. |
| **Skills / activities** (`skills.rs`, `activity.rs`) | seconds | classical code | `chat`, `goto`, `follow_player`, `hunt_player`, `wait` as `lc_core::Tool`s. Pathfinding & combat timing are code. |
| **Deliberation** (`brain.rs`) | ~1 s, event-driven | the model | each wake is one **lc-agent turn**: observation in, the model chains tool calls until it's done. |

The brain wakes on events (chat, damage, reflex fired) plus a 45 s idle
self-wake — an NPC living its own life re-evaluates even when nothing happens
to it. History, session persistence (`data/sessions/<npc>.jsonl`, reloaded on
restart), context-window compaction, and the tool loop all come from
`lc-agent`; the bot only supplies tools, the observation, and a compactor.

### Concurrency model (learned the hard way)
azalea is Bevy-ECS. Querying the ECS from the brain/skill tasks while the client
ticks **deadlocks**. So: the tick handler is the *only* place that touches the
ECS — it rebuilds a cheap `Snapshot` (self, players, monsters) each tick and
steps the one active `ActivityRun`. Skills install an activity and `await` a
oneshot; the brain and observation read the snapshot, never the ECS.

## Layout

- `bot/` — the Rust agent (nightly; azalea pinned to a git rev for MC 26.2).
  Reuses `lc-agent` (the agent loop), `lc-core` (trait vocabulary),
  `lc-provider` (streaming OpenAI client), and `lc-rag` from **lehmann-code**
  as path deps.
- `server/` — superflat, offline-mode **training** arena (compose), `127.0.0.1:25566`.
- `serve/` — vLLM serve script for Ornith on the Spark.
- `run/` — `npc.sh` (launch one NPC; env-driven).
- `train/` — LoRA SFT pipeline (next phase).
- `data/episodes/` — JSONL gameplay logs (gitignored) — the training flywheel.
- `data/sessions/` — per-NPC agent history (its memory across restarts).

## Running an NPC

```bash
./serve/ornith.sh                                # vLLM on :8000 (see dgx-spark runbook)
docker compose -f server/compose.yml up -d       # training server on :25566
run/npc.sh                                       # joins as Emil, model-driven
```

Everything is an env var (`run/npc.sh` header lists them): `MC_USERNAME`,
`MC_HOST`/`MC_PORT`, `MC_AUTH` (`offline` | `microsoft`), `LLM_BASE_URL`,
`LLM_MODEL`, `LLM_CONTEXT_WINDOW`. Any OpenAI-compatible endpoint works as the
brain. Joining the live server (`MC_PORT=25565`) needs the name whitelisted —
an admin action that stays Simon's.

## Research roadmap

1. **Harness + body** ✅ — three-layer stack, live-server deployment, episode
   logging, multi-bot concurrency (scripted-hunter phase; see `FINDINGS.md`).
2. **LLM brain online** ✅ — the lc-agent loop drives the skills; the NPC
   interacts, remembers across restarts, logs every turn (first live session
   2026-07-17: it died to slimes, was asked later what killed it, and answered
   "Slimes!" from reloaded memory).
3. **The skill body for survival** — eat, mine, craft, smelt, place, loot,
   equip: the primitive vocabulary beating the game requires. Primitives only;
   the ordering and the goals stay in the model.
4. **The model program** (the actual research — see below): Minecraft
   knowledge, synthetic training data, RAG for knowledge + memories, SFT/LoRA
   flywheel on the Spark.
5. **Beat the game** — dragon down, measured by the advancement log; then the
   NPC retires to its real job: living on the server with people.
6. **Stretch** — multi-NPC society (the runtime is cheap).

## The model program

A 9B needs help to *know* Minecraft and to *remember* its life. Planned lanes:

- **Version-current game knowledge.** Ornith's pretraining is stale relative
  to the server (MC 26.2): recipes, mechanics, mob behavior, biomes have all
  shifted. Continued training on current-version sources (wiki dumps,
  changelogs) so the model's instincts match the world it lives in.
- **Synthetic training data.** Claude-as-teacher synthesizes decision traces
  in the exact served format: observation → good tool calls → outcome. Plus
  filtered/scored real episodes from `data/episodes/` (SFT is a filter, not a
  reformat) and corrected replays of the bot's own mistakes.
- **RAG, two stores.** *Knowledge*: recipes, mob facts, progression guides
  retrieved into context when relevant (how do I make a blast furnace?).
  *Memories*: the NPC's own life — places, people, promises, deaths — beyond
  what fits in the session window. `lc-rag` is already a dependency; today it
  runs the no-op store.
- **Train → serve → eval loop.** LoRA on the Spark (arm64/cu130), served via
  vLLM `--enable-lora` (runtime adapter swap is already wired in
  `serve/ornith.sh`). Eval = advancement progress, survival time, and
  interaction quality vs. the previous checkpoint.

## Known gaps (the next eval/training targets)
- **Pathfinding in obstructed terrain**: proven in the open; gets stuck in
  caves/ravines/walls (target 2 blocks away, no path). Terrain-survival (fall
  damage) kills the unwary. Real worlds need path-recovery + fall avoidance.
- **Turn latency**: a turn can chain 10 blocking `goto`s (up to 120 s each), so
  chat replies can lag minutes behind. Needs cheaper movement rounds or a cap.
- **Death is invisible to the brain** — the bot respawns without being told it
  died; the event should reach the observation.
- **Goal persistence lives only in chat history** — no explicit goal state
  survives compaction; RAG memories are the plan.

## Box constraints (DGX Spark)
vLLM: `cu130-nightly` only, pin `--max-model-len` + `--gpu-memory-utilization`
(≤0.4 for the 9B alongside the game server). Tear down other GPU jobs before a
training run. See `~/.claude/skills/dgx-spark`.

## Related work
- **Voyager** (GPT-4 + Mineflayer): our lane, but frontier-API prompting; we swap
  in a *trained local* 9B.
- **Mindcraft / "Andy" models**: closest prior — SFT'd small models driving bots.
- **MineStudio / VPT / STEVE-1** ([arXiv:2412.18293](https://arxiv.org/abs/2412.18293)):
  vision-based, 20 Hz pixel policies + RL — different lane; not applicable to a
  text-model-over-a-protocol-client design.
