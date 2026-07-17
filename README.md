# craftnpc

AI research project: a **local model** playing Minecraft as a player-like NPC on
Simon's server. Body written in Rust (azalea); brain is any OpenAI-compatible
endpoint — baseline Ornith-1.0-9B served by vLLM on the DGX Spark, later the same
model fine-tuned (LoRA) on logged gameplay.

The goal: an **interactable NPC that lives its own life** on the server —
talks with players, pursues its own goals, survives. The model drives every
decision through the reused **lc-agent** loop from lehmann-code; there is no
scripted policy anymore. (The retired warm-up milestone — an autonomous
scripted PvP hunter — proved the body on a live server; see `FINDINGS.md`.)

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
run/npc.sh                                       # joins as Ory, model-driven
```

Everything is an env var (`run/npc.sh` header lists them): `MC_USERNAME`,
`MC_HOST`/`MC_PORT`, `MC_AUTH` (`offline` | `microsoft`), `LLM_BASE_URL`,
`LLM_MODEL`, `LLM_CONTEXT_WINDOW`. Any OpenAI-compatible endpoint works as the
brain. Joining the live server (`MC_PORT=25565`) needs the name whitelisted —
an admin action that stays Simon's.

## Research roadmap

1. **Harness + body** ✅ — three-layer stack, live-server deployment, episode
   logging, multi-bot concurrency (scripted-hunter phase; see `FINDINGS.md`).
2. **LLM brain online** (here now) — the lc-agent loop drives the skills; NPC
   lives on the server, interacts, logs every turn.
3. **Richer life** — survival skills (eat, mine, craft, build), long-term
   memory (lc-rag), more of the world in the observation.
4. **SFT loop** — Claude-as-teacher filters/scores logged episodes +
   synthesizes corrections → LoRA on the Spark (arm64/cu130) → serve adapter
   via vLLM `--enable-lora`. Eval = survival/goal metrics + human vibes.
5. **Stretch** — multi-NPC society (the runtime is cheap).

## Known gaps (the next eval/training targets)
- **Pathfinding in obstructed terrain**: proven in the open; gets stuck in
  caves/ravines/walls (target 2 blocks away, no path). Terrain-survival (fall
  damage) also kills the bot before it engages — hence the superflat arena for
  capability tests. Real worlds need path-recovery + fall avoidance.
- **Target selection is nearest-first** — no line-of-sight, threat, or gear
  reasoning yet. This is exactly what a trained brain should improve over the
  scripted baseline.
- **Combat is fixed melee** — no strafing, blocking, gap-closing, or gear swap.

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
