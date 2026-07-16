# craftnpc

AI research project: a **local model** playing Minecraft as a player-like NPC on
Simon's server. Body written in Rust (azalea); brain is any OpenAI-compatible
endpoint — baseline Ornith-1.0-9B served by vLLM on the DGX Spark, later the same
model fine-tuned (LoRA) on logged gameplay.

Current milestone: an **autonomous PvP hunter** that joins a server without
disturbing it, finds a set of players, and kills them one by one. Proven on the
superflat training arena (Hunter cleared a 3-player roster in ~16 s).

## Three-layer control stack (why an LLM can drive a real-time game)

The model is never in the fast path. Latency is handled by *not making the LLM
responsible for fast things* — the split a nervous system uses.

| Layer | Rate | Who | Job |
|-------|------|-----|-----|
| **Reflexes** (`reflexes.rs`) | 20 Hz | pure code | melee mobs in range, retreat at low health, damage→wake. Preempts skills. |
| **Skills / activities** (`skills.rs`, `activity.rs`) | seconds | classical code | `hunt_player`, `goto`, `follow_player`, `chat`, `wait`. Pathfinding & combat timing are code. |
| **Deliberation** (`brain.rs`) | ~1 s, event-driven | the model | reads a compact JSON observation, emits ONE action, sleeps. |

The brain wakes on events (chat, damage, action-done) — plus a 2 s self-wake in
auto-hunt mode, since targets don't announce themselves. Objectives (who to hunt,
what next) are the model's; twitch survival is the reflex layer's.

### Concurrency model (learned the hard way)
azalea is Bevy-ECS. Querying the ECS from the brain/skill tasks while the client
ticks **deadlocks**. So: the tick handler is the *only* place that touches the
ECS — it rebuilds a cheap `Snapshot` (self, players, monsters) each tick and
steps the one active `ActivityRun`. Skills install an activity and `await` a
oneshot; the brain and observation read the snapshot, never the ECS.

## Layout

- `bot/` — the Rust agent (nightly; azalea pinned to a git rev for MC 26.2).
  Reuses `lc-core` (trait vocabulary) + `lc-provider` (streaming OpenAI client)
  from **lehmann-code** as path deps.
- `server/` — superflat, offline-mode **training** arena (compose), `127.0.0.1:25566`.
- `serve/` — vLLM serve script for Ornith on the Spark.
- `run/` — `hunt-arena.sh` (demo on training server), `hunt-live.sh` (live server).
- `train/` — LoRA SFT pipeline (next phase).
- `data/episodes/` — JSONL gameplay logs (gitignored) — the training flywheel.

## Running the hunter

**Training arena (safe, no real players):**
```bash
docker compose -f server/compose.yml up -d      # superflat, mobs off
cargo build --manifest-path bot/Cargo.toml
run/hunt-arena.sh                                # 3 victim bots + autonomous hunter
```

**Live server** — connects a PvP bot to real players; you pull this trigger:
```bash
# one-time, needs YOUR input:
#   - a bot Microsoft account (NOT the one you play on; server is online-mode)
#   - docker exec minecraft rcon-cli whitelist add <BotName>
BOT_ACCOUNT="bot@example.com" HUNT_TARGETS="Alice,Bob,Carol" run/hunt-live.sh
```
The live server config is never touched — the bot joins as an ordinary client.
First run opens a device-code login in your browser.

### Brain modes
- `BRAIN=scripted AUTO_HUNT=1 HUNT_TARGETS=a,b,c` — no-LLM objective loop (what
  the demo uses; deterministic, the baseline for eval).
- `BRAIN=llm LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=ornith-9b` — the
  model decides each action from the observation and tool specs. `./serve/ornith.sh` first.

## Research roadmap

1. **Harness + PvP capability** ✅ — bot, three-layer stack, autonomous multi-kill,
   episode logging.
2. **LLM brain online** — serve Ornith-9B, let the model drive the same skills;
   log episodes in the served message/tool format.
3. **SFT loop** — Claude-as-teacher filters/scores logged hunts + synthesizes
   corrections → LoRA on the Spark (arm64/cu130) → serve adapter via vLLM
   `--enable-lora`. Eval = kill success rate + time-to-kill vs the scripted baseline.
4. **Harden** — the known gaps below become the eval suite and the training signal.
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
