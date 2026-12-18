# emil

AI research project: a **local model** playing Minecraft as a player-like NPC on
Simon's server. Body written in Rust (azalea); **Clef**, a decision model, picks
every control from a first-person picture of what he sees, while an LLM
(Qwen3.6-35B-A3B, NVFP4 on the DGX Spark) writes his thoughts beside it.

> **Status (December 2026).** This is the rebuilt Emil: since 2026-10-03 a
> decision model picks every control from a rendered first-person picture.
> The earlier design — an LLM tool-calling loop over a skill layer, with an
> SFT flywheel behind it — is frozen at the
> [`v0.1.0`](https://github.com/simon-lehmann/emil/releases/tag/v0.1.0) tag;
> its code is no longer in this tree. Source-available, see [License](#license).

## The goal

A **fully autonomous AI agent living in a Minecraft world**: it interacts with
people naturally, has its own goals, plans, and memories, and lives its own
life on the server — a neighbor, not a chatbot with legs. Every decision is
the decision model's.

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

**The one rule: no scripts.** The body offers player controls and nothing
more; what to do, when, why — all of it comes from the models. If he can't
beat the game, we train the model until it can; we don't write the plan into
Rust.

## How he plays

**Clef drives.** [Clef](https://huggingface.co/Cloudflare/clef) (Cloudflare's
27B multimodal decision model: typed questions in, one probability per allowed
option out, in a single prefill pass; served by `serve/clef.sh` as an NVFP4
quant, ~1 s/step on the Spark) picks every control. Each step the bot renders ONE first-person picture
of what Emil sees (`bot/src/eye.rs` — a ray-cast of the azalea world with real
block textures and entity models, in-process, no browser) and sends it with a
short text state: his recent thoughts, what he heard, what happened, his last
controls, health/food/hotbar. Clef answers with one option from a fixed menu of
player-sized, body-relative controls — turn 10/30/90°, look up/down, step
forward/back/sideways, jump, pillar up, left-click, right-click, hotbar slot,
sneak, wait, chat. Targeting is done the way a player does it: turn until the
thing is under the crosshair. No option names an id or a coordinate.

**The LLM thinks beside him.** The thought lane (`serve/qwen.sh`, the
Qwen3.6-35B-A3B NVFP4 serve) reads a text observation every few seconds and
writes Emil's thoughts in plain words; the newest go into Clef's context and
steer it only indirectly. Chat is typed by Clef word by word.

**No reflexes, no scripts.** Nothing moves the body except Clef (2026-10-03:
the LLM tool loop, the skill/activity layer and every reflex were removed).
The harness only reports what happens to him — death, respawn, damage, a
hostile closing in (`bot/src/vitals.rs`).

### Concurrency
azalea is Bevy-ECS; touching it from an async task deadlocks. The tick handler
is the only ECS writer: it rebuilds a cheap `Snapshot` (`bot/src/snapshot.rs`)
and executes the one Clef control in flight (`clef::tick`). The driver task
hands controls over through `Shared::clef_run` and awaits the outcome.

**Honest perception**: what the snapshot and the observation carry passes a
line-of-sight raycast from the eye (`bot/src/visibility.rs`); what walls hide,
Emil doesn't know.

### Episode rows
`data/episodes/ep-<epoch>-<npc>.jsonl`: one `session` header (full config,
`driver: "clef"`, `bot_built`, drill `stage` stamp), `clef_menu` once, then per
step a `clef` row (choice, all probabilities, outcome, state text, frame name,
timings), `clef_type` rows while typing, `thought` rows from the LLM, `event`
rows for deaths/respawns. Frames: `<episode>.frames/<step>.png` (last 3000).

## Layout

- `bot/` — the Rust body + Clef driver (nightly; azalea pinned for MC 26.2).
- `serve/` — `clef.sh` (+ `clef_server.py`, the decision model on :11437) and
  `qwen.sh` (the thought-lane LLM on :8000).
- `run/` — `npc.sh` (launch one NPC; env-driven), `live.sh` (supervised live
  run: preflights both models + the server, restarts on crash, stall watchdog).
- `server/` — offline training server plus the stage-drill sides (one compose
  file; all `127.0.0.1`-only).
- `train/stages/` — the drill factory: scripted sandbox worlds with
  world-truth success predicates; the bot holds until the runner's go file.
  Companion stages are refused until a new scripted second player exists.
- `tools/eye/` — bakes the render assets `eye.rs` uses (`data/mc/eye/`).
- `tools/dash/` — the ops dashboard (`/clef`: every step's picture, state, all
  probabilities, outcome); `tools/speccam/` — the spectator livecam.
- `data/episodes/` — append-only gameplay logs (gitignored).

## Running an NPC

One-time setup:

- **Clef weights** in `~/models/clef-NVFP4` (or point `CLEF_MODEL_DIR` at any
  Clef release that ships `joint_schema_model.py` + `joint_head.safetensors`).
- **Eye assets** into `data/mc/eye/`: `python3 tools/eye/bake_assets.py`
  bakes block models, the texture atlas and entity geometry (needs
  `npm install` in `tools/speccam/` first — the source is prismarine-viewer's
  asset pack); `python3 tools/eye/bake_gui.py` adds the inventory-screen
  assets from your own game jar (`MC_SERVER_JAR`). Nothing Mojang-derived is
  shipped in this repo.
- **Game data** (only the drill linter and its tests need it):
  `scripts/extract_mc_data.py` against your own server jar, then
  `scripts/check_data_version.py`.

```bash
./serve/clef.sh                                  # decision model on :11437
./serve/qwen.sh                                  # thought lane on :8000 (see dgx-spark runbook)
docker compose -f server/compose.yml up -d       # training server on :25566
run/npc.sh                                       # joins as Emil
```

Env (`run/npc.sh` header): `MC_USERNAME`, `MC_HOST`/`MC_PORT`, `MC_AUTH`,
`EMIL_CLEF_URL`, `EMIL_EYE_ASSETS`, `LLM_BASE_URL`, `LLM_MODEL`. The thought
lane is any OpenAI-compatible endpoint. For a continuous presence on a real
server use `run/live.sh` (start/stop/status; `MC_AUTH` must be set explicitly).
Those episodes are uncontrolled — never score them.

## Box constraints (DGX Spark)
vLLM: `cu130-nightly` only; pin `--max-model-len` and the KV budget
(`serve/qwen.sh` pins KV bytes directly — the unified-memory pool is shared
with the OS, and the 0.9 default has taken the box down). Clef and the thought
LLM share the pool (~30 GB + the A3B serve). Tear down other GPU jobs before a
training run.

## Related work
- **Voyager** (GPT-4 + Mineflayer), **Mindcraft / "Andy"** — LLM tool-calling
  agents; emil ran that way until 2026-10-03.
- **MineStudio / VPT / STEVE-1** ([arXiv:2412.18293](https://arxiv.org/abs/2412.18293)):
  vision-based control policies — the lane Clef is closer to now.

## License

Source-available, **not open source**: see [`LICENSE`](LICENSE) — all rights
reserved; the code is published to be read. Model weights and gameplay
episodes are not part of this repository.

Clef is Cloudflare's model (Apache-2.0); `serve/clef_vllm.py` is this
project's serving wrapper around the model's own `joint_schema_model.py`.
This project is not affiliated with or endorsed by Cloudflare, Mojang or
Microsoft.
