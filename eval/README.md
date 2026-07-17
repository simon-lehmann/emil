# eval/ — the emil measuring stick

Spin up a fresh training world on the **disposable** `mc-training` server
(:25566), run the NPC for a fixed wall-clock window against the locally-served
model, and score what happened. Nothing here ever touches the live `minecraft`
server or any GPU container, and no world data is ever deleted (old worlds are
moved aside).

## Usage

```bash
# full run (30 min baseline)
./eval/run_eval.sh

# just check the environment is sane, change nothing
EVAL_PREFLIGHT_ONLY=1 ./eval/run_eval.sh

# a short custom run
EVAL_MINUTES=5 EVAL_SEED=probe-2 EVAL_DIFFICULTY=normal ./eval/run_eval.sh

# re-score an already-finished run without re-running it
./eval/scoreboard.py --run-dir eval/results/<run-id> --world-dir server/data/world \
    --player Emil --start-epoch <start> --end-epoch <end> \
    --episode-dir data/episodes --session-dir data/sessions
```

Each run gets a timestamped id (`YYYYMMDD-HHMMSS`). Artifacts land in
`eval/results/<run-id>/`: `bot.log`, `scoreboard.json`, `scoreboard.md`.
The pre-run world (if any) is moved to `server/data/world-backups/<run-id>/`.

The model server is **yours to manage** — the harness only health-checks
`$LLM_BASE_URL/models` and aborts with instructions if it is down. It never
starts, stops, or restarts a GPU container.

## Environment variables

| var | default | meaning |
| --- | --- | --- |
| `EVAL_MINUTES` | `30` | wall-clock run length (clock starts once the bot joins) |
| `EVAL_SEED` | `emil-baseline-1` | world seed (only applied when a fresh world is created) |
| `EVAL_LEVEL_TYPE` | `minecraft:normal` | world type, unescaped (itzg escapes it into server.properties); fresh-world only |
| `EVAL_DIFFICULTY` | `easy` | difficulty (applies live each start) |
| `EVAL_FRESH_WORLD` | `1` | `1` = move current world aside and generate a new one |
| `MC_USERNAME` | `Emil` | bot name (also picks the offline UUID for player-data) |
| `LLM_BASE_URL` | `http://localhost:8000/v1` | OpenAI-style model endpoint |
| `EVAL_PREFLIGHT_ONLY` | `0` | `1` = run preflight checks then stop, no world change |
| `SPAWN_MONSTERS` / `SPAWN_ANIMALS` / `GENERATE_STRUCTURES` | `true` | fresh-world mob/structure toggles (default off in `compose.yml`) |

The bot always connects to `127.0.0.1:25566` offline-mode — the harness
**refuses** to run if that port is ever the live server's `25565`.

`server/compose.yml` reads `LEVEL_TYPE`, `SEED`, `DIFFICULTY`, `SPAWN_MONSTERS`,
`SPAWN_ANIMALS`, `GENERATE_STRUCTURES` from the environment, each defaulting to
the original superflat-arena value, so a plain `docker compose up` is unchanged.

## Scoreboard fields

`scoreboard.json` (and the compact `scoreboard.md`) carry:

- **meta** — run id, player, derived offline UUID, run window (epoch + ISO), duration.
- **advancements**
  - `earned_during_run` — real advancements *completed* inside the run window,
    each with a timestamp. Read from the world's
    `players/advancements/<offline-uuid>.json`.
  - `recipes_during_run` — `minecraft:recipes/*` unlocks, kept separate from real
    advancements (they fire constantly and would drown the signal).
  - `earned_total_done` / `recipes_total_done` — totals in the file regardless of window.
- **episode** (from `data/episodes/ep-<epoch>-<Name>.jsonl`)
  - `turns` — agent turns (one observation → decision each).
  - `tool_calls_total` / `tool_calls_by_name` — actions the model took, by tool.
  - `tool_errors_total` / `tool_errors_by_name` — tool calls that returned an error.
  - `damage_events` — observations reporting "you took damage".
  - `respawns` — deaths inferred from re-spawns in the episode.
  - `agent_notices` / `model_errors` — loop notices (e.g. "stopped after N rounds") and model failures.
  - `usage` — token usage **if** the episode log ever carries it (it does not
    today; reported as "not recorded" rather than faked).
- **stats** (from `players/stats/<offline-uuid>.json`) — with a fresh world these
  counters are run totals: `deaths`, `player_kills`, `mob_kills`, `damage_dealt`,
  `damage_taken`, `play_time`, movement.
- **derived.longest_survival_s** — longest uninterrupted stretch between run
  start, each respawn, and run end.
- **session** — final size / line count of `data/sessions/<Name>.jsonl` and its
  growth over the run (the runner snapshots a baseline before launch).
