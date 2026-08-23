# eval/ — the emil measuring stick

> **Read [`BENCH_PLAN.md`](BENCH_PLAN.md) before changing anything about the
> bench.** It carries the redesign rationale, the v2-era calibration verdicts
> (a perfect oracle failed 4 of 5 stages through the pre-fixplan harness — and
> the start-pos-in-canopy discovery behind it), the suite-v3 era cut that
> voids v2 scores, and the ordered next steps.

Spin up a fresh training world on the **disposable** `mc-training` server
(:25566), run the NPC for a fixed wall-clock window against the locally-served
model, and score what happened. Nothing here ever touches the live `minecraft`
server or any GPU container, and no world data is ever deleted (old worlds are
moved aside).

Two smaller tools live here too:
- `bench_tps.py` — the cheap first gate for a model/serve change: single-stream
  decode tok/s + tool-call wire validity against the OpenAI endpoint on :8000.
  Not a substitute for a full eval run.
- `audit_episodes.py` — flags memory-shaped facts (coordinates, names) that an
  episode *states* but never *observed* — the diary-leak signature the
  turn-level recall filter can't see in episodes that predate recall logging.
  Output is a human-review list; quarantine hits into
  `data/episodes/quarantine/` (+ MANIFEST.md entry).

The **interaction suite** ([`INTERACTION_EVAL_PLAN.md`](INTERACTION_EVAL_PLAN.md))
measures the model's side of every harness contract — does he *read* what the
harness sends — where the bench measures outcomes and audit_obs measures
harness honesty:
- `interaction_scorecard.py` — Layer 1, pure episode analytics (no GPU):
  adaptation after failure, repeat streaks, wasted round-abort calls, ack-gap
  stacking, breaker-fighting. Mandatory before/after any harness surface
  change and on every new stage's first batch (see the harness-not-oracle and
  drill-design skills).
- `mine_probes.py` + `run_probes.py` — Layer 2, replay probes against any
  OpenAI-compatible endpoint (vLLM or `mock_llm.py`), scored by machine
  predicates: belief tracking, obs extraction, trim survival, attribution.
  Exception to the never-score-live-episodes rule: the scorecard MAY read
  live episodes, because it scores per-decision reactions, not
  world-outcome performance — but cross-checkpoint comparisons still come
  from controlled runs only.

Eval runs write their episodes into `results/<run>/episodes/` — never into the
shared training pool — and the bot additionally stamps them `sandboxed` so
`build_dataset.py` drops them even if one ever strays.

## Eval run vs real-server run — where metrics come from

**All checkpoint metrics and comparisons come from these controlled eval runs,
never from the continuous run** (`run/live.sh` on :25565). An eval holds
the conditions fixed — fresh world, known seed, fixed wall-clock window, fresh
session, no other players — so scoreboards are comparable across checkpoints.
The real-server run has none of that (persistent world, real players interfering with
advancements/combat stats, supervisor restarts splitting episodes), so its
episodes are **training data for the flywheel only**; never score them or quote
them as model performance.

Evals are safe to run while the live bot is up: the two never share a server
(eval is :25566 only), and teardown kills only `emil-bot` processes whose
environment says `MC_PORT=25566`, matched via `/proc/<pid>/environ` — a live
bot (`MC_PORT=25565`) can never match.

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
**refuses** to run if that port is ever the real server's `25565`.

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

## bench.sh — the staged capability ladder

`run_eval.sh` free-plays and counts; **`bench.sh` measures capability**: a
ladder of scoped early-game scenarios (`bench_scenarios.json`), each started
with a fresh session + diary and a stage kit (over rcon), scored by
world-truth objectives — crafted-stat scoreboard criteria or live inventory
counts, never episode self-reports. Stage N's kit contains stage N-1's
outputs, so one broken capability can't cascade into every later score.

```bash
./eval/bench.sh                                # full ladder, fresh world
BENCH_ONLY=s2_wooden_pickaxe ./eval/bench.sh   # one scenario
BENCH_SEED=emil-bench-2 ./eval/bench.sh
```

Artifacts land in `results/bench-<ts>/`: per-scenario `bot.log` + episodes +
`trace.jsonl` + `bench.json` / `bench.md`, and one summary line appended to
`results/history.jsonl`. `meta.json` pins the conditions — model + served-weight
lineage (`dataset_id`/`train_run`), bot rev, `harness_rev` (the era stamp,
docs/INTERFACES.md §3), seed, `tool_choice`, the `obs_v2` /
`progression_imperatives` flags, `suite_version`, and `stages_expected` (the
scorer's denominator, see below) — **scores are only comparable when seed and
suite_version match**, and the tooling enforces it: `bench_trend.py` refuses
to trend rows across suite versions (era cuts void older scores). Peaceful
difficulty by default: the ladder measures tool-use and progression, not
combat.

### Scoring: milestones, not pass/fail

Each stage declares an **ordered list of world-truth milestones**; the last
one is flagged `completion` and is the stage objective. A stage scores

    0.5 · (milestones hit / milestones total)  +  0.5 · (completed ? 1 : 0)

and the suite score is the mean over stages.

**The denominator is what the run promised, not what survived.** `bench.sh`
records the suite's expected stage list up front (`meta.stages_expected`), and
`bench_score.py` scores every id on that list: a stage with no result row —
runner crash, wedged bot — scores 0 and carries `died: true`. The summary
reports `died_stages`, `history.jsonl` rows carry the flag, and
`bench_trend.py` marks those points with `†` (a trend point with died stages is
not a capability measurement). Before this, a run that crashed after two
stages averaged over two stages — absence of evidence read as a smaller suite
instead of as zeros.

The reason for milestones is empirical. Under the old single-objective scoring, every run in
this directory read either 0/5 or 1/5 — a metric with two observed values
can't rank checkpoints, and "got four of the five steps" was indistinguishable
from "stood still". Completion still carries half the weight by itself, so
partial credit never adds up to finishing. This is the standard partial-credit
formulation from the agentic-benchmark literature, which hit the same wall.

Milestones are **latched**: first sighting wins, and a hit milestone stops
being polled. That is what makes a non-monotonic probe safe, but prefer
monotonic `crafted`/`mined`/`picked_up` scoreboard counters anyway — an
inventory count falls again when the item is consumed and a 5s poll can miss
it entirely. Species-varying goals ("any log") are `criteria_sets` in the
scenario file: several criteria registered as separate objectives and summed,
so a stage can't read 0 because the bot found spruce where the criterion said
oak.

`trace.jsonl` records every milestone's value on each 5s tick — the progress
curve, which is what lets a failed stage still say *where and when* it
stalled. `bench.md` reports `stall_s` (time spent after the last bit of
progress) for exactly that reason.

### Calibration — is the stage even winnable?

A ladder score means nothing until two things are known about each stage: that
a competent agent can finish it inside the timeout (**task validity**), and
that the kit alone cannot (**outcome validity**). Both are measured with
`eval/mock_llm.py`, a scripted OpenAI-compatible stand-in that replays a fixed
list of tool calls. **It needs no GPU and no weights**, so calibration can run
while the box is busy training.

```bash
./eval/check_criteria.py                                   # every criterion still valid?
BENCH_SCRIPT_DIR=eval/oracle_scripts ./eval/bench.sh       # upper bound (competent play)
BENCH_SCRIPT_DIR=eval/floor_scripts  ./eval/bench.sh       # floor (does nothing)
```

Calibration deliberately runs through the *same* `bench.sh` path as a real
run — same world, kit, milestones and scoring — because a calibration that
took a different code path would not be measuring the same thing.

Read the results as:

- **oracle fails a stage** → the stage is mis-specified (timeout too short, kit
  wrong, objective unreachable on this seed) and every model score on it has
  been noise. Fix the stage, bump `suite_version`.
- **floor hits a milestone** → that milestone is satisfied by the kit or by
  spawn and measures nothing. If the floor hits *completion*, the stage is
  invalid.
- oracle time becomes the stage's `par_s`, so model runs can be read against a
  known-achievable pace rather than against the timeout.

Run `check_criteria.py` after every scenario edit **and after any server
upgrade** — criterion names track the game version, and a rejected criterion
fails silently: the objective is never created and the milestone reads 0
forever, which looks exactly like an agent that never got there.

Checkpoint gate: run the ladder before promoting any adapter; a candidate that
scores below the incumbent (same seed, same suite) does not ship. Note that
with a single trial per stage this gate cannot yet separate a real regression
from run-to-run variance — repeat trials with confidence intervals are the
next step.
