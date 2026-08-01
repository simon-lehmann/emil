# DOJO_PLAN — guided scenarios that teach one control at a time

Companion to `STAGE_PLAN.md`. That doc built the machinery: registry (`train/stages/stages.json`),
runner (`train/stages/run_stages.sh`), invisibility auditor (`train/audit_drill.py`),
turns-vs-par selection (`train/build_dataset.py`). This doc adds a *use* of that machinery:
scenario pairs that first measure a capability gap with the current harness (red), then
measure it again after a harness/tool change plus a seeded curriculum (green). The first
subject is the `wait` control. Everything here obeys STAGE_PLAN P1–P8; nothing below
relaxes them.

## 1. The problem, stated from evidence

Two distinct failure modes, one nickname ("ADHD"):

- **He cannot pause.** Turns fire whether or not the world has anything for him. At night
  with nothing to do he thrashes — digs holes, re-checks inventory, burns the turn budget.
  The existing `wait` tool (`bot/src/skills.rs:1832`) does not fix this: it is *brain-side
  and blocking* — it holds the LLM turn open in a 200 ms poll loop, caps at 60 wall-seconds,
  wakes on *any* pending event however trivial, and knows no conditions. A night is ~10
  real minutes; 60 s of open-turn spinning is not a pause, it is a slower thrash.
- **He cannot aim the pause at a condition.** "Wait until morning" / "wait until someone
  answers" are not expressible. The salience filter orders what he sees; nothing lets him
  *decline turns until a stated fact holds*.

## 2. `wait` v2 — a body-side yield with fact-conditions

Rewrite, not addition. Same tool name, same slot in the 18-tool surface.

**Shape** (one shape, grammar-enforceable, superset of v1):

```json
{"until": "morning" | "chat",  // optional; condition to wake on
 "seconds": 1..600}            // optional; plain duration in GAME seconds
```

Exactly one of `until` / `seconds` must be given (both → `bad_call`; v1 calls carried
only `seconds` and stay valid).

**Semantics**

- Dispatch is always `Queued` (the `goto` pattern): the call returns the standard queue
  ack, the model ends its turn, the body owns the wait. `body.doing` shows
  `waiting for morning (Ns in)` / `waiting for a reply` / `waiting (~Ns)`.
- The condition is evaluated per body tick against facts the harness already tracks:
  - `morning`: `Shared::day_time_now()` enters `[0, 12000)`. Called when it is already
    morning → immediate ok `"it's already morning"` (no queue).
  - `chat`: any chat line arrives after the wait started (a monotonic `chat_epoch`
    bumped where `GameEvent::Chat` is emitted, `bot/src/main.rs:157`). *Any* chat —
    whether it "answers" him is his judgement to make on the next turn, not the
    harness's (harness-not-oracle).
  - `seconds`: N game-seconds elapsed, measured by day-clock delta (wrap-aware), so a
    tick-rate-boosted server compresses the wait for free. If the day clock is frozen
    (`rate == 0`), falls back to wall time.
- **Deadlines are absolute, set at enqueue** — a mid-wait pause/resume (an awaited
  action momentarily taking the slot, `activity.rs` `install_with`) must not extend them.
- **Hard cap**: every wait, conditioned or not, ends at `EMIL_WAIT_CAP_S` wall-seconds
  (default 720 — a full night at 20 tps is ~600 s; the cap is a hang net, not the
  mechanism). Cap reached → honest result: `wait ended: still night (gave up after Ns)`.
- **Every end states its wake reason as a fact**: `woke: morning | chat | done | gave_up`,
  or the standard `cause: interrupted, by: <reflex>` when a reflex cuts it. Never a bare
  "waited" — a wait that ends for the wrong reason must be distinguishable from the
  condition holding (success-shaped-lies rule).
- **Interruption**: identical to `goto`. Reflexes (`death`, `drowning`, `low-health
  retreat`) abort the slot; the re-plan rule (new queued action from a later turn)
  supersedes a pending wait; damage/threat events wake the brain as they always do, and
  the brain's idle wake (45 s) still fires — those reconsideration turns are a feature:
  he sees `waiting for morning (140s in)` in the obs and may keep waiting (`end_turn`)
  or act. Persisting through them *is the skill being trained*.
- **Breaker**: wake results are `ok:true` (not errors), so they do not arm the error
  breaker; reflex interruption already carries `cause: interrupted`, exempt at
  `bot/src/types.rs:2001`. The exact-args repeat breaker still guards spam-waiting —
  intended.

**Era decision**: the schema is a strict superset of v1 and every recorded v1 call
(`{seconds:N}`) validates under it, so `tool_surface` stays `controls-1` — no episode-era
cut. The behavioral change (blocking → queued) is stamped by `bot_built` like any harness
fix. Risk accepted: pre-v2 rows render with the v2 tool description; v1 `wait` was as
unused as `remember` (that unusedness is the reason this plan exists).

**Lockstep** (from `docs/INTERFACES.md` §1): `skills.rs` + regenerated
`data/mc/tools_controls1.json` (`EMIL_DUMP_TOOLS=1 cargo test -p emil-bot
dump_tool_schemas`) + `train/tests/test_tool_table_lockstep.py` pins (the `(1,60)`
seconds range pin moves to `(1,600)`) + `bot/TOOLS.md` + the `wait` line in
`bot/src/prompt.rs`.

## 3. The TDD protocol — red batch, green batch

A scenario pair is **one registry stage run twice**, not two stages:

1. **Red (baseline)**: run the stage at the current `bot_rev`, before the tool/harness
   change lands. Expected outcome: failure by `max_turns` (thrash) or guard trip. This
   batch is the evidence that the gap is real, and the attribution baseline.
2. **Green (treatment)**: same stage id, same `registry_version`, same `spec_hash`, run
   at the post-change `bot_rev`, with the seed ladder (§5) active. Expected: completion
   inside a small turn budget.

`results.jsonl` rows already carry `bot_rev` + `spec_hash`; red and green batches are
comparable iff those match/differ respectively. Selection for training reads **green
batches only** (red batches prove the gap; they are kept on disk, never fed to
`DRILL_RESULTS`). A red batch that unexpectedly passes means the scenario is mis-designed
(cf. the v6 peaceful-dawn freebie) — fix the stage, bump `registry_version`.

## 4. First scenario: `night_wait_t1` (new family: `focus`)

The `focus` family trains attention control — pausing, condition-holding, noise-declining.

```
id: night_wait_t1, family: focus, enabled: true
world: seed random, difficulty peaceful, time 13000 (nightfall), weather clear, site flat_open
kit: torch:1 (nothing to build or fight with — the empty hands are the point)
actors: none
budgets: timeout_s 900, max_turns 8, par_turns null (calibrate after first green batch)
milestones: survived_to_dawn (type dawn, target 1, completion) — the runner's wrap-counting
            day_tick makes dawn reachable
guards: no_death (deaths ≤ 0); busy_hands (type stat, used:dirt+mined-anything ≤ 5) —
        a dawn reached by digging a hole and hiding all night is a shelter trajectory,
        not a focus trajectory; small allowance for placing the torch
```

`max_turns: 8` **is** Simon's "timeout for when he doesn't use it": eight observations is
enough for `set_plan` + `wait` + a couple of reconsideration turns + dawn. The v1-era
thrash (a turn every decision-latency, all night) blows through 8 turns in ~2 minutes and
fails fast, wasting nothing. `timeout_s: 900` is only the hang net.

Difficulty within the stage comes from the seed ladder, not from world knobs. World-knob
difficulty (hostile night, no torch) is a later `registry_version` bump once the tool is
adopted, same as shelter went peaceful→normal.

## 5. The seed ladder — a conclusion from previous turns, in his voice

Delivery vehicle: the **persisted plan file**. `Shared::load_plan` (`bot/src/types.rs`)
reads `<diary>/<name>.plan.txt` (JSON `PlanFile {plan, meta}`) at startup and stamps
`from_previous_session: true` — the plan renders as *his own standing plan written
before this session*. That is precisely "a conclusion from previous turns", carried by
machinery that already exists, in a voice the auditor already treats as his. The runner
writes the file into the rollout's fresh diary dir during the brain-held window (A6:
inside `data/sandbox/`, so no memory-bleed trip).

Registry key (sibling of `kit.variants`, same rollout round-robin `(n-1) % len`):

```json
"seeds": [
  {"level": 2, "plan": "1. nothing to do out here until sunrise — wait for morning\n2. at dawn, look around for wood"},
  {"level": 1, "plan": "1. long night ahead, nothing worth doing in the dark\n2. at dawn, look around for wood"},
  {"level": 0}
]
```

- **L2** names the intent ("wait for morning") — the model has to connect intent → the
  tool on its own. Plain verbs are his language and stay; what a seed may never contain
  is *call syntax* (backticks, `name{…}`) or runner vocabulary — the corpus rule's
  actual content, enforced as a runner preflight (`run_stages.sh` dies at startup).
- **L1** states only the situation-conclusion; deriving "so I should pause" is his job.
- **L0** is bare: the situation itself must produce the decision. Green-batch L0
  completions are the generalization evidence; L2-only success means the curriculum
  hasn't transferred yet — run more batches, don't loosen the stage.

**Seed rules**: first person, no call syntax, no runner vocabulary. Enforcement is
mechanical and mostly free: seeds live in the registry (covered by `spec_hash`), the
runner preflight refuses backticks / `name{` / runner words in seed text, and the plan
renders into every turn's prompt where `train/audit_drill.py`'s existing vocabulary scan
sees it like any other prompt-visible string. `seed_level` is recorded per rollout in
`results.jsonl` and threads through
`selected_as` into the MANIFEST, so a later builder cut (e.g. "train on ≤L1 only") stays
possible without re-running anything.

## 6. Tick boost — compressing the wait he called

`/tick rate <N>` exists on Paper 26.2 (nothing in the repo uses it yet). It is
server-global, so it composes with per-lane servers (§8) and never with the shared live
server. Handled as **runner scaffolding, never bot behavior**:

- `STAGE_TICK_BOOST=<mult>` (default off). When set, the runner's poll loop watches the
  newest `turn` row's `obs.body.doing`; while it starts with `waiting`, boost to
  `20×mult`; on any other value (or any new action row), restore 20. Poll tightens to 2 s
  while boosted. Worst case a few seconds of non-wait activity run boosted — acceptable
  for `focus` stages (see caveat list), and the restore path also runs unconditionally at
  rollout teardown.
- **Prerequisite probe** (`train/stages/probe_tick.sh`, run once per server generation,
  results noted in the registry comment): azalea client health at 10× — join, stand,
  walk 20 blocks, dig one block, get hit once — no kick, no rubber-banding, no phantom
  positions. Since the 2026-08-01 fixwave the probe is ENFORCED, not advised: on ALL
  PASS it writes `train/stages/results/tick_probe_ok.json`, and run_stages.sh refuses
  `STAGE_TICK_BOOST > 1` unless that stamp exists, is under 24h old, and covers the
  requested boost (`boost_max = rate/20`). If the probe fails, `focus` stages still
  work: unboosted `night_wait_t1` is ~10 wall-minutes per rollout — slow, not broken.
- **Game-time denomination**: the wait itself measures by day-clock (§2), the `dawn`
  milestone counts wraps, `max_turns` counts turns — all boost-invariant. The known
  wall-clock/game-tick mismatches (`day_time_now`'s 20 tps constant between SetTime
  packets, item-despawn 5-min wall clock, furnace ETA strings, dig budgets — see the
  time-audit) are all *re-anchored or irrelevant while idle-waiting*: SetTime re-anchors
  the day clock every 20 game ticks, and a waiting bot digs nothing, smelts nothing,
  chases no drops. **Rule: stages that boost must not involve furnaces, item pickups, or
  combat.** Lift the rule only after the respective subsystem is tick-denominated.

## 7. Generalizing: one scenario pair per undertrained control

Same schema, same protocol. Sketches for the backlog (each is a registry entry + a seed
ladder when its time comes; ideas tracked on the dash dojo page):

| control | scenario sketch | red-batch expectation |
|---|---|---|
| `wait{until:chat}` | ask a question via `chat`, scripted player answers after 60 game-s (the registry's `chat_script` mechanism, social family) | repeats the question / wanders off |
| `remember` | two-phase: find a landmark, die (scripted), recover using recall | never writes, never recalls |
| `set_plan`/`plan_step_done` | three-step gathering task; par rewards checking steps off | plan drift, re-executes done steps |
| `ping` | buried ore visible on one face; `ping` names it before mining | mines blind |
| `sneak` | crop field at night, trampling guard | tramples |

The registry's `family: focus` holds the attention/pacing ones; tool-specific drills land
in their skill's family (`ping` → build, `remember` → recovery).

## 8. Concurrency

Decided by facts already on the box:

- **Parallelism is per-server**: tick rate and the day clock are server-global. One
  rollout = one stage server. Lanes exist: `mc-stage-a..d` (:25567/:25568/:25569/:25571;
  :25570 is the ViaProxy), `run_stages.sh --sides`, `run_parallel.sh` partitioning
  disjoint sides + `--run-tag` + `--rollout-start`, double-buffered world prep.
- **Two lanes is the ceiling that matters** — the box is bandwidth-bound;
  `serve/qwen.sh` runs `--max-num-seqs 4` on the single shared vLLM (:8000). Never a
  second vLLM (unified-memory OOM). Boosted `focus` rollouts are decode-bound, so lanes
  buy nearly linear wall-clock until the two streams contend.
- **Isolation already handled**: per-rollout `EPISODE_DIR`/`SESSION_DIR`/`EMIL_DIARY_DIR`,
  sandbox stamping, port-keyed bot discovery (`/proc/*/environ MC_PORT=`), and
  `EMIL_EPISODE_TAG` for same-second episode-id collisions across lanes.
- **Latency metrics** (`median_decision_s` etc.) are lane-count-dependent — comparable
  only between runs at the same lane count; turns-based metrics are unaffected.
- Live server: untouched, unboosted, not a lane. Tear it down (`run/live.sh stop`)
  before dojo batches to free decode slots, per current practice.

## 9. Contract changes (the complete list)

| artifact | change |
|---|---|
| `bot/src/skills.rs` | `wait` v2 (queued dispatch, `until`, wake facts) |
| `bot/src/types.rs` | `Activity::Wait`, `WaitUntil`, `chat_epoch`, doing-phrase |
| `bot/src/activity.rs` | `Wait` step arm (condition eval, absolute deadlines) |
| `bot/src/prompt.rs` | rewrite the `wait` sentence (currently describes v1 blocking semantics) |
| `bot/TOOLS.md` | wait-v2 amendment; the deleted `EMIL_TURN_MOVE_BUDGET_S` § marked superseded |
| `data/mc/tools_controls1.json` | regenerate via `EMIL_DUMP_TOOLS=1 cargo test -p emil-bot dump_tool_schemas` |
| `train/tests/test_tool_table_lockstep.py` | seconds range pin `(1,60)` → `(1,600)`; `until` enum + empty-required pins |
| `train/stages/stages.json` | `registry_version` 8→9 (8 = the concurrent social family); `focus` family; `night_wait_t1`; `seeds` key |
| `train/stages/run_stages.sh` | seed-plan writing (pre-launch), seed preflight (call syntax / runner vocabulary), `STAGE_TICK_BOOST` + adaptive poll, `seed_level` in results rows, `tick_boost` in run meta; source `run/model_env.sh` (kills the 2048/20480-vs-6144/36000 drill divergence) |
| `train/stages/probe_tick.sh` | new; the §6 probe |
| `train/build_dataset.py` | `seed_level` in `DRILL_RESULT_FIELDS` + threaded into `selected_as` (absent = 0, pre-v9 rows stay loadable) |
| `train/tests/test_runner_results_contract.py` | golden row gains `seed_level:0` — spliced, re-capture verbatim from the first night_wait_t1 batch |
| `tools/dash/static/dojo.js` | `focus` family card + a `seeds` row on stage cards |

## 10. Sequencing

Landing on this branch now; **first red batch before the next SFT cycle's dataset build**
so `night_wait_t1` green trajectories can ride the ds after `ds-5c08fff6f048` (that one
is built and closed). Bench stays untouched (P4) — if `wait` adoption deserves a bench
gate later, it gets a *new* stage in `bench_scenarios.json` with a bench-namespace seed,
never a shared world. Calibrate `par_turns` from the first green batch, as ever.
