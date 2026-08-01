# train/stages — the drill loop (STAGE_PLAN.md, built)

Stages manufacture trajectories; the bench (eval/) measures them. The two
never share content: separate scenario file, separate seed namespace
(`emil-stage-*`), separate servers.

```
./train/stages/run_stages.sh --stage shelter_nightfall --rollouts 8
```

- **Registry**: `stages.json` (registry_version 8 as of 2026-08-01 — v6
  dropped shelter_nightfall to peaceful as the beginner rung after the
  first real batch went 0/8 on ambush damage with zero blocks placed;
  v8 added the social family; each stage's own comment carries the
  evidence). Ten stages: shelter_nightfall, respawn_recovery, build_hut_t1,
  four combat stages — combat_zombie_1v1, combat_skeleton_cover,
  combat_zombie_pack (enabled; the runner exports `EMIL_COMBAT_ENGINE=1` for
  family=combat), combat_retreat + combat_drowned (still disabled) — and two
  social stages: follow_leader (scripted companion) + instruction_craft
  (injected chat). Combat actors are
  summoned HELMETED (daylight sun-burn strands the killed-by-player stat)
  with the modern `equipment:{head:{…}}` NBT — legacy ArmorItems is a silent
  no-op on this server generation.
- **Servers**: `mc-stage-a` (:25567) … `mc-stage-d` (:25571, :25570 is the
  speccam ViaProxy) in server/compose.yml. One runner invocation owns the
  sides it was given (`--sides`, default `a,b`) and double-buffers them —
  rollout N plays on one while the next fresh world generates on the other.
  The runner hard-refuses :25565/live and :25566/bench by port and by
  container name.
- **Parallel lanes**: `run_parallel.sh` runs two lanes at once — same stage
  split across lanes (`--stage X --rollouts 8`: lane 1 gets rollouts 1–4 on
  a,b; lane 2 gets 5–8 on c,d) or one stage per lane (`--plan
  follow_leader=6,shelter_nightfall=8`). Each lane is an ordinary
  run_stages.sh with a disjoint side pair, a `--run-tag` (rides in run ids,
  seeds, and the episode filename via `EMIL_EPISODE_TAG` —
  `ep-<ts>-Emil_l1.jsonl` — so same-second starts can't mint colliding
  episode ids), and a disjoint rollout range. vLLM batches the two bots
  (`--max-num-seqs 4`); per-stream tok/s drops under batching, so two lanes
  is the ceiling on this box.
- **Companion + injected chat** (social family): a `companion` block gives a
  stage a scripted second player — a real survival-mode emil-bot body driven
  through eval/mock_llm.py by a per-rollout script from `gen_companion.py`
  (greet → ask → waypoint walk paced by `wait_for` gates on Emil's distance
  in the companion's own observation → done-line). It joins during the hold
  window, is tp'd ≥12m front (actors' honest-perception rule), and releases
  on the same go file. A `chat_script` block injects bodiless player chat
  (tellraw shaped as vanilla chat — the chatctl.py path) after the first
  turn. New probe types: milestone `near` (cumulative 5s polls within
  `radius` of the companion), guard `stall` (consecutive still polls outside
  `near_exempt` of the companion — standing still ends a follow; standing
  still at the companion's side is arrival). Name pools are stage content
  and must never contain real players' names.
- **Handshake** (bot contract): the runner exports `EMIL_HOLD_BRAIN=1`,
  `EMIL_STAGE_GO_FILE`, and `EMIL_STAGE_META` (compact JSON
  `{id, registry_version, spec_hash, rollout}`). The bot joins, idles
  brainless, and starts thinking only when the go-file appears — after every
  scaffold rcon reply has been verified. The meta is stamped into the episode
  session header only (provenance, never a training row).
- **Scoring**: world-truth scoreboard objectives for milestones and guards,
  polled every 5s; guards are monotonic caps, so a trip disqualifies and
  stops the rollout. `dawn`-type milestones read `time query day` (sleep
  jumps the world clock; play_time can't see that).
- **Turns**: one `"kind":"turn"` episode row = one observation delivered to
  the model = one turn. `round`/`action` rows are within-turn structure.
  Exceeding `budgets.max_turns` stops the rollout.
- **Results**: `results/<run-id>/results.jsonl`, one fixed-shape row per
  rollout (`stage_id, family, registry_version, spec_hash, rollout, seed,
  variant, completion, guards_ok, turns, par_turns, wall_s, episode`);
  per-rollout `milestones.json` carries the detail the selection layer needs
  (e.g. respawn_recovery's recovered-OR-slept rule). `family` feeds the
  builder's combat rule: a combat completion with no engine `engaging` ack in
  the episode is an incidental/reflex kill and is dropped (`no_engagement`)
  — the 2026-07-30 smokes proved world-truth stats alone cannot tell a
  decision from a reflex.
- **Actor timing**: `actors_when: "after_first_turn"` (all enabled combat
  stages) holds the world calm through his first turn, then summons — the
  clean A/B measured that a t=0 mob resolves entirely inside the first COLD
  turn (full prefill + plan lane, 8–15s) while a 12m mob arrives in ~5s;
  warm-start summon is also the live-realistic condition. `placement:
  "front"` (caret coords) puts the actor in his honest view cone —
  hostile_mobs honors facing, and a random-angle spawn is usually a mob the
  brain never learns exists.
- **Memory isolation**: per-rollout session/diary dirs live under
  `data/sandbox/stage-{sessions,diaries}/` — audit_drill's memory-bleed
  fail-safe treats anything outside `data/sandbox/` as a leak (it caught the
  first version of this runner parking them under `results/`).

## Site resolution, v1 semantics

All builds anchor at the bot's join position, pre-go (P1 — never witnessed):

| site | what v1 actually does |
|---|---|
| `flat_open` | 17×17 grass platform under the join point, 7 blocks of air cleared above; natural terrain beyond the edge |
| `arena:flat` | same, 25×25 — room to strafe and retreat |
| `arena:cover` | 33×33 platform (ranged actors spawn at 16m) + two 3-wide 2-high stone walls at 5 and 8 blocks forward in FACING-local coords — always on the line between him and a front-placed actor |
| `arena:shore` | arena:flat + stone-shelled 9×9×2 water basin cut in east of the join point; `site_anchor:"water"` actors summon at its center |

Perfect biome matching is explicitly not a v1 goal.

## The rest of the pipeline (built 2026-07-30)

- **Admission**: `train/episode_gate.py` — sandboxed + `stage` header stamp +
  `DRILL_EPISODES=1`, all other era gates unchanged.
- **Scrub**: `train/audit_drill.py` — renders through the builder's own
  renderer, fails on any scaffolding leak; `--quarantine` follows the
  nothing-gets-deleted MANIFEST convention.
- **Selection/build**: `train/build_dataset.py` — `DRILL_RESULTS` (globs of
  results.jsonl), `DRILL_K_EFF` (1.5), `DRILL_MAX_PER_STAGE` (50),
  `DRILL_MAX_FRAC` (0.4); scrub preflight fails the build on dirty episodes;
  per-stage provenance under `manifest["drills"]`.
- **Combat engine**: `bot/src/combat.rs` behind `EMIL_COMBAT_ENGINE=1`
  (default off; the runner exports it for family=combat stages). Both `hit`
  and `hunt` on a hostile route into it — hunt is the model's natural engage
  verb for a target beyond reach, and engagements are attributed to the verb
  the model actually called. Threat doctrine (2026-07-30): a closing hostile
  wakes a plan-lane turn, the defensive reflex's first swing wakes the brain
  too — the reflex holds the line, it never silently resolves fights, and
  reflex kills never train.

## Focus family: seeds + tick boost (registry v9, DOJO_PLAN.md)

The `focus` family drills attention control against the body-side `wait` (v2).
Three additions ride with it, all runner-side:

- **`seeds`** (per-stage, optional): a ladder of prior-conclusion scaffolds,
  round-robin by rollout like kit variants. A seed's `plan` is written as a
  legacy plain-text plan file into the rollout's fresh diary before launch —
  `load_plan` stamps `from_previous_session`, so it renders as his own
  standing plan from a previous session at honest unknown age. Preflight
  refuses call syntax (backticks, `name{`) and runner vocabulary in seed
  text; `seed_level` rides in every results row and through `selected_as`.
- **`STAGE_TICK_BOOST=N`** (env, default off): raises `tick rate` to 20×N
  while the newest turn's `body.doing` shows `waiting …`, restores otherwise
  (2s polls while boosted). focus-family only, ceiling 20; run
  `./train/stages/probe_tick.sh` once per server generation before first use
  and note the result in the boosting stage's registry comment. `tick_boost`
  is recorded in the run's meta.json.
- **Red/green protocol**: a red batch (pre-change bot_rev) proves the gap and
  never feeds `DRILL_RESULTS`; only green batches (post-change, seeded) are
  selection input. The runner now sources `run/model_env.sh`, so drills run
  the same model-facing budgets as bench and live.

## Not here yet

Calibration/par (`par_turns` stays null until a mock-oracle run writes it),
floor scripts (a stage the oracle can't beat 5/5 is a broken stage, §9), a
stages-schema port of eval/check_criteria.py, combat_retreat enablement (the
pack rollouts proved avoidance is what he actually does under 3v1 — that
stage is the frame that scores it), and the Threat-event rendering question
(the wake reached only ~1/12 first observations; engagement distances
improved anyway — 9m/13m decisions vs 3-4m cold).

## First smoke run — checklist (completed 2026-07-30; kept as the recipe)

Prereqs: model server up (`curl :8000/v1/models`), live bot untouched, no
GPU-hungry second job (box rule: one GPU tenant).

1. `docker compose -f server/compose.yml up -d mc-stage-a` — first-ever
   start creates `server/stage-a-data/`; check EULA/ops parity with
   mc-training if the image asks.
2. `./train/stages/run_stages.sh --stage shelter_nightfall --rollouts 2` —
   watch for: both hard-refusal guards pass, scaffold rcon_expect lines all
   green, "GO — brain released" only after the settle probe, world teardown
   after the bot leaves.
3. Verify P1 on the recorded episodes:
   `python3 train/audit_drill.py --results train/stages/results/<run>/results.jsonl`
   → every rollout CLEAN (the first real-world test of the denylist).
4. Verify admission end-to-end:
   `DRILL_EPISODES=1 DRILL_RESULTS='train/stages/results/<run>/results.jsonl' python3 train/build_dataset.py ...`
   (dry/normal build) → `manifest["drills"]` shows the rollouts, selection
   counts add up, unset-knob build is byte-identical.
5. Watch one rollout live on the dash camera — the §11.2 visual spot-check:
   does the world look like what the probes claim (settled start, actors
   ≥12 blocks out, no ops chatter in chat)?
6. Only after 1–5: an 8-rollout batch, then read the trajectories themselves
   before any of it trains — the selection rule is only as good as what
   "completion" turned out to reward.
