# train/stages — the drill loop (STAGE_PLAN.md, built)

Stages manufacture trajectories; the bench (eval/) measures them. The two
never share content: separate scenario file, separate seed namespace
(`emil-stage-*`), separate servers.

```
./train/stages/run_stages.sh --stage shelter_nightfall --rollouts 8
./train/stages/run_stages.sh --stage shelter_nightfall --dry-scaffold --sides a
```

Two modes, and only the first one needs a GPU: `--rollouts` plays the drill,
`--dry-scaffold` builds its world and reads every probe once without ever
starting the brain (see below).

- **Registry**: `stages.json` (registry_version **20** as of 2026-08-02 — v14
  merged the two v10/v11 lines, v15 tightened the strip-mine freebie, v16 added
  the `wood` family and `blocks_clear`, v17 retro-tagged all 37 stages against
  `taxonomy.json`, v18 added `world.dimension` + the `nether:*` sites and the
  first stage that stands in another dimension, `nether_quartz_face_t0`, v19
  added the `locate:<structure>` site and the first stage sited on real
  worldgen, `desert_temple_reach_t0`, v20 landed the last six predicates of
  BREADTH_PLAN §2 — `block_at`, `block_count`, `dimension_is`, `entity_absent`,
  `advancement` and the `item_lost` guard — with four proof stages and the
  `portal` family they opened. The
  paragraph below is the v11-era history and is kept for the reasoning; v6
  dropped shelter_nightfall to peaceful as the beginner rung after the
  first real batch went 0/8 on ambush damage with zero blocks placed;
  v8 added the social family; v9 the focus family + seeds; v10 motion-gated
  `near` scoring and pulled the companion onto the platform; v11 the
  far-goal crafting ladder + follow_show, per the drill-design skill; each
  stage's own comment carries the evidence). The v11 list, kept as-is —
  the registry is 43 stages across 12 families today, and `stages.json` is
  the authority for what exists:
  shelter_nightfall, respawn_recovery, build_hut_t1,
  four combat stages — combat_zombie_1v1, combat_skeleton_cover,
  combat_zombie_pack (enabled; the runner exports `EMIL_COMBAT_ENGINE=1` for
  family=combat), combat_retreat + combat_drowned (still disabled) — six
  social stages: follow_leader (scripted companion), instruction_craft
  (injected chat), the v11 far-goal crafting ladder craft_pickaxe_t0/t1/t2
  (a character asks for a wooden pickaxe; the derive-the-chain path is the
  tested behavior — t0 standing table, t1 derive-and-place, t2 acquire off
  scaffolded trees; one_table guards price the five-tables death-spiral
  shape) + follow_show (the companion invites, walks around a corner into
  the arena:pocket dead-end; completion is ARRIVAL inside the pocket via
  the `in_box` probe — the v10 comment's "real fix"; assumes the
  player-locator channel era) — and one
  focus stage: night_wait_t1 (body-side wait +
  seed ladder). v20 added four more, one per new predicate: hut_door_t0
  (`build`, block_at), arena_clear_t0 (`combat`, entity_absent),
  portal_step_t0 and portal_cast_t0 (the new `portal` family — dimension_is +
  advancement, and block_count + item_lost). Combat actors are
  summoned HELMETED (daylight sun-burn strands the killed-by-player stat)
  with the modern `equipment:{head:{…}}` NBT — legacy ArmorItems is a silent
  no-op on this server generation.
- **Servers**: `mc-stage-a` (:25567) … `mc-stage-d` (:25571, :25570 is the
  speccam ViaProxy) in server/compose.yml. One runner invocation owns the
  sides it was given (`--sides`, default `a,b`) and double-buffers them —
  rollout N plays on one while the next fresh world generates on the other.
  The runner hard-refuses :25565/live and :25566/bench by port and by
  container name.
- **Side locks**: ownership is enforced, not assumed — each invocation takes
  a non-blocking flock per owned side
  (`results/.side-locks/side-<letter>.lock`, held on an open fd for the
  whole run, released by the kernel on exit so a crash can't leave a stale
  lock) and dies naming the holder if a side is taken. probe_tick.sh takes
  the same lock for its side. Without this, a second invocation claiming an
  in-use side would `docker compose stop` another run's container
  mid-rollout.
- **Run/episode identity**: run ids are
  `stages-<YYYYMMDD-HHMMSS>-<stage>[-tag]-p<pid>` — the pid suffix keeps two
  untagged same-second invocations from sharing a results dir (the timestamp
  prefix stays first; the dash sorts on it). The pid also rides in
  `RUN_STAMP`, so minted seeds can't collide either. Episode filenames carry
  `EMIL_EPISODE_TAG`: an explicit `--run-tag` (1-8 lowercase alphanumeric,
  enforced runner-side to fail before any server is touched) wins; untagged
  runs default the tag to the side LETTER (`ep-<ts>-Emil_a.jsonl`), so
  episodes from different sides can never share an id.
- **Parallel lanes**: `run_parallel.sh` runs two lanes at once — same stage
  split across lanes (`--stage X --rollouts 8`: lane 1 gets rollouts 1–4 on
  a,b; lane 2 gets 5–8 on c,d) or one stage per lane (`--plan
  follow_leader=6,shelter_nightfall=8`; every lane's n must be >= 1). Each
  lane is an ordinary
  run_stages.sh with a disjoint side pair, a `--run-tag` (`l1`/`l2`), and a
  disjoint rollout range; the side locks make lane collisions structurally
  impossible. vLLM batches the two bots
  (`--max-num-seqs 4`); per-stream tok/s drops under batching, so two lanes
  is the ceiling on this box.
- **World template pool** (2026-09-07): `build_world_pool.sh` pre-generates
  N worlds (seeds `emil-stage-pool-NN`, the 26x26-chunk square around spawn
  force-loaded once) into `server/world-pool/`. When the pool exists,
  `run_stages.sh` draws "random" seeds from it and `prepare_server` COPIES
  the template instead of generating a world — the never-touched-world
  guarantee is unchanged (a template is never played in), the per-cycle
  world-gen burst is gone, and `meta.json` records `seed_mode: pool`. Each
  template records the Paper jar it was built with; a side running a
  different jar refuses the template and names the rebuild. Point
  `STAGE_WORLD_POOL` at an empty dir to generate fresh worlds as before.
- **Companion + injected chat** (social family): a `companion` block gives a
  stage a scripted second player — a real survival-mode emil-bot body driven
  through eval/mock_llm.py by a per-rollout script from `gen_companion.py`
  (greet → ask → waypoint walk paced by `wait_for` gates on the follower's
  distance in the companion's own observation → done-line; the follower name
  is `--follower`, passed as `$MC_USERNAME` by the runner). It joins during
  the hold window, is tp'd 10–12m front (10-block minimum keeps it out of
  arm's reach; 12-block maximum keeps it ON the ±12 arena:flat platform —
  v10 pulled place_distance from 14, which landed it on natural terrain),
  and releases on the same go file. Since v11 a companion block may carry
  `place: [dx, dz]` — a world-axis placement override (same 10..12 band,
  euclidean) for stages whose site builds world-axis structures: the caret
  front tp follows Emil's arbitrary join facing and could land the
  companion inside arena:pocket's walls. Waypoints come from `walk` (bounded
  random walk) or, since v11, `route` (fixed [dx, dz] offsets from Emil's
  settled position, ±12-bounded — for walks that must end inside a built
  structure). The runner verifies the mock's port is
  actually listening before the companion bot launches, and watches both
  pids every poll — a companion or mock that dies mid-rollout ends the
  rollout as `env_fail` (see Results). A `chat_script` block injects
  bodiless player chat
  (tellraw shaped as vanilla chat — the chatctl.py path) after the first
  turn. New probe types: milestone `near` (cumulative 5s polls within
  `radius` of the companion, counted ONLY while the companion has moved ≥1
  block since the last counted poll — its script ends parked, and
  co-location with a parked leader is loitering, not following), guard
  `stall` (consecutive still polls outside
  `near_exempt` of the companion — standing still ends a follow; standing
  still at the companion's side is arrival), and since v11 milestone
  `in_box` (`box: [ox,oy,oz,dx,dy,dz]` — Emil inside a box anchored at the
  JOIN POINT, the position every site fill ran `execute at` from; stateless
  `execute positioned … if entity` probe, latched by the poll loop; the
  reply-wording check ("Test passed") shares near_probe's smoke
  obligation). Name pools are stage content
  and must never contain real players' names.
- **Handshake** (bot contract): the runner exports `EMIL_HOLD_BRAIN=1`,
  `EMIL_STAGE_GO_FILE`, and `EMIL_STAGE_META` (compact JSON
  `{id, registry_version, spec_hash, spec_key, rollout}`). The bot joins, idles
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
  rollout (`stage_id, family, registry_version, spec_hash, spec_key,
  registry_dirty, rollout, seed,
  variant, seed_level, completion, guards_ok, turns, par_turns, wall_s,
  env_fail, episode` — pinned by
  train/tests/test_runner_results_contract.py). `env_fail` is null when the
  scaffolding stayed healthy; `"companion_died"` / `"mock_died"` mark a
  rollout the runner ended because the scripted companion or its mock brain
  died mid-rollout — a scaffolding failure, never Emil's, and never
  admissible as one;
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

## The runner contract at a glance (registry v22 / taxonomy v6)

Everything the runner accepts, in one place. `taxonomy.json` is the machine
authority and `lint_stages.py` is what enforces it; the two must agree with
`run_stages.sh`'s own `case` arms, and `test_dry_scaffold_contract.py` pins that
agreement. Each row links to the section below that explains it.

**CLI flags** — `--stage <id>` · `--rollouts <n>` · `--rollout-start <n>` ·
`--sides <letters>` (default `a,b`; a dry sweep truncates to the first) ·
`--run-tag <1-8 lowercase alnum>` · `--dry-scaffold` · `--all-variants` (dry
mode only; the default, so passing it states the default) · `--variant-0-only`
(dry mode only; opts OUT of the default, discloses `variants-not-swept:` and
floors the verdict at `warn` — which still exits 0) · `--dry-dir <path>` (dry
mode only).
**Env knobs** — `STAGE_REGISTRY` (point at another registry file; the linter and
every negative-path test use it) · `STAGE_TICK_BOOST` · `EMIL_TOOL_CHOICE` ·
`EMIL_PROGRESSION_IMPERATIVES` · `DRY_VARIANTS`.

**Milestone types (12, all implemented):** `stat` · `dawn` · `chat_reply` ·
`near` · `in_box` · `entity_in_box` · `blocks_clear` · `block_at` ·
`block_count` · `dimension_is` · `entity_absent` · `advancement`.
The last five landed at v20 — see *The six predicates* below for their shapes,
their caps and their blind spots. Exactly one milestone per stage may carry
`completion: true`.

**Guard types (3, all implemented):** `stat` (cap and/or floor) · `stall`
(consecutive still polls) · `item_lost` (floor on a derived picked_up/used pair;
a `max` is refused). Guards are monotonic disqualifiers; `max` caps are judged
every poll, `min` floors only at the end of the rollout.

**Site families (13):** `flat_open` · `arena:flat` · `arena:cover` ·
`arena:shore` · `arena:pocket` · `farm:plot` · `farm:pen` · `farm:pen_gap` ·
`mine:shallow` · `mine:deep` · `nether:waste` · `nether:lava_shore` ·
`locate:<structure>`. The two `nether:*` sites require
`world.dimension: "the_nether"`; `locate:` is overworld-only (B7) and knows
`mineshaft desert_pyramid jungle_pyramid stronghold village_plains
ruined_portal buried_treasure`.

**Dimensions:** `world.dimension` ∈ `overworld` (default) · `the_nether`.
`the_end` is refused as a stage's dimension — there is no `end:*` site builder
(B6) — but is legal as a `dimension_is` **destination**. `world.time` and
`world.weather` are refused at load outside the overworld rather than silently
skipped.

**Runner features nameable in `requires.runner` (18):** `companion` ·
`chat_script` · `actors` · `kit_variants` · `scaffold` · `seeds` · `tick_boost`
· `combat_engine` · `dimension` · `site_nether` · `locate_structure` ·
`block_at` · `block_count` · `dimension_is` · `entity_absent` · `advancement` ·
`item_lost` — all `present: true`; and `site_end`, the one `present: false`
(B6). A stage naming an absent feature is `skip`ped by a dry sweep, not failed.

**Modes (2):** `rollout` (needs a GPU and the vLLM endpoint) · `dry_scaffold`
(needs Docker, a Rust toolchain and a built `emil-bot` — the body still joins,
brain-held; it does **not** need a GPU or the LLM).

## `--dry-scaffold` — the world without the drill (BREADTH_PLAN §4 W4)

```
./train/stages/run_stages.sh --stage chop_clean_t1 --dry-scaffold --sides a
./train/stages/run_stages.sh --stage craft_pickaxe_t2 --dry-scaffold \
  --all-variants --dry-dir train/stages/results/dry-sweep
```

Reset the world, build the site, run the kit scaffold, evaluate **every
milestone and every guard exactly once** on that untouched world, tear down.
It answers the two questions the linter structurally cannot, because both are
statements about the world rather than about the JSON:

1. **can this scenario's world actually be built on Paper 26.2** — every fill,
   setblock, summon and companion tp checked by its own rcon reply, through the
   same `stage_world_setup()` a real rollout calls (the two modes share that
   function on purpose: if the dry path ever forks, it starts certifying a
   world no rollout plays in); and
2. **does any completion predicate already read TRUE at t0.** A completion
   milestone true before Emil has done anything is a drill that scores the
   empty trajectory, so it is a `fail` of the sweep and exits non-zero — never
   a curiosity. (Verified negatively: moving `chop_clean_t1`'s `blocks_clear`
   cells 40 blocks off its own trunks — cells nothing is ever built in — makes
   the sweep report `completion-true-at-t0:nothing_left_standing@v0` and exit 1.)

First full-registry sweep, 2026-08-02: **37/37 pass** — after it caught its
first real bug, which was in the runner rather than in a scenario. An actor
with no `nbt` built `summon minecraft:zombie ~0 ~1 ~-14 ` with a trailing
space, which Paper 26.2 reads as the start of an NBT compound and rejects;
`combat_retreat` and `combat_drowned` are the only two stages whose actors are
bare, and both are disabled, so no batch had ever executed that line.

**No LLM, ever.** The preflight curl is skipped. The body still joins, because
`in_box` / `entity_in_box` / `blocks_clear` are all anchored at `JOIN_X/Y/Z`,
which the runner floors from a settled `Pos` — but it joins with
`EMIL_HOLD_BRAIN=1` and the go file is created **nowhere**, so the brain never
starts, no episode is written and no request is made. That is what makes the
sweep a CI artifact on a box with no GPU.

- **Verdicts**: `pass` (built, nothing true at t0) · `warn` (a NON-completion
  milestone was already true — visible, not fatal) · `fail` (the world did not
  build, or the completion predicate was true, or a guard was already over its
  `max`) · `skip`. Exit code is non-zero only on `fail`.
- **Skips are not failures**: a stage whose `requires.runner`, milestone type
  or guard type names anything `taxonomy.json` marks `present:false` is
  reported `skip` with the feature names and exits 0. A stage authored ahead of
  its probe is waiting, not broken.
- **Disabled stages ARE swept.** The disabled refusal exists so a disabled
  stage can never produce a training row; a dry sweep produces none. The ~60
  scenarios authored-and-blocked behind B1/B4 are exactly the ones whose
  scaffolds have never been proven, and `enabled` rides in the report.
- **What legitimately reads 0**: loop state. `dawn` counts day wraps the poll
  loop never ran, `near` counts polls never taken, `stall` counts still-polls
  never compared, and `entity_in_box`'s score is CONSECUTIVE holding polls.
  A counter that is 0 by construction is not by itself a finding — **but the
  world question underneath it is still asked for three of the four**, and
  those three CAN fail a sweep. `dawn` and `near` carry
  `"probe": "loop_state+world"`, a different string from `"loop_state"` on
  purpose: `dawn` is asked how much dark is actually left between the stage's
  clock and the sunrise it waits for (a free pass lands in its own field,
  `free_at_t0`, and fails the sweep as `completion-free-at-t0:`), and `near` is
  asked whether the body is ALREADY inside the radius at the join point.
  `entity_in_box`'s underlying world question *is* asked too (`value` is the
  live count in the box, `need` is what makes it a predicate), because a pen
  scaffolded pre-stocked is broken in exactly the way (2) is about.
  `stall` is the only one still unasked — a guard, not a completion, and its
  world question is answerable only by standing still for `max+1` polls, which
  is a rollout and not a probe.
  `entity_absent` gets the same treatment with `need: 0`, and the strict
  reading is deliberate: a box already empty on the untouched world is
  `true_at_t0`, so a cleared-room stage whose mobs arrive after the first turn
  **fails the sweep**. That is not pedantry — the poll loop's first two polls
  land at 5 s and 10 s, and a cold first turn takes 8–15 s.
- **Report**: one `<stage_id>.json` per stage under `--dry-dir` (default
  `results/dry-<stamp>/`), schema `dry_scaffold/2` — `{verdict, reasons[],
  variants[{idx, seed, join, scaffold_cmds, companion, milestones[], guards[]}],
  enabled, site, spec_hash, all_variants, variants_in_registry, dimension,
  llm_contacted, …}`. `reasons` are kebab-slugs, never prose, so W4 aggregates
  without reading English. The full slug vocabulary:
  `completion-true-at-t0:<id>@v<idx>` / `milestone-true-at-t0:…`,
  `completion-free-at-t0:<id>@v<idx>` / `milestone-free-at-t0:…` (the weaker
  statement — the predicate is not true yet, but the world reaches it with
  nothing done), `guard-over-max-at-t0:<id>@v<idx>`,
  `variants-not-swept:<swept>/<total>` (the one slug about neither a milestone
  nor a guard), `absent-runner-feature:<name>`,
  `actor-distance-off-anchor` (an actor declares a `distance` band its
  `site_anchor` cannot reach — decided at load, no world built), and
  `scaffold-aborted`. The
  `@v<idx>` suffix becomes **`@load`** when the finding was decided at load time
  with no server built, so an aggregator that splits on `@` and expects
  `v<int>` needs to know. Every probe records `value`, `value_unit`, `target`,
  `target_unit`, `probe` (`world`, `episode`, `loop_state`, or
  `loop_state+world`), `true_at_t0` and `free_at_t0`. A run that dies partway
  still finalizes a `fail` report carrying the abort message — a sweep must
  never leave a hole that looks like a stage nobody attempted. **The schema
  string was bumped to `dry_scaffold/2` on 2026-08-02**, because `/1` had been
  written for two payloads: it grew `free_at_t0` on every milestone and
  `all_variants` / `variants_in_registry` / `dimension` / `llm_contacted` in the
  body without the version moving, so one name covered two shapes.
  `test_the_report_payload_is_frozen_to_the_schema_it_declares` now freezes
  every key set the report writes, so the next growth cannot happen in silence.
  Archived sweeps are separable without the stamp: a `/1` report whose
  `variants[].milestones[]` carry `free_at_t0` is really `/2`
  (`results/dry-v21-full`, `results/dry-v22-full`) and wants re-stamping; one
  whose milestones do not is genuinely `/1` and must keep it.
- **Variants**: **every variant, in a fresh world each, by default**
  (`DRY_ALL_VARIANTS=1`). Fresh worlds because variants may build different
  geometry and overlaying one on the next would certify a world neither of them
  is; all of them because a kit variant is a different world and a leak in
  variant 1 is as fatal as one in variant 0. `--all-variants` is therefore a
  no-op that states the default. `--variant-0-only` opts out for a fast local
  loop: it adds a `variants-not-swept:<n>/<N>` reason and floors the verdict at
  `warn` — but **`warn` exits 0**, so it is a disclosure and not a gate, and CI
  keys on the exit code. On a stage with no variants it reports `pass` (1/1
  swept is complete coverage).
- **Sides**: one side per invocation (a dry sweep has nothing to
  double-buffer). A multi-side `--sides` is truncated to its first letter with
  a notice, so a 16-way sweep does not idle half the box on locks it never uses.
- `min` guard floors are recorded but **not checked** (`min_checked: false`):
  floors are judged at the end of a rollout, and every floor is under water on
  an untouched world by definition.
- Guard `max` caps ARE checked: a stat guard already over its cap at t0 means a
  rollout that starts disqualified, which is a `fail`.
- **Pinned by** `train/tests/test_dry_scaffold_contract.py` (no server needed):
  the flags `taxonomy.json` advertises exist, the report schema string matches,
  the LLM preflight stays inside its `DRY_SCAFFOLD` guard, the go file is
  touched in exactly one place (`run_rollout`), and **every milestone and guard
  type the runner accepts has a `dry_units` case** — so §2's new probes cannot
  land with their numbers reported in unit `"unknown"`.
- **What a dry sweep does NOT exercise**, and must not be read as covering:
  `seeds` (the plan file is written for a brain that never starts),
  `chat_script` (injection is gated on a first turn there is none of),
  `STAGE_TICK_BOOST`, the poll loop, and the results-row contract. Their
  preflight validation still runs at load, so a malformed seed or an empty
  chat pool still aborts the sweep — but a green dry sweep says the world is
  buildable and the predicates are honest at t0, not that the drill runs.

## Site resolution, v1 semantics

All builds anchor at the bot's join position, pre-go (P1 — never witnessed):

| site | what v1 actually does |
|---|---|
| `flat_open` | 17×17 grass platform under the join point, 7 blocks of air cleared above; natural terrain beyond the edge |
| `arena:flat` | same, 25×25 — room to strafe and retreat |
| `arena:cover` | 33×33 platform (ranged actors spawn at 16m) + two 3-wide 2-high stone walls at 5 and 8 blocks forward in FACING-local coords — always on the line between him and a front-placed actor |
| `arena:shore` | arena:flat + stone-shelled 9×9×2 water basin cut in east of the join point; `site_anchor:"water"` actors summon at its center |
| `arena:pocket` | arena:flat + an L-shaped 3-high walled dead-end east of the join point (world-axis, so `in_box` can state its interior as join-relative offsets): screen wall at x+6, back wall x+11, south wall z+5, north wall z-2 with a 2-wide entrance gap at x+7..8; 4×6 interior at x+7..10 / z-1..+4, glowstone in the far corner. Every sightline from the open platform into the interior crosses the screen wall — the destination is structurally invisible from the loiter area |

| `farm:plot` | flat_open + a 1×5 water channel sunk FLUSH into the platform at x+2, z−6..z−2. Flush, not a pool: every neighbour at platform level is solid, so the sources do not spread, and any column within 4 blocks can be hoed into hydrated farmland. What is growing on it is stage content (`kit.scaffold`), never the site |
| `farm:pen` | arena:flat + a 7×7 oak-fence ring east of the join point (x+6..x+12, z−3..z+3) with a 2-wide entrance gap in the west wall; interior x+7..x+11 / z−2..z+2 is what an `entity_in_box` milestone names |
| `farm:pen_gap` | `farm:pen` with the whole EAST wall missing — a funnel, not an enclosure, until he builds it |
| `mine:shallow` | y=12 (the iron band): lava and water within a 33×13×33 box around his column become stone, a 3×3×2 pocket is carved with a floor under it, and he is teleported in. **Ore is never placed** — what he finds is this seed's own distribution, so no layout can be memorised. The purge is the only edit; a brain-held drop next to a lava lake is a scaffolding death, not a drill |
| `mine:deep` | the same carve at y=−52 (deepslate, the diamond band) |
| `nether:waste` | **the_nether only.** Doubled lava/water purge out to ±12, then one `fill … hollow`: an 11×7×11 netherrack shell whose 9×9×5 interior (x/z ±4, y 0..4, floor at y−1) is the pocket he stands in. The walls are what a stage puts ore into. Beyond the purge it is this seed's own nether, never placed |
| `nether:lava_shore` | `nether:waste`'s pocket as a 17×17×6 room (shell ±9, purge ±14) with a 4×5 lava pool sunk **flush** into its floor four blocks east, on its own netherrack sub-floor. A hazard to price, not a flood: every horizontal neighbour and the block under each source is solid, so it stands still (farm:plot's argument) |
| `locate:<structure>` | **overworld only.** The one site that does not build the world it stands in: it asks the server where a generated structure is and teleports to a pocket 24 blocks north-west of it, leaving the structure untouched. See the section below |

## Dimensions — `world.dimension` and the nether sites (BREADTH_PLAN B2)

```jsonc
"world": { "seed": "random", "difficulty": "peaceful",
           "dimension": "the_nether", "site": "nether:waste" }   // no time, no weather
```

`world.dimension` defaults to `"overworld"`; `"the_nether"` is real since
2026-08-02. Everything below was **measured** by `probe_dimensions.sh`, whose
verbatim rcon replies are in `results/dimensions-*/replies.tsv` — none of it is
inferred, and the six facts are quoted at the top of the dimension block in
`run_stages.sh`.

(The one-shot probes — `probe_dimensions`, `probe_structures`, `probe_probes`,
`probe_probes2`, `probe_interact_wire`, `probe_ignite`, `probe_portal`,
`probe_pre_e1` — were deleted on 2026-09-04 once their findings had landed in
the reports and the runner; read them at git tag-less commit `059c5a2` or
earlier. Only `probe_tick.sh` and `probe_mechanics.sh`, which this README and
`bot/TOOLS.md` tell you to re-run, remain.)

- **The move.** After the world reset and the bot's join, `enter_dimension()`
  runs before anything else is built, because every later fill anchors on
  `execute at <player>` and therefore inherits whatever dimension the body is
  in. It forceloads a 5×5-chunk box (a chunk nobody has visited answers *"That
  position is not loaded"*), purges lava and water twice, floors and carves a
  3×3×3 pocket, teleports, and then **checks `data get entity <p> Dimension`** —
  a tp that silently failed would let the whole site build in the overworld,
  correctly and invisibly.
- **The join point** is the vanilla 8:1 link from where he actually spawned,
  y clamped to 40..100 (below is the lava sea, above is the bedrock roof plus
  the site's own headroom). Derived from the seed, so no nether layout can be
  memorised across rollouts — `mine:*`'s "ore is never placed", one level up.
- **Which probes need the prefix.** `execute at <entity>` follows the entity's
  dimension for free, so `build_site`, `summon_actors`, the kit scaffold, the
  companion tp and `near_probe` need no change. `execute positioned … if entity`
  (`in_box`, `entity_in_box`) and `execute if block` (`blocks_clear`) do **not**
  follow and carry `in <dim>`. The second one is not cosmetic: `blocks_clear`
  counts any non-passing reply as *cleared*, so an unprefixed nether
  `blocks_clear` reports every cell broken before Emil swings once. That is
  pinned live — `nether_quartz_face_t0`'s completion is a `blocks_clear`, and
  dropping the prefix makes `--dry-scaffold` fail it with
  `completion-true-at-t0:faces_gone@v0`.
- **A dimension stage may not set `time` or `weather`.** Both the runner (at
  load) and the linter (`R7.overworld_only_world_knob`) refuse them, rather than
  sending a command that is ignored: `time set` inside the nether answers *"There
  is no default clock in dimension minecraft:the_nether"*, and `weather` is
  accepted there and applied to the overworld. Same discipline as `rcon_expect`
   — a silently-ignored world knob is a stage that lies about its own setup.
- **No `dawn` outside the overworld** (`R2.dawn_outside_overworld`, driven off
  `overworld_only` in `taxonomy.json`). This is the one the runner structurally
  cannot catch: the bare `time query day` it polls keeps answering the overworld
  sun no matter where the body is, so a nether `dawn` milestone does not fail,
  it measures a sun that dimension does not have.
- **Site and dimension must agree** (`R7.dimension_site_mismatch`): a `nether:*`
  site needs `the_nether`, and `the_nether` needs a `nether:*` site. Because
  `execute at <player>` follows the body, the wrong pairing *builds* — grass and
  water into the nether, or netherrack around his overworld body.
- **The seal is the safety, not the purge alone.** Nether lava runs seven
  blocks, so an open clearance fill is an invitation for the neighbouring lake
  to pour in over a 600 s rollout. Measured 2026-08-02 on the first version of
  `nether:waste` (an open ±8 platform behind a ±12 purge): **116 lava blocks had
  re-entered the purged box within ~3 minutes on one seed and zero on another**
   — seed-roulette, and the losing rolls would have recorded as Emil walking into
  lava. Both nether sites are now sealed shells (`fill … hollow`, one command,
  so there is no instant where the body stands inside solid rock). The purge
  stays and is still mandatory: it is what keeps a lava source from sitting one
  block behind a wall he is about to mine through.
- **Stat milestones and guards are dimension-blind** (`play_time` ticked 21→182
  with the body in the nether) and need nothing.
- **No teardown change.** Paper 26.2 keeps all three dimensions inside
  `world/dimensions/minecraft/`, so `prepare_server`'s existing `mv $data/world`
  takes the nether with it — verified with a gold-block marker that read "Test
  passed" before the reset and "Test failed" after it, at the same seed.
- **`the_end` is refused**, and deliberately: the join mechanism is proven there
  (floor+carve+tp with `end_stone`, 19 hp held for 15 s, and the `in_box` probe
  reads him) but no `end:*` site builder exists, so a stage authored for it would
  have nowhere to stand. That residue is blocker **B6** in `taxonomy.json`, split
  out of B2 the day B2 was fixed.
- **`actors` and a `companion` are refused outside the overworld**, at load and
  by name. Both have a 10–12 block minimum placement range and no nether site is
  that big, so the summon/tp lands inside the sealed shell or the rock behind
  it — and both commands still answer *"Summoned"* / *"Teleported"* while the
  body suffocates, i.e. they fail in the one way `rcon_expect` cannot see. The
  fix is a nether arena wide enough for them, not a smaller minimum.
- **Still unguarded**: a scaffold row that names ABSOLUTE coordinates instead of
  `execute at {player}` would run in the overworld. Every scaffold in the
  registry is player-anchored today; the first one that is not has to prove it.

Perfect biome matching is explicitly not a v1 goal. Stages can also carry
their own site scaffolding as `kit.scaffold` rcon rows (craft_pickaxe_t0's
pre-placed table, t2's three oak trees, the mine rungs' exposed ore and the
farm rungs' standing crop) — same brain-held window, same checked replies.
Note that `scaffold` belongs to a KIT VARIANT: variant 0 is `kit.scaffold` and
a stage with variants must repeat the geometry in each one, or that rollout
gets a different world.

## Structure siting — `locate:<structure>` (BREADTH_PLAN B3)

```jsonc
"world": { "seed": "random", "difficulty": "peaceful", "time": 1000,
           "weather": "clear", "site": "locate:desert_pyramid" }
```

Every reply this is built on was **measured** — `probe_structures.sh`'s
twelve-structure sweep (`results/structures-*/replies.txt`) plus a re-measure on
side g the same day — and the runner quotes them at the top of
`build_locate_site()`. Nothing here is inferred from the wiki.

- **The grammar is one line, and both failures are distinguishable from a hit.**
  `The nearest minecraft:desert_pyramid is at [5280, ~, -5120] (7354 blocks
  away)` is read by a sed anchored at both ends; a bad id answers *There is no
  structure with type "…"* and an out-of-range or wrong-dimension search answers
  *Could not find a structure of type "…" nearby*. That distinguishability is the
  whole licence to act on the reply — `rcon-cli` exits 0 either way.
- **The search anchors on the BODY** (`execute positioned <his x> 64 <his z> run
  locate structure …`), not on world spawn, so which instance a rollout gets is
  seed-derived. Same argument as `mine:*`'s "ore is never placed", one family up.
- **locate answers no `y`** — a literal `~` — and the x/z is the structure's
  **start chunk** origin, not its interior or its entrance. So the site scans for
  its own surface, and **any predicate an author anchors on the structure has to
  be stated generously** or it reads false while the building is right there.
- **The join point is 24 blocks north-west** of the located coordinate, and both
  halves are load-bearing. Negative, because the located coordinate is the start
  chunk's minimum corner and the bulk lies toward +x/+z. 24 and not more, because
  Emil's visibility pass is 32 blocks: a player standing there sees the building,
  so he must too, and a longer offset would be a blind search built on a channel
  the game does give a player (drill-design's perception-parity rule). **Every
  `locate:` stage states its predicates against this number**, so changing it
  re-sites all of them.
- **Nothing sleeps a guess.** `forceload add` first (a cold chunk answers *That
  position is not loaded* to a block test, and that reply IS the readiness
  signal — the site polls until it stops saying it). Measured cost: a 7×7-chunk
  box on virgin ground 7.3 km out generated in **263 ms**, so distance is not a
  scaffold cost at all when the runner teleports.
- **The carve goes THROUGH the top block** (`gy..gy+3`), then plugs any hole
  under the stand. The scan's "highest non-air" is often not ground — a desert
  cactus damages the body while the brain is still held, and grass, a dead bush
  or a snow layer make him drop a block. Taking the top layer deletes all of them
  without a block-name list to keep current, and makes the stand height
  deterministic so `JOIN_X/Y/Z` is the pocket rather than wherever he came to
  rest. The cost is a 1-deep 3×3 depression when the top block was real terrain.
- **Water is refused, not fought**, and the refusal retries the next instance.
  Filling an ocean back would deface the site and flow in again anyway (the
  nether-lava lesson in reverse), so a wet column is a rejection — and because a
  `die` inside `build_site` takes the whole batch with it, the site then
  re-searches from up to six origins in a fixed 3 km rosette. Deterministic, so a
  seed reproduces; and the offset never moves, so predicates never move. The bias
  is real and named: coastal instances get skipped.
- **The teleport uses bare integers.** A whole number in a position argument is
  centre-corrected by vanilla (`summon … -1048 74 -1912` → `[-1047.5d, 74.0d,
  -1911.5d]`), which is exactly the middle of the block `floor_i` reads back.
  Writing the centre by hand as `"$jx.5"` is right only for positive coordinates
   — measured, it anchored a −3880 pocket at −3881 and slid every join-relative
  predicate by one on negative ground.
- **Seven structures are sitable**, and the list lives in one place
  (`LOCATE_STRUCTURES` in `run_stages.sh`, which `lint_stages.py` parses):
  `mineshaft desert_pyramid jungle_pyramid stronghold village_plains
  ruined_portal buried_treasure`. All seven built and held the body on the first
  seed each was tried on. `fortress` / `bastion_remnant` / `end_city` are out
  because the site is **overworld-only** (blocker **B7**: the join height comes
  from a surface scan and the nether's finds the bedrock roof over a lava sea);
  `monument` is out because it is deep-ocean-only; `shipwreck` is out on
  measurement — 18 of 18 candidates across 3 seeds put the pocket in water.
- **What the site does NOT promise.** That the pocket is outside the structure's
  footprint (locate names a start *chunk*; a village or a mineshaft reaches past
  it, which is why the proof stage picks a compact single-piece structure), that
  the structure is reachable on foot, or that a chest is where the stage thinks.
  `mineshaft` and `stronghold` put the pocket on the **surface above** the
  structure — a site for "dig down to it", not for "walk into it". Everything
  past *he is standing safely, this close to it* is the stage's to state and
  `--dry-scaffold`'s to falsify.
- **`place structure` is not used**, and that is a measured choice rather than a
  preference. It exists and is capable, but it does no terrain adaptation, its
  footprint is spread and offset from the coordinate you name, and — the
  disqualifier — it answers `Generated structure "…"` **while writing nothing at
  all** when the terrain refuses the structure. That is a success-shaped lie
  `rcon_expect` structurally cannot catch. A stamped structure also has no
  worldgen context, so a drill on one could claim "worked a mineshaft" but never
  "found one while caving".

## Production families: mine / farm / husbandry (registry v14)

Two runner primitives ride with them, both usable by any family:

- **milestone `entity_in_box`** — `{box:[ox,oy,oz,dx,dy,dz], entity:"cow",
  need:2, target:N}`: how many animals of a kind stand inside a join-anchored
  box, counted over **consecutive** polls (the counter resets the moment the
  box empties). Vanilla has no count-entities command, so the probe uses
  `execute store result score … if entity @e[…]`, whose stored value IS the
  match count, against a scratch `sbox` objective created per rollout.
  Consecutive is what makes it a predicate about a *pen* rather than about a
  cow that happened to walk past.
- **guard floors (`min`)** — the mirror disqualifier. `max` asks "did the
  trajectory cost too much"; `min` asks "did it ever do the thing that makes it
  worth imitating" (come back with ore, breed instead of butcher). Floors are
  judged **only at the end** — a counter under its floor mid-run is a rollout in
  progress, not a failed one — and only `stat` and `item_lost` guards may carry
  one.

## The six predicates of BREADTH_PLAN §2 (registry v20)

The last runner extension of Phase 2: five milestone types and one guard type,
landed together. Every one is a world-truth predicate checked from outside by
rcon, and none of them is a state counter. **`entity_absent` and `dimension_is`
are the ones to reach for first** — between them they retire the whole "survive
N polls" class of design that §6 refuses to ship and that `combat_retreat` and
`combat_drowned` are still stuck on (both complete on
`minecraft.custom:minecraft.play_time >= 2400` today).

Three of the plan's own sketched mechanisms were **refuted by measurement**
before any of this was written (`probe_probes.sh`, `probe_probes2.sh`, side g,
2026-08-02; replies under `results/probes-*` and `results/probes2-*`):

- **`fill … replace` cannot count without mutating.** A self-fill answers *"No
  blocks were filled"* — `Level.setBlock` returns false for an identical state
  and `FillCommand` counts only placed blocks — so the only counting version is
  one that writes a *different* block, and `FillCommand` runs
  `Clearable.tryClear` on every block entity in the box before it even tries. A
  predicate may not rearrange the drill it is measuring. `block_count` scans.
- **`advancement query` does not exist.** *"Incorrect argument for command"*.
  Vanilla has `grant` and `revoke` only, and both mutate; the read is the
  selector option.
- **rcon-cli concatenates its arguments into ONE command**, so there is no
  batching: three `execute if block`s in one invocation came back as one
  malformed command. Every scan is therefore priced at **48 ms per cell**
  (1/8/16/27/64 cells measured at 59/368/786/1322/3079 ms), which is why
  `block_at` and `block_count` are the only two predicates in the registry
  carrying a hard size cap.

| type | shape | what it answers |
|---|---|---|
| `block_at` (milestone) | `{block:"minecraft:obsidian", cells:[[x,y,z], [x,y,z,"#minecraft:doors"]], target:N}` | how many named join-relative cells DO hold that block or tag. **Max 32 cells.** |
| `block_count` (milestone) | `{box:[ox,oy,oz,dx,dy,dz], block:"minecraft:obsidian", target:N}` | how many blocks in a join-anchored box match. **Max 64 cells.** |
| `dimension_is` (milestone) | `{dimension:"the_nether"}` | the body is standing in that dimension |
| `entity_absent` (milestone) | `{box:[ox,oy,oz,dx,dy,dz], entity:"zombie", target:N}` | zero of that kind in the box, for N **consecutive** polls |
| `advancement` (milestone) | `{advancement:"minecraft:nether/root", target:1}` | vanilla granted it |
| `item_lost` (guard) | `{type:"item_lost", item:"bucket", min:N}` | the item shows up in the record — used or recovered |

- **`block_at` is `blocks_clear`'s missing sibling, at the OPPOSITE polarity,**
  and that is the important sentence. `blocks_clear` counts every *non*-passing
  reply as cleared, so a reply it did not anticipate (*"That position is not
  loaded"*) reads as progress; `block_at` counts only `Test passed` as present,
  so a surprise can delay a real completion but can never mint a false one. It
  is the honest predicate for *the frame is complete*, *the bed is placed*, *the
  door is hung* — a placement drill that measures the **placement** rather than
  the crafting. One milestone carries a whole frame: `cells` is a list of
  (position, block-or-tag) pairs, each cell either naming its own block as a
  fourth element or inheriting the milestone-level `block`. No `[block=state]`
  syntax — the state grammar spends the commas the spec is flattened with.
- **`block_count`'s box is spans, not extents.** The last three numbers are
  CELL COUNTS (each ≥ 1) from the origin, unlike `in_box`/`entity_in_box`,
  whose last three are selector extents. Volume × 48 ms is the poll cost, hence
  the 64-cell cap: the biggest single probe the loop has, at ~3.1 s of a 5 s
  poll.
- **`dimension_is` uses the form `probe_dimensions.sh` measured**, not the one
  §2 sketched: `data get entity <p> Dimension` → *`Emil has the following entity
  data: "minecraft:overworld"`*, matched on the **quoted** name. Both obvious
  alternatives are traps that probe caught — `@a[dimension=…]` does not exist on
  this generation, and `execute in <dim> if entity @a[name=…]` passes in BOTH
  dimensions because an unpositioned selector is not dimension-scoped. The
  runner **refuses** a `dimension_is` that names `world.dimension`: a predicate
  true before he acts is not a predicate. `the_end` is legal as a *destination*
  even though `world.dimension` refuses it (B6) — walking into a dimension the
  runner cannot build a site in is exactly the drill.
- **`entity_absent` is `entity_in_box` mirrored**, consecutive polls included
  and for the mirrored reason: one poll that finds the box empty is a mob behind
  a corner of it, not a cleared room. It shares `box_count` and the `sbox`
  scratch objective. It depends on one thing `entity_in_box` never had to care
  about, and it was measured: `execute store result` **does** run when the
  condition matches nothing (a scratch pre-set to 7 and to 9 read back 0 both
  times), so a zero reads as zero rather than inheriting the last nonzero poll.
  **It is incompatible with `actors_when: after_first_turn`** — the sweep found
  that, not the author: with warm-start actors the box is empty on the untouched
  world, `--dry-scaffold` fails the stage `completion-true-at-t0`, and at rollout
  time the polls at 5 s and 10 s would run before a cold first turn finished.
  Every `entity_absent` stage pays the cold-start cost and summons `pre_go`.
- **`advancement` is the cheapest world truth there is**, and name-scoped
  (`@a[name=<p>,advancements={<id>=true}]`) so a companion standing in the same
  world cannot complete the drill. **Its runtime blind spot is real and nothing
  downstream catches it**: an id the server does not know answers `Test failed`
  rather than an error, and no rcon validates an id without a player online and
  without granting it — so at rollout time a typo and an unearned advancement
  are the same answer, and `--dry-scaffold`, whose whole question is whether a
  predicate reads false at t0, cannot tell them apart either. **Both halves have
  therefore moved to lint time**, and this paragraph's earlier claim that "there
  is no advancement dump in `data/mc/`" was wrong: the jar ships all 1688 as
  ordinary datapack files. `lint_stages.py` now checks (a) the shape, (b) the
  namespace, (c) the whole id against `data/mc/advancements.json`, and (d)
  whether the stage's OWN starting state already grants it — a
  `changed_dimension` criterion naming the stage's `world.dimension` (the runner
  enters it before the go signal), or an `inventory_changed` criterion whose
  items the kit hands him. Criteria the linter cannot decide (locations, kills,
  breeding, item *tags*) are left alone, so past those four it is still on the
  author.
- **`item_lost` is a floor on a picked_up/used PAIR derived from one item
  name**, so the two criteria cannot drift and there is exactly one name to get
  wrong: `minecraft.picked_up:minecraft.<item>` + `minecraft.used:minecraft.<item>`
  ≥ `min`. The case is *he did not lose the water bucket in the lava* — if it
  went in, neither counter moved. The pair is what keeps it safe for the marquee
  cast drill: a bucket emptied to place water is consumed **on purpose**, and
  `used` is what makes that legible, so a guard meant to catch *losing* the item
  does not trip on *using* it. It is a floor like every other floor — judged
  only at the end of the rollout — and it is **floor-only**: a `max` is refused,
  because a cap on "picked up or used" would disqualify the trajectory for
  succeeding. What it cannot see: *which* loss happened (lava, a chest, a
  despawn and never-carried all read identical); a loss **after** the floor is
  met (criteria only grow, so used-then-dropped still passes — it is a statement
  about the rollout, not about the end state); *which instance* (a second bucket
  picked up elsewhere counts the same); and a death, which is the death guard's
  job.

**The four proof stages** (`hut_door_t0` block_at · `arena_clear_t0`
entity_absent · `portal_step_t0` dimension_is + advancement · `portal_cast_t0`
block_count + item_lost) are `--dry-scaffold` verified and nothing more. No
rollout has ever played one, so every target, budget and floor in them is
provisional in the v10 sense and `par_turns` stays null.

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
- **What a batch is** (the grouping key, fixed 2026-08-02 B5, refined
  2026-08-03 — SPEC_HASH_DECISION.md §5): selection groups a stage's rollout
  rows by `spec_key`, the BEHAVIORAL sha256 of the stage object — the
  descriptive denylist (`title, comment, tags, capability, ladder, requires,
  lanes_max, budgets.par_turns, budgets.calibrated_from`) removed and
  `criteria_set` references expanded inline, `train/stages/spec_key.jq` being
  the single statement of the algorithm. `spec_hash` (the whole object,
  verbatim) stays on every row as full-object PROVENANCE, and
  `registry_version` likewise: a comment edit, a lanes_max change or a
  par_turns calibration mints a new spec_hash but the same spec_key, so the
  batch keeps accumulating; a milestone, kit, world or referenced
  criteria_sets edit changes spec_key and correctly orphans it. Rows of one
  stage spanning two `spec_key` values still fail the build with
  `DrillSelectionError` — a changed behavioral spec is a changed drill, and
  turns-to-outcome across it ranks two different tasks. Pre-spec_key rows
  resolve through the generated `train/stages/spec_key_backfill.json`
  (committed registries only; regenerate with `gen_spec_key_backfill.py`);
  rows whose spec_hash no committed registry reproduces stay excluded,
  counted as `no_spec_key`. To stop that class growing, the runner refuses a
  real batch while stages.json is dirty in git unless
  `STAGE_ALLOW_DIRTY_REGISTRY=1`, and then stamps `registry_dirty: true` on
  every row. The per-stage MANIFEST block carries `spec_key` plus
  `spec_hashes` and `registry_versions`, the sorted SETs the population spans
  (sets, not the first one seen: mixing must be legible).
- **Combat engine**: `bot/src/combat.rs` behind `EMIL_COMBAT_ENGINE=1`
  (default off; the runner exports it for family=combat stages). Both `hit`
  and `hunt` on a hostile route into it — hunt is the model's natural engage
  verb for a target beyond reach, and engagements are attributed to the verb
  the model actually called. Threat doctrine (2026-07-30): a closing hostile
  wakes a plan-lane turn, the defensive reflex's first swing wakes the brain
  too — the reflex holds the line, it never silently resolves fights, and
  reflex kills never train.

## Focus family: seeds + tick boost (registry v9/v10, DOJO_PLAN.md)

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
  (2s polls while boosted). focus-family only, ceiling 20. The probe is a
  hard precondition: `./train/stages/probe_tick.sh --rate <20×N>` writes
  `results/tick_probe_ok.json` on ALL PASS, and run_stages.sh refuses a
  boost without that stamp, with a stamp older than 24h, or with a stamp
  whose `boost_max` (probed rate / 20) doesn't cover the requested N —
  `tick rate` is sent best-effort, so an unprobed server generation would
  silently run a "boosted" batch at 20 tps. Note the result in the boosting
  stage's registry comment too. `tick_boost`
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
