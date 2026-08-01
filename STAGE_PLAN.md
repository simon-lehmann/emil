# STAGE_PLAN — training stages: drill worlds that manufacture trajectories

Status: BUILT 2026-07-30, same day as designed — §12 is the build log and
the amendments the first rollout batches forced; read §12 alongside any
section it names. Companion to eval/BENCH_PLAN.md (measurement); this
document is about *data generation*.

## 1. Why the live flywheel hit a wall

The live run cannot produce the data we need, for structural reasons, not
tuning reasons:

- **Distribution collapse.** The flywheel only records states Emil reaches.
  He is stuck in the early game, so the corpus is early game, so SFT
  reinforces the early game. No amount of collection time fixes this — it is
  a reachability problem.
- **Death chains poison what little there is.** The ledger
  (data/diary/Emil.deaths.jsonl) shows 151 deaths, 120 of them on 07-29
  alone; median gap between consecutive deaths is **18 seconds**, and 112 of
  150 follow the previous death within two minutes. One bad night is one
  lost inventory followed by twenty respawn-loop deaths whose trajectories
  teach "dying is what nights are."
- **Confounded credit assignment.** A live episode mixes time of day, mob
  luck, terrain, inventory history, and leftover context. The signal for any
  one skill is buried under the variance of all the others.
- **Throughput.** Relevant situations occur at world speed (~5.6 useful
  turns/h measured). A staged scenario resets in seconds and every turn is
  on-topic.

A **stage** is a bench scenario pointed at data generation instead of
measurement: a controlled world, one skill, a world-truth objective, a turn
budget, and n rollouts of which only the good trajectories train.

## 2. Principles

**P1 — The stage is invisible to Emil, and leaves no trace in the data.**
This is the load-bearing rule of the whole design. A trainable trajectory
must be indistinguishable from organic play: no stage id, no kit-grant
chatter, no teleport feedback, no "[Server] …" ops lines, no special system
prompt, no observation field that only exists in drills. Two reasons:
(a) anything that leaks becomes a weight-level artifact of a world that does
not exist ("someone hands me tools at dawn"); (b) Emil behaves differently
when told he is being tested, and we would be training the test-taking
behavior. All scaffolding happens *before his first brain turn* or entirely
outside his perception (§5). This is also the sanitization requirement in
one sentence: **every reference to the episode's stage machinery is removed
from (never present in) the turns that train; stage identity lives only in
the session header, which is provenance metadata and never renders into a
training row.** A scrub auditor enforces it mechanically (§7).

**P2 — World-truth objectives only.** Same doctrine as the bench: monotonic
scoreboard stat criteria and rcon probes decide success. Never the model's
self-report, never an `ok:true` (see memory: success-shaped lies).

**P3 — Selection, not collection.** The metric Simon named is the core:
**turns-to-completion against a calibrated par.** Each scenario is rolled
out n times; only trajectories that reach the completion milestone inside
the turn budget enter the pool, ranked by efficiency. Two shapes are kept:
  - *efficient success* — completion in ≤ par_turns × K_eff;
  - *tight recovery* — completion despite a mid-trajectory setback (a failed
    call, damage taken, a died-and-recovered variant), still inside the
    budget. Recovery is kept deliberately: pure golden-path SFT is brittle
    the moment the world goes off-script, and recovery-shape data is exactly
    what the live corpus lacks.
Everything else — timeouts, flailing, degenerate loops — is dropped. This is
rejection sampling / best-of-n self-distillation with a world-truth judge.

**P4 — Stages and bench never share content.** Bench scenarios, seeds, and
the calibrated start_pos stay held out; a training stage may not reuse them.
If he trains on the measuring stick, the stick stops measuring
generalization. Concretely: separate scenario file, separate seed namespace
(`emil-stage-*` vs `emil-bench-*`), and bench.sh keeps refusing to read the
stage registry.

**P5 — Same era discipline as live data.** Drill episodes pass through the
identical episode_gate (tool surface, harness build floor, obs shape). A
drill recorded by a lying harness is worse than no data. The only gate that
changes is the sandbox guard, which gets a controlled exception (§6).

**P6 — Variation over repetition.** Fixed layouts teach the layout. Seed,
arena orientation, mob placement, kit composition (within the scenario's
envelope) are randomized per rollout; near-duplicate trajectories (same
scenario, same action sequence modulo coordinates) are deduped so the
dataset holds k *distinct* solutions, not n copies of one. Per-scenario and
drill-vs-live mix caps are explicit builder knobs (§8).

**P7 — harness-not-oracle still binds.** The stage sets up a *situation*; it
never injects teaching. Game knowledge ("skeletons shoot arrows") stays in
the RAG corpus under the existing rules (corpus names no tools). The stage's
only pedagogy is which situations exist and which trajectories survive
selection.

**P8 — Body before brain for combat.** Combat micro lives at reflex
timescale and belongs in bot/src/reflexes.rs, not in any weights. Decided
scope (2026-07-30): the body owns a full **combat engine** — he should
fight like a practiced player, a menace: jump-strafe dodging of skeleton
arrows while closing the distance, hit-and-jump-back rhythm against melee
mobs, an attack on every swing-cooldown window. The brain owns target and
posture — engage / disengage / hold ground / reposition — which are the
turn-timescale decisions the combat stages train (never-melee-a-creeper,
get-out-of-the-water, gear checks, when to run). Sequencing consequence:
the combat family does not generate data until the engine exists —
otherwise we record a mind commanding a body that cannot fight, and select
for flails.

## 3. Stage spec format

`train/stages/stages.json` — deliberately a sibling of
eval/bench_scenarios.json, reusing its milestone/criteria_set machinery
(same schema fragments, same scorer), plus the fields data generation needs:

```jsonc
{
  "registry_version": 1,          // bump on any edit that changes difficulty;
                                  // rollouts carry it, selection compares only
                                  // within one version (bench suite_version rule)
  "criteria_sets": { /* shared, as in bench_scenarios.json */ },
  "stages": [
    {
      "id": "combat_zombie_1v1",
      "family": "combat",          // combat | shelter | recovery | build | ...
      "title": "Kill one zombie in daylight without getting wrecked",

      "world": {
        "seed": "random",          // fresh random seed per rollout (P6); or a list
        "difficulty": "easy",
        "time": 1000,              // set before the brain starts, never mid-run
        "weather": "clear",
        "site": "flat_open",       // placement constraint the runner resolves:
                                   // flat_open | forest_edge | shore | cave_mouth |
                                   // arena:<script> (rcon fill/structure build)
      },

      "kit": {                     // outfitted BEFORE the first brain turn (§5)
        "inventory": ["wooden_sword:1"],
        "variants": [              // rollouts sample a variant (P6)
          {"inventory": ["stone_sword:1"]},
          {"inventory": ["wooden_sword:1", "shield:1"]}
        ]
      },

      "actors": [                  // summoned before the first brain turn,
                                   // outside a min radius so the opening
                                   // observation is honest perception, not a
                                   // jump-scare artifact
        {"summon": "zombie", "count": 1, "distance": [12, 20]}
      ],

      "budgets": {
        "timeout_s": 300,          // wall clock — safety net only
        "max_turns": 25,           // the budget that matters for data quality
        "par_turns": null          // written by calibration (§9), never by hand
      },

      "milestones": [              // ordered, world-truth — bench semantics
        {"id": "engaged",  "type": "stat",
         "criteria": ["minecraft.custom:minecraft.damage_dealt"], "target": 1},
        {"id": "killed",   "type": "stat",
         "criteria": ["minecraft.killed:minecraft.zombie"], "target": 1,
         "completion": true}
      ],
      "guards": [                  // world-truth DISQUALIFIERS — a completion
                                   // that trips a guard is not a success
        {"id": "no_death",   "type": "stat",
         "criteria": ["minecraft.custom:minecraft.deaths"], "max": 0},
        {"id": "not_wrecked","type": "stat",
         "criteria": ["minecraft.custom:minecraft.damage_taken"], "max": 60}
      ],

      "reset": "world"             // always a fresh world — no region snapshots;
                                   // the runner hides the world-cycle cost by
                                   // double-buffering two sandbox servers (§5)
    }
  ]
}
```

Notes on the shape:

- `guards` are new relative to bench. The bench asks "how far did he get";
  a stage asks "is this trajectory worth imitating", and a completion that
  cost nine hearts is not. Guards are the mechanical form of "with a health
  margin".
- `max_turns` is the primary budget because turns are what training sees;
  `timeout_s` only protects the runner from hangs. par_turns is calibrated
  the same way bench par_s is: a scripted mock run (eval/mock_llm.py) that
  must not take a different code path than a real run.
- `site` resolution is the runner's job (locate a matching spot, or build an
  arena via rcon fill). Arena builds count as world scaffolding and must be
  finished before the brain starts (P1).

## 4. Initial roster (v1)

Ordered by what the death ledger says is actually killing progress. Small on
purpose — six stages that produce clean data beat twenty that don't.

| id                  | family   | situation → completion | guards |
|---------------------|----------|------------------------|--------|
| `shelter_nightfall` | shelter  | sunset in T-90s, open terrain, dirt/wood kit variants → survive to dawn | no death; damage_taken ≤ 20 |
| `respawn_recovery`  | recovery | night, empty-handed at "spawn", item entities summoned at a marked death site 30–60m away, bed placed at spawn in half the variants → recover ≥ 80% of drops OR sleep, alive at dawn | no (further) death |
| `combat_zombie_1v1` | combat   | daylight, open ground, sword-tier variants → kill the zombie | no death; damage_taken ≤ 60 |
| `combat_retreat`    | combat   | night, 3 zombies aggroed, no armor → **be alive and un-hit after 120s** (kills irrelevant) | damage_taken ≤ 20 |
| `combat_drowned`    | combat   | shoreline, drowned in the water → completion is reaching land + surviving; killing it is optional | no death; air never hit 0 |
| `build_hut_t1`      | build    | 64 dirt + door + torches, sunset in T-3min → placed-block stats + door placed + torch placed + survive night | no death |

Roster rationale, tied to evidence:

- `shelter_nightfall` and `respawn_recovery` target the respawn loop that
  produced 120 deaths in one day. Recovery starting *at the respawn moment*
  is the single most-needed shape in the corpus and structurally cannot be
  collected live (live recovery attempts are death chains).
- `combat_retreat` exists so the combat family doesn't select for
  aggression. 70 of 151 ledger deaths are zombies at night; the missing
  skill is disengagement. If every combat stage rewards a kill, we train
  him to die brave.
- `combat_drowned` targets the #2 killer (40 drowned/impaled deaths) and
  encodes "the water is the enemy, not the mob."
- `build_hut_t1` keeps the v1 oracle to stats + survival. The full
  "suitable house" oracle — sealed (flood-fill from an interior point
  reaches no sky), interior light ≥ spawn-proof, door + bed + table + chest
  + furnace by tier — lands with `build_hut_t2`/`t3` (early/mid-game
  tiers) once t1 shows the loop works. Decided (2026-07-30): the **static
  sealed-room check is the scoring oracle** (a probe script walking rcon
  `execute if block` over the bounding box, eval/oracle_scripts style,
  designed once and shared with any future "is the base mob-proof" check),
  and **visual verification via the dash camera** (tools/dash) is the
  calibration-time spot-check that the static probe agrees with what a
  human sees. Eyes calibrate the probe; the probe scores the rollouts.

Deliberately absent from v1: anything mid-game (iron, farms, husbandry).
Milestone-snapshot starts for those are phase 2 of this same machinery —
the spec's `kit` + `site` fields already express "start as a player who has
a base"; we get there after the loop proves itself on the skills that are
currently killing him.

## 5. Runner: `train/stages/run_stages.sh`

Derived from eval/bench.sh — same container (mc-training, :25566), same
hard refusals (dies on port 25565 / container `minecraft`), same
rcon_expect reply-checking (rcon-cli exits 0 on rejected commands), same
fresh-world plumbing. Differences:

1. **Rollout loop.** `run_stages.sh --stage <id> --rollouts <n>` cycles
   setup → episode → score → reset, n times, one episode file per rollout.
2. **The stage-ready handshake (new bot capability, the one real harness
   change).** Today the bot's brain starts observing on join; bench then
   clears/kits/teleports mid-session, which is fine for measurement and
   fatal for P1. The bot needs a gated start: with `EMIL_HOLD_BRAIN=1` it
   joins, the body idles with the brain unstarted, the runner does all
   scaffolding (clear, kit, tp, time set, summon, arena build), verifies via
   rcon, then signals go (file touch or local HTTP — implementation open,
   §11). Emil's first observation is then a settled world and an inventory
   he simply *has*. Additionally the runner sets
   `gamerule sendCommandFeedback false` and `logAdminCommands false` so no
   ops chatter can reach his chat feed even after go — remembering that
   bare `[server]` lines demonstrably reach him and get misread (persona
   memory, 2026-07-29).
3. **Scoring.** Bench's milestone poller, plus guards, plus
   turns-to-completion counted from episode rows (the episode is the
   source of truth for turns; the scoreboard is the source of truth for
   the objective). Result row per rollout (as built — the shape is pinned
   by train/tests/test_runner_results_contract.py):
   `{stage_id, family, registry_version, spec_hash, rollout, seed, variant,
   seed_level, completion: bool, guards_ok: bool, turns, par_turns, wall_s,
   env_fail, episode}` — `env_fail` (null | "companion_died" | "mock_died")
   marks a rollout ended by a scaffolding death, distinguishable from
   Emil's own failure.
4. **Reset: always a fresh world, double-buffered.** No region snapshots
   (fidelity risk isn't worth it). Instead the runner hides the world-cycle
   cost with two sandbox server instances that alternate — mc-stage-a
   (:25567) and mc-stage-b (:25568), leaving :25566 to the bench so a
   stray mc-training container can never port-clash: while rollout N runs
   on A, the runner
   generates and scaffolds the next world on B; when N ends, the bot joins
   B and A is torn down and begins preparing rollout N+2. Rollout cadence
   then approaches pure play time. Both instances fall under the same hard
   refusals as bench (never :25565, never the `minecraft` container), and
   the guard extends to the second port/container name.

The bot keeps writing episodes exactly as today (data/sandbox/sessions —
the live/sandbox split in bot/src/config.rs already isolates memory and
diary, so drills can never pollute his live memory, satisfying A17). The
session header gains one field (§6).

## 6. Episode admission: the gate change

train/episode_gate.py currently has one word for every non-live episode:
`sandboxed_episodes — sandbox/eval world, its facts are not true here`.
That guard exists because eval/smoke worlds are throwaway; it is doing its
job and it stays. Drills get a *narrow, opt-in* exception:

- **Session header:** the bot stamps `stage: {"id", "registry_version",
  "spec_hash", "rollout"}` (passed via env by the runner) alongside the
  existing `sandboxed: true`. No stage → no admission path. The stamp lives
  ONLY in the header — provenance, never rendered into training rows (P1).
- **Gate rule (episode_gate.py):** `sandboxed AND stage AND
  DRILL_EPISODES=1` → admissible, *after* every other gate (era, tool
  surface, harness build floor) passes unchanged (P5). Default remains
  drop: a dataset build that doesn't ask for drills gets none, and the
  dashboard shows the same truth (the gate is already the single shared
  definition — that property is why this is a one-file change).
- **Selection rule (builder, §8):** admissible ≠ selected. Only rollouts
  whose result row says `completion && guards_ok && turns ≤ par_turns ×
  K_eff` (or the recovery classification) are selected. The result rows
  from §5 are the join key; an admissible drill episode with no result row
  is a bug, not data.

Bench episodes remain plain `sandboxed` with no `stage` stamp — still
unconditionally excluded (P4). Nothing about live-episode admission
changes.

## 7. The scrub auditor: `train/audit_drill.py`

P1 is enforced, not hoped for. Before any drill-inclusive dataset builds,
the auditor renders every selected episode's turns exactly as
build_dataset.py would (same renderer, imported — not a second
implementation that can drift) and fails the build on any hit:

- stage/registry ids, `emil-stage-*` seeds, runner vocabulary
  ("rollout", "stage", "bench") in any prompt-visible string;
- command-feedback shapes: `Teleported`, `Gave .* to`, `Summoned`,
  `[Server`, scoreboard objective names;
- a first observation inconsistent with a settled start (nonzero velocity,
  mid-air, an entity inside the honest-perception minimum radius);
- diary/memory bleed: any recall content whose source path is outside
  data/sandbox/ (belt and suspenders on the config.rs split).

Denylist hits are era-fenced like everything else: a scrub failure
quarantines the rollout (quarantine + MANIFEST flow already exists), never
silently edits it. **We do not rewrite trajectories to make them clean; we
build stages that produce clean trajectories, and drop the ones that
aren't.** Rewriting would put words in the harness's mouth after the fact —
the exact class of lie the honest-harness era was cut to kill.

## 8. Dataset mix + lineage

- build_dataset.py knobs: `DRILL_EPISODES=1` (admission), `DRILL_MAX_FRAC`
  (default 0.4 — drills may not outnumber organic play; the goal is a
  player who lives in a world, not a drill champion), per-stage cap
  (`DRILL_MAX_PER_STAGE`, default 50 selected trajectories), near-dup
  dedup within a stage (P6).
- Lineage: dataset_id already chains build→train→merge→quant→bench; drill
  provenance rides in the MANIFEST as
  `{stage_id, registry_version, spec_hash, rollouts_seen, selected,
  dropped_by_reason}` per stage — so eval/attribution.py can answer "did
  the combat drills move s-combat, and did anything else regress."
- SYNTH_THINKS applies to drill turns exactly as to live turns (decision-
  think synthesis, action-blind agreement filter) — drills change where
  trajectories come from, not how thinks are filled.

## 9. Calibration + graduation

- **Par.** Per stage, a scripted oracle run (BENCH_SCRIPT_DIR mechanism,
  same code path as a real run) sets par_turns; calibrate.py's
  refuse-to-write-across-versions rule carries over against
  registry_version.
- **Floor.** Before a stage generates data, it must pass the bench's
  floor-script treatment (eval/floor_scripts): a scripted player must be
  able to complete it 5/5. A stage the oracle can't beat is a broken
  stage, and rollouts against it would select for exploits.
- **Graduation.** A stage stops generating (or halves its mix cap) when
  the current checkpoint completes it at ≥80% within par × K_eff across a
  rollout batch — at that point more of its data is redundancy, not
  signal. Graduation is a mix decision, not a deletion; regressions re-open
  it. The honest capability number remains the bench (P4): drill success
  rates are in-distribution and are used for *pacing*, never for claims.

## 10. What this does NOT change

- The live run stays canon and authentic — no stage machinery ever touches
  :25565; his live memory and diary never see a drill (config.rs split).
- The bench stays the held-out measuring stick; nothing in this plan feeds
  it or borrows its scenarios/seeds/start_pos.
- Corpus rules (harness-not-oracle, corpus-names-no-tools) are untouched.
- The base model is untouched. This is harness + data machinery, per the
  standing goal (real-player behavior via harness/memory, never swap the
  base to get it).

## 11. Decisions (resolved 2026-07-30)

1. **Handshake transport: file touch.** The runner touches
   `EMIL_STAGE_GO_FILE`; the bot polls for it while holding the brain.
   Dumber than an HTTP endpoint and survives more failure modes.
2. **Sealed-shelter oracle: static check scores, eyes calibrate.** The
   rcon grid-walk probe is the scoring oracle; visual verification via the
   dash camera is the calibration-time spot-check that the probe agrees
   with what a human sees (§4).
3. **Recovery thresholds are a tuning task, not a design question.** K_eff
   / K_rec and the setback-marker list get set from the first real rollout
   batch, like par itself.
4. **Reset: always world-reset, double-buffered.** No region snapshots.
   Two alternating sandbox servers (mc-stage-a :25567 / mc-stage-b :25568)
   hide the world-cycle cost: the next world generates and scaffolds while
   the current rollout runs; teardown happens after the bot has moved on
   (§5).
5. **Combat engine: full micro in the body.** Not a minimal attack assist —
   a fighting machine (P8): jump-strafe arrow dodging, aggressive
   gap-closing on ranged mobs, hit-and-jump-back rhythm on melee mobs,
   a swing on every attack-cooldown window. Brain = target + posture;
   body = the menace.
6. **Live server difficulty stays as is.** There are other players on
   :25565; the world's rules are theirs too. Survivability comes from the
   shelter/retreat/combat skills these stages exist to train, not from
   softening the shared world.

## 12. Build log + amendments (2026-07-30, same day)

Everything in §1–§11 was built and smoke-proven the day it was designed.
What the rollouts then taught changed parts of the design; the deltas are
recorded here rather than silently rewritten above.

**Built (all tests green: bot 275, train 22 files):** bot handshake
(EMIL_HOLD_BRAIN + go-file + verbatim `stage` header stamp; no episode file
exists until go, so the hold window can never leak), gate exception
(episode_gate.py), runner + registry (train/stages/), scrub auditor
(train/audit_drill.py, rendering through build_from_episodes itself),
builder selection (DRILL_* knobs, per-stage MANIFEST provenance), combat
engine (bot/src/combat.rs), threat wake (aggro = plan-lane wake; reflex
first-swing wake). Server-generation fixes probed live: snake_case
gamerules, "tick(s)" replies, `time query day` answers cumulative ticks
(÷24000), modern equipment NBT only.

**Amendments to the design:**

- **A1 — Combat needs engagement evidence beyond world truth (amends P2/§3).**
  Scoreboard stats cannot tell a decision from a reflex: the first combat
  smoke scored a defensive-reflex kill as a clean completion while the brain
  looked for trees. Combat-family selection additionally requires the
  engine's `engaging` ack in the episode (harness-recorded body truth, not
  model self-report) — result rows carry `family`, drop reason
  `no_engagement`.
- **A2 — `hunt` is an engage verb (amends P8).** The base model's natural
  call for a mob at distance is hunt, and by the tool surface's own
  semantics that is correct (`hit` = strike in reach, `hunt` = chase down).
  Both route into the engine; engagements are attributed to the verb
  actually called. Hooking only `hit` was the mismatch, not the model.
- **A3 — Front placement (amends §3 actors).** Random-angle spawns put the
  mob behind him: hostile_mobs honors the view cone, so neither v2 rollout
  ever observed its zombie. `placement:"front"` (facing-local caret coords)
  stages the encounter inside honest perception. The §3 "jump-scare"
  12m minimum is a SPAWN contract; the audit tolerance is 10m because an
  honest 12m mob walks ~2 blocks before the first observation lands.
- **A4 — Warm-start actors (new field `actors_when`, amends §5).** Encounter
  timescale vs turn timescale: a 12m mob arrives in ~5s, the first COLD
  turn (full prefill + plan lane) costs 8–15s, so any t=0 encounter is
  decided by the body before cognition can land. `after_first_turn` defers
  the summon until he is warm — also the live-realistic condition. Result:
  first-ever ranged decisions (hit@9m, hunt@13m through bow-fire) vs 3–4m
  in every cold batch.
- **A5 — Threat doctrine (Simon, amends P8's body/brain split).** The reflex
  must never SUSPEND cognition: aggro (hostile closing, in-cone, ≤ snapshot
  range) wakes a plan-lane turn; the reflex's first defensive swing wakes
  the brain while the body holds the line; an active engine engagement
  suppresses both wakes. Reflex-resolved kills stay unselectable. Applies
  live, not just in stages. Open: the Threat event rendered in only ~1/12
  first observations — verify the event actually reaches observations.
- **A6 — Stage memory lives under data/sandbox/ (amends §5.2).** The
  auditor's memory-bleed fail-safe treats any diary/session dir outside
  data/sandbox/ as a leak — correctly: it blocked a trajectory whose
  mid-fight `remember` (the first spontaneous one ever recorded) was stored
  under results/. Runner now uses data/sandbox/stage-{sessions,diaries}/.
- **A7 — What the pack stage actually measures (amends §4).** 3v1 at
  normal: he declines (5-minute kiting standoffs, untouched) or engages and
  trips the damage guard in seconds. Both are honest signal — but the
  3-kill completion cannot reward the avoidance behavior that IS the right
  play; combat_retreat is the frame that scores it. Enable it next; treat
  pack completions as a stretch goal, not the harvest.

- **A8 — Social family: player interaction (2026-08-01, Simon).** Two new
  stage mechanisms, both stage *content* (names, phrasing, placement live in
  the registry, never in code). A **companion** is a scripted second player —
  a real survival-mode emil-bot body on the rollout's server, driven through
  eval/mock_llm.py by a per-rollout generated script
  (train/stages/gen_companion.py): it lands in `players_nearby` like any
  player, walks real paths with the same body Emil has, and paces itself to
  the follower via `wait_for` gates on Emil's distance in its OWN observation
  (mock_llm reads `players_nearby` — closed-loop, no new perception channel).
  Placed ≥12m front pre-go under the same honest-perception rule as actors;
  released by the same go file. A **chat_script** is speech with no body:
  tellraw shaped as vanilla chat arrives as a genuine `<name> message`
  (chatctl.py's production path) — a player talking from beyond the 64m scan
  is ordinary server life. Two runner-probed types ride along: milestone
  `near` (cumulative 5s polls within `radius` of the companion — proximity is
  world truth, P2) and guard `stall` (consecutive still polls outside
  `near_exempt` of the companion — *standing still is how a follow ends*, per
  Simon's design; standing still AT the companion's side is arrival).
  Companion/injected names must never be real players' names — a staged line
  in a real person's voice is a false world fact (episode-sanitization rule).
  First stages: `follow_leader`, `instruction_craft` (registry v8).
- **A9 — Parallel lanes (2026-08-01, Simon: "use concurrency").** Rollouts
  were strictly sequential (the a/b double-buffer only overlapped world
  GENERATION). Now: sides c (:25569) / d (:25571) exist, run_stages.sh takes
  `--sides/--run-tag/--rollout-start` so one invocation = one lane owning a
  disjoint side pair, and train/stages/run_parallel.sh partitions sides and
  rollout ranges across two lanes (same stage split, or different stages via
  `--plan`). vLLM batches the concurrent bots (`--max-num-seqs 4`) — no serve
  change — but per-stream tok/s drops under batching, so lane count stays at
  2 on this box (bandwidth-bound; see CLAUDE.md). Collision-proofing:
  episode ids gained an opt-in filename tag (`EMIL_EPISODE_TAG` →
  `ep-<ts>-Emil_<tag>.jsonl`) because two lanes starting bots in the same
  second would mint identical ids — which build_dataset's drill join
  correctly treats as a hard error; run ids and seeds carry the lane tag for
  the same reason. `stage_bot_pids` gained a username filter so "a bot is
  alive on this port" and "Emil is alive" stay distinguishable with a
  companion online.

**Standing open items:** par calibration + floor scripts (§9),
check_criteria.py port, combat_retreat/combat_drowned enablement, the
Threat-rendering check (A5), obs_v2 representation judgment (drills record
obs_v2; nothing trains until that gate opens — the strategic decision
upstream of the whole pipeline), and the turn-latency lever (5–10s per
decision is the number every combat finding keeps pointing back to).
