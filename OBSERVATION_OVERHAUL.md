# World-observation overhaul — implementation plan

Status: **P0–P4 implemented 2026-07-26**, off by default behind `EMIL_OBS_V2=1`
(v2 is the live default since the controls cut — `run/live.sh` sets it).
P5 remains design-only. Extends `PERCEPTION_ATTENTION.md` (salience) and is the
prerequisite for the bench work in `eval/BENCH_PLAN.md`. See §9 for what landed,
what the measurements said, and what is still open.

> **Correction pass, 2026-07-27 (HARNESS_FIXPLAN.md lane D, task D2).** The
> 2026-07-26 brutal review (`data/review/brutal-2026-07-26/observation.md`)
> proved §9's P4 record false — the imperatives this doc recorded as retired
> were never gated. The fixplan's lane P fixed the code (merged at 2fb7fc6,
> gate f2e0da7); §9 below now corrects the record first and then states what
> actually shipped (P-O1..O4), adds the post-review perception fixes (P1
> notable starvation, P2 object identity, P4 sighting disproof) with their
> test names, and closes §8.3.

> **Amendment 2026-08-01 — the `surface` layer is removed.** Live observation
> showed the passive 15×15 map consistently misdirecting the model, and it was
> the single largest key in every observation (~22% of ~1.9k tokens/turn,
> measured over ep-1785562482). Looking is an act: `ping` sweeps on demand,
> farther (48 default / 100 max vs the map's 7), with the same
> surface-honesty. The probe itself survives un-rendered — sighting disproof
> (`percept::surface_disproves`, P4) still walks it. Gone with the render: the
> glyph/legend/rows code and the `seen_columns` memory tier (`·` cells), whose
> only consumer was the map. `objects`, `distant`, `focus` and `sounds` are
> unchanged.

---

## 1. Why

Emil plays Minecraft by narration. He is handed a flat list of nouns —
`["SpruceLog S7", "SpruceLog S7", "SpruceLog S8", …]` — with no identity, no
geometry, and no way to refer to any of them. The only verb that fits that
input is a *query*: `mine_block{kind: SpruceLog}`, which throws his observation
away and re-runs the harness's own search. When the search disagrees with the
observation he has no recourse except to ask again.

Four independent measurements from 2026-07-25/26 say this is the binding
constraint.

**(a) The observation contradicts itself.** From one turn of the s1 oracle run
(`bench-20260726-100513`):

```
progression: "a SpruceLog is 2m away, mineable RIGHT NOW: mine_block{...}"
events:      "mine_block failed: no SpruceLog in sight within 32 blocks"
```

and one turn later, 1 m from a spruce trunk with ten logs in `nearby_blocks`:

```
"mine_block done: mined 1 SpruceLog — none left within 32 blocks (got 1)"
```

`nearby_blocks`/`progression` are built on the tick thread; the mine planner
casts `visibility::sees_block` from `snap.pos`. They disagree. Leaves are
already see-through (`visibility.rs:32`), so that is not the cause — the most
likely candidate is a stale `snap.pos` used as the ray origin (see the
stale-obs desync in the 2026-07-22 live audit), but **the root cause is not yet
isolated and must be before anything is built on top.**

**(b) A perfect agent cannot win 4 of 5 bench stages.** Oracle, scripted,
fixed start, full kit, no model: s1 0.25, s2 1.00, s3 0.00, s4 0.00, s5 0.20 —
identical before and after the 2026-07-26 hint fixes. The stages that require
*acquiring* anything score zero. See `eval/BENCH_PLAN.md` §4f.

**(c) The model's top error class is a retry loop.** npc-v10, suite v2: 359 of
657 errors are `duplicate call`, the top error in all five stages, arriving in
bursts of 58 and 130 within a single round. Query-by-name plus a search that
can fail against a positive observation produces exactly this: ask, be refused,
ask again. Mitigated 2026-07-26 by cutting the stream mid-flood; **not fixed** —
the cause is the query interface.

**(d) The harness is doing the perceiving and the deciding.** The
`progression` string locates the tree, picks the goal, and writes the call for
him. He never practises any of it, and every episode is training data.

---

## 2. Principles

Four tiers, and every design question resolves against them.

| tier | definition | example |
| --- | --- | --- |
| **Perception** | what his senses deliver now — line-of-sight gated, no exceptions | the tree in front of him |
| **Memory** | what he saw earlier and has not disproved; shown, marked as remembered | the tree behind him |
| **Knowledge** | how Minecraft works, never location-specific | recipes; "soil sits on stone" |
| **Wallhack** | a location-specific fact about something unseen | **never, at any tier** |

Two rules on top:

- **The harness may improve what Emil can see. It must never say what Emil
  should do.** Today's `progression` line breaks this three times in one
  sentence.
- **One source of truth.** Exactly one visibility computation per turn. What is
  rendered, what is referenceable, and what a tool will act on are the same
  set, by construction. Finding (a) is what happens without this.

---

## 3. Research grounding

| finding | source |
| --- | --- |
| Text/ASCII observations beat images for LLM agents; VLMs scored *worse* given a picture of the same state | [BALROG, ICLR 2025](https://arxiv.org/html/2411.13543v2) |
| Models **read** grid layouts at 55.8–72.5%, **construct** them at 16.1–53.6% — read-only is the safe side | [Learning to Draw ASCII](https://arxiv.org/html/2604.14641v1) |
| Hierarchical egocentric tiers vs flat enumeration: −70% tokens (1,068 vs 3,556 @ 50 objects), 80% vs 16% navigation success | [OmniVLN](https://arxiv.org/html/2603.17351) |
| Connected-component grouping of same blocks, described relative to the agent; 100% of the overworld tech tree on CPU only | [GITM](https://arxiv.org/abs/2305.17144) |
| Rendering state as a 2D grid improves multi-hop spatial reasoning | [Visualization-of-Thought, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/a45296e83b19f656392e0130d9e53cb1-Paper-Conference.pdf) |
| Reference environment ships voxels as only 3×3×3 | [MineDojo](https://docs.minedojo.org/sections/core_api/obs_space.html) |
| Voyager's observation is a flat `Nearby blocks: …` list — Emil is at parity with the 2023 SOTA, and that is the weak part | [Voyager](https://github.com/MineDojo/Voyager/blob/main/voyager/prompts/action_template.txt) |
| Efficient 3D encodings exist but are **learned latent tokenizers** — need a trained modality adapter, unavailable to a text-prompt serve | [Scene-LLM](https://arxiv.org/html/2403.11401v1), [octree tokenization](https://arxiv.org/pdf/2504.02817) |

**Ruled out: the uniform voxel cube.** 16³ = 4,096 voxels ≈ 6,000+ tokens
against a 20,480 window, every turn, ~90% air, on a bandwidth-bound box. And
OmniVLN says the flat dump is not merely dearer but *worse* (16% vs 80%).
Resolution must vary with distance.

---

## 4. Target observation

Four layers, egocentric, ~450 tokens (≈2% of the window). Replaces
`nearby_blocks` and the imperative half of `progression`.

```
underfoot  Dirt ×3, Stone ×6
surface    15×15 top-down, material glyph + relative height
objects    SpruceTree #3 (-44,72,-31) 7m S — trunk 5 tall, 4 logs, visible
distant    8 sectors, one line each (dominant terrain, frontier)
```

Sketch:

```
        N
  ? ? ? ~ ~ ~ ~ .      . grass   ~ water   T tree   # rock
  ? ? . . . ~ ~ .      ^ rise    v drop
  ? . . T T . . .      ? unseen  · remembered
  . . . T @ T . .      @ you
  . . . . ^ ^ # #
```

**Wallhack rules, per layer.**

- **surface** — shadowcast from the eye. Unseen cells render `?`; that glyph is
  the point, not a defect. It is the only thing in the observation that has
  ever made exploration a rational action. Previously-seen cells render dimmed
  from `block_sightings`.
- **objects** — a component qualifies only if ≥1 of its blocks is currently
  visible. Already the intended rule; simply not reflected in what is rendered.
- **underfoot** — report the contiguous run of ordinary terrain classes
  downward, capped at a fixed depth, and stop at the first *discovery*: air (a
  cave), fluid, ore, structure. `Dirt ×3, Stone ×6` is fair — a player knows
  it and would confirm with one dig. A cavern below yields `Dirt ×3, Stone ×2,
  then unknown`: he learns the ground is odd, never what is in it.
  *Accepted leak:* an early stop reveals that *something* is down there. A
  player tapping the ground learns as much in seconds. Documented, not hidden.
- **distant** — extends `horizon`/`explored`, which are already occlusion-honest.

**Audio (new channel, not a wallhack).** Minecraft gives players lava
crackling, mobs, flowing water; Emil has none of it. `you hear lava nearby` is
*restoring* a channel the game provides, and it is how real players detect
caves and lava without seeing them. It is also the honest counterweight to the
`underfoot` mask.

---

## 5. Tool surface

`mine_block{kind}` is a search request; it must become a reference.

```
mine_block{target: "#3"}          acts on an observed object
mine_block{kind: "SpruceLog"}     kept, resolved against the SAME visible set
```

With one source of truth, "no X in sight" against a positive observation
becomes structurally impossible. A stale reference returns *information* —
`#3 is gone now` — not a failed search. The duplicate-call flood loses its
cause.

Same treatment for `goto`, `place_block`, `hunt_mob`: prefer a referenced
percept, keep the by-name form resolving against the identical set.

---

## 6. Phases

Each phase ships independently and is measurable on its own.

### P0 — Isolate the visibility contradiction *(blocking; no GPU)*

Reproduce finding (a) deterministically. Instrument both paths — tick-thread
`nearby_blocks` and the mine planner's `sees_block` — logging eye origin,
snapshot age, candidate set, and verdict for the same block in the same turn.
Confirm or kill the stale-`snap.pos` hypothesis.

*Done when:* the disagreement has a named cause and a failing test.
**Nothing below is worth building until this lands** — every layer depends on
the visibility computation being correct.

### P1 — One visibility pass *(no GPU)*

Single per-turn computation producing a `VisibleSet` of blocks with positions,
consumed by the renderer, the object grouper, and every tool that resolves a
target. Delete the second code path.

*Done when:* renderer and tool resolution provably read the same set (property
test: anything rendered is resolvable, anything resolvable is rendered).

### P2 — Layers, behind a flag *(no GPU)*

`underfoot`, `surface`, `objects`, `distant`, gated on `EMIL_OBS_V2=1`.
Shadowcasting for the surface map (O(cells), ~225 columns once per observation
— cheaper than the LOS sweep `activity.rs` already runs per plan).

*Done when:* both observations render for the same spot on the training server
and read side by side. **This is the human checkpoint — Simon reads both and
judges whether it is something you could play Minecraft from.** No GPU, no
model, an afternoon.

### P3 — Referenceable targets *(no GPU to build, GPU to measure)*

`target:` on the acting tools, resolved against the `VisibleSet`. Keep by-name
as a fallback.

*Done when:* the oracle scripts can be rewritten to reference objects, and the
oracle wins s1 and s3. **That is the acceptance test for the whole overhaul** —
it is exactly what a perfect agent cannot do today.

### P4 — Retire the imperatives *(GPU to measure)*

Strip the pre-written call and the "do this before …" from `progression`. Keep
recipe knowledge. Delete the occlusion hints — with `underfoot`, nobody needs
to be told which way to dig.

*Done when:* re-baselined against §4g. **Expect a score drop.** Take it
deliberately; see risks.

### P5 — Salience can interrupt *(design only in this plan)*

Objects with identity and persistence can outrank a standing plan, instead of
merely being ordered within a list. This is the "pause chopping to take the cow
home" capability. Needs its own plan once P1–P3 land.

---

## 7. Risks

- **Scores will likely drop at P4 before they rise.** Every hint was added
  because the model failed without it; each one fixed a symptom and deepened
  the dependence. Removing them measures how much of v10's behaviour was
  hint-driven — that number is worth having, but budget for a bad run.
- **Suite comparability.** P2/P4 change what the model sees. Bump
  `suite_version` and re-baseline; do not compare across the change.
- **Training contamination.** Episodes become SFT data. Nothing from P0–P4
  should reach a training set until the human checkpoint at P2 passes —
  otherwise we bake in whatever the intermediate representation gets wrong.
- **Never train him to draw maps.** The read/write asymmetry is 13–27 points.
  He reads the grid; he must never emit one. (Parked idea: that same paper
  found training on layout *construction* improves spatial reasoning even when
  no ASCII is produced at inference. Candidate SFT task for a later cycle,
  deliberately out of scope here.)
- **Better perception is necessary, not sufficient.** BALROG: even with good
  ASCII, NetHack is unsolved. And on s2 v10 had planks, sticks, a placed table
  and 200 s left, and never called `craft` — nothing was hidden from it there.

---

## 8. Open questions

1. Grid extent — 15×15 assumed. Trade span against tokens once P2 renders.
2. Does `underfoot` want a matching "overhead" line for cave ceilings?
3. ~~Object persistence: how long does a remembered object stay on the map
   before it must be re-seen? `block_sightings` already validates against the
   world.~~ **Closed 2026-07-27** — settled by the fixplan's P2 + P4 (see §9,
   post-review fixes). While anything of it is visible, an object keeps its id
   through the member-overlap registry, partial occlusion included. Out of
   sight it drops from `objects` and persists as memory tier: `known_places`
   columns with a rendered age. There is no timer — a memory lasts until a
   pass's eye re-resolves the position and disproves it, and it says how old
   it is. (The "already validates against the world" clause above was itself
   false when written: nothing disproved anything until P4.)
4. Should `?` cells feed the frontier in `explored` directly, unifying
   fog-of-war and exploration memory?

---

## 9. What landed (2026-07-26)

Flags: `EMIL_OBS_V2=1` turns on the layers and the tool references;
`EMIL_PROGRESSION_IMPERATIVES=1` forces the old hints back for an A/B.
*(Updated 2026-07-27: both defaults moved since this was written. v2 is the
live default — `run/live.sh` exports `EMIL_OBS_V2=1`, since the controls
surface addresses objects v1 never renders — and `progression_imperatives`
defaults to plain off in `config.rs`; only `bench.sh` still derives an
imperatives default from the obs version for v1-baseline runs.)* `bench.sh`
records both in `meta.json` alongside `suite_version`.

### P0 — the visibility contradiction, isolated

Two named causes, both fixed, both with regression tests.

**(1) The cached sweep had no position.** `nearby_blocks` was memoised on elapsed
time alone (`NEARBY_THROTTLE`, 500 ms) and returned wholesale, so after a few
blocks of walking the observation described the view from where Emil *had been*
while the mine planner raycast from where he *was*. Behind it sat a second,
differently parameterised scan: radius 24 vs 32, candidate budget 96 vs 256, and
an `unwrap_or_default()` origin that silently searched around (0,0,0) whenever
`snap.pos` was `None`. The stale-`snap.pos` hypothesis in §1 was close but not
right: both paths read the same `snap.pos`; it was the *cache* that was stale.
→ `activity::rescan_due` (test:
`a_cached_visibility_pass_does_not_survive_movement`).

**(2) The sweep claimed a fact it had never checked.** `MinePhase::Plan` resolved
only as many targets as `wanted`, and `MinePhase::Reach`, on draining that list,
reported *"none left within 32 blocks"* — a claim about the whole world inferred
from an exhausted list of one. That is verbatim the second half of finding (a).
Reach now returns to Plan (bounded by `MINE_REPLAN_CAP`) and only Plan, having
actually re-asked the world, may say "none left". The `mined == 0` variant of the
same lie surfaced on the first live run of the reference form — *"no SpruceLog in
sight within 32 blocks"* while the observation listed twelve spruce trees — and
is fixed the same way, with "in sight but out of reach" kept distinct from "none
in sight".

### P1 — one visibility pass

`bot/src/percept.rs`. One `VisiblePass` per turn: one eye, one occlusion
predicate, one memo of per-block verdicts. `nearby_blocks` is now a *view* of it;
the mine planner's own scan is deleted and routed through
`activity::resolve_visible`, which additionally consults the rendered set first —
so a world edit between sweep and call can only ADD candidates, never turn a
visible block into "no X in sight". The pass is generic over a `WorldView`, so
the sight gate, grouping, surface map and underfoot probe are all testable
against a fake world with no server (`percept::tests`, 20 tests).

Property tests cover both directions of the invariant:
`rendered_is_resolvable_and_resolvable_is_rendered`,
`moving_cannot_desync_the_two_paths`, `everything_rendered_is_referenceable`.

Cost: ~7 ms per pass on rolling forested terrain, release build, throttled to
≤2/s and invalidated by movement (`percept::perf`).

### P2 — the layers

`underfoot` / `surface` / `objects` / `distant`, plus `sounds`. Two defects the
first renders exposed, both fixed:

- **Grazing terrain.** `sees_block` tested the block centre and its
  dominant-axis face; for flat ground six blocks out the dominant axis is
  horizontal, and that side face is buried in its neighbour. The first surface
  map came out ~90% `?` while standing on an open plain. `sees_block_with` now
  also tries the top face when the eye is above the block — which cannot x-ray
  anything, since a buried block's top face is covered by whatever buried it.
- **`underfoot` masked the wrong thing.** Standing on a spruce canopy it read a
  bare "then unknown" — "the ground is odd" when the truth was "you are up a
  tree". The block under your boots is not a discovery; dy == 1 is now always
  named, and only deeper surprises stay masked.

The human checkpoint is a runnable artefact rather than a server session:
`cargo test -p emil-bot side_by_side -- --nocapture` prints the v1 and v2
observation for the identical spot in the identical world.

Answers §8.1: 15×15 costs ~140 est. tokens; the whole v2 observation measures
under 1,200, against the plan's ~450 for the layers alone. Room to widen.

### P3 — referenceable targets

`target: "#3"` on `mine_block`, `goto` and `place_block`, resolved against
`snap.visible`; by-name kept as a fallback. A stale reference returns
information (*"#3 isn't in view any more — it's gone, or you moved. In view now:
…"*) plus what IS in view, so there is no longer a move that consists of asking
again. Object ids are stable across turns via an anchor-keyed registry, so a
reference the model wrote down last turn still means the same tree.

`hunt_mob` was left on `kind`. It already resolves against `snap.monsters` — the
exact list the observation renders — so it is not a second search; giving mobs
their own id namespace is a real extension of the VisibleSet, not a rename, and
is out of scope here.

`eval/mock_llm.py` grew `$object:<Label>` binding so the static oracle scripts
can reference objects; when nothing matches (or the run is on v1, which has no
`objects` layer) the step is skipped and the by-kind fallbacks run, so v1
baselines are unaffected. It also now advances on `done:` as well as `failed:` —
holds are a deadlock guard, and sitting out 180 s after the body has already
reported back cost the first calibration run all but two of its actions.

### P4 — "imperatives retired": the record was FALSE, corrected 2026-07-27

What this section originally recorded did not survive the review. It claimed
the affordance blocks were "gated off under `EMIL_OBS_V2=1`" and that "the
death-site and night-survival prefixes stay: they are salience, not affordance
hints." Both halves were wrong (review findings, observation.md, at bbc6854):

- the `progression_hint` ladder — "punch trees, craft planks + a crafting
  table", "get 3 wool… craft a bed — sleeping skips the night", "dig deep
  (y≈-58) and mine diamonds" — rode in EVERY observation, v1 AND v2, ungated
  (observe.rs:132-155, 387). The `side_by_side` test asserted "punch trees"
  as if it were knowledge.
- the night override was a four-imperative survival tutorial, ungated in v2
  too (observe.rs:379-386).
- the death-site override wrote the plan, named the tool, and taught despawn
  mechanics — "FIRST recover… goto there… before they despawn"
  (observe.rs:367-377).
- `time_of_day` taught mechanics every observation — "hostile mobs spawn in
  the dark, beds work" (observe.rs:818-828).

Calling the death/night prefixes "salience, not affordance hints" was the
tell: they were imperatives wearing a salience justification. The actual
retirement shipped with the fixplan merges (P-O1..O4, lane P at 2fb7fc6):

- **`progression` is a world-truth stage pointer** — the inventory-witnessed
  milestone plus counts, e.g. `"wood (OakLog x3)"` (`progression_stage`; test
  `progression_is_a_stage_pointer_with_counts_not_a_lesson`). The imperative
  ladder survives only under `EMIL_PROGRESSION_IMPERATIVES=1` for the final
  A/B, then dies; the side-by-side assertion is inverted — v1-with-imperatives
  must write the call, v2 must not.
- **night**: no tutorial. `time` + `hostile_mobs` + `sounds` are the facts
  (test `night_without_a_bed_is_a_time_fact_not_a_tutorial`).
- **death**: facts only — where and how long ago (`"you died at (x,y,z)
  ~4m ago"`). What is lying there is for his eyes when he arrives; despawn
  mechanics are his knowledge (test
  `a_death_site_is_stated_not_ordered_recovered`).
- **`time_of_day`**: phase + tick only — `"night (tick 14200/24000)"` (test
  `time_of_day_is_phase_and_tick_only`).

The recipe/tech-tree text this section wanted to keep as "the Knowledge tier"
went too: knowledge is his to recall, not the harness's to hand him.

### Post-review perception fixes (fixplan lane P, merged 2fb7fc6)

Three defects the 2026-07-26 review found in what P1–P3 shipped, all fixed
with named regression tests:

- **Notable starvation (fixplan P1).** Water/Lava competed as ordinary
  candidates in the nearest-256 notable budget, so a pond consumed the list
  and visible trees vanished from `objects`/`nearby_blocks`. Bulk fluids now
  have their own candidate budget (`percept::FLUID_BUDGET` = 64) and summary
  channel; solids compete only with solids. Test:
  `a_pond_cannot_starve_the_forest_out_of_the_notable_budget`.
- **Object identity under partial occlusion (fixplan P2).** Ids were keyed on
  the lowest *visible* member, so hiding a trunk base renumbered the tree — a
  reference the model wrote down last turn silently changed meaning. The
  registry now matches components to last turn's by member-set overlap.
  Tests: `object_id_survives_hiding_the_trunk_base`,
  `a_disjoint_newcomer_never_inherits_an_id`,
  `object_ids_are_stable_while_the_object_is_still_there`.
- **Sightings never disproven (fixplan P4).** `block_sightings` never expired
  or was disproven in-session — the test named
  `…_and_forget_disproven` tested no disproof (the review called the name a
  lie), and `known_places` printed exact coordinates with no age. Now the
  perception pass decides: where this pass's eye re-resolves a remembered
  position and the block is gone, the memory goes too
  (`percept::disproven_sightings`, run before `known_places` renders), and
  every remembered line carries its age (`"seen ~20m ago"`). Tests:
  `disproof_requires_the_eye_to_resolve_the_position`, and
  `block_sightings_remember_dedupe_and_forget_disproven` now actually forgets
  a disproven sighting.

### The acceptance test — s3 PASSES, s1 does not

§6 P3 set the bar at "the oracle wins s1 and s3".

**s3 now passes: 4/4 milestones, score 1.00, 590 s** (`bench-20260726-124259`,
`first_stone` 177 s → `three_cobble` 183 s → `table_placed` 585 s → `pickaxe`
590 s). That stage was 0/4 on every oracle run in the suite's history and is one
of the four `BENCH_PLAN.md` §4f called "not winnable through the current tool
layer". It is winnable now, with the teleport, kit, milestones and timeout all
untouched.

What made it impossible was **a missing verb, not the observation and not the
start position**. `underfoot` became a first-class perception layer in P2, and
nothing could act on it: `mine_block{kind}` resolves the nearest *visible* block
of a kind, which is horizontal wandering, so "dig down" — the entire route to
stone — was inexpressible. A scripted agent with a perfect plan reached solid
ground at 115 s with stone four blocks below it and spent the remaining 480 s
walking sideways without breaking one (`bench-20260726-122907`). Adding
`mine_block{target:"underfoot", count:N}` — §5's reference form applied to the
one percept that had none — closed it.

**s1 still scores 0.25** and has not been re-measured since the in-reach dig fix
below, which should cut its ~120 s-per-log cost sharply. Re-run it before
concluding anything about s1's specification.

The canopy is still a real defect, just a smaller one than it looked: it eats
~115 s of s3's budget, which is why `table_placed` landed at 585 s with 10 s of
margin. Fixing the teleport target turns a marginal pass into a comfortable one.
The diagnosis that made all of this legible:

> `underfoot: "you are standing on SpruceLeaves, then unknown"`

**The suite's fixed start position (-51, 83, -24 on seed `emil-bench-1`) is
inside a spruce canopy.** The bot never touches ground. Every zero s3 has ever
scored is a *correct* answer given that: "no GrassBlock within 4 blocks", "no
Dirt within 4 blocks", "no Stone in your line of sight" are all true 20 blocks up
a tree. s1 reaches only 0.25 for the adjacent reason — the reference form
addresses the right tree and the body then spends the full 120 s sweep cap
failing to path to a log 2 m away through leaves.

Under that sat a second defect, which the canopy is merely the place it shows up
worst. `MinePhase::Reach` routed **every** target through the pathfinder before
it would break anything — including the block directly under the bot's feet,
which is the entire mechanism for descending. In cluttered geometry the
pathfinder churns, each target burns `MINE_REACH_TIMEOUT`, and the sweep hits its
120 s wall-clock cap having broken nothing: eight consecutive leaf sweeps, zero
blocks broken, never left y=80 (`bench-20260726-121722`). Fixed — a target
already within `REACH_DIST` goes straight to `Dig`. It is in the `VisibleSet` and
within arm's length; there is nothing to search for and nowhere to walk. This is
the same principle as the rest of the overhaul applied to the *acting* side: do
not re-derive a fact perception already established.

So finding (b) — "a perfect agent cannot win 4 of 5 stages" — is explained, and
none of the three causes was the observation: **a missing verb, a tool phase that
navigated to what it could already touch, and a teleport into a treetop.** The
first two are fixed and s3 passes. The third is left alone deliberately —
changing `start_pos` changes every stage's difficulty and needs a
`suite_version` bump — and the s3 oracle carries a leaf-chopping descent as a
documented workaround in the meantime. Written up in `eval/BENCH_PLAN.md`
§4f-bis.

**Not measured:** P4's "expect a score drop" re-baseline (needs a GPU run of the
real model), and s1/s2/s4/s5 since the two body fixes. s4 needs stone exactly as
s3 did, so it is the obvious next thing to re-run — GPU-free, ~10 minutes.

### Still open

- **The imperative ladder's scheduled death.** Since the fixplan merges the
  whole ladder (including the stone-rung branch a 2026-07-26 note here called
  "latent and dead") exists only under `EMIL_PROGRESSION_IMPERATIVES=1`, kept
  for one final A/B against the stage pointer. After that measurement it is
  deleted. *(This supersedes the old bullet about leaving the dead branch
  alone to protect the v1 baseline — v2 is the live default and suite v3
  re-baselined everything anyway.)*
- §8.2 (an `overhead` line) and §8.4 (`?` cells feeding the frontier) untouched.
- ~~§8.3 object persistence~~ closed 2026-07-27 — see §8.3 and the
  post-review fixes above (P2 identity + P4 disproof/age).
- P5 (salience interrupting a standing plan) unstarted, as planned.
