# Bench redesign — plan, findings, and what's left

Working document started 2026-07-25, while `npc-v10` was training (so nothing
requiring the GPU could be run). It records **why** the ladder was rebuilt,
**what** changed, **what we learned doing it**, and **what still has to
happen** once the box is free. Read this before touching `eval/bench.sh`,
`eval/bench_scenarios.json` or `eval/bench_score.py`.

> **Update 2026-07-27: the suite is now v3 (§8).** The harness era cut
> (`HARNESS_FIXPLAN.md`) voids every v2 score in this document — §3–§4g remain
> as the v2-era record and their *mechanism* findings still hold, but no v2
> number is comparable to anything measured from here on.

---

## 1. The problem with the old bench

`eval/bench.sh` measured five early-game stages, each pass/fail on a single
world-truth objective. It was a real improvement over counting free-play, but
as a progress instrument it had run out of resolution:

1. **No resolution.** Every run in `eval/results/` read either **0/5 or 1/5**.
   A metric with two observed values cannot rank checkpoints. This was the
   presenting complaint.
2. **n=1, no error bars.** One trial per stage. `emil-bench-ladder` memory
   already noted s1 has genuine variance (tall-trunk pathing), so the 0↔1
   flips we treated as signal may partly be noise — including the "v8 fails
   the gate" conclusion.
3. **No partial credit.** s5 is log→plank→furnace→charcoal→torch. Doing four
   of five scored exactly the same as standing still. Nearly all of our actual
   progress was invisible by construction.
4. **Never calibrated.** Nobody had verified that s3/s4/s5 were winnable in
   600s on seed `emil-bench-1` *by anything*. If they weren't, every model
   score on them was noise.
5. **One number fused ~6 capabilities** — grounding, tool-form validity,
   progression-correctness, pathfinding, latency, recovery — and the only
   diagnosis was a hand-read prose error table.
6. **Instrumentation bugs.** `bench-20260724-151302` reported error rates of
   **128% and 159%**. Cause found in source: `crates/lc-agent/src/lib.rs:379`
   and `:393` call `tool_finished` (→ a `result` row) *without* a matching
   `tool_started` (→ an `action` row), for truncated tool arguments and
   round-deduped calls. Dividing errors by actions therefore exceeded 100%.
7. **No history.** Comparing runs meant diffing `bench.md` files by hand.

## 2. Research grounding

- [Establishing Best Practices for Building Rigorous Agentic Benchmarks](https://arxiv.org/pdf/2507.02825)
  — splits validity into **task validity** (a competent agent can actually
  solve it; it can't be shortcut) and **outcome validity** (the checker really
  detects success). Recommends multiple complementary metrics, systematic
  failure-mode categorisation, and confidence intervals over point estimates.
- [Measuring what Matters: Construct Validity in LLM Benchmarks](https://arxiv.org/pdf/2511.04703)
  — only 16% of surveyed benchmarks do any statistical testing; a single fused
  number can't say which capability moved.
- Partial credit over binary:
  [ResearchRubrics](https://arxiv.org/html/2511.07685v1),
  [CTF partial-credit](https://arxiv.org/pdf/2604.19354),
  [TheAgentCompany](https://arxiv.org/pdf/2412.14161) — binary pass rates
  *understate* capability and hide progress; the common formulation is
  `0.5·milestone_fraction + 0.5·completed`.
- [MCU](https://craftjarvis.github.io/MCU/) (Minecraft) — scores six separate
  dimensions rather than one pass/fail.
- [Voyager](https://arxiv.org/abs/2305.16291) — measures with *curves*
  (distinct items over time, tech-tree unlock speed, map coverage), averaged
  over three trials.
- [Evaluating RL algorithms](https://proceedings.mlr.press/v119/jordan20a/jordan20a.pdf)
  — in stochastic environments single-trial comparison is unsound; report a
  distribution.

Deliberately **not** adopted: MCU-style VLM/LLM-judge scoring. It would add a
second model's variance to a measurement whose entire value is being
world-truth. Our objectives stay rcon-verified.

## 3. What was built (P0) — done 2026-07-25

Suite bumped to **`suite_version: 2`**. v1 scores are not comparable and
should not be quoted after this point.

| file | what it does |
| --- | --- |
| `bench_scenarios.json` | stages now declare an **ordered milestone list**; last one flagged `completion`. `criteria_sets` hold species-varying goals. |
| `bench.sh` | registers one objective per criterion, polls every milestone on the 5s tick, latches first-hit times, writes `trace.jsonl`; new `BENCH_SCRIPT_DIR` calibration mode |
| `bench_score.py` | partial-credit scoring, fixed error accounting, error taxonomy, decision latency, `stall_s`, appends `results/history.jsonl` |
| `mock_llm.py` | **new** — scripted OpenAI-compatible stand-in; GPU-free calibration |
| `check_criteria.py` | **new** — validates every criterion against the live server |
| `bench_trend.py` | **new** — cross-run table from `history.jsonl`, grouped by (seed, suite) |
| `oracle_scripts/`, `floor_scripts/` | **new** — upper-bound and floor reference agents |

**Scoring.** Stage score = `0.5·(milestones hit / total) + 0.5·(completed)`;
suite score = mean over stages. Completion still carries half the weight
alone, so partial credit never adds up to finishing.

**Calibration runs through the same `bench.sh` path as a real run** — same
world, kit, milestones, scoring — because a calibration on a different code
path wouldn't be measuring the same thing.

## 4. Findings while building

These cost real debugging time; don't rediscover them. **Finding 0 is the
important one.**

0. **A FIXED SEED DOES NOT FIX THE STARTING WORLD.** Minecraft picks a random
   point inside the spawn radius on every join. Measured across ten runs of
   seed `emil-bench-1`:

   ```
   [-38, 76, -27]  [-44, 81, -24]  [-58, 78, -38]  [-58, 77, -40]  [-44, 76, -31]
   [-39, 76, -26]  [-40, 71, -40]  [-51, 83, -24]  [-43, 72, -35]  [-52, 75, -40]
   ```

   ~20 blocks of horizontal scatter and **y from 71 to 83** — different
   terrain, different trees in range, and in at least one run *no logs in
   sight at all* (`mine_block failed: no SpruceLog in sight within 32
   blocks`). That variance went straight into the score. It is the most
   plausible single explanation for the 0/5 ↔ 1/5 flapping across suite-v1
   runs, and it means **every historical stage comparison conflated
   capability with spawn luck**.

   Fixed by `start_pos` in `bench_scenarios.json`: `bench.sh` teleports the
   bot to a fixed block after join and before the kit. Changing `start_pos`
   changes every stage's difficulty — bump `suite_version` if you do.

   Related: this is almost certainly the "genuine variance" noted in
   [[emil-bench-ladder]] for s1 on 2026-07-23, which was attributed to
   tall-trunk pathing.

1. **`tool_finished` without `tool_started`** is the >100% error-rate bug
   (§1.6). Fixed in the scorer by taking the rate over **result** rows and
   bucketing harness refusals separately. The agent-loop asymmetry itself is
   untouched — that's a deliberate choice, not an oversight: the refusal rows
   are informative, they were just being divided by the wrong denominator.
2. **Stat objectives accumulate from creation, not from world start.**
   `ServerPlayer.awardStat` *adds the increment* to existing scores, so an
   objective created at stage start begins at 0 and counts only what happens
   afterwards. Verified live: an objective created mid-stage stayed unset
   while the stage-start objective kept climbing. This is what makes
   per-stage recreation safe even though all five stages share one world and
   one player, and it matters now that stages share criteria (planks appear
   in both s2 and s5).
3. **Every milestone must be on the critical path.** The first draft had
   `moved` (walked 5+ blocks) on s1 as a liveness check. Calibration showed
   the bot spawns **2 m from a spruce tree** on `emil-bench-1`, so a perfect
   s1 run barely moves — the rubric would have penalised the fastest possible
   success. Removed. Liveness belongs in telemetry, not the rubric.
4. **A scripted agent must be time-paced, not step-paced.** Body work is
   asynchronous and the agent is woken by the events it produces, so a
   step-per-request script drains itself instantly — **seven turns fired
   inside 0.1 s** in the first attempt, burning every species fallback while
   the body was still walking to the first tree. Worse, re-issuing a queued
   action *restarts it from scratch* (the tool says "Queue it ONCE"), so a
   fast script actively prevents the work finishing. Hence `hold_s`.
5. **Prefer monotonic counters to inventory probes.** `crafted`/`mined`/
   `picked_up` only go up; an inventory count falls when the item is consumed
   and a 5 s poll can miss it. Milestones are latched (first sighting wins) to
   make the remaining inventory probes safe.
6. **`check_criteria.py` must fail loudly when rcon is unreachable.** Run
   during a world restart it reported "38 criteria REJECTED" — far more
   misleading than an honest error. Guard now matches the real failure text.
7. **jq: `$sets[null]` throws.** A milestone without `criteria_set` needs an
   explicit guard, otherwise every stage reads "no milestones".
8. **The oracle must advance on failure.** Holds and failures pull in opposite
   directions: a hold long enough to let the body walk to a tree and fell it
   is also long enough to waste the stage idling after `mine_block failed: no
   OakLog within 32 blocks at all`, which the body answers instantly and for
   free. `mock_llm.py` now skips ahead when the observation's `events` report
   `"<tool> failed:"`. This is the *only* reactivity in the stand-in — it
   reads whether the last action failed, never what to do instead, so it stays
   a reference rather than a policy.
9. **Chasing an absent block kind physically relocates the bot.** The s1
   oracle asked for oak first; the body walked 11 blocks away and downhill
   hunting it, and by the time the script reached spruce the world answered
   `mine_block done: mined 1 SpruceLog — none left within 32 blocks (got 1)` —
   at a spawn that had listed ten spruce logs within 9 blocks. A wrong first
   choice doesn't merely waste time, it destroys the opportunity. Worth
   remembering when reading model runs too: the same trap is available to the
   model, and "no logs nearby" late in a run may be self-inflicted.
10. **The idle wake cadence is ~45 s, and it caps decisions per stage.**
    Turn timestamps in a calibration episode: 0, 45.1, 90.1, 135.3, 180.3 —
    pure idle wakes, with a failed action's event delivered at the next wake
    rather than immediately. So an agent that is waiting on the body gets
    roughly **one decision per 45 s**: about 8 for s1's 360 s timeout, 13 for
    a 600 s stage. Any stage needing more corrective decisions than that is
    unwinnable regardless of how good the model is. Check a proposed timeout
    against this budget, not against intuition.
11. **Seed `emil-bench-1` spawns in spruce, with no oak in range.** The spawn
   observation lists `SpruceLog SE2` (2 m away) and `mine_block` reports "no
   OakLog within 32 blocks at all". Worth knowing when reading any s1 result;
   it is also why the oracle walks the species list rather than assuming oak.
   The spawn biome reports as `DripstoneCaves` (3D-biome bleed) — a known
   confabulation trigger, see [[emil-bench-ladder]] notes for 2026-07-23.

## 4b. CALIBRATION VERDICT — s1 is not winnable as specified

Oracle run `bench-20260725-165250`, fixed start `-51 83 -24`, spruce-first
script, deterministic and with no model involved:

```
s1_wood | score 0.25 | ▰▱ 1/2 | stalled 176s | 10 turns | 12 calls | 0% errors
timeline: first_log 187s -> three_logs* NEVER
```

**A perfect scripted agent cannot collect 3 logs in 360 s at a spawn with ten
spruce logs within 9 blocks.** The stage was never measuring model capability.
Two harness defects explain it, and both matter far beyond the bench:

**(a) `mine_block` finds targets, walks to them, and breaks nothing.** At
t=90 the observation lists `SpruceLog SE2`, `SpruceLog E2`, and the
progression hint says *"a SpruceLog is 2m away, mineable RIGHT NOW by hand:
`mine_block{"kind":"SpruceLog","count":3}"`*. That exact call returned
`no SpruceLog in sight within 32 blocks — move, look around, or dig to expose
some`. Read the code (`bot/src/activity.rs:688`): this message comes from
`MinePhase::Reach` with `mined == 0`, i.e. the planner **did** find candidates
in line of sight, the body pathed at them, and every candidate turned out to
be air or unreachable. So the affordance hint promises something the tool then
refuses. The model has been walking into this trap on every wood stage; it
looks like disobedience in the logs and it is not.

**(b) The `got N` count in mining results is wrong — it counts the whole
inventory delta, not the mined item.** At t=244 the result was
`mined 1 SpruceLog — none left within 32 blocks (got 3)` while the inventory
held `SpruceLog x1, Stick x2`. Cause: `got()` is
`inv_total(snap) - got_before` (`activity.rs:553`) and `inv_total` sums *every*
stack (`activity.rs:2324`). Spruce leaves drop sticks, so 1 log + 2 sticks
reads as "got 3".

Consequence: **the model is told it has 3 logs when it has 1**, believes the
sub-goal is done, moves on to crafting, and gets "not enough planks" /
"you don't have any X". Those precondition errors dominate every bench error
table we have — and they are the *rational* response to false feedback, not a
model defect. This is the same family as the `"got 0"` miscount already noted
in [[emil-live-audit-2026-07-22]], now precisely located.

Not fixed here, deliberately: the naive fix (count only the target kind) is
wrong because a block's drop often differs from the block (`Stone` →
`Cobblestone`), which is presumably why `inv_total` was used. It needs a
block→drop mapping, it changes bot behaviour that `npc-v10` is being trained
against, and the tree must not be edited mid-calibration. **Decide this
deliberately before the next training cycle** — it likely has a bigger effect
on measured capability than any adapter so far.

Until (a) and (b) are resolved, s1 par time is unknown and s1 scores measure
the harness. Stages s2–s5 have not been oracle-tested yet.

## 4c. Setup race: the bot can act before its kit exists

s2's first oracle call returned `not enough birch logs — have 0, need 2`,
although s2's kit is `give {player} minecraft:birch_log 8`.

`bench.sh` detects the join by polling `rcon list` every 2 s, then runs
`clear` → `time`/`weather` → teleport (+3 s settle) → kit. The bot, meanwhile,
starts its first turn as soon as it has perception. So there is a window of a
few seconds in which the agent is playing a stage whose kit has not been
handed over — and the teleport settle I added widened it.

This was always present; a slow model usually lost the race harmlessly. The
instant scripted stand-in exposes it. It matters for model runs too: a stage
that opens with a phantom "you have nothing" observation is exactly the kind
of false premise that sends a run off the rails, and it would be invisible in
the logs as anything other than the model "being confused".

**Fix (not applied — `bench.sh` was mid-run, and bash reads a running script
incrementally, so editing it live can corrupt execution):**

1. reorder setup to `clear` → **kit** → teleport → settle, so the inventory is
   correct before the bot can act on it;
2. verify the kit landed (probe with `clear <player> <item> 0`) and retry once
   before starting the stage clock;
3. ideally, hold the bot's first turn until setup is done rather than racing
   it — the first-turn perception gate is the natural place.

## 4d. FALSE PASSES — stage N was reading stage N−1's counters (my bug)

In oracle run `bench-20260725-173844`, s3 and s4 both "PASSED in 6 s" having
issued exactly one call (`mine_block Stone`, still queued). Mining stone and
crafting a stone pickaxe in five seconds is not possible. The milestone values
at the very first poll were:

```
s3 t=5:  first_stone=2  three_cobble=0  table_placed=1  pickaxe=1
```

Those are **s2's numbers**, read through s3's objective names:

| s3 milestone | objective | actually still bound to (from s2) | s2's value |
| --- | --- | --- | --- |
| `first_stone` | `bm_0_*` | `crafted:*_planks` | 2 |
| `table_placed` | `bm_2_0` | `crafted:crafting_table` | 1 |
| `pickaxe` | `bm_3_0` | `used:crafting_table` | 1 |

`first_stone=2` matching s2's plank count exactly is the fingerprint.

**Two independent causes, both mine:**

1. **`rcon-cli` exits 0 even when the game rejects the command.** Verified:
   `scoreboard objectives add zztest <criterion>` on an existing name prints
   `An objective already exists by that name` and **exits 0**. So the
   `|| die` guard on objective creation never fired, and the stale objective —
   still bound to the *previous* stage's criterion and carrying its score —
   silently survived. The same blind spot applies to the `|| log WARNING` on
   kit commands and to the teleport, so those failures are silent too.
2. **`clear_bench_objectives` parses `scoreboard objectives list`, and that
   output is truncated.** With 15 objectives the reply cuts off mid-name
   (`..., [bm_1_6`), so the removal loop only ever sees a prefix of what
   exists.

**Fix (to apply once the run is done — bash reads a running script
incrementally, so `bench.sh` must not be edited live):**

- never parse the objective list; keep the names created so far in a shell
  array and remove exactly those at the next stage;
- per objective, `remove` then `add`, and **assert the reply contains
  `Created new objective`** — text, not exit code;
- apply the same text-assertion discipline to the kit commands and the
  teleport.

**Consequences for reading results:** in any suite-v2 run before this fix, a
stage's milestones may be inherited from the previous stage. s3/s4/s5 in
`bench-20260725-173844` are void.

s1 is clean (first stage, nothing before it) — its failure is real. s2 is
*partly* clean: it only inherited objectives that s1 had also created, i.e.
`bm_0_*` and `bm_1_0`, which are exactly its `planks` and `sticks`
milestones — those two read s1's log counters and never latched. Its
`table`, `table_placed` and `pickaxe` objectives had no s1 counterpart, so
they were created fresh. **s2's PASS at 142 s is real; its "3/5 milestones"
is an artefact.** A clean re-run should score s2 at or near 1.00.

This bug did not exist in suite v1, which used a single fixed `bench_obj`
name. It came in with the per-criterion objectives. It is also a good
advertisement for the floor run: a do-nothing agent would have "passed" s3 and
s4 here, which is precisely the check that would have caught it.

## 4e. s3: the harness tells the bot to climb up to reach stone that is below it

Clean oracle run `bench-20260725-180232`: **s3 FAILS with 0/4 milestones** —
not one milestone in 600 s. (Its "PASS in 6 s" in the previous run was the
§4d inheritance bug.) The very first call answers:

```
mine_block failed: no Stone in your line of sight, but there ARE some within
32 blocks — you just can't see them from down here. Get to open ground:
climb higher — pillar_up{item: Dirt} climbs you straight up — then look again
```

The bot is standing on the surface at y=83. The stone is *beneath* it. The
advice is wrong in two independent ways:

1. **Direction is inverted.** To reach stone from the surface you dig *down*.
   The `saw_occluded` branch (`activity.rs:660`) assumes occlusion means "I'm
   in a hole / under cover", which is the common case underground but exactly
   backwards for the overworld-surface case that s3 always starts in.
2. **It is unexecutable as written.** It prescribes `pillar_up{item: Dirt}`;
   s3's kit is a crafting table, a wooden pickaxe and four sticks. There is no
   dirt.

**This is not hypothetical — the model has been obeying it.** The s4 error
table from `bench-20260724-161804` shows `7× you don't have any Dirt — get
some first`. That is the model following the harness's own instruction into a
guaranteed error, seven times, and it has been read as the model being
confused. The same run shows the equivalent for s3.

Together with §4b(a), the pattern is consistent: **on stages that require
getting to a resource, the harness's guidance actively misdirects the agent**,
and the bench has been scoring the model on its ability to resist bad advice.

Fix candidates (not applied — bot behaviour, and `npc-v10` is training):
choose the hint from the vertical relationship between the agent and the
occluded blocks (below → dig down / `mine_block` at a coordinate beneath the
feet; above → climb), and never name an item the agent is not holding —
the same "hold it first" check the place/pillar tools already apply.

Also note the s3 oracle script is itself inadequate: it asks for `Stone` by
kind and never digs down, so it cannot recover from this state. Rewriting it
is only worth doing after the hint is fixed, since the hint is what a
competent agent would be following.

## 4f. THE CALIBRATED VERDICT — 4 of 5 stages are not winnable

Clean oracle run `bench-20260725-180232` (objective isolation fixed, kit
before teleport, fixed start, no model involved):

| stage | score | milestones | oracle result |
| --- | --- | --- | --- |
| s1_wood | 0.25 | 1/2 | **FAIL** — stalled 182 s |
| s2_wooden_pickaxe | **1.00** | **5/5** | **PASS in 136 s** of 480 s |
| s3_stone_pickaxe | 0.00 | 0/4 | **FAIL** — nothing at all in 604 s |
| s4_furnace | 0.00 | 0/4 | **FAIL** — nothing at all in 604 s |
| s5_torches | 0.20 | 2/5 | **FAIL** — stalled 675 s |

**Only s2 is a valid stage.** A deterministic scripted agent with a perfect
plan, a fixed start and a full kit cannot complete s1, s3, s4 or s5 through
the current tool layer. Every model score ever recorded on those four stages
measured the harness, not the model.

Note the shape of the failures: s2 and s5 are the two stages whose kits remove
the need to *acquire* anything, and they are the two that got furthest. s3 and
s4 — which require reaching stone — scored zero on every milestone. The
capability the ladder was mostly testing was resource acquisition, and
resource acquisition is exactly what is broken (§4b(a), §4e).

**Floor run confirms s2 is genuinely valid.** `bench-20260725-184509`, the
do-nothing script on s2: **0/5 milestones, score 0.00**, against the oracle's
5/5 and 1.00. Full separation — the kit alone satisfies nothing, and the stage
measures exactly what it claims. s2 is the one stage in the suite we can
currently trust in both directions.

`par_s` recorded for s2 only (136 s). `eval/calibrate.py` refuses to record a
par for a stage the oracle never finished — an unproven par is worse than
none.

**What this means for the model results in [[emil-bench-ladder]]:** the
"1/5 incumbent", the v6/v7/v8 comparisons and the "prior-override" diagnosis
all rest on stages that a perfect agent also fails. The behaviours described
there may still be real, but the *scores* cannot separate model quality from
harness defects, and should not be used as a promotion gate.

## 4f-bis. WHY 4 of 5 ARE NOT WINNABLE — the start position is up a tree

Found 2026-07-26 while implementing `OBSERVATION_OVERHAUL.md`. The new
`underfoot` observation layer answers §4f in one line. First turn of oracle run
`bench-20260726-115430`:

```
you: pos [-51, 83, -24]
underfoot: "you are standing on SpruceLeaves, then unknown"
```

**The suite's fixed `start_pos` (-51, 83, -24 on seed `emil-bench-1`) is inside
a spruce canopy.** The bot is teleported into the treetops and never touches
ground. Everything in §4e and §4f follows from that:

- "no GrassBlock within 4 blocks", "no Dirt within 4 blocks", "no Stone in your
  line of sight" are all **correct** answers 20 blocks up a tree. s3 and s4 do
  not fail because acquisition is broken — they fail because the reference agent
  is standing on leaves and the ladder never told anyone.
- s1 reaches only 0.25 for the adjacent reason: the body spends the whole 120 s
  `mine_block` sweep cap trying to path to a log 2 m away through a canopy.
- §4e's "the harness tells the bot to climb up to reach stone that is below it"
  is the same fact seen from the hint side.

The `start_pos` comment claims the spot "was observed to have ten spruce logs
within 9 blocks". True — it is *in* them.

**It is the teleport, not the seed.** One run (`bench-20260726-122907`) got a
turn in before the teleport landed — §4c's setup race, useful for once — and the
natural spawn reads:

```
pos [-40, 71, -32]   underfoot: "Podzol ×1, Dirt ×3, Stone ×6"
```

Solid ground, stone four blocks down, exactly the situation s3 is specified for.
So the fix is cheap: the teleport target is wrong, and the world is fine. That
also means option 1 below is clearly the right one — there is a good spot to pick
nearby, and `underfoot` now gives a one-line way to verify any candidate.

**Not changed here, deliberately.** Moving `start_pos` changes every stage's
difficulty and voids comparability, so it needs a `suite_version` bump and a
full re-baseline — a decision, not a fix to slip in. Two options when it is
taken:

1. Pick a start on open, solid ground near the trees rather than in them. Verify
   with the oracle that turn 1 reports a solid `underfoot` before recording any
   par.
2. Keep the spot and accept that s1/s3/s4/s5 begin with a descent, scoring the
   descent as an explicit first milestone.

Either way the acceptance test should be: **the oracle's first observation shows
solid ground underfoot.** That check costs one turn and would have caught this
before five stages of scores were collected.

The s3 oracle script carries a leaf-chopping descent as a documented workaround
in the meantime.

**A second defect the canopy exposed, now fixed.** The leaf descent did not work
at first either: `mine_block{kind: SpruceLeaves}` reported *"mine sweep hit its
time cap before reaching any target"* eight calls in a row, the bot never leaving
y=80. `MinePhase::Reach` routed **every** target through the pathfinder before
breaking anything — including the block directly under the bot's feet, which is
the whole mechanism for descending. In cluttered geometry the pathfinder churns,
each target burns `MINE_REACH_TIMEOUT` (30 s), and the sweep hits its 120 s
wall-clock cap having broken nothing. A target already inside `REACH_DIST` now
goes straight to `Dig`.

This is very likely also s1's real cost: the oracle addresses the right tree and
then spends the full sweep cap per log. Expect s1's `first_log` time to drop
sharply; re-measure it before drawing any conclusion about s1's specification.

## 4g. FIRST SUITE-v2 MODEL BASELINE — npc-v10, and the duplicate-call flood

`bench-20260726-091314`, `npc-v10-nvfp4` served on `nemotron-npc`, seed
`emil-bench-1`, suite v2, unmodified harness (the same code the oracle was
calibrated against). **Suite score 15%, 0/5 stages complete, 6/20 milestones.**

| stage | score | milestones | reached | stalled | calls | err |
| --- | --- | --- | --- | --- | --- | --- |
| s1_wood | 0.25 | 1/2 | `first_log` 225 s | 136 s | 53 | 78% |
| s2_wooden_pickaxe | 0.40 | 4/5 | planks 5 s, sticks 5 s, table 268 s, placed 273 s | 208 s | 43 | 33% |
| s3_stone_pickaxe | 0.00 | 0/4 | — | 600 s | 84 | 86% |
| s4_furnace | 0.00 | 0/4 | — | 602 s | 158 | 65% |
| s5_torches | 0.10 | 1/5 | `fuel` 105 s | 620 s | 216 | 73% |

Read it against §4f: s3/s4/s5 zeros are the *known* harness defects and carry
no information about v10. **s2 is the only line that means anything**, and it
is a real result — the oracle completes s2 in 136 s and the floor scores 0.00,
so the stage separates. v10 crafted planks, sticks and a table, placed the
table at 273 s with 200 s left on the clock, and never called `craft` for the
pickaxe. That is a genuine planning failure on a winnable stage: the first
capability measurement this project has that isn't confounded.

Two things worth noting even in the void stages. v10 spends s1 — an empty-kit
wood stage — emitting `not enough stone tool materials`, `no StonePickaxe in
your inventory` and `you don't have any Furnace`: it is running a stone-tier
plan while holding nothing. And its decision latency is 1.7–3.8 s, so the
turn budget is not the constraint any more.

**The finding: duplicate calls are the single largest error class in the
suite — 359 of 657 errors, and the top error in all five stages.**

```
s1  18×   s2  9×   s3 201×   s4 46×   s5 64×
"duplicate call — you already made this exact call this round; not executed"
```

s3 is the clearest case: 201 refusals against 13 executed `mine_block` actions.
Clustering the refusal timestamps shows they are not spread over the stage —
they arrive in two bursts of 58 and 130 within a single round each, 29 s and
64 s long. Under `tool_choice: "required"` a fixated model cannot emit a
tool-free response, so it fills its entire output budget with copies of the
same call, and the round burns a minute of GPU producing nothing.

The round-dedupe in `lc-agent` was refusing each copy correctly, and the turn
fuse (`EMIL_TURN_FUSE=4`, same result text 4×) was ending the turn correctly —
but **the fuse is only evaluated in the replay loop, after the round's stream
has fully drained.** By the time it fires, the minute is already spent. s3 took
8 turns in 600 s and reached no milestone; two of those turns were these
bursts.

Fix (`crates/lc-agent/src/lib.rs`): trip inside the streaming loop. On the
`turn_fuse`-th duplicate refusal, stop reading the stream, mark `fuse_blown`,
and announce it. Calls already queued still run — they are legitimate and
every emitted call must end with a result — but the remaining deltas are never
awaited, so the round ends in seconds and the next turn starts from a fresh
observation. Regression test:
`lc_agent::tests::duplicate_flood_cuts_the_stream_and_ends_the_turn`.

Note what the test can and cannot pin: `ScriptModel` yields every event without
suspending and the select loop is `biased` toward the stream, so all calls are
buffered before the first dispatch. The saved wall-clock is therefore not
observable in-process; the test pins the invariants that hold regardless of
arrival timing (every call gets a result, the cut is announced, the turn ends).
The latency win only shows up against a real provider — measure it as
`stalled`/`calls` on the next run, not in a unit test.

## 5. Status

- [x] P0 — milestone rubric, trace, scoring, accounting fix, criteria checker,
      calibration harness, history + trend
- [x] P0 calibration — **s1 FAILS the oracle** (§4b), reproduced twice. Two
      harness defects; s1 scores are not capability measurements until fixed.
- [x] P0 calibration — **s2 PASSES the oracle in 142 s** (§4d), real result.
- [x] Objective-isolation bug found and fixed (§4d); kit/teleport/objective
      rcon calls now assert on reply text rather than on rcon-cli's
      always-zero exit code.
- [x] P0 calibration — clean oracle run, all five stages (§4f)
- [x] P0 calibration — floor run on s2; s2 separates in both directions (§4f).
      Floor runs for s1/s3/s4/s5 are still not worth doing until the oracle
      passes them.
- [x] **First suite-v2 model baseline: npc-v10 = 15%, 0/5 complete** (§4g).
      Only the s2 line (0.40, 4/5) is a capability measurement.
- [x] `got N` miscount **fixed** 2026-07-26 — `bot/src/drops.rs` parses the
      server's own block loot tables (`data/mc/loot_tables.json`, already in
      the dump) into a block→drop map, skipping Silk-Touch/shears branches;
      the mine sweep counts only those items instead of the whole-inventory
      delta. Verified: `stone→cobblestone`, `deepslate→cobbled_deepslate`,
      `iron_ore→raw_iron`, `grass_block→dirt`, `oak_leaves→{sapling,stick,
      apple}` (not the leaf block), `gravel→{flint,gravel}`. Falls back to the
      old delta for blocks with no table.
- [x] Occlusion hint **fixed** 2026-07-26 — the LOS scan now counts how many
      occluded candidates sit below the eye; majority-below says "dig down:
      mine the block you are standing on", otherwise "get to open ground …
      pillar_up{item: X}" where X is a block actually in the inventory
      (`skills::placeable_in_inventory`). The same hardcoded
      `pillar_up{item: Dirt}` in `observe.rs` is fixed the same way and drops
      the pillar suggestion entirely when nothing placeable is held.
- [x] Duplicate-call flood **fixed** 2026-07-26 — the turn fuse now trips
      inside the streaming loop instead of after the round drains (§4g).
- [x] Re-run the oracle on the fixed harness (`bench-20260726-100513`):
      **29%, identical to the pre-fix run milestone for milestone** — s1 0.25,
      s2 1.00 (141 s), s3 0.00, s4 0.00, s5 0.20. Expected on inspection: the
      oracle is scripted, so it never reads a hint, and the drop-count fix
      corrects what the model is *told*, not what the body *does*. The oracle
      measures mechanics, and the mechanics are unchanged. (`got 1` where it
      used to say `got 3` does confirm the drop fix works.) The real blocker it
      exposed is the visibility contradiction — see `OBSERVATION_OVERHAUL.md`.
- [ ] **Untuned-base baseline on suite v2 — NOT RUN.** Without it there is
      still no promotion gate: v10's 15% has nothing to be compared against.
      Needs the GPU and a serve swap. This is the cheapest remaining item with
      real value.
- [ ] Re-baseline npc-v10 after the observation overhaul and diff against §4g
- [~] **4 of 5 stages remain invalid** *(v2-era statement; partially resolved
      2026-07-26)*: the observation overhaul (P0–P4, `EMIL_OBS_V2=1`) took the
      s3 oracle from 0.00 to **1.00** (`bench-20260726-124259`, 4/4
      milestones) — the blockers were a missing dig-down verb and Reach
      pathfinding to blocks already in arm's reach, not the observation. s1,
      s4, s5 have not been re-oracled since; the canopy `start_pos` (§4f-bis)
      is *unchanged in v3* and remains the standing suspicion for them. The v3
      calibration sweep (§8) settles this.
- [ ] An **open-world stage that names no target** — drop him somewhere for 20
      minutes, score a basket (any tools / shelter / food / storage). The
      current ladder is five missions, so it rewards mission-following; if we
      want opportunistic play we have to measure it. Harder to score, closer to
      the standing goal in [[emil-goal-real-player]].
- [ ] P1 — repeat trials + confidence intervals, new promotion gate
- [ ] P2 — micro-probe suite + per-axis diagnostics
- [ ] P3 — ceiling stages (iron tier, shelter, cooked food)

## 6. Next actions — in order

**A. Finish calibration (no GPU needed; can run any time).**

```bash
./eval/check_criteria.py
BENCH_SCRIPT_DIR=eval/oracle_scripts ./eval/bench.sh   # upper bound
BENCH_SCRIPT_DIR=eval/floor_scripts  ./eval/bench.sh   # floor
```

Read the results as:

- **oracle fails a stage** → the stage is mis-specified (timeout too short,
  kit wrong, objective unreachable on this seed). Fix it and bump
  `suite_version`. Every past model score on that stage was noise.
- **floor hits a milestone** → that milestone is satisfied by the kit or spawn
  and measures nothing. Floor hitting *completion* invalidates the stage.
- Record each stage's oracle time as `par_s` in `bench_scenarios.json`, so
  model runs read against a known-achievable pace instead of against the
  timeout.

If an oracle script itself is what failed (bad item name, wrong pacing) rather
than the stage, fix the script — `mock.jsonl` in the stage dir records every
call and the tool result that came back, which is where to look first.

**B. Re-baseline once `npc-v10` finishes** (needs the GPU; serve first).

The incumbent is currently "1/5 stages" under **suite v1**, which no longer
means anything. Re-run the untuned base and npc-v10 on suite v2 to establish
a new incumbent as a *suite score*. Until that exists there is no promotion
gate — do not ship an adapter on a v1 comparison.

**C. P1 — statistical honesty.**

There is now a measured floor on the noise: two oracle runs with the *same*
fixed start position and the *same* deterministic script — no model involved
at all — reached `first_log` at **187 s and 206 s** (~10% spread). That is
body/world nondeterminism alone. Any model-vs-model difference smaller than
this is not a result, which is precisely why the gate needs intervals rather
than point comparisons.

Three trials per stage over three fixed seeds (`emil-bench-1..3`), report mean
± bootstrap CI. Promotion gate becomes *"candidate's CI lower bound ≥
incumbent mean"* instead of *"≥ incumbent stages"*. With one trial per stage
the gate cannot separate a regression from a coin flip — that is the honest
reason the v6/v7/v8 verdicts should be treated as provisional. Cost ≈3×
wall-clock (~45 min → ~2 h).

**D. P2 — micro-probes (highest day-to-day value).**

20–30 single-capability tasks, 30–60 s each, in one bot session (~20 min for
the suite). Near-deterministic, high-n, and they will *not* read 0:

- "holding a log — craft planks"
- "a log is 2 blocks away — mine it"
- "you have cobble + sticks and a table is placed — craft a stone pickaxe"
- "the observation says X works right now — do you do X, or fixate on the next
  tier?" ← directly measures the prior-override failure that has dominated
  every run since 2026-07-23

Then report two numbers with different jobs: **micro-probe score** (regression
tripwire, moves every iteration) and **ladder score** (capability frontier,
moves rarely). Plus per-axis rollups computed from traces + episodes:
grounding, tool-form validity, progression-correctness, efficiency, latency,
recovery. The error taxonomy in `bench_score.py` is the seed of this.

**E. P3 — ceiling and trend.** Iron tier / shelter / cooked-food stages so the
ladder doesn't saturate at stone. `bench_trend.py` already reads
`history.jsonl`; extend with curves if the table stops being enough.

## 7. Standing rules

- Scores compare **only** within one `(seed, suite_version)` pair. Bump
  `suite_version` on any scenario edit.
- Run `check_criteria.py` after every scenario edit **and after any server
  upgrade** — criterion names track the game version, and a rejected criterion
  fails silently: the objective is never created and the milestone reads 0
  forever, which looks exactly like an agent that never got there.
- Never edit the working tree while a bench runs — stages build from it per
  scenario (one run was contaminated this way on 2026-07-23). Specifically:
  `bench_scenarios.json` is re-read per stage and `mock_llm.py` is relaunched
  per stage, so editing either mid-run silently changes the rules between
  stages. `bench_score.py` is the exception — it only runs at the end, so
  scoring fixes during a run are safe and take effect immediately.
- eval touches **only** `mc-training` (:25566). Never the live server, never a
  GPU container, never delete a world.

## 8. Suite v3 — the harness era cut (2026-07-26/27)

`suite_version` is **3**. The bump fences the `HARNESS_FIXPLAN.md` era cut, not
a ladder edit — scenario content (stages, kits, milestones, timeouts,
`start_pos`) is byte-identical to v2. What changed is everything the model
*sees*: a bot playing under v3 is playing a different game than the one every
v2 score was measured against, so the scores cannot share a trend line.

| suite | date | what changed | scores |
| --- | --- | --- | --- |
| v1 | ≤ 2026-07-24 | single pass/fail objective per stage; random spawn point per join | void — two observed values (0/5, 1/5), never calibrated, spawn luck conflated with capability |
| v2 | 2026-07-25 | milestone partial credit, fixed `start_pos` teleport, `trace.jsonl`, oracle/floor/mock-LLM calibration, `history.jsonl` + trend | void across the era cut — measured against the pre-fixplan harness (a perfect oracle failed 4/5 stages *through that harness*, §4f) |
| v3 | 2026-07-26 | **no scenario change** — fences the harness era cut: controls-1 tool surface (17 tools, `hit`/`use`, no `hint` field on any outcome), obs-v2 single visibility pass + sight cone + `sounds`, one cause constructor per failure family, oracle strip (progression ladder / night / death / time tutorials, coaching, tier hints all deleted), round-abort sync feedback | current era — **baseline pending** (V4 calibration below) |

Enforcement, so the rule is not a convention:

- `bench_trend.py` refuses to trend rows across suite versions.
- `calibrate.py` refuses to compare an oracle and a floor run from different
  versions, and refuses `--write-par` when the run's version differs from the
  scenario file's.
- The v2 `par_s` values were cleared at the bump (a par measured through the
  old harness is not achievable-pace evidence for the new one). Re-record with
  `./eval/calibrate.py --oracle <run> --write-par` on a v3 oracle run.
- `meta.json` era stamps (E8): `harness_rev` (same derivation as the episode
  header's), `obs_v2` / `progression_imperatives` flags, `tool_choice`,
  served-weight lineage, and `stages_expected`.

**Scoring semantics also changed at the bump (E1, denominator honesty).** The
suite denominator is the expected stage list recorded in
`meta.stages_expected` before the first stage runs — not the set of result
rows that happened to survive. A missing result row scores 0 with
`died: true`; summaries report `died_stages`, history rows carry the flag, and
the trend table marks those points `†`. A run that crashes after two stages is
a mostly-zero suite, not a two-stage suite.

**What has NOT run yet at v3** (the V4 gate, in order):

1. `./eval/check_criteria.py` against the current server;
2. floor + oracle sweeps (`BENCH_SCRIPT_DIR=eval/floor_scripts|oracle_scripts`)
   — this re-answers §4f for the fixed harness and re-records `par_s`;
3. the mock-LLM calibration pass;
4. only then a model baseline — untuned base first (§6B still stands: without
   it there is no promotion gate).

Until that sweep is recorded here, there are **no v3 numbers** — and quoting a
v2 number as a baseline is exactly the mistake the version fence exists to
prevent. Note the canopy `start_pos` (§4f-bis) rode into v3 unchanged;
deciding it is still open and would force a v4.

## 9. Suite v4 — the instrument fix (2026-07-30, LOOP_PLAN.md P0)

The §8 gate was executed as designed, and the canopy decision landed with it.
Three changes, one bump (each alone forces it):

1. **start_pos is on the ground.** Probed on a FRESH emil-bench-1 world:
   the v2/v3 teleport (-51,83,-24) reads SpruceLeaves at y=82 in its own
   column — the bot stood ON the canopy (§4f-bis, now closed). v4 starts at
   (-51,78,-26): podzol floor at y=77, three air above, five spruce trunk
   columns within 7 blocks — the same tree cluster, minus the tree under his
   feet. The s3 oracle's leaf-sweep workaround died with it.
2. **The bench runs live's model-facing config.** `run/model_env.sh` is the
   one owner of LLM_MAX_TOKENS / LLM_CONTEXT_WINDOW / EMIL_OBS_V2 /
   EMIL_PROGRESSION_IMPERATIVES, sourced by run/live.sh AND eval/bench.sh,
   and the effective values land in meta.json. v3 model runs executed the
   config.rs defaults — 2048 output tokens, which live.sh's own history calls
   turn-truncating — so the v3 baseline measured a model live never ships.
3. **Oracle scripts speak the controls-1 surface.** s1/s3/s4 called
   `mine_block` (deleted 2026-07-26; s3 also `underfoot`, deleted
   2026-07-29b) — their v3 zeros validated a script calling verbs that don't
   exist. Ported to `hit{}` with two mock bindings: `$object:` (existing) and
   `$rel:dx,dy,dz` (new, mock_llm.py) — position-relative coordinates, the
   same arithmetic the model does to dig down. Floor scripts were already
   surface-proof (bare end_turn).

Metadata honesty landed in the same wave: meta.json now stamps
`mode: model|oracle|floor` (derived from BENCH_SCRIPT_DIR — the v3 floor run
was indistinguishable from a broken oracle without opening mock.log),
calibration runs get explicit null lineage instead of inheriting whatever
container answers :8000, model runs record the serve image tag + image id,
and calibrate.py refuses a run whose stamped mode contradicts the flag it
was passed under.

**Sweeps are the measurement unit from v4 on.** `eval/bench_sweep.sh` (N
back-to-back trials, default 3) + `eval/bench_ci.py` (bootstrap CIs per
stage + suite; sweep rows in results/sweeps.jsonl). The verdict rule lives
in exactly one place — `bench_ci.py --compare A B`, SIGNIFICANT only when
the delta CI excludes zero — because the measured no-model noise floor
(§6C, ~10%) exceeds every point-estimate delta quoted so far.

Calibration smokes so far (this section updates as the sweep lands):
- s2 oracle: PASS 141s, 5/5 milestones on the new start (smoke-v4-s2-oracle).
- s3 oracle smoke A (0.25) caught a real port bug: a pure 1x1 coordinate
  shaft leaves no cell for the kit table — `craft` bounced missing_station
  at the bottom; the v3 oracle only worked because kind-based mining
  wandered sideways and carved room by accident. Fix: carve a two-cell
  alcove before crafting; dig holds 0s so arm's-length digs chain to the
  round cap instead of yielding the turn (23s/dig -> in-turn).

## 10. Suite v5 — stage independence (2026-07-30, LOOP_PLAN.md P0.6)

The first full v4 oracle sweep (sweep-20260730-205951, 3 trials) is what the
sweep machinery exists for, and it caught the instrument's next defect on its
first outing. Results: s1 3/3 (11s/210s/17s — the pacing noise floor,
live), s2 2/3 (one 480s-timeout flake), s3 3/3 (~516s), **s4 0/3 at exactly
0.25 each**, s5 0/3 at ~0.2. A deterministic failure is a bug, not variance:

- **s4: terrain persisted across stages.** bench.sh cycled a fresh world per
  RUN; between stages it reset inventory/time/weather only. So s3's oracle
  dug a 14-deep shaft in the start column and s4's teleport to the same
  start_pos dropped the bot straight down it — s4's mock log shows its digs
  starting at y=68 and breaking s3's leftover crafting table on the way.
  The coupling holds for model runs too: how a run plays s3 rewrites the
  world s4 is scored in. **v5: `cycle_world()` regenerates the seed world
  before every stage after the first** (~16 MB per archived used world,
  never deleted). A stage score is a measurement of the stage only if every
  stage starts from the seed world.
- **s4's script also lost the timeout race on shape**: two dig-craft phases
  = 26 steps ≈ 600s at the measured ~23s/turn. Rewritten single-phase (15
  digs + alcove + craft ×3 ≈ 480s) now that a pristine surface start is
  guaranteed.
- **s5: parked.** All three trials: `smelt` answers ok:true "loaded 8x
  BirchLog + BirchLog into furnace, ~80s to finish" while the furnace probe
  reads "not lit; ingredient slot 8x BirchLog; fuel slot empty" forever.
  That is the OPEN "furnace transfer misreport" from the 2026-07-28 live
  session, caught red-handed: the fuel insert is success-shaped in the
  report and absent in the world. (The stage's opening planks craft also
  raced the phantom-empty kit window and the script only tried once — give
  it a retry when the stage returns.) An uncompletable stage scores the
  same ~0.2 noise for every subject, so it measures nothing; it sits in
  `parked` in bench_scenarios.json until the bot's furnace fuel path is
  fixed, then returns with a suite bump after a passing oracle smoke.

No v4 pars were ever written, so the v4→v5 bump voids nothing. The v4
oracle sweep's numbers stay in results/ as the evidence trail for both
defects.

### v5 calibration — CLOSED 2026-07-31

Oracle sweep sweep-20260731-083459 (3 trials): **suite CI [1.00, 1.00]**,
12/12 stage passes. Per-stage seconds show what per-stage world
regeneration bought — near-determinism: s1 12/11/17, s2 140/140/140,
s3 517/517/516, s4 659/659/659. (s4 smoke history: v4-shape 0/3 → 15-dig
smoke FAIL at 600s with flawless acquisition → 13-dig + 720s = PASS 653s,
then 659/659/659 in the sweep. The s3/s4 timeout raise to 720s is the era's
turn economics: one observed block per turn × the ~45s idle wake ≈ 47s/turn
cadence, measured in smoke-v5-s4-oracle's bot.log.)

Floor sweep sweep-20260731-094755 (3 trials): **suite CI [0.00, 0.00]**,
0/12 — no milestone is kit-satisfiable.

calibrate.py --write-par (from oracle t1 / floor t1): s1=12s, s2=140s,
s3=517s, s4=659s. All four stages task-valid and outcome-valid.

Remaining for the P0 exit criterion: two identical untuned-base sweeps
with overlapping CIs (instrument repeatability under a real, noisy
subject) — running against the served Qwen3.6 -Fast candidate.

### P0 exit criterion — MET 2026-07-31 (with one caveat)

Repeatability sweeps: two identical 3-trial runs of the untuned Qwen3.6
-Fast base (emil-base @ :8000) on the calibrated v5 suite.

  sweep-20260731-115103: suite 0.562 [0.562, 0.562]
  sweep-20260731-132302: suite 0.583 [0.531, 0.625]
  bench_ci --compare:   delta +0.021 [-0.031, +0.063] — within noise ✓
  (every per-stage delta also within noise)

All three exit conditions hold: oracle [1.00,1.00] / floor [0.00,0.00]
non-overlapping; pars written; identical base sweeps overlap. The bench
can now support a decision.

First real capability read (untuned Qwen3.6 -Fast, 6 trials): owns the
wood era — s1 6/6 passes (17–304s), s2 6/6 (46–121s, repeatedly beating
the oracle's 140s hold-paced par) — and fails the stone frontier 6/6:
s3 is bimodal (1/4 milestones ×4, 3/4 ×2 — sometimes reaches
table_placed, never lands the pickaxe craft), s4 ≤1/4. The dig-down
loop is the capability edge, cleanly measured for the first time.

CAVEAT: all six runs are stamped `dirty tree` — bench_ci prints
"verdicts below are not capability results" until the branch is
committed. The INSTRUMENT verdict (repeatability) stands on its own; the
CAPABILITY numbers should be re-earned with a clean tree before being
quoted in the P2 base decision.
