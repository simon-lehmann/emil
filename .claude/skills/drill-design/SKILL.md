---
name: drill-design
description: The rules for designing drill scenarios (train/stages/stages.json) that manufacture honest training data — far goals, world-truth predicates, no exploitable metrics, no baked-in handicaps. Invoke BEFORE adding or editing a scenario, a success predicate, a milestone, a seed ladder, or a companion script. Triggers - "add a stage/drill/scenario", "new rung", "success criteria", "he games the drill", "make the drill harder/easier", "teach him X with a scenario".
---

# Drill design: instrument the destination, not the path

A drill exists to manufacture trajectories worth training on. The scenario
names a **far goal**; the path there — the decisions, the ordering, the
recoveries — is the behavior under test and becomes the SFT data
(turns-to-outcome selection keeps the efficient paths). The moment a scenario
scripts the path, checks the path, or hints the path, it stops producing
decisions and starts producing compliance.

So: give him "a wooden pickaxe" and measure the pickaxe. The logs → planks →
table → **place it** → sticks → craft chain is what we want him to *derive*,
which is exactly why no probe may mention it as anything but a milestone.

## The laziest-policy test

Before a predicate ships, write down the laziest policy that fires it. If that
policy is not the capability, redesign — usually the geometry, not the number.

Case study (registry v9→v10): `followed` counted polls where Emil was near the
companion. The companion's last waypoint idled 600 s near spawn — so *standing
still* completed a following drill. The v10 patch gates on leader motion; the
real fix is v11's shape: the leader walks **around a corner** to a thing, and
success is Emil arriving where the thing is. Loitering cannot fire it, because
the destination is not observable from the loiter spot. When geometry encodes
the predicate ("inside the pocket" ⇔ "went and looked"), the metric has no
seam to game.

Numbers picked from theory are provisional by default: targets, radii and
timeouts get calibrated from the first real batch (the v10 registry carries
exactly this note on `followed: 14`). A drill that has never produced a batch
has never had its predicate tested.

## Terminal success, always

Every stage ends: a world-truth predicate the runner can check from outside
(rcon — inventory contains X, entity inside box Y, block placed at Z), a time
budget, and guards. No proximity-forever metrics, no "survive N polls" as the
headline outcome. Purpose-shaped trajectories — invitation → pursuit → payoff
— are better data than open-ended states, and they give selection a clean
turns-to-outcome denominator.

World-truth means the *world*, not the harness's opinion: if the predicate
can be true while the capability was not exercised, or false while it was
(the scaffolding died, see below), it is measuring the wrong thing.

## Instruction is diegetic, goal-only

Goals arrive as a **character speaking** (tellraw from the companion NPC) —
never as harness text. And the character names the goal, never the steps:

| ✗ | ✓ |
| --- | --- |
| "craft planks, then a crafting table, place it, then…" | "could you make me a wooden pickaxe?" |
| "follow me — if you lose me, walk to where you last saw me" | "I found something amazing, come look!" |

Chat is training data. A step list in an NPC's mouth trains the same
dependence as a harness hint (harness-not-oracle) — it just launders the
provenance. If the drill only works when the NPC explains the method, the
drill is testing reading, not the capability.

## Perception parity before difficulty

Never build a drill around an information gap **the game does not impose on
players**. Check first: does a vanilla player at that spot have a channel Emil
lacks?

Case study: following breaks at corners because Emil has no locator bar and no
through-wall name tags — every vanilla player has both. A follow drill built
on that gap trains blind-corner search, bakes the handicap into the weights,
and is voided (obs era cut) the day the channel is added. Order of
operations: **fix the channel, then drill the behavior.** Difficulty must come
from the task, never from blindness a player wouldn't share. (The mirror rule
also holds: the channel gives what the game gives — direction, not
coordinates — or the drill trains x-ray. See harness-not-oracle.)

## Seed ladders isolate one link

Rungs differ by exactly one new capability link, strictly easier below:

- rung 0: table already placed, logs in hand — *use the station that exists*
- rung 1: logs only — *derive planks → table → place → sticks*
- rung 2: an axe and standing trees — *acquire, then all of the above*

If a rung introduces two new links, split it: when it fails you must know
which link broke. A rung whose new link is untestable in isolation is not a
rung, it's a hope. The seed's whole job is to place the missing link — the
world state does the teaching, not the text.

## Scaffolding is invisible and never blamed

- All builds finish before the go signal; Emil's first observation is a world
  that could always have been that way.
- Zero stage references reach the brain or the training rows' `messages` —
  stage identity lives in `meta` only (P1). Probes are rcon-side; the
  companion is a character, not a narrator.
- Scaffolding failures are `env_fail`, never Emil's failure — a dead mock or
  companion records a scaffolding outcome, not a capability outcome
  (attribution poisons selection otherwise). Same family as
  "interrupted ≠ failed".

## Registry discipline

- Behavior change → `registry_version` bump; results-row shape change → jq
  template + contract test in the same commit; golden rows are captured from
  real batches, never hand-edited into agreement.
- A new stage lands with: site (geometry stated), seeds (ladder rationale),
  success + milestones (each rcon-checkable), guards, time budget, and a
  comment saying what the laziest passing policy is and why it can't pass.
- Drills always train, never val; the drill's organic near-dup twins pin to
  train with it (build_dataset does this — don't defeat it with a scenario
  that clones an organic episode verbatim).

## First batch gets an interaction scorecard pass (MANDATORY, 2026-08-07)

A stage's score says whether he won; it does not say whether the episodes
are worth training on. Run `eval/interaction_scorecard.py` over every new
stage's first batch alongside audit_drill (it is free — no GPU, seconds per
batch). Pathological interaction numbers — verbatim-repeat streaks,
fighting-the-breaker, stacking onto failed queued calls — mean the batch
recorded Emil fighting the harness, and turns-to-outcome selection will
happily pick the trajectory that fought most efficiently. That is compliance
data wearing a capability costume.

Read it as a fork: if the pathology tracks a harness surface (one cause
class, one tool), fix the surface (harness-not-oracle now requires the same
scorecard on that side) — if it tracks the scenario (a streak at one
coordinate = an unreachable target seeded into the site), fix the stage.
Either way the batch does not enter training until a re-run scores clean;
calibrating `par_turns` from a fighting batch bakes the fighting into the
par.

## When you catch yourself

The tells: a probe that counts *states* instead of checking an *outcome*; an
NPC line containing "then"; a rung note saying "also tests…"; a difficulty
knob that works by hiding information; a target number with no batch behind
it. Each one is this file in miniature — stop and redesign.
