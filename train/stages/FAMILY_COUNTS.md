# FAMILY_COUNTS — BREADTH_PLAN §3 reconciled against what W1 actually mined

**Status: this file supersedes BREADTH_PLAN.md §3's count table.** That table is a
set of targets written before the corpus was mined; this one is measured off
`train/stages/candidates.jsonl` (83 candidates as first mined, deduped from 86 raw
across 10 miner groups / 37 sheets; **75 rows on disk today** — see §0) and
`train/stages/stages.json` (registry v23, 43 stages, 12 families). Where the two
disagree, this file is what W2 and W3 read.

The plan said the counts were targets and that mining would find some families
thinner and others richer. It found **one** family richer and **fifteen**
thinner. That is the correction.

## 0. The live numbers — post-W2 merge, measured 2026-08-06

**The W2 re-ladder wave has landed, and its measured output supersedes every
planning number in this section, §4 and §5.** Measured off
`train/stages/ladders.json` (the mechanical merge of the 23 family shards) and
`LADDERS_REPORT.md`, not asserted:

| | measured |
|---|---:|
| families in the merge | **23** |
| ladders | **45** |
| rungs | **55** |
| …new (id not among registry v24's 43 live stage ids) | **42** |
| …cited in-place edits to already-shipped stages | **12** |
| …renamed | **1** — `craft_pickaxe_t2` → `errand_tool_t0` (ships today under the old id; no rollout row exists for any `craft_pickaxe_*`, so the rename is free on disk) |
| candidate/ladder records preserved in `ladders.json.culled` | **184** (151 dropped / 25 collapsed / 8 split) |

(The 45 is the cross-family audit's ladder count, at 1.60 rungs/ladder with 26
singletons; `ladders.json` itself holds 36 ladder *objects*, because the audit
also counts the shipped-only ladders the shards' family profiles carry.)

**Of the 43 new-or-renamed rungs, only 18 are clear to author and enable
today.** The other 25 split two ways, and the split is the trap §4 and §5 are
rewritten around:

- **16 carry a named pre-authoring probe or registry repair in their own
  `gate` array with `requires.blocked_by` EMPTY** — so they would *lint* as
  unblocked. Two of them (`enemies`' `zombie_pack_high_ground_t0` /
  `cave_spider_spawner_t0`) are even marked `enabled_on_merge: true` while
  their own gate entry says the probe "blocks: authoring". Treat a non-empty
  `gate`, never `enabled_on_merge`, as the signal that something must land
  first (LADDERS_REPORT §6 item 1).
- **9 carry a taxonomy blocker in `requires.blocked_by`** and must ship
  `enabled: false`. Measured off the file: **G1 ×4** (`brew_awkward_t0/t1/t2`,
  `recovery_regear_t1`), **G2 ×1** riding with one of the G1s
  (`brew_awkward_t2`), **B4 ×5** (`elytra` ×4 + `dragon_crystal_clear_t0`),
  **B6 ×1** (`dragon_crystal_clear_t0`, which since taxonomy v8 also carries
  **GAP-A**). LADDERS_REPORT §1's parenthetical reads "G1 ×3"; the file says
  four — the report under-counts `recovery_regear_t1`.

18 + 16 + 9 = 43.

**The registry lands at ~97 stages (43 + ~54), not §1's ~124 and not §2's
~170.** The ~54 is the audit's *stage* count against the 42 new *rungs* — a
few rungs fork into more than one stage object by their shard's own
declaration (e.g. `mine`'s rung-2 fork of two). The audit row, verbatim from
the merge: "26 of 45 ladders are singletons at 1.60 rungs/ladder; the wave
delivers 54 new stages so the registry lands at ~97, not ~124 and not ~170,
and every downstream number planned against those figures is wrong."

**Two families deliberately ship ZERO new rungs, argued rather than
overlooked**: `nether_structures` (its own critic re-applied the
"two shipped stages spliced" test to its last surviving rung and it failed;
the residue is a documented defect in the shipped `nether:waste` site plus
three probe items) and `redstone` (cut to `eval/bench.sh`, reconfirmed for
the fifth time). `wood` ships one cited unchanged reference and zero new
rungs.

> **Record — the post-W1c candidate counts (measured 2026-08-06, pre-W2
> merge).** Kept below as the record of what W2 was handed; W2's cull has
> spent it (the 184 `culled` records above), so the "53 vs 48" carry number
> is no longer the number to carry. The live accounting is the W2 block
> above.

**`candidates.jsonl` holds 75 rows.** §1's table below is the pre-prune **83** and
is retained as the record of what the corpus yielded; it is no longer the count.
Read this section for the count, §1 for the arithmetic behind it.

The path was `86 raw → 83 deduped → 53` (W1's refuter cut 30 at blocker severity)
`→ 61` (W1b added 8 survivors from the three-family re-mine) `→ 75` (W1c added 14
of 16 survivors from the four-family sheets-first re-mine; 2 dropped at merge as
capability duplicates — see the W1c addendum below). Measured off the file, not
asserted:

| | rows |
|---|---:|
| candidates in `candidates.jsonl` | **75** |
| carrying a non-empty `requires.blocked_by` | **22** |
| authorable by that measure | **53** |
| …minus rows whose blocker exists only in prose (G1/G2/G3 gates named in ladders files) | **48** |
| shipped stages in registry v24 | 43 |
| distinct `ladder_hint.ladder` ids | 55 |
| …of them singletons (one rung, nothing below) | 41 |

**53 vs 48 is the number to carry** (updated at the 2026-08-06 W1c count; the
B1 rows still carry the id in `blocked_by` pending the live-restart half of the
fix). `blocked_by` undercounts, because taxonomy v6
defines no id for the item-component probe (G1), the `GlassBottle`/`uses_bare_use`
hole (G2) or the non-Food-Consumable hole (G3), and CANDIDATES_REPORT §6.9's
B8/B9 precedent forbids writing an undefined blocker into `requires.blocked_by`.
Five rows are gated in prose only: `brew_awkward_t0/t1/t2` (G1, +G2 on t2),
`ruined_portal_loot_t0` (G1) and `raid_defend_t0` (G3). **W2's first act is to
give G1/G2/G3 taxonomy ids so this stops being a prose fact.** *(DONE
2026-08-03, taxonomy v7: G1/G2/G3 exist, and all five rows now carry the id in
`blocked_by` in the ladders files — the brew rungs in
`ladders/brew_enchant.json` + `ladders.json`, the two dropped records in
`ladders/structures_ow.json` / `ladders/enemies.json` + `ladders.json`. The
same edit flipped B1 to fixed — the five husbandry stages re-enabled at
registry v24 — so the 21-blocked / 40-authorable split above is stale on the
B1 axis too; re-measure at the next count.)*

Per-family, against §1's pre-prune `cand` column:

`enemies 9→3→8→13` · `structures_ow 7→1→4` · `caves 3→3→5` · `prep_nether 1→1→5`
· `brew_enchant 3→0→3` · `redstone 5→0` · `villager 8→6` · `water_ocean 6→4` ·
`end 11→10` · `nether_structures 5→4` · `elytra 4→3` · `shelter 2→1` ·
`mine 2→1` · `farm 2→1`. All others unchanged.
Blockers now land as: `end` B6×7 (1 also B7, 1 also B4) · `villager` B1×5 (1 also
B4) · `nether_structures` B7×3 · `elytra` B4×3 · `water_ocean` B1×2 ·
`husbandry` B4×1 · `enemies` B4×1 (W1c's `blaze_snowball_t0`, the probe case for
splitting B4's throwable arm).

### W1c addendum — the four-family re-mine with sheets + floor, 2026-08-06

W1c re-mined the four families whose knowledge sheets did not exist until
2026-08-03 (`hostile-mob-counterplay.md`, `overworld-structures.md`,
`caves-descent-return.md`, `nether-preparation.md` — corpus commit `a19007c`),
with **both rulers attached from the start**: the sheet in front of the miner and
`CAPABILITY_FLOOR.md` in front of the refuter. Yield per family: **enemies +5**
(pack_high_ground, a 2-rung headroom_refuge ladder, spawner_source, and
`blaze_snowball_t0` merging blocked on B4), **structures_ow +3** (a 2-rung
tnt_chamber ladder + village_supply), **caves +2** (caves_geode,
caves_lava_pocket — the first candidate making the `sounds` channel's unseen-lava
report load-bearing), **prep_nether +4** (a 3-rung obsidian_for_the_door
acquisition ladder + the crying-obsidian repair rung that survives
`portal_repair_t0`'s refutation). **Kill rate: 0 of 16 at the refute step (0%),
against W1's 48 of 83 (58%) and W1b's 11 of 20 (55%).** Every W1c refuter finding
landed as a repair, batch-gate or pre-authoring probe in `w1_audit`
(`"from": "W1c refuter"`) instead of a kill — the sheets-first + floor-first
combination is the difference, and it is the measured endpoint of the trend §
"The counts are now measured twice" describes. The merge step then dropped 2 of
the 16 as capability duplicates (total attrition 2/16, 12.5%):
`mansion_totem_hunt_t0` (same 'press the caster, not the adds' selection link as
the existing `evoker_rush_t0`, as the refuter's own finding flagged; its residue —
a LOCATE_STRUCTURES mansion extension, siting probe, and unfakeable totem-pickup
completion — is recorded for revival if W2 rules the residue a new link) and
`spawner_corridor_break_t0` (same break-the-source capability as fellow survivor
`cave_spider_spawner_t0` once the refuter's own restatement removed the
light-discipline half; the mineshaft-dressed longer-corridor variant is recorded
as a possible rung above `spawner_source`, not a separate capability).

### The counts are now measured twice

This is the methodological change W1b bought, and it is why the two thin families
that got re-mined came back differently.

1. **Against the corpus** — does a knowledge sheet document the capability at
   all? This is what W1 measured, and it is what §1's table and §2's rung
   shortfall are about. It is a ceiling on *what may honestly be authored*:
   authoring past the corpus trains against the base model's priors instead of
   the RAG Emil actually retrieves.
2. **Against the floor** — can Emil *perceive* the cue and *express* the act, and
   does the body already perform the capability for him?
   **[CAPABILITY_FLOOR.md](CAPABILITY_FLOOR.md)**, extracted from `bot/src`, is
   that second ruler. It did not exist for W1, and its absence is the single
   documented cause of W1's failure rate: 48 of 83 candidates refuted, **28 of
   them on harness facts one grep away in `bot/src`**.

A family can be rich on the first ruler and empty on the second — that is exactly
`redstone` (5 mechanically honest candidates, 0 authorable, because no mechanism
component is in `NOTABLE_STATES`), and it is why `redstone` reads 0 above rather
than 5. **A `cand` number is only meaningful with both rulers applied.**

The re-mine measured the floor's effect directly: W1b refuted 11 of 20 (55%)
against W1's 48 of 83 (58%) — but only **5 of the 11 died on a harness fact**
(45%, against W1's 58%), and only 4 on a hole in the floor itself. W1's signature
failure, inventing perception that does not exist, did not recur once in 20
candidates. **The remaining loss is no longer ignorance of the harness; it is the
laziest-policy test, which belongs to the `drill-design` skill, not to this page.**
Raising the miner tier without the floor in front of it would have bought back
about half; the floor is what bought the other half.

Two consequences for W2, both binding:

- **The floor has four known holes**, each one a W1b candidate's cause of death:
  §5 is wrong about engine-off (`hunt` still tracks and swings via
  `Activity::HuntMob`), §1.3 renders `' closing'` without defining it as a
  velocity heuristic rather than an aggro flag, §2.2's hardcoded-off list is
  missing the non-Food-Consumable drink hole, and §5 gives the actor *minimum*
  (12 m) but no per-site prepared *maximum*. Patch them before W3 authors.
  *(ALL FOUR PATCHED as of 2026-08-03 and re-verified against `bot/src` /
  `run_stages.sh`: the engine-off correction and the `closing` definition were
  already in the floor and check out against `activity.rs:666`/`235`/`240` and
  `observe.rs:1150`–`1164`; the drink hole is §2.2 item 6 and now cross-refs
  its taxonomy id **G3** (with G2 for the GlassBottle fill); and §5 now carries
  the full per-site prepared-extent table with the legal actor band per site,
  derived from `build_site()` via `lint_stages.load_site_radii`.)*
- **`minecraft.picked_up:<item>` counts ground pickups only** — vanilla awards it
  from `ItemEntity.playerTouch`, never from a container menu, and all 18 shipped
  `picked_up` criteria are mined blocks, crop drops or mob drops. Nobody had
  written this down. It means `structures_ow` has **no honest completion for
  "loot a chest"** today, and it is why G1 is the highest-value single runner
  change available.

Per-family reasons for the W1 prune are in
**[CANDIDATES_REPORT.md](CANDIDATES_REPORT.md)** §2 and §5; that report is still
what W2 reads first. The W1b survivors carry their refuter findings in `w1_audit`
with `"from": "W1b refuter"`; the W1c survivors likewise with
`"from": "W1c refuter"`.

---

Written 2026-08-03. §0 counts and W1c addendum updated 2026-08-06 (W1c merge).
Sources: `candidates.jsonl`, `stages.json` (v23),
`taxonomy.json` (v6), `W0_REPORT.md` §4, §5.4, §12.
§0, §4 and §5 rewritten 2026-08-06 against the measured W2 merge — sources
for those three sections are now `ladders.json`, `LADDERS_REPORT.md`,
`stages.json` (v24) and `taxonomy.json` (v8); superseded numbers are kept
below their replacements as annotated records, per this file's own
convention.

### W3 final — the authoring program is complete, measured 2026-08-07

All 15 W3 waves have run (order per §4; per-wave records in
`train/stages/authored/<family>/REPORT.md`, held rungs in
`needs_human.jsonl`, 31 rows). Measured off `stages.json` v44 / taxonomy v10:

| | measured |
|---|---:|
| registry | **68 stages** (v24's 43 + 25 new ids merged) |
| …enabled | **55** |
| …disabled | **13** (2 combat pinned-fatal · 3 brew G1/G2 · 4 elytra B4 · 3 herd runner/probe gates · 1 fetch probe gate) |
| cited in-place repairs landed | **6 of 12** — `mine_smelt_t3`, `herd_breed_t0`, `herd_meat_t0`, `night_wait_t1`, `instruction_craft`, `follow_show` (+ the two un-gated prose repairs R4/R5 at v44) |
| …cited repairs authored but NOT applied | 3 herd (stages disabled instead; gates H-A/H-B/FENCES open) + `combat_retreat` (probe-refuted, respec needed) |
| rungs held for a human | `errand_tool_t0` (family-size decision), `combat_retreat`, the herd trio, 2 prep_nether (PRE-C/D/E), `dragon_crystal_clear_t0` (refuted, held) |
| rename executed | **0 of 1** — `craft_pickaxe_t2` → `errand_tool_t0` waits on the errand_tool gate choice |
| lint | 2 fatal (the pinned combat pair, unchanged) · 75 notes · 66 uncalibrated |

Against §0's prediction: 18 predicted clear, **25 new ids actually merged**
(17 enabled + 8 merged disabled on their gates) — the gap is the merged-
disabled channel §4's waves adopted (brew, elytra, fetch), which the
prediction counted as "not authorable today". **No number in this registry
has a batch behind it newer than v14** — every W3 stage ships
`R8.uncalibrated`, and W4 (smoke/calibration batches, vLLM required) is the
program's next phase. The consolidated runner/bot debt the waves accumulated
is in `train/stages/RUNNER_DEBT.md`.

---

## 1. The corrected table

`target` is BREADTH_PLAN §3. `today` is stages already in registry v23.
`cand` is candidates in `candidates.jsonl`. `blk` is candidates carrying a
non-empty `requires.blocked_by`.

> **This table is the pre-prune 83 and is kept as the record of what the corpus
> yielded.** For the live counts read **§0**. Its `today` column (registry v23,
> 43 stages) is still current.

| Family | target | today | cand | blk | by which blocker | verdict |
|---|---:|---:|---:|---:|---|---|
| `prep_nether` | 12 | 0 | **1** | 0 | — | thinner |
| `portal` | 14 | 2 | **4** | 0 | — | thinner |
| `nether_travel` | 12 | 0 | **2** | 0 | — | thinner |
| `nether_structures` | 16 | 0 | **5** | 3 | B7 ×3 | thinner |
| `enemies` | 30 | 0 | **9** | 0 | — | thinner (instruction-limited, re-mine) |
| `caves` | 14 | 0 | **3** | 0 | — | thinner |
| `structures_ow` | 20 | 1 | **7** | 0 | — | thinner |
| `end` | 16 | 0 | **11** | 8 | B6 ×7 (1 also B7, 1 also B4), B4 ×1 | on target in count, 73% blocked |
| `elytra` | 8 | 0 | **4** | 4 | B4 ×4 | thinner, but complete as a ladder |
| `villager` | 10 | 0 | **8** | 6 | B1 ×6 (1 also B4) | on target |
| `husbandry` | 5 | 5 | **1** | 1 | B4 ×1 | **richer** |
| `brew_enchant` | 12 | 0 | **3** | 0 | — | thinner |
| `water_ocean` | 8 | 0 | **6** | 2 | B1 ×2 | on target |
| `redstone` | 6 | 0 | **5** | 0 | — | **should be cut** |
| — 14 plan families — | **183** | **8** | **69** | **24** | | |
| `build` | (in ~37) | 2 | **4** | 0 | — | thinner vs the implied ~70 |
| `shelter` | (in ~37) | 1 | **2** | 0 | — | thinner |
| `recovery` | (in ~37) | 1 | **2** | 0 | — | thinner |
| `mine` | (in ~37) | 11 | **2** | 0 | — | thinner |
| `farm` | (in ~37) | 5 | **2** | 0 | — | thinner |
| `wood` | (in ~37) | 1 | **2** | 0 | — | thinner |
| `combat` | (in ~37) | 6 | **0** | 0 | — | thinner (absorbed by `enemies`) |
| `social` | (in ~37) | 7 | **0** | 0 | — | thinner |
| `focus` | (in ~37) | 1 | **0** | 0 | — | thinner |
| — 9 existing families — | ~37 + ~70 | **35** | **14** | **0** | | |
| **TOTAL** | **~290** | **43** | **83** | **24** | | |

### The plan's own arithmetic, for the record

§3's rows sum to **183** new + **~37** existing = **220**, not 290. The headline
"~290 authored" therefore already assumed **~70 unenumerated rungs** on the ten
existing families ("plus calibration rungs where a ladder has a hole"). W1 found
**14**. Any reconciliation that compares 83 against 290 is comparing against a
number 70 of which was never written down.

### The real achievable registry size

| Scenario | Stages | Of which runnable day one |
|---|---:|---:|
| Registry today (v23) | 43 | 36 |
| + every candidate authored, W2 as currently specced (cull collapses, split two-link rungs) | **~124** | **~95** |
| + W2 also authors a floor rung under each singleton ladder (see §2) | **~170** | **~135** |
| BREADTH_PLAN §3 headline | ~290 | ~230 |

The middle row is the honest planning number: **~124 stages, ~95 of them
enabled**, on W2's current mandate. `43 + 83 = 126`, minus ~5 W2 culls already
flagged in the candidates' own `w1_note` fields (`villager_economy_t1` collapse,
`witch_close_t0` unpriced guard, `end_step_t0` near-twin of `portal_step_t0`,
`nether_fortress_reach_t0` near-twin of `desert_temple_reach_t0`, one of
`mineshaft_loot_t0`/`stronghold_library_t0` on the depth-luck problem), plus ~3
splits the notes also name.

**290 is not reachable from these 37 sheets.** Not because the miners were lazy —
see §2 for what they actually hit — but because the corpus contains ~64 distinct
capabilities, and 290 counted rungs.

---

## 2. Why the shortfall is a RUNG shortfall, not a capability shortfall

This is the single most useful number in the file, and it is the one W2 has to
act on.

The 83 candidates carry **64 distinct `ladder_hint.ladder` ids** (pre-prune; the
61 rows on disk today carry **46**, of which **35** are singletons — §0. The
shortfall this section describes survived the prune and the re-mine unchanged):

| Rungs on a ladder | Ladders |
|---:|---:|
| 1 | 49 |
| 2 | 12 |
| 3 | 2 |
| 4 | 1 |

**1.30 rungs per ladder.** BREADTH_PLAN assumed t0/t1/t2 — three. The miners were
instructed to return capabilities with checkable predicates, and that is exactly
what they returned: 64 capabilities, mostly at whatever rung the sheet described.
**49 ladders are a single rung with nothing below it.**

Drill-design's seed-ladder rule ("rung 0: table already placed, logs in hand")
means a floor rung under a singleton is usually a *real* rung, not a manufactured
one — it is the same task with the missing link handed over. W2's mandate as
written in BREADTH_PLAN §4 is subtractive only: "which candidates collapse into
one, which are two links wide and must split, which are blocked". **W2 must also
be told to author floor rungs**, or the registry lands at ~124 and every ladder
in it is a cliff.

Guidance for W2, in priority order:

1. Every singleton ladder gets a floor rung **only if** the floor is one real
   removed link (the station already placed, the ingredient already in the kit,
   the mob already in the pen). If the honest floor is "do the same thing with a
   shorter walk", there is no rung — say so and leave the singleton.
2. Do not build to t2 for symmetry. A third rung with no new link is exactly the
   "also tests…" tell drill-design names.
3. Realistic yield: ~2 rungs average across the 64 ladders → **~130 new stages,
   ~170 total**. That is the ceiling worth planning against.

---

## 3. Per-family verdicts, one line each

**`prep_nether` — thinner (1/12).** The corpus's own answer, not an oversight:
the four nether sheets describe the departure checklist in prose (bring gold
armor, do not bring a bed) and almost none of it has a completion an rcon probe
can read from outside; the one sibling that did, `prep_nether_obsidian_tier_t0`,
merged into `mine_diamond_t0` as the same tier-gate link. Author the 1, do not
hunt for 11 more.

**`portal` — thinner (4 + 2 authored / 14). GATE LIFTED 2026-08-03.** Three of the
four complete on `dimension_is == the_nether`, i.e. on azalea surviving a **real**
portal transition, which W1 could not show (`W0_REPORT.md` §5.4 —
`probe_dimensions.sh` only moved the body server-side). **W1b ran the experiment
and the outbound half passed** (`probe_portal.sh` on stage side a,
`results/portal-20260803-110012`): the body was in `minecraft:the_nether` 4 s
after being placed in a lit frame — the vanilla mechanic, not an
`execute in <dim> run tp` — azalea survived it, its own observation read
`the_nether` with no entity-registry desync, the landing was survivable at 20.0
hp, and vanilla created a destination portal at the arrival cell. **Portal is an
authoring task. Author all four.** Two caveats, carried on each row's `w1_audit`:
the **return leg is NOT SHOWN** (120 s and 35 placements at the arrival cell and
he never came back — recorded as not shown, not disproven), so no cross-dimension
round trip may be designed and a nether rollout has to end in the nether; and one
probe check still failed (`survive-log`), so outbound is proven at the world level
and not certified clean at the log level. **The proof does not transfer to `end`:**
it exercised the nether portal block only, so `end_step_t0` and
`end_frame_complete_t1` stay gated on B6 *and* now on needing their own transit
proof.

**`nether_travel` — thinner (2/12).** Both need `site_nether`, the most expensive
scaffold in the runner (sealed shell + doubled lava purge, and one seed still let
116 lava blocks back in). One of the two, `nether_lava_crossing_t0`, is a
near-twin of the registry's `mine_lava_t2` and survives only on the boundary W1
drew. Cheap to author, expensive to run, small.

**`nether_structures` — thinner (5/16), 3 blocked on B7.** The two authorable
rungs are `ancient_debris_strip_t0` (a `nether:*` site with a depth, no structure
siting — exactly as the plan predicted) and `netherite_upgrade_t0`, which W2 must
re-home: it is an overworld station transform and that is the shape
`brew_enchant` owns.

**`enemies` — thinner as mined (9/30), but NOT corpus-limited.** This is the
biggest absolute shortfall (−21) and the one worth a second pass.
`mobs-roster-reference.md`'s hostile table names **43 mobs**; the candidates
cover 7.
The reason is mechanical: for most mobs the completion is the same predicate
(`minecraft.killed:<mob> >= 1`) and the *drill* lives in the guard (damage cap,
`no_death`, `item_lost`) — so the miners only emitted a candidate where the sheet
gave them a number to price the guard with. Re-mine
`mobs-roster-reference.md` + `threats-combat-survival.md` with the instruction
"the completion is the kill; the capability is the guard", and expect **18–22**.
Two flags to carry: `witch_close_t0` dies at W2 unless its damage cap is priced
off a measured number, and `raid_defend_t0` needs a village (`locate:`) and is
the family's one long rollout.

**`caves` — thinner (3/14).** All three are honest, all three are `in_box`
traversal with no new runner feature, and the family is the cheapest new one in
the plan. It is small because `mine` already owns most underground work — W1's
boundary is that `mine` owns tunnels *he dug*, `caves` owns terrain he did not.
Keep the boundary load-bearing or `caves_pit_return_t0` collapses into
`mine_round_trip_t3`.

**`structures_ow` — thinner (7 + 1 authored / 20).** The plan already knew
monument and shipwreck were out (wet join columns) and mansion/outpost are not in
`LOCATE_STRUCTURES`. New problem the candidates surfaced: `locate:` puts the join
pocket on the **surface above** the structure with no depth named, so
`mineshaft_loot_t0` and `stronghold_library_t0` ("dig down and find it inside the
budget") carry a luck component the site cannot remove. Price it or drop to 5.

**`end` — on target in count (11/16), 73% blocked.** The richest new family the
miners produced, and 8 of 11 land disabled. Three rungs dodge B6 entirely
(`end_step_t0`, `end_frame_complete_t1`, `eye_of_ender_craft_t0` — all
overworld-sited, because a vanilla end portal generates its own arrival
platform), which contradicts BREADTH_PLAN §3's blanket `B6 B4` gate on the
family. Ladder-order defect W2 must fix: as mined, `dragon_fight` rung 0 is the
perch melee and rung 1 is clearing the crystal ring, so rung 1 does not build on
rung 0.

**`elytra` — thinner (4/8), but the 4 rungs ARE the whole capability.** takeoff →
boost → terrain-follow → return trip is a complete, correctly-ordered ladder with
one new link per rung. The plan's 8 was double-counting. All four blocked on B4;
author them disabled and stop.

**`villager` — on target (8/10).** And **2 of the 8 are not blocked by B1** —
`villager_iron_golem_t0` and `villager_golem_sightline_t0` are block placement and
one block break, no entity right-click anywhere. BREADTH_PLAN §3's blanket `B1`
gate on the family is wrong. `villager_economy_t1` is a flagged collapse
(`traded_with_villager >= 3` is t0's predicate plus one; the stat cannot see
*which* villager traded).

**`husbandry` — richer (5 authored + 1 / 5).** The only family that beat its
target. The new one, `flock_hatch_t0`, is blocked by **B4, not B1** — throwing
eggs at a flock is the one husbandry mechanic that never right-clicks a creature,
and it dispatches through the same bare-use path as ender pearls. It unblocks on
a different fix from the other five.

**`brew_enchant` — thinner (3/12).** All three are one clean ladder
(`brew_fire_resist` t0/t1/t2) with one real new link per rung — the best-shaped
ladder in the whole candidate file, and a good W3 shakedown for ladder handling.
The other 9 the plan wanted (enchanting table + lapis, anvil combine, grindstone)
produced nothing: `diamonds-enchanting-basics.md` and
`enchantments-reference.md` describe outcomes an rcon probe cannot read (which
enchantment landed on which tool is item-component state, and item component ids
are still refused by the linter — `W0_REPORT.md` §10.4). Do not author them
before that hole closes.

**`water_ocean` — on target (6/8).** And the plan's "un-authorable today, the
linter refuses every boat id" note is **stale** — the name universe closed
2026-08-02 (`W0_REPORT.md` §10.2, 0 refused / 0 ghosts). 4 of 6 are authorable
now; only the two `boat_crossing` rungs need B1.

**`redstone` — SHOULD BE CUT.** Five candidates, all mechanically honest, and
**all five complete on exactly one tool call after arrival**: press the button
(t0), place one repeater (t1), press the flush button, flip one lever, break one
pressure plate. That is a recognition test, not a drill. Drill-design's whole
premise is that the *path* to a far goal is the behavior under test and becomes
the SFT data; a 2-turn trajectory gives turns-to-outcome selection no dynamic
range and `par_turns` no room to discriminate. These belong in the **bench**
(`eval/bench.sh` — "does he know an iron door ignores a hand click") where a
one-call answer is the right shape. Recommendation: author **0** as drills, file
the five as bench items, and reclaim the slot. The plan already marks the family
low priority; this is the reason.

**Existing 9 families — 14 candidates against ~70 implied.** `build` (4) is the
most valuable of them because two of its four (`build_hut_t2`, `build_roof_t0`)
are the completion `build_hut_t1`'s own comment says it was written for, before
`block_at` existed — authoring them pays down named registry debt. `combat` (0),
`social` (0) and `focus` (0) produced nothing: the corpus is a game reference and
those three families are about the harness, not the game.

---

## 4. Authoring order for W3

> **Rewritten 2026-08-06 against the measured W2 merge.** The `order` column
> below is `ladders.json`'s own — carried from this section's previous table,
> and **stale on two rows the merge itself flags**
> (`ladders.json.boundaries_order_note`; LADDERS_REPORT §2 reading notes):
> `villager`'s 12 was assigned when the family's wave was "blocked, B1", and
> B1 is fixed (registry v24) with both villager rungs shipping on an empty
> `blocked_by`, so 12 no longer reflects cost; `enemies`' 4 assumed 9–13
> authorable stages from the re-mine and the wave shipped 2, both still
> pending a mandatory pre-authoring probe. `combat`/`social`/`focus` never
> had a written wave number (0 mined candidates) — 14 is asserted
> lowest-priority, not carried. The pre-W2 plan this table replaces is kept
> further down as the record.

`new` = new rungs authored by W2 (42 total; the `errand_tool_t0` rename is
counted in wave 14's clear column, making the 43 new-or-renamed). `clear` /
`gated` / `blocked` are §0's three-way split per wave.

| order | wave | new | clear | gated | blocked | note |
|---:|---|---:|---:|---:|---:|---|
| 1 | `build` | 3 | 3 | 0 | 0 | + 1 cited edit; `build_walls_t1` and `build_roof_t2` repair `build_hut_t1`'s stated predicate debt; `build_pillar_reach_t0` is the vertical-ascent floor the `end` shard defers to |
| 2 | `caves` | 2 | 1 | 1 | 0 | `caves_ravine_cross_t0` clear (cheapest new family in the wave); `caves_lava_pocket_t0` gated on PRE-CAVES-A |
| 3 | `brew_enchant` | 3 | 0 | 0 | 3 | all G1, `brew_awkward_t2` also G2 — author, ship disabled |
| 4 | `enemies` | 2 | 0 | 2 | 0 | PRE-E1 / PRE-E2 block *authoring* yet both rungs are marked `enabled_on_merge: true` — §0's trap, and the stale-order row |
| 5 | `farm` / `mine` / `recovery` / `shelter` / `wood` | 6 | 4 | 1 | 1 | farm's 2 and `recovery_regear_t0`, `shelter_seal_dig_t0` clear; `mine_smelt_stock_t2` gated on 3 registry repairs discharged in its own merge commit; `recovery_regear_t1` blocked G1; wood 0 new by refusal |
| 6 | `water_ocean` | 4 | 1 | 3 | 0 | `boat_afloat_t0` clear; `boat_crossing_t0/t1` gated on `riding_in_box` (minted present:false at taxonomy v8) + a riding observation field; `boat_crossing_t2` on B9 (proposed, still no id) + `arena:channel` + the swim-policy experiment |
| 7 | `portal` | 5 | 0 | 5 | 0 | all gated PRE-1/PRE-3/PRE-4; the shard re-authors the two shipped ids (`portal_step_t0`, `portal_cast_t0`) under their own names — count portal by its gates, not by id novelty |
| 8 | `structures_ow` | 2 | 1 | 1 | 0 | `tnt_chamber_salvage_t0` clear (the one addition that does not ride the G1 chest-loot defect); `ruined_portal_quarry_t0` gated (desert-variant locate + N-window measurement); + 1 cited |
| 9 | `nether_travel` / `prep_nether` | 5 | 3 | 2 | 0 | nether_travel's 3 all clear; prep_nether's 2 gated PRE-C/D/E |
| 10 | `nether_structures` | **0** | — | — | — | deliberate zero (§0) — the family's output is a site defect plus three probe items |
| 11 | `end` | 1 | 0 | 0 | 1 | `dragon_crystal_clear_t0`, blocked B6 + B4 + GAP-A — an authored-disabled record, no rollout cost |
| 12 | `villager` | 2 | 2 | 0 | 0 | both clear, first rungs to exploit the B1 fix — order stale, see the block above |
| 13 | `elytra` / `husbandry` | 6 | 1 | 1 | 4 | elytra ×4 all B4; `herd_milk_t0` clear, `herd_meat_fetch_t1` gated BEEF-PICKUP; husbandry also carries 5 cited edits, 3 of which recommend disabling currently-*enabled* `herd_*` stages (§5) |
| 14 | `combat` / `focus` / `social` | 1 | 2 | 0 | 0 | `errand_deliver_t1` clear + the `errand_tool_t0` rename (clear, free on disk); combat and focus ship cited rows only |
| — | `redstone` | **0** | — | — | — | cut to the bench, fifth confirmation |
| **total** | | **42** | **18** | **16** | **9** | 18 + 16 + 9 = 43 new-or-renamed |

Sweep cost, from LADDERS_REPORT §5 (every rung carries `est_timeout_s`, zero
missing): the 18 clear rungs are **11,880 s ≈ 3.3 h** sequential single-lane;
all 43, if every gate cleared today, **24,780 s ≈ 6.9 h**. Run the
`--dry-scaffold` pass first — 43 new stages ≈ 33 min on one side, ~8 min
across four.

### The pre-W2 plan (superseded — kept as the record)

> **SUPERSEDED 2026-08-06 by the measured table above.** This is the
> pre-prune-83 plan the `order` column was carried from; its two correction
> blockquotes are part of the record. Do not schedule from it.

### The criterion actually used

Lexicographic, ascending on cost, descending on yield:

1. **Blocked fraction.** A family with zero blocked candidates comes before one
   where some land disabled. A disabled stage produces no training row, so
   authoring it is a record-keeping act that can wait behind work that produces
   data.
2. **Most expensive runner feature the family needs**, priced by measured
   dry-scaffold cost and by whether any stage has ever passed on that path:
   `scaffold` only < `actors`/`combat_engine` < `locate_structure` <
   `dimension`+`site_nether` < `site_end` (absent). Every candidate's
   `requires.runner` was checked against `taxonomy.json`: **`site_end` is the
   only absent feature any candidate names** (7 candidates, all `end`), so
   feature-availability separates exactly one family and cost does the rest.
3. **Surviving candidate count, descending** — a wave that clears the pipeline
   buys the most registry per prompt.
4. Tie-break: a family that repairs existing registry debt outranks one that
   only adds.

Where this deviates from BREADTH_PLAN Phase 4 ("caves, enemies, brew_enchant,
prep_nether, then portal/nether, then structures_ow, then end, then blocked"): it
puts `build` first (debt repair at the same cost as caves), it moves
`prep_nether` back to sit with the nether wave (1 candidate, and `nether_travel`
is the only thing that needs `site_nether`), it splits three families into
authorable and blocked halves rather than treating them as whole units, and it
removes `redstone` from the authoring list entirely.

### The waves

| # | Wave | Stages | Runner cost | Why here |
|---:|---|---:|---|---|
| 1 | `build` | 4 | scaffold, `block_at`/`block_count` | Cheapest, zero blocked, proof stage `hut_door_t0` already sweeps green, and 2 of 4 repair `build_hut_t1`'s stated predicate debt |
| 2 | `caves` | 3 | scaffold, `in_box` | Cheapest **new** family; smallest blast radius for a first new-family prompt |
| 3 | `brew_enchant` | 3 | scaffold, `advancement` | One clean 3-rung ladder — the shakedown for W3's ladder handling |
| 4 | `enemies` | 9 (18–22 after re-mine) | `actors` + `combat_engine`, non-peaceful | Biggest unblocked yield; the registry already runs 6 stages on this path. **Re-mine the roster sheet before or during this wave** (§3) |
| 5 | existing-family infill: `shelter` 2, `recovery` 2, `mine` 2, `farm` 2, `wood` 2 | 10 | scaffold | Same cost class as wave 1; each slots under an existing ladder. Run as one wave with `limit`/`offset`, or five small ones |
| 6 | `water_ocean`, unblocked half | 4 | scaffold + `actors`, water fills | Boats deferred to wave 12 |
| 7 | `portal` | 4 | scaffold, `dimension_is` | **Gated**: one live rollout of `portal_step_t0` first. Every rung completes on a real portal transition that has never been observed |
| 8 | `structures_ow` | 7 (5 if the depth-luck pair is dropped) | `locate_structure` | Proven and fast to generate (263 ms for a 7×7-chunk box 7.3 km out), but the re-search rosette adds wall clock and 2 of 7 ride a luck component |
| 9 | `prep_nether` 1 + `nether_travel` 2 | 3 | `dimension` + `site_nether` | One wave. Most expensive scaffold in the runner, and only 3 stages want it |
| 10 | `nether_structures`, unblocked half | 2 | `dimension` + `site_nether` (debris), scaffold (netherite) | Re-home `netherite_upgrade_t0` to `brew_enchant` first if W2 agrees |
| 11 | `end`, unblocked half | 3 | scaffold, `dimension_is`, `block_at` | Overworld-sited; the family's only B6-free rungs |
| 12 | **blocked, B1**: `villager` ×6, `water_ocean` boats ×2 | 8 | authored disabled | Highest-value blocked wave: the mechanism is measured (`W0_REPORT.md` §4), and a commit + a live restart turns 12 stages on |
| 13 | **blocked, B4/B6/B7**: `elytra` ×4, `end` ×8, `nether_structures` ×3, `husbandry` `flock_hatch_t0` ×1 | 16 | authored disabled | Lowest priority; these are the record of what the tool surface is missing |
| — | `redstone` | **0** | — | Cut. File the 5 as bench items |

Waves 1–11 are **52 stages**, all enabled on merge. Waves 12–13 are **24
stages**, all disabled on merge.

Two candidates appear in no wave above and must be added: `villager_iron_golem_t0`
and `villager_golem_sightline_t0` are **B1-free** (block placement and one block
break — no entity right-click), so they belong in wave 5's cost class, not with
their blocked family. That makes **54 enabled + 24 disabled = 78 authored**, and
78 + the 5 cut `redstone` candidates = 83, the whole file. Nothing is dropped
silently.

> **Post-W1b corrections to the wave table** (2026-08-03 — the table itself is the
> pre-prune 83 plan and is W2's to rewrite, not this page's):
>
> - **Wave 3 `brew_enchant` — the runner cost is wrong.** It reads `advancement`;
>   the three surviving rungs (`brew_awkward_t0/t1/t2`, a clean 3-rung ladder as
>   the wave assumed) explicitly refuse an advancement completion, because
>   `nether/brew_potion` fires on *any* brew including a water bottle
>   round-tripped through a bottle slot. They need the **item-component probe
>   (G1)**, which does not exist and has no taxonomy id. The wave cannot run
>   until G1 lands; `brew_awkward_t2` additionally needs G2.
> - **Wave 7 `portal` — no longer gated.** The `portal_step_t0` rollout ran on
>   2026-08-03 and the outbound half passed; see §3's `portal` entry. Move it
>   forward: 4 stages, unblocked, on a proven transition.
> - **Wave 4 `enemies` — the re-mine happened and returned 5, not 9–13.** The
>   family now holds 8 candidates on 4 ladders. The refuter's §6.2 line ("the
>   enemies family may only drill what the brain owns: target selection and
>   posture") is what bounds it, and the sheet named in §3 still has to be
>   written before it grows further.
> - **The 78/83 reconciliation above is superseded** by §0's 61 rows. Redo it
>   after W2's cull rather than patching it here.

> **Post-W2 correction (2026-08-03) — the table is SUPERSEDED on two rows; read
> LADDERS_REPORT.md for scheduling, not this table.** Not renumbered here, per
> LADDERS_REPORT §6 item 1's own warning that `order` was carried, not
> re-validated:
>
> - **Wave 7 `portal` — the gate is LIFTED.** The `portal_step_t0` live rollout
>   ran 2026-08-03 and the outbound transition passed; portal authors as an
>   ordinary unblocked wave.
> - **Wave 4 `enemies` — WITHDRAWN, 0 of 8.** W2's shard authored zero rungs
>   from the family's 8 candidates (6 deferred, 2 dropped, and the previous
>   pass's 5 rungs withdrawn — `ladders/enemies.json` `result`), pending the
>   new knowledge sheets §3 names and the runner/harness gaps the shard's
>   `dropped` records price. The "biggest unblocked yield" claim this table
>   hangs on wave 4 is void until then.

---

## 5. The blocked inventory

> **Rewritten 2026-08-06 against the measured W2 merge.** The previous
> version priced 29 blocked / 31 disabled against a ~124-stage registry that
> no longer exists (the wave delivers ~97 — §0). It is kept below as the
> record.

### Day one, measured

| | rungs | note |
|---|---:|---|
| clear to author and enable | **18** | LADDERS_REPORT §3 ranks the top ten by expected training value |
| gate-carrying, `blocked_by` EMPTY | **16** | named pre-authoring probes or registry repairs; they *lint* as unblocked — `lint_stages.py` reads `requires.blocked_by` and cannot see a `gate` array, so this inventory is invisible to every mechanical check |
| taxonomy-blocked, ship `enabled: false` | **9** | per-blocker table below |
| **new-or-renamed total** | **43** | |

Registry side, same date: **41 of the 43 shipped stages are enabled**; the 2
disabled are `combat_retreat` / `combat_drowned` (the `play_time >= 2400`
debt — still the two pinned lint fatals, unchanged). Three *enabled* stages —
`herd_pen_t0`, `herd_close_the_gap_t1`, `herd_shear_t0` — are recommended
for a disable-or-repair decision this file does not make for you: their shard
gates them on the taxonomy-v8-minted `entity_in_box_conditioned` /
`entity_in_box_nbt` milestone types (both `present: false`) plus a FENCES
`NOTABLE_STATES` line, but today they run enabled against predicates the
wave's own critics found incomplete (LADDERS_REPORT §6 item 2).

### Per blocker, measured off the merge

| Blocker | State | Carried by (new-or-renamed rungs) | Turns on |
|---|---|---|---|
| **G1** item-component probe | open | 4 — `brew_awkward_t0/t1/t2`, `recovery_regear_t1` | the scoring-half rcon read; still the highest-value single runner change (it also owns every chest-loot completion) |
| **G2** GlassBottle bare-use | open | 1 — `brew_awkward_t2` (with G1) | one enum arm; t2 must NOT flip enabled on a G1-only fix |
| **B4** flight/bow/throwables | open, **NOT split in v8** | 5 — `elytra` ×4, `dragon_crystal_clear_t0` | the aim-arm/flight-arm split waits on `blaze_snowball_t0`'s probe, which has not run — B4 stays one id |
| **B6** no `end:*` site | open | 1 — `dragon_crystal_clear_t0` | a human choosing the island geometry (the join is proven) |
| **GAP-A** ECS marker-component hole | open, minted at v8 | 1 in `blocked_by` (`dragon_crystal_clear_t0`, beside B6/B4); governs `enemies` / `water_ocean` / `combat` drops as prose | the entity channel; nothing may be *culled* on it before the one-summon smoke test |
| **GAP-B** per-cell addressing | open, minted at v8 | 0 in `blocked_by`; binds as a prohibition at N=12 / N=4 / N=2 | per-cell addressing for an N-member object; `end_frame_complete_t1` revives on it and on nothing else |
| **B7** non-overworld locate | open | 0 — `nether_structures` shipped zero rungs | a height model for the nether/end |

The 16 gate-carrying rungs are the larger and the more dangerous half of the
day-one inventory: unlike the 9 blocked rungs they are invisible to the
linter, and two of them arrive marked `enabled_on_merge: true` by their own
shard (§0). Read each rung's `gate` array, never `enabled_on_merge`.

### The pre-W2 inventory (superseded — kept as the record)

> **SUPERSEDED 2026-08-06** — counted candidates against the ~124 planning
> registry; the B1 rows below flipped when B1 was fixed (registry v24).

#### Day one

| | Stages | Note |
|---|---:|---|
| Candidates carrying a blocker | **24** | of 83 (pre-prune). Post-W1b: **21** of 61 by `requires.blocked_by`, **26** once the 5 prose-only G1/G2/G3 gates in §0 are counted |
| Registry stages already carrying a blocker | **5** | the `herd_*` husbandry ladder, all B1 |
| **Total blocked on day one** | **29** | of ~124 |
| Registry stages disabled for a non-blocker reason | 2 | `combat_retreat`, `combat_drowned` — the `play_time >= 2400` debt, `W0_REPORT.md` §5.5 |
| **Total disabled on day one** | **31** | ~25% of the registry |

BREADTH_PLAN §3 said "~60 land disabled behind B1/B4, deliberately". The real
number is **29 blocked / 31 disabled** — half the absolute count, but almost the
same *fraction* (25% here vs 21% there). The plan's reasoning survives; only its
arithmetic changes.

#### Per blocker

| Blocker | State | Blocks (candidates) | Turns on the day it lands |
|---|---|---:|---|
| **B1** entity right-click | open in `taxonomy.json`, **measured dead** on this working tree | 8 (7 sole + `villager_cure_zombie_t0` also needs B4) | **12** — 7 candidates + the 5 `herd_*` stages already in the registry |
| **B4** no flight/bow/throwables | open, untouched, no probe written | 8 (6 sole, +1 with B1, +1 with B6) | **6** alone; **8** if B1 and B6 have already landed |
| **B6** no `end:*` site | open, split out of B2 | 7 (5 sole, +1 with B7, +1 with B4) | **5** alone; **7** with B7 and B4 |
| **B7** no non-overworld `locate:` | open, split out of B3 | 4 (3 sole, +1 with B6) | **3** alone; **4** with B6 |

Reading of that table:

- **B1 is the cheapest capability in the project.** No design, no probe, no
  runner feature: 222 already-written lines in `bot/src/activity.rs` that need a
  commit and a live restart. Twelve stages for a commit. It is also the only
  blocker whose mechanism is already proven by captured NBT deltas
  (`Sheared 0b→1b`, `milk→1`, `riding no→YES`, cow `InLove 0→531`) —
  `W0_REPORT.md` §4. BREADTH_PLAN §3's "15 stages turn on" counted targets
  (10 villager + 5 husbandry); the candidate-backed number is **12**.
- **B4 is the highest-leverage unwritten work** — 8 stages, and the only blocker
  that gates an entire family (`elytra`) with no partial path. It is also the
  only one of the four that needs *tool-surface* design rather than runner
  geometry.
- **B6 and B7 are the same shape**: not command gaps (both `locate` and the end
  join are proven) but geometry a human has to choose — where a platform hangs in
  the void, how a fortress join stands over lava. Together they are 10 stages,
  all of them in the two most expensive families to run.
- **No blocker gates a whole family the way BREADTH_PLAN §3 assumed.** See §6.

---

## 6. Corrections W2 and W3 must carry

1. **`taxonomy.json`'s family-level `gate` is the wrong granularity, and it is
   not linted.** `lint_stages.py` never reads it, so it cannot cause a false
   refusal — but it *can* make an authoring agent skip authorable work. Measured
   against the candidates:

   | Family | taxonomy `gate` | Candidates actually free of it |
   |---|---|---:|
   | `enemies` | `["B4"]` | **9 of 9** |
   | `water_ocean` | `["B1"]` | 4 of 6 |
   | `end` | `["B6","B4"]` | 3 of 11 |
   | `villager` | `["B1"]` | 2 of 8 |
   | `nether_structures` | `["B7"]` | 2 of 5 |
   | `husbandry` | `["B1"]` | 0 of 1 — but the 1 is blocked on **B4**, not B1 |

   **Blockage is a per-stage property.** Read `requires.blocked_by` on the
   candidate, never the family gate. The gate should be rewritten as a note
   ("N of M rungs gated on X") in the same edit that bumps the taxonomy.

2. **BREADTH_PLAN §3's `water_ocean` note is stale.** "The linter refuses every
   boat and raft entity id" was fixed 2026-08-02 (`W0_REPORT.md` §10.2 — the name
   universe reads `data/mc/registries.json`, 0 real ids refused, 0 ghosts
   accepted). Boats are authorable; only *mounting* one is B1.

3. **`brew_enchant` beyond the fire-resistance ladder is blocked by a linter
   hole, not by a blocker.** Item **component** ids are still refused
   (`W0_REPORT.md` §10.4.1), so an enchanted-tool kit or an anvil-combine
   completion cannot be scaffolded. That is a linter change, not a stage rewrite
   — `W0_REPORT.md` §12.2 is explicit that routing a family around a linter false
   positive and calling it design is not allowed.

4. **Every W3 stage must diff its key set against a known stage of the same
   shape.** `kit.items` instead of `kit.inventory` lints clean and ships a stage
   with no kit (`W0_REPORT.md` §12.2). This is the most likely way an
   agent-authored stage passes the gate while measuring nothing.

5. **Run both gates.** `lint_stages.py` exits 1 on the shipped registry with
   exactly 2 deliberate fatals (`combat_retreat`, `combat_drowned`) and 46 notes;
   a third fatal is yours. `--dry-scaffold` exits 0 on a scaffold that pays its
   own completion. Neither is sufficient alone.

6. **`par_turns` is null on 40 of 43 stages** and every stage authored here
   inherits that. K_eff/K_rec do not bite; selection is bare completion+guards.
   Nothing in this file changes that — it is Phase 5's bill, and at ~124 stages
   it is a smaller bill than the plan budgeted for.
