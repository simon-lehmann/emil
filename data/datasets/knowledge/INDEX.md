# Knowledge Corpus Index

Generated: 2026-07-21

## Game version assumptions

- Corpus targets server version "Minecraft 26.2" (nicknamed "Chaos Cubed" in-corpus, dated
  2026-06-16), described as part of a year-based (`YY.r`) versioning scheme Mojang is claimed to
  have adopted in place of the legacy `1.x.y` scheme.
- **This version string does not exist on minecraft.wiki.** No page, changelog, or snapshot
  record for "26.2", "Java Edition 26.2", or a year-based Minecraft versioning scheme could be
  found during generation. Every sheet that touches version identity flags this explicitly rather
  than inventing a resolution.
- Working assumption used throughout the corpus (stated per-sheet): treat current stable
  minecraft.wiki content (reflecting modern Java Edition, informally ~1.21.x-era mechanics at
  generation time) as the factual baseline, since no evidence of a mechanically-different "26.2"
  changeset exists. All crafting recipes, mob stats, damage values, and world-generation numbers
  below are sourced against that stable-wiki baseline, not against a verified 26.2 delta.
- Practical implication for RAG/SFT use: numeric/mechanical facts (recipes, hardness, damage,
  drop rates, hunger/saturation values, portal/structure dimensions) should be treated as
  reliable current-Java-Edition facts. Any claim specifically about "what changed in 26.2" should
  be treated as unverified scenario framing, not confirmed game content — with one exception:
- **Canonical version-note target: `26_2-version-deltas`.** As of 2026-07-18 the bot's protocol
  library (azalea, which speaks the 26.2 protocol) had its runtime registries dumped and diffed
  against minecraft-data 1.21.11. The name-level deltas are therefore verified ground truth:
  +32 items / +30 blocks / +1 entity (sulfur + cinnabar block families, the sulfur cube mob,
  golden dandelion, one music disc), and **zero removals or renames** — the full 1.21.x
  vocabulary survives into 26.2. Every sheet's version note now defers to that sheet; behavior
  claims about 26.2 content remain unverified framing.
- **2026-07-21: recipes + loot tables closed the version gap entirely (no longer "unverified
  framing" for these two sheets).** `recipes-reference.md` and the new
  `loot-reference.md` are generated from `data/mc/recipes.json` /
  `data/mc/loot_tables.json` — dumped directly out of the running server's own
  `mojang_26.2.jar` by `scripts/extract_mc_data.py` (see `data/mc/VERSION`). This is exact
  ground truth for 26.2 itself, not a minecraft-data/wiki stand-in, and the bot loads the
  same `recipes.json` at startup (`bot/src/recipes.rs`) — so the brain's recipe sheet can no
  longer contradict the body's live recipe table the way the old 1.21.11-sourced sheet
  theoretically could. Re-run `scripts/extract_mc_data.py` then
  `data/ingest/fetch_minecraft_data.py` after any server upgrade;
  `scripts/check_data_version.py` asserts `data/mc/VERSION` still matches
  `server/compose.yml`'s `VERSION`, that both dumps exist, and that these two generated
  sheets were rebuilt for that same version (each embeds it in its version note). Wired
  into `run/live.sh`'s startup preflight since 2026-07-21 — a failure prints a loud
  warning there but does not block the run.

## Sheets

- **blaze-rods-nether-fortress** — Nether fortress generation/location, structural components, chest loot tables, blaze spawning/stats/combat/drops, why blaze rods gate brewing stands and eyes of ender, fortress raid prep checklist, optional blaze spawner farming. 11 sections.
- **diamonds-enchanting-basics** — Diamond ore location/mining requirements/drops, diamond gear crafting costs, enchanting table crafting/placement/bookshelf bonus/level costs, enchantment compatibility rules, treasure enchantments, anvil crafting/repair/combine mechanics, material enchantability values. 11 sections.
- **dragon-respawn-ritual** — Post-first-kill Ender Dragon respawn trigger via 4 end crystals on the exit portal, crystal placement mechanics, ghast tear/end crystal crafting and sourcing, respawn sequence behavior, dragon egg mechanics. 9 sections.
- **block-placement-basics** — the attach-to-a-face rule (aim at the surface, never the air), placing on the ground beside you, wall courses, pillaring up, the three fastest emergency shelters, placement facts (falling blocks, torch faces, crouch-bridging). Added 2026-07-31 after the first shelter drill batch placed 0/8 blocks. 6 sections.
- **early-game-wood-crafting-tools** — Version-note framing for 26.2, punching trees for logs, plank/stick/crafting-table/tool recipes, wood tool tier stats, progression sequence into the stone age. 10 sections.
- **end-dragon-fight-mechanics** — End dimension layout, exit portal location, dragon hitbox/health/phases, crystal-destroying strategy, dragon attacks and retarget/charge ranges, outer End islands (chorus, End cities/ships — brief mention only, not a full treatment), fight preparation. 9 sections.
- **ender-pearls-endermen-piglin-barter** — Why ender pearls matter (eye of ender crafting, portal activation cost), enderman kill-farming spawn conditions/aggro/water vulnerability/drop rates, piglin bartering mechanics/neutrality/spawn locations/zombification risk, comparison of the two acquisition paths, ender pearl combat/traversal use. 10 sections (uses `##` headers, not `###` — same self-contained-chunk structure, different markdown level).
- **eye-of-ender-stronghold-portal** — Eye of Ender crafting recipe, stronghold-locating throw mechanics and recovery rate, stronghold structure, end portal frame activation (12-eye requirement), portal room finding. 6 sections.
- **food-hunger-farming** — Hunger/saturation/exhaustion system stability note, farmland/hydration mechanics, crop farming, animal breeding, food item values, starvation effects by difficulty. 9 sections (1 heading is `##` rather than `###`).
- **iron-age-mining-gear** — Iron ore identification and block properties (regular vs. deepslate), smelting, iron tool/armor crafting, mining tier requirements, strip-mining/branch-mining guidance, related ore encounters at iron-age depth. 11 sections.
- **nether-portal-nether-survival** — Nether portal frame dimensions/obsidian requirements, portal linking/coordinate math, nether biomes and hazards, hostile mob roster, bed-explosion danger, survival preparation checklist for nether trips. 10 sections.
- **stone-coal-smelting-torches** — Wood-to-stone age bridge prerequisites, stone tool crafting, furnace crafting/smelting mechanics and times, coal vs. charcoal, torch crafting and light-level basing. 10 sections.
- **vertical-movement-escape** — Why digging straight down/up kills and has no safe version, stair-mining as the default way down and up (permanent walkable mine entrance), using existing caves/ravines instead of mining a shaft, the two-block straddled descent and the ladder + spare-pickaxe budget it costs, pillar-jumping to climb out and scout (and why coming down off one is not the reverse), trap escapes, recognizing being enclosed underground. 7 sections.
- **threats-combat-survival** — Version-note caveat on 26.2, critical-hit mechanics, shield recipe/durability/mechanics, armor points by material, creeper HP/explosion/damage-by-difficulty, fall-damage negation list (including elytra gliding, mentioned briefly), general hostile-mob threat summary. 8 sections.
- **death-item-recovery** — What drops on death (full inventory + armor, partial XP), the 5-minute/6000-tick item despawn clock and that it starts at the moment of death, respawn point vs. death point distance, judging whether the return trip is possible, hazards that destroy drops early (lava/void/fire/water drift), chunk-unload timer pause, and reducing the cost of the next death (beds, chests, spares). 6 sections.

### Added 2026-07-17 (gap-filling batch — online-sourced, grounded on minecraft.wiki)

- **brewing-potions** — brewing stand + blaze-powder fuel, awkward-potion base path, the effect potions and their ingredients, redstone/glowstone/gunpowder/dragon's-breath modifiers, fermented-spider-eye inversions, and which potions to prioritize for the Nether and End fight. 9 sections.
- **villager-trading** — profession job-site blocks and per-profession trades, Novice→Master tier progression, the emerald economy, Librarian Mending/enchanted-book route, buying enchanted gear/ender pearls, price mechanics (demand, restock, Hero of the Village, zombie-cure discounts), trading-hall basics. Notes the common misconception that villagers sell obsidian (they do not). 9 sections.
- **netherite-ancient-debris** — ancient-debris generation/Y-distribution, physical properties (blast res 1200), diamond-pick requirement, smelt→scrap, 4 scrap + 4 gold → ingot, smithing template (bastion loot + duplication), diamond→netherite upgrade, stat deltas, bed/TNT strip-mining at Y=15, and that netherite is not required to beat the dragon. 11 sections.
- **raids-pillagers-totems** — pillager outposts, captains and the 1.21 Ominous Bottle / Bad Omen → Raid Omen change, raid waves by difficulty, raider roster, evokers dropping Totems of Undying, the totem second-life mechanic, totem as a beat-the-game safety net, Hero of the Village, raid-vs-mansion farming. 11 sections.
- **shelter-base-mobproofing** — 1.18 block-light-0 spawn rule, first-night options, torch-spacing light math, bed spawn-points (and Nether/End bed explosion), mob-proofing (lighting, slabs/carpets, walls, water), creeper/enderman/phantom dangers, and a minimum-viable safe base. 9 sections.
- **end-cities-elytra** — reaching outer End islands via the gateway, End cities (purpur loot), End ships (Elytra + dragon head), shulkers (levitation, shells), the Elytra glider + rocket boosting + repair, chorus fruit teleport, endgame mobility. Post-first-dragon-kill content. 9 sections.
- **farms-overview** — conceptual mechanics of survival farms (auto-collection, mob-spawn spheres/cap, iron-golem village mechanic, mob grinders, crop/tree/animal/food/sugarcane farms) and a which-farm-to-prioritize decision guide. Detailed builds live in the `build-*` sheets. 10 sections.

### Added 2026-07-18 (registry ground truth)

- **26_2-version-deltas** — the canonical version-note sheet: the three-way version story
  (26.2 "Chaos Cubed" server runtime with no wiki / stable ~1.21.x factual baseline /
  minecraft-data 1.21.11 structured data) plus the verified name-level registry diff between the
  azalea 26.2 runtime and minecraft-data 1.21.11 — sulfur family (15 blocks), cinnabar family
  (13 blocks), sulfur cube mob, golden dandelion, `music_disc_bounce`; nothing removed. All
  other 26.2 claims stay unverified scenario framing. 9 sections.

### Added 2026-07-18 (gap-closing batch — online-sourced, grounded on minecraft.wiki)

- **redstone-automation-basics** — dust/signal-strength 0–15, power sources, repeaters,
  comparators (incl. container reading), pistons/sticky pistons and what can't be pushed,
  observers, simple clocks, hoppers/droppers/dispensers, plus four compact builds
  (auto-smelter hopper column, iron-door button lock, water-flush crop harvester, 2-piston
  door) and an explicit what-NOT-to-attempt scope guide. 15 sections.
- **ocean-aquatic-survival** — breath/drowning mechanics, door air-pockets, drowned/guardians/
  elder guardians threat profiles, ocean monument raiding, conduits, shipwrecks/ruins/buried
  treasure, fishing, kelp, sponges, and a per-phase is-it-worth-it guide. 16 sections.

### Added 2026-07-29 (priorities cleanup — anti-hoarding, persistence, safepoints)

Live-run evidence (40 episodes ending 2026-07-29) showed the `stone-coal-smelting-torches`
"Actionable Progression Checklist" chunk as the most-retrieved corpus chunk by a 2-4× margin,
and Emil's observed behavior matched its emphasis: re-stockpiling torches daily, no chest use,
no persistent base, tier progression stalled. Changes:

- **progression-priorities** — NEW decision-guide sheet: the tier ladder as the yardstick
  ("your stage is the best tool you own; the priority is the first missing rung"), the
  upgrade rule (never re-earn a completed stage), chests-survive-death, one compounding base,
  world persistence (placed stations are still standing — reuse, don't duplicate), the
  write-it-down/maintain-memories habit, a day loop, and explicit stop-gathering thresholds.
  8 sections.
- **stone-coal-smelting-torches** — checklist section rewritten: torches demoted from a
  stockpile-gate ("8-16 before proceeding") to a cheap one-craft side-product; the stage's
  exit condition is now explicitly the stone pickaxe + furnace, pointing at iron.
- **death-item-recovery** — new "safepoint" section: a stocked re-gear chest at spawn
  (spare weapon/pickaxe/food/blocks) so a death becomes respawn → re-gear in seconds →
  armed sprint that can actually beat the 5-minute despawn clock; waypoint chests when
  working far from base.
- **build-starter-base** — checklist gains the safepoint-stocking step.
- **build-\* (all four)** — heading levels normalized `##` → `###`: the chunker splits on the
  shallowest marker present and DROPS everything before its first occurrence, so each build
  sheet's "Why it works" + plan-overview sections were unretrievable. Pre-edit originals
  archived in `archive/pre-priorities-cleanup-20260729/` (subdirectories are not indexed).

### Generated reference sheets (`*-reference`)

Machine-generated from structured game data, regenerable via `data/ingest/fetch_minecraft_data.py`. **2026-07-31: moved from `gen/` to the top level of this directory** — the knowledge store never descends into subdirectories, so for the entire `gen/` era these five sheets were never once retrievable; only top-level placement puts them in recall. Two different sources feed these sheets — see the 2026-07-21 version-assumptions note above for why:

**From the server's own jar (`data/mc/*.json`, exact 26.2 ground truth — extracted by `scripts/extract_mc_data.py`):**
- **recipes-reference** — key progression crafting recipes (tools, armor, utility blocks) with accurate ingredient counts (tag families collapsed to the bot's oak/cobblestone canon, e.g. "any wood species' planks").
- **loot-reference** — mob drops (all entities, per-roll drop chance / count range / "situational" flag) + key structure chest loot (top-level `chests/*`, including the nether fortress as `NetherBridge`). Village per-profession and Trial Chambers reward-tier loot exist in the full `data/mc/loot_tables.json` dump but aren't individually enumerated in the sheet.

**From PrismarineJS/minecraft-data 1.21.11 (MIT) — stable-Java baseline, not 26.2-verified:**
- **foods-reference** — hunger + saturation values, best-first.
- **enchantments-reference** — enchantments by slot: max level, treasure/curse flags, incompatibilities.
- **mobs-roster-reference** — mob roster by category with hitbox sizes (combat stats stay in threats-combat-survival).

**Known static gap — villager trades:** profession trade tables (what a Librarian/Armorer/etc. offers, at what emerald price, per tier) are **hardcoded in the vanilla server code, not data-driven** — there is no `data/minecraft/...` jar file to extract them from, unlike recipes/loot. `villager-trading.md` (hand-authored, minecraft.wiki-grounded) remains the only source for this and cannot be regenerated or version-checked the way the `gen/` sheets are.

### Build plans (`build-*`, why-it-works + compact block list; seed scenarios staged under scenarios/staged/)

- **build-iron-farm**, **build-mob-farm**, **build-tree-crop-farm**, **build-starter-base** — see each sheet.

## Coverage gaps vs. the beat-the-game arc

**Update 2026-07-17:** the gap-filling batch above closes most of the gaps listed below —
brewing, villager trading, netherite/ancient debris, shelter/base & mob-proofing,
farms/automation, raids/pillagers/totems, and End cities/elytra/shulkers now each have a
dedicated sheet. The original gap notes are retained for provenance:

The corpus covers the full critical-path spine (wood → stone → iron → diamond/enchanting →
nether/blaze rods → ender pearls/eye of ender → stronghold/portal → dragon fight → respawn) but
several things an NPC would still not know from this corpus alone:

- **No dedicated potion/brewing sheet.** Brewing stand use is only referenced in passing (as the
  reason blaze powder is needed); there is no fact sheet on brewing ingredients, potion effect
  durations/levels, splash vs. lingering potions, or which potions matter for a dragon fight
  (e.g. potion of fire resistance/slow falling/healing use during Nether trips or the fight
  itself).
- **No villager trading sheet.** Villages, trading, and librarian/enchanted-book trading are
  mentioned only in passing across other sheets (e.g. as an alternate gear source); there is no
  standalone treatment of profession blocks, trade mechanics, price mechanics, or
  mending/curing-a-zombie-villager acquisition, despite trading being a common shortcut to
  enchanted gear.
- **No End cities / elytra / shulker sheet.** End ships, End cities, shulkers, and elytra are
  mentioned in a single line inside `end-dragon-fight-mechanics`; there is no dedicated sheet on
  finding End cities, shulker combat, chorus fruit teleportation, or elytra acquisition/use —
  relevant to post-dragon exploration and any "beat the game" definition that extends past the
  first dragon kill.
- **No dedicated netherite / ancient debris sheet.** Netherite is referenced across several
  sheets (crafting mentions, upgrade templates) but there is no standalone sheet with ancient
  debris generation depth, mining-without-explosion guidance (TNT/bed strip-mining), netherite
  smithing recipe specifics, or netherite tool/armor stat deltas vs. diamond.
- ~~No shelter/base/mob-proofing sheet.~~ **Closed 2026-07-17** by `shelter-base-mobproofing`
  (stale gap entry corrected 2026-07-18).
- ~~No redstone/automation sheet.~~ **Closed 2026-07-18** by `redstone-automation-basics`
  (basics + four compact builds + scope guide).
- ~~No raid/pillager/totem-of-undying sheet.~~ **Closed 2026-07-17** by `raids-pillagers-totems`
  (stale gap entry corrected 2026-07-18).
- ~~No aquatic content.~~ **Closed 2026-07-18** by `ocean-aquatic-survival` (mechanics,
  hostiles, monuments, conduits, fishing, per-phase value guide).
