# CAPABILITY_FLOOR — what Emil perceives, what he can say, what his body already does

Read this **before** proposing a drill, and again before defending one.
`taxonomy.json` says what the **runner can check**; this page says what **Emil
can perceive**, what he **can express**, and what his **body already does for
him**. W1 mined 83 candidates without it: 48 failed a design test and **28 died
on facts one grep away in `bot/src`**. Every claim below carries a `file:line`,
verified against the tree at registry v23 / taxonomy v6 / 43 stages, 2026-08-03.

Two rules govern everything here. **A cue he cannot perceive is not a cue** —
"the zombie with the sword", "the librarian", "the lit portal frame": no trigger,
no drill. And **a capability the body performs is not a capability** — if `hit`
picks the tool, a drill measuring tool choice measures the harness.

## 0. READING THIS PAGE IS NOT THE SAME AS APPLYING IT

W1b re-mined three families with this page in hand, and the adversarial pass
found that W1's signature failure — inventing perception that does not exist —
**did not recur once in 20 candidates**. The page works. But 11 of those 20 were
still refuted, and the four that this page should have caught share one shape:

> **every one of them quoted the correct line from this page, and then failed to
> apply it to their own predicate.**

A candidate cited `NOTABLE_STATES` correctly and then built its completion on a
block state. One cited `closing` accurately and then read it as aggro. One quoted
the `Consumable` gate and then had Emil drink a potion. Citing this page in a
`perception_check` field is not evidence; the check is whether the *predicate*
survives the citation.

So the remaining loss is **no longer ignorance of the harness — it is the
laziest-policy test**, and that belongs to `drill-design`, not to this page. Read
§6's checklist, then read the drill-design skill, then write down the laziest
policy that fires your predicate and ask whether this page permits it.

## 1. WHAT HE SEES

### 1.1 Blocks: `NOTABLE_STATES` is the entire passive block world

**Rule: a block kind not in `NOTABLE_STATES` appears in no passive observation
field, at any distance, however clear the line of sight.** `NOTABLE_STATES`
(`bot/src/activity.rs:5409`) is the *only* index the perception sweep queries
(`bot/src/percept.rs:105`, `percept.rs:159`), and `nearby_blocks` is a derived
view of that same pass (`types.rs:806`). Its members, exhaustively:

| group | source | contents |
|---|---|---|
| ores | tags + `ORE_SINGLES` `activity.rs:5369` | coal, iron, copper, gold (incl. nether gold), redstone, lapis, diamond, emerald, nether quartz, ancient debris |
| stations | `STATION_SINGLES` `activity.rs:5349` (15) | CraftingTable, Furnace, BlastFurnace, Smoker, Chest, EnderChest, Barrel, EnchantingTable, BrewingStand, SmithingTable, Grindstone, Stonecutter, Bell, Lectern, Spawner — plus the `ANVIL` and `CAMPFIRES` tags (`activity.rs:5420`) |
| resources | `RESOURCE_SINGLES` `activity.rs:5373` (17) | Sand, Gravel, Clay, Cactus, SugarCane, Pumpkin, Melon, Wheat, Carrots, Potatoes, Beetroots, AmethystCluster, Glowstone, Obsidian, CryingObsidian, NetherWart, SoulSand — plus the `BEEHIVES` tag |
| terrain | `activity.rs:5424`–`5431` | every `LOGS` species, `BAMBOO_BLOCKS`, every `BEDS` colour, Farmland, Water, Lava |

Not on that list, therefore passively invisible: **every redstone component**
(lever, button, pressure plate, tripwire, repeater, comparator, dust, piston,
observer, hopper, dispenser, dropper, rail, target, note block), doors,
trapdoors, fence gates, ladders, torches, signs, banners, cauldrons, composters,
end portal frames, respawn anchors, netherrack, stone, dirt, ice, snow, sculk,
every wool/terracotta/concrete, every sapling, flower and leaf.

Rendering (`percept.rs:496` via `observe.rs:892`): `#3 SpruceTree (12,68,-4) 9m
NE — 6 visible, 5 tall`. Logs/wood/stems collapse to a `<Species>Tree` label
(`percept.rs:698`); `count` is what the eye reached, never the true size
(`percept.rs:486`); cap **12 objects** (`observe.rs:920`). Sweep radius **32 m**
(`percept.rs:32`), 256 solid + 64 fluid candidates (`percept.rs:35`, `:40`); v1's
`nearby_blocks` is 24 m / 10 (`activity.rs:182`, `:5343`). Every candidate passes
a raycast from the eye; unloaded chunks occlude (`percept.rs:139`, `:57`).

### 1.2 The three channels that DO name any block kind

Three escape hatches. All narrow, and **none reports block state**.

1. **`focus`** (`observe.rs:957`, `controls.rs:206`/`219`) — whatever the
   crosshair hit-result is on, always rendered, any `BlockKind`:
   `#3 CraftingTable (30,68,1) 2.1m — right-click would OPEN it`. The verb is a
   *category* from `focus_verb` (`controls.rs:170`), never a state.
2. **`ping`** (tool `skills.rs:3154`; sweep `ping.rs:125`; report
   `activity.rs:3352`) — 2048 rays (`ping.rs:49`), default 48 m, max 100
   (`ping.rs:40`/`43`). **CORRECTED 2026-08-03 — this is NOT x-ray.** The visitor
   returns `!solid` (`ping.rs:145`), so each ray **stops dead at the first
   occluding block**: a ping reports **the first SURFACE per ray**, plus any
   see-through blocks it passed through on the way (glass, leaves, ice, slime,
   honey, barrier, spawner — `visibility.rs:66`). `ping.rs:158`'s own test states
   the property: *"a ping reports SURFACES, and learns nothing about what is
   behind one."* A lever comes back **only if a ray can reach it** — one under a
   sealed floor or behind a wall does not, and a candidate that assumed otherwise
   was refuted on exactly this. It also folds to one row per kind, caps at the
   **20 nearest kinds**
   (`activity.rs:3381`), costs an explicit call, and reports kind + count +
   nearest coordinate only.
3. **`distant.sightlines`** (`observe.rs:818`, built `activity.rs:5188`) — 8
   compass rays at eye height to 96 m (`activity.rs:5164`), first occluder per
   direction, **only with sky access** (`activity.rs:5195`): empty in a cave, in
   a building, in the nether.

**Consequence:** "he cannot see a lever" is *wrong*; "he cannot see whether the
lever is on" is right. Every block collapses through `state.as_block_kind()` —
no `powered=`, no `open=`, no `eye=` on a portal frame, no crop `age=`, no
furnace lit/unlit, no `waterlogged`. **A drill whose success cue is a block state
change has no cue.**

### 1.3 Entities: five lists, bare kind + compass + distance

Rendered shape, per list:

| key | built at | line format | radius | cap |
|---|---|---|---|---|
| `players_nearby` | `observe.rs:314` | object: `name`, `dist`, `pos[3]`, `alive`, `facing` (8-way), `approach` | 64 m (`activity.rs:4753`) | — |
| `hostile_mobs` | `observe.rs:348` | `"Blaze E22"`, `+ " closing"` | 24 m (`activity.rs:4800`) | — |
| `animals` | `observe.rs:652` | `"Cow NE9"` | 24 m (`activity.rs:188`) | 8 (`:190`) |
| `items` | `observe.rs:658` | `"Coal SW3 x12"` | 24 m (`:192`) | 8 (`:194`) |
| `villagers` | `observe.rs:687` | `"Villager N14"` | 24 m (`:197`) | 8 (`:199`) |
| `vehicles` | `observe.rs:697` | `"OakBoat E11"` | 24 m (`:201`) | 8 (`:203`) |

**W1's measurement is confirmed: no equipment, no name tag, no profession, no
held item, no health, no age/baby flag, no variant, no tamed/leashed state, no
NBT.** `MonsterSnap` is kind/pos/dist/vel/`swelling` (`types.rs:945`);
`AnimalSnap` is kind/pos/dist (`types.rs:967`), reused for villagers and
vehicles. `swelling` (a creeper mid-fuse) never reaches the observation — it
feeds the body's flinch (`types.rs:957`). So "the zombie holding a sword", "the
librarian", "the patrol captain with the ominous banner", "the tamed wolf", "the
baby zombie" are **not perceivable cues** — five identical `Pillager NE12` tokens
is what he gets. Nor can he address one of five: the resolver takes a player name
or a bare kind and returns the **nearest of that kind** (`skills.rs:2125`–`2141`).

**`closing` IS NOT AN AGGRO FLAG.** (Patch 2026-08-03, after a candidate died on
exactly this misreading.) The `" closing"` suffix and `players_nearby.approach`
both come from `approach()` at `observe.rs:1150`–`1164`: it projects the entity's
velocity onto the line to Emil and reports `closing` when that radial component
exceeds **0.05 blocks/tick**, `leaving` below −0.05. The function's own comment
calls it *"a heuristic, not a salience score"* (walking is ≈0.21/tick). A
wandering passive mob that happens to drift toward him trips it; a hostile
standing still targeting him does not. **There is no aggro, hostility, targeting
or anger channel anywhere in `bot/src`** — `grep` for it in `observe.rs` returns
nothing. So "engage only the one that is actually coming for you" is not a
readable cue, and any threat-reading rung built on `closing` is reading Brownian
motion.

### 1.4 The marker-component gate — entities in NO list at all

The lists are ECS queries on azalea marker components: `With<AbstractMonster>`
(`activity.rs:4795`), `With<AbstractAnimal>` (`:4838`), `With<Item>` (`:4861`),
`Or<AbstractVillager, IronGolem>` (`:4891`), `Or<AbstractBoat,
AbstractMinecart>` (`:4913`), `With<Player>` (`:4750`). Cross-referencing all
158 `EntityKind`s against azalea's generated hierarchy
(`~/.cargo/git/checkouts/azalea-*/c35b57e/azalea-entity/src/metadata.rs`, the rev
pinned in `Cargo.toml`) exposes a hole nobody has written down. These match
**none** of the six queries and are **invisible and unaddressable**:

> **Hostile-but-invisible:** `EnderDragon`, `Ghast`, `Phantom`, `Slime`,
> `MagmaCube`, `Shulker` — none of them is an `AbstractMonster`.
> **Passive-but-invisible:** `Allay`, `Bat`, `Dolphin`, `Squid`, `GlowSquid`,
> `Cod`, `Salmon`, `TropicalFish`, `Pufferfish`, `Tadpole`, `SnowGolem`,
> `CopperGolem`, `ArmorStand`, `Mannequin`.
> **Everything projectile-, effect- or decoration-shaped** (59 unbucketed kinds
> in all): `Arrow`, `SpectralArrow`, `Trident`, `EyeOfEnder`, `EnderPearl`,
> `Snowball`, `Egg`, every `*Fireball`, `WitherSkull`, `ShulkerBullet`,
> `WindCharge`, `LlamaSpit`, `FishingBobber`, `FireworkRocket`, `SplashPotion`,
> `LingeringPotion`, `ExperienceBottle`, `AreaEffectCloud`, `EvokerFangs`,
> `LightningBolt`, `EndCrystal`, `Tnt`, `FallingBlock`, `ExperienceOrb`,
> `Painting`, `ItemFrame`, `LeashKnot`, `Marker`, `Interaction`, `*Display`.

Bosses that *are* visible: `Warden`, `Wither`, `ElderGuardian`. `IronGolem`
renders in `villagers`.

This kills, on perception alone: the ender dragon fight, ghast counter-play,
phantom drills, slime/magma-cube drills, shulker drills (so the end-city elytra
candidate has no visible guard), fishing, dolphin/squid drills, eye-of-ender
triangulation, arrow dodging, and any drill whose cue is a projectile in flight.

### 1.5 Self-state (`you`) and the harness-owned channels

`you` (`observe.rs:287`): `pos`, `health`, `hunger`, `holding`, `inventory`,
`dimension`, `biome`, `time` (a phase word + tick, `observe.rs:1170`), plus
`armor` when worn (`:305`), `hazards` when non-empty (`:839`), `sneaking` while
held (`:847`). **`biome` IS a channel** (`observe.rs:295`, resolved
`activity.rs:5019`–`5023`) — W1 listed it as missing; it is not.

**`hazards`** is the complete debuff surface (`activity.rs:4667`–`4741`):
`HAZARD_EFFECTS` = exactly six — poison, wither, hunger, weakness, blindness,
nausea (`activity.rs:211`) — plus `on_fire` (`:4700`), `low_air` (air < 150,
`:4707`) and `inventory_full` (`:4740`). **No MiningFatigue, slowness,
levitation, darkness, bad/raid omen, and no beneficial effect at all.** Breath
itself (`Snapshot::air`) is not rendered, only the `low_air` tag. "Read a debuff
as a clock" has no channel unless the debuff is one of those six.

**Item components:** durability percentage and enchantment names/levels ride on
held, worn and inventory item strings (`activity.rs:3248`, applied `:5001`,
`:5005`, `:5011`). **Nothing else does** — no potion contents, no custom name, no
stored-enchantment book contents, no map data, no written-book text, no attribute
modifiers, and no explorer-map channel anywhere in `bot/src`.

Other genuine channels: `player_locator` (`observe.rs:378`, line `:936`) — name +
direction + coarse above/below, **never coordinates or distance**, fed by the
server's own waypoint packets so its exclusions are vanilla's; `known_places`
(`observe.rs:976`, cap 8) — freshest remembered sighting per notable kind, with
coordinates and age; `distant.coverage` (`observe.rs:822`) — sector coverage +
frontier; `sounds` (`percept.rs:240`, `observe.rs:712`) — unseen lava/water within
20 m (`percept.rs:48`) and out-of-cone hostiles within 8 m (`observe.rs:1096`),
**direction + loudness band only** (`percept.rs:290`); the `death` pointer
(`observe.rs:542`) and `deaths` ledger (`observe.rs:567`, newest 3); the `chat`
inbox (`observe.rs:858`, cap 8 `types.rs:2032`); `events`; `body.doing`/`queued`
(`observe.rs:578`); `plan`; `craftable_now` (`:619`); `furnace_ready` (`:624`).
**Empty lists render nothing** (`observe.rs:310`) — an absent key means "none
seen"; `memories`/`deaths` render only on change, plan turns, or after a context
cut (`observe.rs:270`).

### 1.6 The sight gates

- **Blocks:** every rendered block passed a raycast from the eye
  (`percept.rs:139`); unloaded chunks occlude.
- **Entities:** every list is filtered by `sees_entity` from the eye
  (`activity.rs:4943`–`4960`). No position or no world ⇒ nothing renders.
- **Hostiles additionally get a 60° half-angle sight cone** around yaw
  (`observe.rs:349`, `:1093`, `in_fov` `:1102`) — a zombie behind him is *not in*
  `hostile_mobs`, and within 8 m surfaces in `sounds`. Players, animals, items,
  villagers and vehicles are **not** cone-gated: they render behind his back.

### 1.7 No channel exists for — the author-facing kill list

Light level (no `light` in `bot/src` at all) · block state properties of any kind
· **mob aggro / hostility / targeting state (see §1.3 — `closing` is radial
velocity, not aggro)** · mob equipment, health, profession, variant, age,
tame/leash state · every item
component except durability and enchantments · maps and explorer maps ·
projectiles and thrown entities · XP level/points · the compass or clock item ·
scoreboard/team data · advancements (the *runner* reads them by rcon; Emil
cannot) · weather · moon phase · name tags · another player's inventory, health
or held item · block hardness and tool-tier requirements *as a stated fact*
(retired on purpose — `harness-not-oracle` §"Derived advice is still advice").

## 2. WHAT HE CAN SAY — the 18-verb surface

### 2.1 The verbs, and the limit on each that decides a drill

`data/mc/tools_controls1.json` (18 entries) and `bot/src/skills.rs`; full docs in
`bot/TOOLS.md`.

| verb | shape | the limit that decides a drill |
|---|---|---|
| `hit` | `target`, `count?` | Target is `#id` \| `x,y,z` \| entity name. **A coordinate breaks exactly ONE block** (`skills.rs:2021`); an `#id` breaks at most **16** cells (`skills.rs:2103`). Bare coordinates require line of sight (`activity.rs:996`). Mobs only within ~6 m. |
| `use` | `intent:hand\|focus`, `item?`, `target?` | The single interaction verb. `intent:focus` on a creature always passes `trade_index: None` (§2.2). Placement into his own feet cell is a pillar move (§3.4). |
| `goto` | `target` \| `x,y,z`, `allow_break?` | `allow_break` defaults **true** (`skills.rs:1750`) — the pathfinder digs. Walking to a creature freezes its position at call time; chasing is `hunt`. |
| `hunt` | `target` | Chase + fight to the death. Start range ≤ 24 m (`combat.rs:109`) — and only for something already in a rendered list. |
| `craft` | `item`, `count?` | Grid recipes only. **Auto-chains prerequisites and auto-places the station** (§3.2). |
| `smelt` / `equip` | `item`, `count?` / `item?` | `smelt` is furnace recipes only, call again to collect. `equip` with **no item auto-equips the best armor carried** (`skills.rs:2558`). |
| `transfer` | `target?`, `put[]`, `take[]` | Whole stacks by item name. **No slot argument** — a specific slot, a shulker box interior, or an ordered container layout cannot be addressed (`skills.rs:3067`). |
| `drop` / `follow` | `item`, `count?` / `target` | `drop` tosses in front, no aimed give. `follow` is player-only and ends on arrival — call again to keep following. |
| `wait` | `until:morning\|chat` \| `seconds` | Body-side, conditioned; anything happening to him wakes him early. |
| `sneak` | `on` | Holds/releases shift. **This is the live way out of a vehicle** (`activity.rs:2074`). |
| `ping` | `radius?` | See §1.2. Does not consume the body (`skills.rs:3174`). |
| `chat` | `message`, `reply_to?` | The only expressive channel; `reply_to` clears an inbox entry. Nothing else he "does" is legible to a companion. |
| `set_plan`, `plan_step_done`, `remember`, `end_turn` | | Bookkeeping. `end_turn` wakes again after 45 s (`brain.rs:19`). |

### 2.2 Hardcoded-off paths — families nobody can author until code changes

1. **Trade-offer selection is dead.** `use{intent:"focus"}` on an entity builds
   `InteractEntity` with **`trade_index: None` hardcoded** (`skills.rs:2791`),
   `dismount: false` beside it; `activity.rs:2068`–`2077` says so in the source
   (*"NO live caller since the controls cut to 16 tools"*), and the fill/buy
   phases (`activity.rs:2244`, `:2288`, `:2322`) are unreachable machinery. He
   can list a villager's offers; he can never buy one. **W1's proposed B8** —
   cite in prose, never in `requires.blocked_by`, until a taxonomy edit defines
   it. (Taxonomy v7, 2026-08-03, minted **G1/G2/G3 only** — B8 still has no id.)
2. **No vehicle control.** No `ServerboundPlayerInput` anywhere in `bot/src`;
   nothing paddles a boat or drives a minecart. B1's fix (landed 2026-08-03)
   makes a boat *mountable*; `goto` walks. **W1's proposed B9** — same
   prose-only rule; v7 did not mint it either.
3. **The `dismount` branch is superseded, not merely unreachable** —
   `activity.rs:2074` names `sneak` as the live exit from a vehicle.
4. **`hint` is a retired channel**, pinned by a source-grep test in
   `controls.rs`: no drill may lean on the harness naming a next step.
5. **`EnderEye` is absent from `uses_bare_use`** (`activity.rs:1895`–`1913`), so
   throwing an eye of ender reaches `Item::useOn` and the server silently PASSes.
6. **HE CANNOT DRINK ANYTHING THAT IS NOT FOOD — blocker `G3` (taxonomy v7,
   2026-08-03; this and the two ids below may now be written into
   `requires.blocked_by`).** (Patch 2026-08-03; this one kills candidates in
   every family, so it is the most reusable fact on the page.) `use_held` gates
   on the **`Consumable`** component and hands off to `Activity::Eat`
   (`skills.rs:2822`–`2830` — note the local is *named* `is_food` but tests
   `Consumable`). `Eat`'s `pick_food` then walks the hotbar requiring a
   **`Food`** component (`activity.rs:3161`) and skips everything else, so the
   call finds nothing and sends no packet. A **Potion, MilkBucket or
   OminousBottle is `Consumable` and not `Food`** — so *drink the fire-resistance
   potion before the lava*, *drink milk to clear the debuff* and *drink the
   ominous bottle to start a raid* are all dead calls, in `brew_enchant`,
   `enemies`, `caves`, `nether_travel` and anywhere else they look tempting.
   Also absent from `uses_bare_use`: **`GlassBottle`** — blocker **`G2`** — so a
   bottle cannot be filled at water either (no *aimed* call reaches the fill; an
   untargeted bare use fires unaimed, a lottery). The fill and the drink are
   both missing, which is why the whole potion loop is unauthorable rather than
   merely awkward; and reading the *identity* of a potion is a third, separate
   hole, the item-component probe **`G1`**.

**Correction to B4 an author must know:** the bow/throwable half is
**implemented**. `uses_bare_use` (`activity.rs:1895`) covers buckets, boats,
rafts, Bow, Crossbow, Trident, FishingRod, EnderPearl, Snowball, Egg,
ExperienceBottle, SplashPotion, LingeringPotion; `is_chargeable`
(`activity.rs:1917`) draws Bow/Crossbow/Trident at a **derived** fixed 1100 ms
(`skills.rs:2972`, `activity.rs:1924`). Genuinely missing: elytra/firework flight
(no code anywhere) and the `EnderEye` arm. Taxonomy v6 still states B4 as one
open blocker, so `requires` must keep naming `B4` until it is split — but do not
assume a bow drill is dead; probe it.

## 3. WHAT THE BODY DOES FOR HIM — the section that kills the most drills

**Rule: if the body does it automatically, a drill measuring it measures the
harness.** Each item names what is automatic and what to measure *instead*.

### 3.1 `hit` picks the tool

`activity.rs:1004`–`1011` calls `equip_best_tool` (`activity.rs:3463`) on the
first target of every run, reaching into the **backpack**, not just the hotbar —
*"Picking a tool is mechanism, not a decision."* `can_break_at_all`
(`activity.rs:3475`) then answers "can any swing break this" with it held.
*Undrillable:* "choose the right pickaxe before swinging", decoy-tool tests, tier
gates as a decision. *Drill instead:* **acquiring** the tool that must exist in
the inventory for the swing to yield anything (`got` is empty otherwise —
`activity.rs:3490`), and the ordering of that acquisition against a clock.

### 3.2 `craft` derives the chain and places the station

With `EMIL_CRAFT_CHAIN` (default **1**, `config.rs:410`; the drill runner does
not override it), `craft{item:"WoodenPickaxe"}` holding only logs runs
logs→planks→sticks itself (`skills.rs:2487`–`2530`). If the craft then fails on a
missing station, `place_station_nearby` (`skills.rs:2383`) **crafts the crafting
table or furnace from inventory and places it beside him**, then retries once
(`skills.rs:2536`–`2543`).

*Undrillable as stated:* "derive planks → table → **place it** → sticks" — one
`craft` call does the whole chain including the placement, so a `placed_table`
milestone can fire off a call that never mentioned a table. *Drill instead:*
**acquisition** (does he go get logs) and **ordering** against a threat or a
clock. Turning `EMIL_CRAFT_CHAIN=0` for one stage is a harness decision, not a
drill design, and it forks the data era.

### 3.3 Combat: the brain owns target and posture, the body owns the fight

`combat.rs:1`–`45` is explicit: *"the brain owns target and posture — engage,
disengage, hold ground, reposition. The body owns the fight."* With
`EMIL_COMBAT_ENGINE=1`, once `hit` or `hunt` names a hostile the engine runs
**continuous tracking, cooldown-timed swings** (weapon attack-speed aware),
**the melee hit-and-jump-back rhythm** (`combat.rs:68`–`87`), **jump-strafe
weaving against ranged mobs**, and **the creeper flinch** (`combat.rs:88`–`93`,
which *ends* the engagement because re-engaging is posture). Bounds:
`ENGAGE_MAX_START` 20 m, `HUNT_ENGAGE_MAX_START` 24 m, `KILL_RANGE` 4.5 m,
`LOST_WINDOW` 8 s (`combat.rs:98`–`117`).

*Undrillable:* spacing, kiting, strafing, swing timing, "back off from the
creeper", "close the gap on the skeleton" — four W1 candidates named the
engagement itself as their capability. *Drill instead:* **target selection**
(which of several, or none) and **posture** (engage / disengage / hold /
reposition) — W1's binding boundary rule for `enemies` (CANDIDATES_REPORT §6.2).

### 3.4 The reflexes and the queue

Running every tick in `reflexes.rs:127`, above and below the engine:

- **Drowning escape** (`reflexes.rs:231`, `:343`) — takes the body at air ≤ 200
  (~10 s left, `reflexes.rs:21`), replans every 400 ms, releases at 290, gives up
  at 60 s, **preempts any engagement** (`:235`). Undrillable: "notice you are
  drowning and swim up".
- **Defensive swing** (`reflexes.rs:254`) — any hostile in melee range is hit on
  cooldown whenever no engagement is running.
- **Low-health retreat** (`reflexes.rs:277`) — health < 6 with a hostile inside
  10 m aborts the activity and flees 12 blocks. Undrillable: "run when hurt".
- **Aggro wake** (`reflexes.rs:201`) and **first-defensive-swing wake** (`:270`)
  force a plan-lane turn, once per mob encounter.
- **Death/respawn** is automatic (`AutoRespawnPlugin`, `reflexes.rs:130`–`179`).
- **Auto-pickup**: `hit` waits out a `Collect` phase and takes one bounded step
  onto the mined cell for a stray drop (`activity.rs:1220`–`1245`, `:154`);
  `hunt` and the engine diff the inventory after a kill.
- **Pathfinding** is body-side and digs by default (`skills.rs:1750`).
- **Placement into the feet cell auto-jumps** — the old `pillar_up`, timing owned
  by the body (`skills.rs:2879`–`2903`). One block per call.
- **`equip` with no item** wears the best armor carried (`skills.rs:2558`).
- **Body queue**: 8 slots (`activity.rs:5529`); a new body action supersedes a
  running one; `EMIL_ABORT_ON_ERROR=1` cancels the rest of a response after the
  first failing call (`config.rs:394`).

## 4. TIMESCALE — a turn is seconds

`combat.rs:6` states it: *"The model cannot fight at 20 Hz — a turn is seconds,
an attack-cooldown window is twelve ticks, and an arrow crosses the gap in under
a second."* `reflexes.rs:19` repeats it for the swim reflex. The brain is
event-driven with a 45 s idle wake (`brain.rs:19`); the runner polls world truth
every ~5 s (`run_stages.sh:966`).

**Rule: anything whose decision window is under one second belongs to a body-side
reflex or to nobody.** MLG water buckets, perch-window melee, dodging a specific
arrow, a heading change at elytra speed, timing a piston — all sit on the wrong
side of the brain/body line. Record them as out of scope; do not re-propose them.

## 5. RUNNER FACTS THAT BITE AN AUTHOR

- **Actors have a 12-block minimum distance.** `run_stages.sh:1313` dies on
  `distance[0] < 12` — the honest-perception minimum, so the first observation
  never opens with something in arm's reach no play could have put there;
  `site_anchor` no longer exempts an actor (`:1302`–`:1312`). **A drill needing a
  mob nearer than 12 blocks at t0 cannot be scaffolded**, and on a nether site
  actors are refused outright — 12 blocks from the middle of a 9×9 pocket is
  inside the shell (`run_stages.sh:1343`).
- **`EMIL_COMBAT_ENGINE` is keyed off the literal family string `"combat"`:**
  `COMBAT_ENGINE=0; [ "$STAGE_FAMILY" = "combat" ] && COMBAT_ENGINE=1`
  (`run_stages.sh:515`). A stage in `enemies`, `water_ocean`, `nether_*` or
  anywhere else **runs with the engine off**; declaring
  `requires.runner:["combat_engine"]` outside `family=combat` changes nothing.
  An author in `enemies/` must either accept engine-off behaviour and say so in
  the stage comment, or block the stage on the runner fix.
  **CORRECTED 2026-08-03 — engine-off is NOT "the body will not fight for him",
  and reading it that way killed a candidate.** `hunt` at a hostile with the
  engine off falls through to `Activity::HuntMob` (`skills.rs:1640`–`1660` →
  `activity.rs:666`–`770`), which **re-pathfinds to the live target every 500 ms,
  looks at it, and attacks on every `!has_attack_cooldown` window for up to
  `MAX_HUNT` 120 s, breaking off itself at `RETREAT_HEALTH` 6.0.** One call still
  buys a whole pursued fight. Engine-off loses exactly four things: the
  hit-and-jump-back spacing, the jump-strafe weave, the creeper flinch, and the
  verified `engaging` ack. So a drill whose capability is "press the attack" is
  performed by the body in one call in EITHER mode — measure target selection,
  posture, ordering or acquisition instead.
- **`defensive_swing` fires outside `family=combat` too.** `reflexes.rs:572`
  takes the nearest monster inside 3.5 m gated only on `!combat::engaged`, which
  is always false when the engine is off. **The body can therefore spend a
  `killed:<species> max 0` guard and record a harness action as Emil's failure**
  — precisely what `drill-design` forbids. Where a guard depends on something
  staying alive, fix the GEOMETRY (fence the line, as `farm:pen` does at
  `run_stages.sh:2119`–`2124`) so 3.5 m is unreachable. Never lower the number.
- **Each site prepares a bounded extent, and an actor past it lands on raw
  worldgen.** Registry v21 repaired exactly this defect after measuring actors
  at 14 on a ±12 platform dropping outside the prepared ground and out of the
  completion box. Pair every actor distance with its site — and here is the
  whole table, so the 12-block *minimum* above finally has its per-site
  *maximum* beside it (derived 2026-08-03 from `build_site()`'s own platform
  fills via `lint_stages.load_site_radii`, the half-width being the smallest
  horizontal extent of the site's floor fill; delegating sites inherit):

  | site | prepared half-width | legal all-angle actor band |
  |---|---:|---|
  | `flat_open`, `farm:plot` | ±8 | **none** — the 12 minimum is already past the platform; livestock/props go in as *scaffold summons*, never actors |
  | `arena:flat`, `arena:shore`, `arena:pocket`, `farm:pen`, `farm:pen_gap` | ±12 | **[12, 12]** only (an omnidirectional summon stays on prepared ground only up to the inscribed half-width) |
  | `arena:cover` | ±16 | [12, 16] |
  | `mine:shallow`, `mine:deep` | ±1 (join carve; purge box is not a floor) | none |
  | `nether:waste`, `nether:lava_shore` | ±5 / ±9 (pocket shells) | none — actors on a nether stage are refused outright (`run_stages.sh:1343`) |
  | `locate:*` | none (no platform at all) | none |

  Why ≤ half-width is the whole test at any angle: a summon at distance *d* has
  axis components ≤ *d*, so *d* ≤ half keeps it on the ±half **square** no
  matter what angle the draw picks. `placement:"front"` lands at exactly
  `distance[0]` along the facing, so only the band's low end must fit; a `ring`
  draw reaches `distance[1]`, so the whole band must. The linter enforces
  exactly this (`R7.actor_off_the_platform`, half-widths parsed live from the
  runner) — *except* behind `site_anchor`, where it returns early
  (W0_REPORT §11.6 item 12) and only the built world refuses it, and for
  non-mob summons (an item pile may land past the platform on purpose;
  `respawn_recovery` does).
  A **`locate:` site prepares almost nothing** — a lava purge plus a 3×3×3 join
  carve (`run_stages.sh:1983`–`2000`), no platform — so a scaffolded cairn or
  marker there can be buried or left floating, and a buried marker is invisible
  because block sight is raycast-gated.
- **`minecraft.picked_up:<item>` counts GROUND pickups only.** Vanilla awards it
  from `ItemEntity.playerTouch`, not from a container menu, and all 18 shipped
  uses in `stages.json` are mined blocks, crop drops or mob drops. So there is
  **no honest completion for "loot a chest" today**: the sane trajectory
  (`transfer`) scores zero, and the only scoring policy is smashing the chest so
  the loot hits the floor. This blocks every chest-loot rung in `structures_ow`,
  `caves` and `nether_structures`. Together with the missing item-component
  probe it makes an inventory/component probe the highest-value single runner
  change available.
- **Structure siting is seven names, not 34.** `LOCATE_STRUCTURES` at
  `run_stages.sh:1780` = mineshaft, desert_pyramid, jungle_pyramid, stronghold,
  village_plains, ruined_portal, buried_treasure. `lint_stages.py` parses that
  string as the authority.
- **Milestone probe budgets:** `block_at` ≤ 32 cells, `block_count` box ≤ 64
  cells (`run_stages.sh:972`, `:996`) — one rcon per cell at ~48 ms inside a 5 s
  poll. `entity_in_box` with `need: 0` is refused because it holds on an empty
  box (`run_stages.sh:932`).
- **Observation shape:** drills run `EMIL_OBS_V2=1` and
  `EMIL_PROGRESSION_IMPERATIVES=0` (`run_stages.sh:67`–`68`), so the imperative
  progression ladder (`observe.rs:409`–`535`) is **off** — no copy-paste call is
  handed to him. Do not design against it.
- **Clocks a drill cannot outrun.** **Item despawn is 5 minutes** — vanilla's
  6000 ticks, named in the harness as `ITEM_DESPAWN_S` (`types.rs:475`). Anything
  dropped, killed for, or scattered by a death is gone after that, so a "go back
  for your stuff" leg must fit inside it; the death-site pointer expires on
  exactly that constant, or on arrival within 3 m (`types.rs:2540`–`2549`,
  rendered `observe.rs:542`). `STAGE_TICK_BOOST` raises the server tick rate to
  compress body-side waits, and `run_stages.sh:86` restricts it to focus-family
  stages, naming **furnaces, item despawn and combat** as clocks it does not
  account for — do not put a despawn race on a boosted stage. Also fixed: idle
  wake 45 s (`brain.rs:19`); a lost combat target ends the engagement at 8 s
  (`combat.rs:117`); the drowning escape gives up at 60 s (`reflexes.rs:30`).

## 6. THE CHECKLIST — run this against every candidate

Answerable entirely from the sections above. A "no" is a refutation, not a
worry.

1. **Can he SEE the thing the drill turns on?** Is the block kind in
   `NOTABLE_STATES` (§1.1) — or is the cue reachable only via `focus`/`ping`
   (§1.2)? Is the entity in one of the six ECS queries (§1.4)? If the cue is a
   block **state**, a mob **attribute**, a **projectile**, a **light level**, an
   **item component** other than durability/enchantment, or an effect outside the
   six in `HAZARD_EFFECTS` (§1.5) — **there is no cue and this is not a drill.**
2. **Can he ADDRESS it?** Bare kind or player name only, nearest-of-kind
   (`skills.rs:2125`). "That one of five", a trade offer, a container slot, a
   boat that moves — all hit §2.2 and need a tool-surface change first.
3. **Does the BODY already do the thing being measured?** Tool choice, the craft
   chain and its station placement, the whole melee engagement, the drowning
   escape, the low-health retreat, the defensive swing, drop pickup, pathfinding,
   the pillar jump, armor equipping (§3). If yes, name what the brain still
   decides — target, posture, ordering, acquisition — and measure **that**, or
   drop the candidate.
4. **Is the decision window longer than a turn?** Seconds, not ticks (§4).
   Sub-second control belongs to a reflex or to nobody.
5. **Can the runner scaffold and check it?** Actors ≥ 12 blocks (§5); milestone
   type in taxonomy's 12 and guard type in its 3; probe inside the cell budgets;
   completion is world truth an rcon poll reads, not a state only Emil reports.
6. **Does the family string give the runtime the drill assumes?** Only
   `family=combat` gets the combat engine (`run_stages.sh:515`); only the seven
   allowlisted structures site (`run_stages.sh:1780`).
7. **Would the laziest passing policy be the capability?** (drill-design skill.)
   Write it down. If standing still, one call after arrival, or a body reflex
   fires the predicate, redesign the geometry — not the number.
