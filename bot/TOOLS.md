# emil tool vocabulary (FROZEN CONTRACT)

This is the single source of truth for the NPC's action vocabulary. It is consumed by
(a) the Rust implementation batches (`bot/src/{skills.rs,activity.rs,types.rs,observe.rs,prompt.rs}`),
(b) synthetic-trace generation for SFT — **traces must emit exactly these tool names, arg
keys, and value formats**, and (c) `prompt.rs`.

Grounded against azalea rev `c35b57ebf82fa8b26ada77ab9eb795e3827d6c16` (0.16.0+mc26.2),
checkout `~/.cargo/git/checkouts/azalea-55f499961895c5bc/c35b57e`.

Total tools: **17** — the 10 of the original freeze (5 existing, 1 extended; 4 new; 1 new +
folded-in modes; nine input specs merged, see §Decisions), plus `hunt_mob` and `remember`
(§7 amendments 2026-07-17), `use_block`/`use_chest`/`drop_item` (§7 amendment
2026-07-19), and `use_item`/`interact_entity` (§7 amendment 2026-07-21, finding H-8). The
2026-07-19 honest-perception amendment (§7) added the line-of-sight gate across the
observation and all block targeting.

---

## 1. Conventions (apply to every tool)

- **Names**: `snake_case`, matching `goto`/`follow_player`/`hunt_player`.
- **Coordinates**: integer `x`/`y`/`z`, block coords, exactly like `goto`. The body adds the
  `+0.5` centering.
- **Item AND block kinds**: the **PascalCase `{:?}` Debug string the model already sees** in
  `you.holding` / `you.inventory` / (new) `nearby_blocks` — e.g. `"OakLog"`, `"Stone"`,
  `"IronOre"`, `"CraftingTable"`, `"CookedBeef"`, `"DiamondChestplate"`. One vocabulary; the
  model copies what it read. The body folds PascalCase → snake_case internally before
  `FromStr` (azalea's `ItemKind`/`BlockKind: FromStr` expect `oak_log`). Matching is
  case-insensitive on the folded form; an unrecognized name is an error that echoes the name.
- **Results**: terse, lowercase, present-tense fact — same register as `arrived` / `waited` /
  `said it` / `killed X. Hunt over (N hits).`. State counts, not steps.
- **Errors**: terse, lowercase, and **teaching** — say what failed *and* the concrete next
  action that would work. Errors are returned via `ToolResult::err`; the model repeats failed
  calls, so never emit a bare "failed".
- **Two budgets:**
  - **Movement budget** — *SUPERSEDED (Phase 6, 2026-07-25): `EMIL_TURN_MOVE_BUDGET_S` is
    deleted. Movement yields the turn instead of being budget-gated; the body's bound is the
    per-activity timeout derived from `EMIL_GOTO_TIMEOUT_CAP_S` (see `types.rs
    set_move_config`).* Original text: charged for any tool that pathfinds, enforced in
    `SkillCx::run_activity` → `BUDGET_SPENT` fail-fast.
  - **No separate action-time budget.** Non-walking body ops (`eat`, `craft`, `equip`) are
    **not** gated by nor charged against the movement budget. They need a new install path
    that skips the budget check — `run_action` / `install_action` with `is_movement:false` on
    `ActivityRun` (see Batch 1). The global governor for expensive tools is the per-turn
    tool-round cap (§6), not a time budget.
- **ECS discipline (hard rule)**: the brain/tool task NEVER touches the ECS. Anything that
  reads world/inventory/held state or sends interact packets installs an `Activity` that the
  tick `step()` drives. Instant tools that only fire a fire-and-forget event (`chat`) may run
  inline. Every new tool here except none installs an `Activity`, because all of them read
  per-slot inventory or block state that only exists in the ECS.

---

## 2. The tools

### Existing, unchanged
- **`chat`** `{message:string, reply_to?:string}` — say something in game chat. → `said it`.
  Instant, no budget. `reply_to` (2026-08-01) answers a message waiting in the observation's
  `chat` inbox by its id (`c3`; `#c3`/`[c3]`/bare `3` also parse) and clears it — the result
  says `said it — answered c3`, and only the reply path says so (the stage runner's
  `chat_reply` milestone counts exactly that string). An unknown/already-cleared id refuses
  with the fact; a refused send (repeat guard) clears nothing.
- **`follow_player`** `{name:string}` — one-shot approach to a player. Movement budget.
- **`wait`** `{seconds:int 1..60}` — idle, wake early on any event. Instant, no budget.
- **`hunt_player`** `{name:string}` — chase+attack until dead/escaped/endangered.
  Movement budget. **Unchanged**: drops from the kill are picked up next turn via `goto`
  (see §Decisions, "collect").

### `goto` — EXTENDED (existing tool, shape change)

- **Purpose**: walk to block coordinates (pathfinds around obstacles, mines through
  obstructions with whatever tool is in the hotbar, descends only fall-safe drops).
- **Args**:
  ```json
  {"type":"object",
   "properties":{"x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
                 "allow_break":{"type":"boolean","description":"may break blocks in the way (default true)"}},
   "required":["x","y","z"]}
  ```
  `allow_break` → `PathfinderOpts::allow_mining` (azalea default **true**, so the tool already
  digs today). The arg exists so the model can opt **out** (`false` = don't tunnel through a
  player's build/farm). No `allow_place` — azalea's move set has no placement/bridging move;
  the arg would silently do nothing (see §Decisions).
- **Success**: `arrived` (unchanged).
- **Errors** (the real win — replace the two opaque strings with a classified set computed on
  the tick thread from `ExecutingPath.is_path_partial` + final-pos delta + a few
  `World::get_block_state` samples along the bot→target line):
  - `"blocked by a cliff — {N}m drop, no safe way down; try a lower approach or different x/z"`
  - `"blocked by water — breaking won't help, go around or bring a boat"`
  - `"blocked by a wall {N}m short — allow_break is {on|off}; enable it or route around"`
  - `"path ended before reaching the target"` (kept as the fallback so we never fabricate a
    wrong reason)
  - `"goto timed out"` (unchanged)
  - `BUDGET_SPENT` (unchanged)
- **Budget**: movement (unchanged). **Cost**: variable, ≤ `goto_cap_s`, distance-scaled.

### `mine_block` — NEW (wood / stone / ore keystone)

- **Purpose** (model-facing description): `"Mine a block by exact coordinates, or mine up to N
  blocks of a kind within radius (e.g. 3 OakLog). Auto-picks the best tool in your hotbar and
  collects the drops. Reports what you actually got."`
- **Args** (two mutually-exclusive modes, validated in `run()`; loose schema like `goto`, no
  `oneOf`):
  ```json
  {"type":"object","properties":{
    "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
    "kind":{"type":"string","description":"block kind, e.g. OakLog, Stone, IronOre"},
    "count":{"type":"integer","minimum":1,"maximum":16},
    "radius":{"type":"integer","minimum":1,"maximum":32,"description":"kind mode only, default 16"}
  }}
  ```
  - Mode is **inferred, not exclusive** (a small model emits mixed/partial args; the parser
    tolerates them instead of erroring — the schema stays a flat optional bag on purpose):
    - Mode B (count) wins when `kind`+`count` are present — an explicit count is a request for a
      *quantity* of a kind, so a stray `x/y/z` is treated as a hint and ignored. Finds up to
      `count` nearest blocks of `kind` within `radius` (default 16, cap 32), mined in one call.
    - Else Mode A (exact) when `x,y,z` are present → mine that one block (any stray `kind` is a
      descriptive label, ignored).
    - Else `kind` alone → Mode B with `count` defaulting to 1.
    - Only a call with **neither** full coordinates nor a kind is a validation error.
  - `kind` names are normalized before lookup (case/spacing, ±plural, a small alias table, and an
    edit-distance *suggestion* — never a silent rewrite), so `OakLog`, `oak log`, `WheatCrop`
    resolve; a near-miss returns `did you mean …?`. Same normalizer backs `craft`.
- **Success**:
  - single: `mined OakLog at (12,64,-3), got 1`
  - count full: `mined 3 OakLog (got 3)`
  - count partial, exhausted: `mined 2 OakLog — none left within 16 blocks (got 2)`
  - count partial, budget spent mid-run: `mined 2 of 3 OakLog — movement budget spent (got 2)`
    → returned as **ok** (real work happened), mirroring the "partial = ok" rule below.
- **Errors** (teach; each names the block+coord):
  - `"can't reach {Kind} at (x,y,z) — pathfinding failed; try a closer/clearer approach"`
  - `"no tool in your hotbar can break {Kind} at (x,y,z) — equip a pickaxe/axe first"`
    (from `best_tool_in_hotbar_for_block` `percentage_per_tick == 0`; block-specific tier name
    is not available from azalea — see §Decisions)
  - `"no {Kind} found within {radius} blocks — widen radius or move closer"` (Mode B)
  - `"don't recognize block kind '{k}' — did you mean {Nearest}?"` (near-miss name)
  - `"say which block: give x,y,z coordinates, or a kind like OakLog ..."` (true-neither)
  - `BUDGET_SPENT` (only when the very first block can't start — zero progress)
- **Budget**: movement (walks to each block). Charged as one lump on completion via the
  existing generic `charge_move_budget(run.started.elapsed())`. **Cost**: ~2–6s/block incl.
  walk; count mode multiplies.
- **Auto-collect**: no pickup packet exists; vanilla auto-collects within ~1 block. The tool
  reaches each block via `ReachBlockPosGoal` (adjacent), which is inside pickup range, and
  reports the drop by diffing `Snapshot.inventory` for the target kind before/after the run.

### `place_block` — NEW (build / pillar-escape)

- **Purpose**: `"Place a block from your hotbar at coordinates, or pillar straight up under
  yourself (fall-escape / height). Hold the block in your hotbar first (see equip)."`
- **Args** (two mutually-exclusive modes):
  ```json
  {"type":"object","properties":{
    "item":{"type":"string"},
    "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
    "under_self":{"type":"boolean"},
    "count":{"type":"integer","minimum":1,"maximum":4,"description":"pillar mode, default 1"}
  },"required":["item"]}
  ```
  - Targeted: `item`+`x,y,z` → place against the nearest solid face adjacent to the target.
  - Pillar: `item`+`under_self:true` (+`count` 1..4) → jump-and-place under the feet.
  - `under_self` and `x/y/z` are mutually exclusive.
- **Success**: targeted `placed Dirt at (100,64,-32)` · pillar `pillared up 3 with Dirt, now at
  (100,70,-32)` (or partial `pillared up 1 of 3 — out of Dirt`).
- **Errors**:
  - `"don't have {Item} in your hotbar — equip it first"` (hotbar-only; equip is the mover)
  - `"target already occupied by {Block} — pick empty space or mine it first"` (targeted)
  - `"nothing solid next to the target to place against — stand beside an existing block face"`
    (targeted; block placement is always click-a-face, new block lands at `face_pos.relative(dir)`)
  - `"too far to place ({d}m, reach ~4.5m) — goto closer first"` (targeted, reach pre-check)
  - `"no clear line of sight to that face — approach from another side"` (targeted, raycast miss)
  - `"placement didn't register — check {Item} is a placeable block and the face is clear"`
  - `BUDGET_SPENT`
- **Budget**: movement (targeted mode reaches/looks; pillar jumps in place). **Cost**: targeted
  ~1–2s; pillar ~1.5s/block.
- **Impl note**: targeted mode uses `look_at` + wait-for-`HitResultComponent`-match + plain
  `start_use_item()` (NOT `block_interact`/`force_block`, which fabricates `Direction::Up`
  unless already looking at the block and "may trigger anticheats"). Pillar mode is the one
  legitimate `block_interact`+`set_jumping(true)` case (never looking down → fabricated Up →
  block lands at foot level), the standard pillar-jump; flagged for anti-cheat review.

### `craft` — NEW (grid crafting **and** smelting, unified)

- **Purpose**: `"Make N of an item. The body knows whether it's crafted on the grid or smelted
  in a furnace and uses whatever station is in reach. Call again to collect finished smelts."`
  This folds the `smelt` spec: from the model's view, "produce item X" is one intent; grid vs
  furnace is body-level muscle memory (see §Decisions).
- **Args**:
  ```json
  {"type":"object","properties":{
    "item":{"type":"string","description":"output item, e.g. Stick, WoodenPickaxe, IronIngot"},
    "count":{"type":"integer","minimum":1,"maximum":64}
  },"required":["item"]}
  ```
  `count` = wanted output count; the body multiplies by the recipe yield and repeats until met
  or inputs run out.
- **Behavior**: look `item` up in the full recipe table loaded at startup from the server's own
  datapack dump (`data/mc/recipes.json`, extracted from the server jar by
  `scripts/extract_mc_data.py`; loader: `bot/src/recipes.rs`): all `crafting_shaped` /
  `crafting_shapeless` / `smelting` recipes with tag ingredients expanded (`#minecraft:planks`
  → any plank species). ~1129 recipes on 26.2, zero drift from the running server. An output
  with several recipes is planned by inventory: first satisfiable grid recipe, else the furnace
  path. Missing dump → curated fallback table in `skills.rs` (startup log warns).
  - **2x2 grid** (planks, sticks, torches, table…): `open_inventory()` (no station), place
    ingredients into the `craft` slots via `PickupClick`, shift-click (`QuickMoveClick`) the
    result out. Instant.
  - **3x3 grid** (tools, chest, furnace…): find `CraftingTable` within ~4.5m via
    `find_block`; error (below) if none in reach. Same click sequence on `Menu::Crafting`.
  - **smelt method** (IngotIron←RawIron, CookedBeef←Beef…): find `Furnace` within ~4.5m.
    (1) collect any finished output from the result slot first (shift-click to inventory);
    (2) if ingredients+`count` given, load ingredient + auto-picked fuel (priority: Coal >
    Charcoal > any `*Planks`/`*Log` > LavaBucket) into the furnace; (3) **return immediately** —
    the furnace cooks server-side (~10s/item). The model calls `craft {item: IronIngot}` again
    later to collect. The new-obs field `furnace_ready` (§3) tells it when there's output.
- **Success**:
  - grid: `crafted 4x Stick from 2x OakPlanks` · partial `crafted 2x Stick from 1x OakPlanks
    (out of OakPlanks, wanted 4)`
  - smelt load: `loaded 12x RawIron + Coal into furnace, ~120s to finish`
  - smelt collect: `collected 8x IronIngot from furnace`
  - smelt both: `collected 8x IronIngot; loaded 12x RawIron + Coal, ~120s to finish`
  - nothing collected or loaded → the furnace screen's facts (flame gauge, progress arrow,
    slot contents), e.g. `cooking 3x BirchLog: current item ~7s, all ~27s; flame: ~12s of
    fuel left; fuel slot 2x BirchPlanks; output empty` — or, idle: `not lit; ingredient
    slot empty; fuel slot 1x BirchPlanks; output empty`. (Replaced the unconditional
    `still cooking` line, which was a falsehood at an idle furnace — live livelock
    2026-07-28. Whether the fuel-slot stock covers the batch stays his arithmetic.)
- **Errors**:
  - `"unknown item '{item}' — check spelling/case (e.g. OakPlanks)"`
  - `"no recipe known for {Item}"` (not craftable on grid/furnace: stonecutter/smithing/special)
  - `"{Item} needs a crafting table — none within reach; goto near one first"`
  - `"{Item} must be smelted — no furnace within reach; goto near one first"`
  - `"not enough {Ingredient} — have {n}, need {m}"`
  - `"no fuel — need Coal, Charcoal, planks/logs, or a LavaBucket"` (smelt, empty fuel slot)
  - `"furnace's ingredient slot has {Block} in it — collect/clear it first"` (smelt mismatch)
  - `"the station closed mid-craft — made {k}x {Item} before it did"` (partial, honest)
- **Budget**: **action** (never walks — errors instead of walking to a station). Ungated,
  uncharged. **Cost**: grid ~0.5–1s; furnace load/collect ~1s; cooking is async server-side.
- **Impl note**: drive containers on the **tick thread** via `ContainerHandleRef::click`
  (`PickupClick`/`QuickMoveClick`) — do NOT await azalea's async `open_container_at`/
  `ContainerHandle` from the brain task (awaits across ticks outside the tick handler → the
  documented cross-task ECS deadlock). azalea retains no recipe data (`ClientboundUpdateRecipes`
  is dropped unread), so the table comes from the server-jar dump instead (see Behavior) — the
  jar is the same ground truth the packet would carry, plus exact grid layouts the modern
  display-oriented packet no longer includes.

### `equip` — NEW (loadout: hold item / wear armor / **the hotbar mover**)

- **Purpose**: `"Equip an item: hold a tool/weapon/block, wear an armor piece, or hold a shield
  — resolved to the right slot automatically. With no item, auto-equips the best armor you
  have. Also how you move an item from your backpack into your hotbar."`
- **Args**:
  ```json
  {"type":"object","properties":{"item":{"type":"string"}}}
  ```
  - `item` present → equip that item to its natural slot (mainhand for tools/blocks/food,
    armor slot for armor, offhand for shield), resolved via the item's default `Equippable`
    component — no hardcoded list. For mainhand items this **moves it into the hotbar and
    selects it**, which is the project-wide fix for "food/block/tool is in my backpack, not my
    hotbar" that `eat`/`place_block`/`mine_block` all point at.
  - `item` absent → auto-equip best armor: for each of head/chest/legs/feet, rank candidates by
    base `Attribute::Armor` (+`ArmorToughness` tiebreak) and swap in any that beats current.
    (Folds the `auto_equip_best_armor` spec.)
- **Success**: `equipped DiamondChestplate (chest)` · `equipped Shield (offhand)` ·
  no-arg `equipped: IronHelmet, DiamondChestplate, DiamondLeggings, LeatherBoots (upgraded
  chest, legs)` · no-arg noop `already wearing the best armor you have`.
- **Errors**:
  - `"no {Item} in your inventory"` (didn't match any held stack)
  - `"{Item} can't be equipped — it has no armor/hand/offhand slot"` (no `Equippable`)
  - `"can't equip — another container is open; finish that first"`
- **Budget**: **action** (opens own inventory, 1–2 ticks, no walking). Ungated, uncharged.
  **Cost**: ~0.5s.
- **Impl note**: `SwapClick{source_slot, target_slot}` is the mechanism (one packet, any slot →
  hotbar/offhand/armor). Shift-click into armor is a `// TODO` in this azalea rev, so use
  `SwapClick`. After a mainhand SwapClick, `set_selected_hotbar_slot` to actually hold it. Base
  (unenchanted) armor ranking, but auto-equip refuses to replace an enchanted worn piece with an
  unenchanted "better base stats" one (2026-07-21, perception track) — see §Decisions.

### `eat` — NEW (survival)

- **Purpose**: `"Eat food to restore hunger. Auto-picks the best food in your hotbar, or eats a
  specific one if you name it."`
- **Args**:
  ```json
  {"type":"object","properties":{"item":{"type":"string","description":"optional; a specific food, else auto-picks"}}}
  ```
  `item` absent → hold and eat the highest-nutrition food in the hotbar/hand (body picks:
  observation exposes no nutrition for the model to reason over). `item` present → eat that food
  if it's in the hotbar/hand (lets the model save a GoldenApple for emergencies — a real
  model-level choice, so allowed).
- **Success**: `ate CookedBeef, hunger now 18/20` · full/no-op still ok: `ate Bread, hunger
  unchanged at 20/20` (eating at full is a legitimate model call, not second-guessed by the body).
- **Errors**:
  - `"no food in your hotbar or hand — equip a food item first"` (returned instantly, no delay;
    `equip` is the mover from backpack → hotbar)
  - `"{Item} isn't in your hotbar — equip it first"` (named item not reachable)
- **Budget**: **action** (no walking; a couple of ECS event-writes + a ~1.7s wait for the eat
  animation). Ungated, uncharged. **Cost**: ~1.8s.
- **Impl note**: `start_use_item()` holds the use action through the ~1.6s vanilla animation
  automatically (no repeated calls). Completion inferred by elapsed time (no finished-eating
  event in this rev), then re-read `Snapshot.hunger`. Hotbar-only in v1 (backpack food →
  `equip` first).

---

## 3. Observation additions (hard budget ≤120 tokens)

Added to `observe.rs::observation()`, sourced from new `Snapshot` fields built on the tick
thread only. Concrete shape (measured ~85 tokens for a busy scene, under budget):

```json
"nearby_blocks": ["OakLog N4", "CoalOre down3", "Water W6", "CraftingTable SE5"],
"items_on_ground": ["RottenFlesh x2 E5", "Bone x1 E4"],
"armor": ["IronHelmet", "-", "IronLeggings", "-"],
"furnace_ready": "IronIngot x5",
"world": {"biome": "plains", "underground": false}
```

- **`nearby_blocks`**: notable blocks only (ores, logs, water/lava, functional:
  crafting_table/furnace/chest/bed) — PascalCase kind + compass dir + rounded distance. Cap
  **6**, nearest-first. This is what feeds `mine_block {kind}` and `craft` station-finding; it
  replaces the standalone `look` tool.
- **`items_on_ground`**: dropped-item entities, cap **3**, nearest-first, `Kind xN DIRd`; empty
  array when none. This replaces the standalone `collect_items` tool: the model `goto`s a
  drop's position and vanilla auto-collects it.
- **`armor`**: `[head, chest, legs, feet]`, `"-"` for empty. Feeds `equip`.
- **`furnace_ready`**: present only when a furnace within ~8 blocks has finished output; omitted
  otherwise. Feeds the collect side of `craft`.
- **`world`**: `biome` (from `get_biome` + `resolve_registry_key`) and `underground` (bot y vs
  the column heightmap). **`time`, `weather`, `light` are deferred** — azalea drops
  `ClientboundSetTime`/rain-thunder `GameEvent` unread and tracks no light at all, so those
  need net-new `Event::Packet` plumbing + a faked light heuristic; not worth the tokens/plumbing
  for v1 (see §Decisions).

**Perf**: `nearby_blocks` must NOT run a wide cube scan on every 20 Hz tick. Recompute it on a
throttle (e.g. only when an observation is about to be built, or ≤2 Hz) and cache between —
`build_snapshot` currently only reads entity/inventory components, never a block sweep.

---

## 4. Decisions (resolving the nine specs' open_questions)

Naming / cross-cutting:
- **Item & block naming**: PascalCase `{:?}` Debug (what the model already reads), folded to
  snake_case internally. One vocabulary, no re-teaching. Applies to every `item`/`kind` arg.
- **The "food/block/tool is in my backpack, not my hotbar" gap** (flagged by eat, place_block,
  mine_block independently): resolved by making **`equip` the single inventory→hotbar mover**
  (`SwapClick`). Those tools stay hotbar-scoped and their errors point at `equip`. No separate
  inventory-management tool.
- **`collect_items` as a tool**: dropped. Folded into `items_on_ground` (obs) + `goto` (drops
  auto-collect on proximity) and `mine_block`'s own walk-over auto-collect. *Known gap*:
  drops knocked far by combat that the model never `goto`s. Acceptable v1; a dedicated sweep
  tool is the clean 11th if evals show it's needed.
- **`look` as a tool**: dropped. On-demand ambient detail is delivered by `nearby_blocks`
  (bigger value, always-on, no extra round). *Deferred*: point-inspect-by-coordinate and
  facing-raycast (the latter needs rotation/eye-height plumbing azalea doesn't expose cheaply).
- **`descend_safely` as a tool**: dropped. azalea's pathfinder already skips any drop >3 blocks
  on every descend edge (full and partial paths), so `goto` is fall-safe by construction. Real
  fall deaths are almost certainly combat knockback / manual movement, which a new *pathfinding*
  tool wouldn't fix — check eval death logs before building anything here.

Per-tool:
- **eat item choice**: optional `item` arg (auto-pick best in hotbar by default; name one to
  save a GoldenApple). Auto because the obs exposes no nutrition; the optional arg covers the
  one real model-level choice (rationing rare foods).
- **eat at full hunger**: succeeds with `unchanged` rather than refusing — the model owns the
  when-to-eat call; ~1.8s wasted is cheaper than a body override the model must reason around.
- **mine_block defaults**: radius default 16, cap 32; count cap 16 — bounds worst-case walk vs
  the 90s budget. `find_blocks` sorts by Manhattan distance, so `radius` is a coarse cutoff
  (documented, acceptable).
- **mine_block wrong-tool message**: generic "no tool in your hotbar can break X" — azalea
  exposes `percentage_per_tick==0` (can't break), not a required-tier name; no tier table
  shipped in v1.
- **mine_block partial = ok**: budget-spent-mid-run returns **ok** with partial counts (work
  happened), unlike `goto`'s zero-progress hard fail. Same for `craft` shortfalls.
- **place_block pillar cap**: 4/call — bounds fall exposure and tick cost; retune from eval
  footage.
- **place_block anti-cheat**: targeted mode avoids `force_block` (real look+raycast); pillar
  mode's `force_block`-Up is the accepted exception (flagged for review).
- **craft ⊕ smelt merge**: **merged into `craft`** — "produce item X" is one model intent; grid
  vs furnace is body-level. Keeps the vocab at 10 and is on-philosophy. *Product fork for the
  human*: if implementation cleanliness (instant grid vs async furnace under one tool) matters
  more than tool count, split `smelt` back out — it's a clean +1.
- **craft recipe scope**: full parity with the server's own recipe data since 2026-07-21
  (server-jar dump, see §craft Behavior) — the earlier curated-table deferral bit hard when the
  oak-only table walled off the tech tree in a birch forest. Out of scope still: stonecutter,
  smithing table, and `crafting_special_*` (no fixed grid pattern / body has no station driver).
  Re-run `scripts/extract_mc_data.py` after a server upgrade.
- **craft station auto-walk**: no — `craft` hard-errors and makes the model `goto` the table/
  furnace itself (keeps `craft` a non-movement action tool; saves the "one tool silently spends
  the movement budget" surprise).
- **craft smelt partial-stack**: shift-click moves whole stacks; v1 loads the whole matching
  stack it finds and treats `count` as intent/reporting. Precise partial-count loading is
  deferred (needs multi-click quantity placement).
- **craft/smelt scope**: `Furnace` only in v1 (BlastFurnace/Smoker are a one-line
  generalization later — identical menu shape).
- **equip vs auto-armor**: one tool, `item`-optional (present = specific, absent = best armor).
  Clearest errors, minimal count.
- **equip armor ranking**: base (unenchanted) `Armor`/`ArmorToughness` in v1, with a guard
  (2026-07-21): auto-equip never swaps an enchanted worn piece for an unenchanted one, so a
  higher-tier plain item no longer clobbers enchanted gear; full per-stack enchant-aware
  ranking still deferred.
- **goto allow_break**: azalea already digs by default (`allow_mining=true`), so `allow_break`
  only lets the model opt **out**. The valuable half of that spec is the error rework, not a new
  capability. `allow_place`/bridging is a separate future pathfinder spec (new custom move), not
  a flag — deferred.
- **all action tools + the budget gate**: `run_activity` unconditionally rejects on
  `move_budget_exhausted()`, which would wrongly block `eat`/`craft`/`equip` after a walk-heavy
  turn. Resolved by the `is_movement:false` install path (Batch 1) — non-movement activities
  skip the gate and aren't charged.

---

## 5. Implementation batch plan

Shared chokepoints: `skills.rs` (register the `Box::new(..)` in `all()`), `types.rs` (append an
`Activity` variant + `Snapshot` fields), `activity.rs` (append a `step()` match arm + snapshot
build). Keep conflicts low by **appending** (new enum variants, new match arms, new tool structs)
rather than editing shared lines. Ordered by value for beating the game (food/wood/stone first).

### Batch 1 — Gather core + budget infra + senses (unblocks wood/stone/food)
- **Tools**: `mine_block`, `eat`.
- **Shared infra (do first, others depend on it)**: add `is_movement: bool` to `ActivityRun`;
  add `install_action`/`run_action` (skip budget gate, don't charge) alongside `install`/
  `run_activity`; `tick()` only calls `charge_move_budget` when `is_movement`.
- **Obs**: `nearby_blocks` (+ throttle) in `Snapshot`/`build_snapshot`/`observe.rs`.
- **Files**: `types.rs` (`Activity::Mine`, `Activity::Eat`, `Snapshot.nearby_blocks`,
  `ActivityRun.is_movement`), `activity.rs` (Mine step, Eat step, nearby_blocks scan),
  `skills.rs` (`MineBlock`, `Eat`, `run_action`), `observe.rs`.
- **azalea**: `start_mining`/`is_mining`, `best_tool_in_hotbar_for_block`,
  `set_selected_hotbar_slot`, `World::find_block`/`find_blocks`, `BlockStates::from`,
  `ReachBlockPosGoal`, `start_use_item`, `Hunger`, `Menu::hotbar_slots_range`,
  `BlockState -> BlockKind`.
- **What can go wrong**: driving `start_mining`/`is_mining` on the tick thread instead of
  awaiting azalea's internal broadcaster (must reimplement the poll loop); the `nearby_blocks`
  sweep tanking tick rate if not throttled; `ReachBlockPos` leaving the bot just outside pickup
  range (do a short step onto the block if the drop diff comes back empty).

### Batch 2 — Make things (unblocks tools/armor/iron/cooked food)
- **Tools**: `craft` (grid+furnace), `equip` (+auto-armor).
- **Obs**: `armor`, `furnace_ready` fields.
- **Files**: `types.rs` (`Activity::Craft`, `Activity::Equip`, `Snapshot.armor`/`furnace_ready`),
  `activity.rs` (Craft step, Equip step, armor/furnace snapshot), `skills.rs` (`Craft`,
  `Equip`), `observe.rs`.
- **azalea**: `open_inventory`/`open_container_at`, `ContainerHandleRef::click`, `PickupClick`,
  `QuickMoveClick`, `SwapClick`, `Menu::{Player,Crafting,Furnace}` shapes, `find_block`
  (CraftingTable/Furnace), `get_default_component::<Equippable>`, `Attribute::Armor`.
- **What can go wrong**: the recipe-table authorship (tedious, error-prone — start with ~15
  recipes and test each); container ops MUST run on the tick thread, never awaited from the
  brain task (deadlock); furnace fuel/ingredient slot indexing; reach re-check after the
  world-unbounded `find_block`.

### Batch 3 — Build + traverse polish (survival/mobility)
- **Tools**: `place_block` (targeted+pillar), `goto` extension (allow_break + classified errors).
- **Files**: `types.rs` (`Activity::PlaceBlock`, `Goto` gains an `allow_break`/opts field),
  `activity.rs` (PlaceBlock step, Goto error classification via `is_path_partial` + block
  samples), `skills.rs` (`PlaceBlock`, `goto` arg).
- **azalea**: `look_at`, `HitResultComponent`, `start_use_item`, `block_interact`,
  `set_jumping`, `get_block_state`, `Direction::normal`, `PathfinderOpts::allow_mining`,
  `ExecutingPath.is_path_partial`, block-interaction-range attribute (4.5).
- **What can go wrong**: targeted-placement raycast timing (looking → hit-result settle across
  ticks); pillar-mode `force_block`/anti-cheat and fall timing between layers; goto error
  sampling adding block reads to a code path that currently only reads components.

---

## 6. Per-turn tool-round cap

Inference is **seconds-to-tens-of-seconds per tool round** (thinking tokens dominate on a reasoning base), so rounds are the dominant cost, not body time.
Recommend a **cap of ~6 tool rounds per turn** (≈2 min of inference worst case) enforced in the
brain loop: after N rounds, stop calling tools and force the turn to end (emit any pending chat,
else `wait`). This bounds turn latency, complements (does not replace) the 90s movement budget,
and pairs with the "counts, not single steps" tool design — each round should complete a full
unit of work (mine 3 logs, craft 4 sticks), so 6 rounds is a lot of real progress. Make it a
config knob (e.g. `EMIL_TURN_ROUND_CAP`, default 6) so it can be tuned against eval latency.

---

## 7. Post-freeze amendments

### `hunt_mob` — NEW (amendment 2026-07-17, implement in batch 4)

**Why amended**: the freeze left offensive mob combat with no tool — `hunt_player` is
player-only and reflexes are defensive melee. Blazes (rods), endermen (pearls), and the Ender
Dragon are all mobs; the beat-the-game arc is impossible without model-directed mob combat.
Surfaced by the scenario-bank coverage check.

- **Purpose** (model-facing): `"Fight the nearest mob of a kind: chase and attack until it
  dies, escapes, or you're endangered. Picks up drops in reach and reports them."`
- **Args**:
  ```json
  {"type":"object","properties":{
    "kind":{"type":"string","description":"mob kind, e.g. Blaze, Enderman, Zombie"},
    "radius":{"type":"integer","minimum":1,"maximum":32,"description":"search radius, default 16"}},
   "required":["kind"]}
  ```
- **Success**: `killed Blaze (got 1 BlazeRod)` — drop reporting via inventory diff, like
  `mine_block`; `killed Enderman (no drops in reach)` when nothing landed.
- **Errors** (teach):
  - `"no {Kind} within {radius} blocks — widen radius or move closer"`
  - `"{Kind} escaped"`
  - `"broke off — low health"` (retreat reflex preempted; same convention as `hunt_player`)
  - `BUDGET_SPENT` (only on zero progress, per the partial=ok rule)
- **Budget**: movement. **Cost**: variable chase+fight, bounded by the existing hunt timeout.
- **Implementation note**: reuse the existing Hunt activity — target selection = nearest entity
  of `kind` from `Snapshot.monsters` (tick thread, ECS rule intact). Melee only in v1: ranged
  mobs must be closed on; tactics are the model's to learn, the body just swings.

### `remember` — NEW (amendment 2026-07-17 #2, implement in batch 4)

**Why amended**: the diary write-side now exists (lc-rag `DiaryStore` implements
`MemoryWriter`); an NPC that writes its own memories is the north star. Retrieval is automatic
(CombinedMemory recalls diary + knowledge into context each turn); this is the write half.

- **Purpose** (model-facing): `"Write a lasting diary memory — people, places, promises,
  deaths, discoveries. It will come back to you in future moments when relevant."`
- **Args**:
  ```json
  {"type":"object","properties":{
    "name":{"type":"string","description":"short title, e.g. 'Simon's tower location'"},
    "body":{"type":"string","description":"the memory itself, 1-3 sentences"}},
   "required":["name","body"]}
  ```
- **Success**: `remembered "{name}"`
- **Errors**: `"give both name and body"` (empty/blank rejected)
- **Budget**: none, instant (no activity — direct `MemoryWriter` call, same pattern as `chat`).

### `hostile_mobs` render — CHANGED (amendment 2026-07-17 #3)

**Why amended**: `hostile_mobs` rendered as `[{dist, pos}]` dicts with no mob kind, so the
model had no way to name a target for the new `hunt_mob {kind}` tool. `MonsterSnap` now
carries `kind: EntityKind` (added alongside `hunt_mob`), so the observation can surface it.

- **Old shape**: `"hostile_mobs": [{"dist": 22, "pos": [120, 64, -30]}]`
- **New shape**: compact compass strings, same style as `nearby_blocks`/`items_on_ground`:
  ```json
  "hostile_mobs": ["Blaze E22", "Zombie NW4"]
  ```
  `{Kind:?} {DIR}{dist}` — PascalCase kind via Debug, 8-way compass tag (reuses
  `nearby_blocks`'s `compass()`, `up`/`down` handled the same way), dist rounded to the nearest
  block. `pos` is dropped — direction+dist replaces it.
- **Reason**: `hunt_mob` targeting needs the model to see kinds; the compact string also cuts
  token budget and matches the compass-string convention the scenario bank and dataset renderer
  already use for `nearby_blocks`.

### Honest perception — LOS gate on everything (amendment 2026-07-19, IMPLEMENTED)

**Why amended**: perception and targeting were radius scans over the ECS/chunk data — x-ray
by construction (`nearby_blocks` surfaced ores through solid stone; mine kind-mode targeted
unseen blocks; snapshot mobs/players/animals/items ignored walls). Simon's direction: all
tools human-like, no hacker abilities.

- **`visibility.rs`** (new): Amanatides–Woo voxel raycast from the eye (feet +1.62).
  Occluder = full-cube collision shape (`BlockWithShape::is_collision_shape_full`) minus a
  see-through family list (Glass/Leaves/Ice/Slime/Honey/Barrier/Spawner). Unloaded chunks
  occlude (unknown ≠ transparent). Vision is omnidirectional — no FOV cone (a human turns
  their head freely; yaw is pathfinder-controlled and a cone would flicker).
- **Gated at the Snapshot** (`build_snapshot`): players, monsters (2 rays: torso/feet),
  animals, dropped items; `nearby_blocks` sweep (2 rays: center + eye-facing face point).
  Sort/cap/`_more` overflow counters run post-gate so "+N more" can't leak hidden entities.
  Reflexes consume the snapshot, so a creeper behind a wall no longer triggers the flee
  reflex (the audible-hiss case is the Phase-5 sound channel).
- **Gated at targeting**: mine kind-mode candidates; mine exact-mode first tick (a hidden
  coordinate errors `"you can't see (x,y,z) from here — move or dig to expose it first"` —
  otherwise the state read is a coordinate-probing oracle); `find_station`; the new
  `use_block`/`use_chest` reach phase. Dig-down/tunnel loops are unaffected — the block
  underfoot and tunnel faces are always in sight.
- **Message changes**: mine's no-target error is now `"no {Kind} in sight within {radius}
  blocks — move, look around, or dig to expose some"` (skill-level nearest-mob miss:
  `"no {Kind} in sight within {radius} blocks — move or look around"`).
- **Hunts**: unchanged code, new behavior — targets tracked via the LOS-filtered snapshot,
  so breaking line of sight starves `last_seen` and ends the hunt via the existing 15s
  lose timeout. Human-like pursuit for free.
- **Training impact**: traces that relied on through-wall `nearby_blocks` ores are now
  off-distribution; underground observations shrink drastically. Expect mining-task eval
  movement before retraining.

### `use_block` / `use_chest` / `drop_item` — NEW (amendment 2026-07-19, IMPLEMENTED)

**Why amended**: the vocabulary had no right-click, no container access, and no way to hand
items to a player — all core human abilities azalea supports cleanly. (Surveyed azalea rev
c35b57eb: bows/crossbows/shields need a release-use-item packet azalea doesn't send, sign
writing is a stub upstream — both deferred until azalea grows support.)

- **`use_block`** `{x,y,z}` — right-click a block in sight: doors, gates, levers, buttons,
  beds. Walks into reach (movement budget). Success: `used {Kind} at (x,y,z)`. A click that
  opens a container screen is auto-closed and redirects: `"{Kind} opened a container screen
  — use use_chest to move items"` — except station screens, which get an accurate
  per-station line (2026-07-21, data-tables track + integration hardening):
  **click-driven** screens (enchanting table, stonecutter, loom, beacon) need a menu click
  no tool sends and return the honest `"operating a {Kind} isn't supported yet — its screen
  needs a menu click … that no tool sends"`, while **slot-driven** stations (brewing stand,
  anvil, smithing table, grindstone, cartography table) do their work purely from slot
  contents — vanilla's own `quickMoveStack` routes shift-clicked stacks to the right slots,
  so those teach `"use use_chest on this block to put the inputs in … and take the result
  out"` (the old blanket "no tool drives that screen" for a brewing stand was a wrong game
  fact that foreclosed a workable path). Errors teach: `"you can't see (x,y,z) from here —
  move until you can"`, `"nothing to use at (x,y,z) — it's air"`, `"couldn't get within
  reach"`.
- **`use_chest`** `{x,y,z, put?:[{item,count?}], take?:[{item,count?}]}` — open a chest or
  barrel in sight, shift-click whole stacks in/out (paced per tick), report the diff and
  contents: `took 12 Coal, stored 32 Cobblestone. Chest now holds: 26 Coal, ...` (contents
  capped at 10 kinds). Both lists empty = just look inside. Counts debit by clicked stack
  whether or not the receiving side had room (termination guarantee); the report diffs the
  player inventory, so it never overstates. Movement budget.
- **`drop_item`** `{item, count?}` — toss items on the ground (give/discard). `ThrowClick`
  All per stack / Single for remainders, paced; default count = 64. Success: `dropped N
  {Item} on the ground`; error: `"no {Item} in your inventory"`. No movement budget
  (`run_action`, like eat/craft/equip).
- **Total tools: 15** (was 12).

### LostSight events + hunt kill/cover disambiguation (amendment 2026-07-19 #2, IMPLEMENTED)

**Why amended**: with the LOS gate, a tracked thing can vanish for two very different
reasons — it died/left, or it slipped behind cover. Humans treat the sudden offset of an
attended object as an orienting cue (attention capture, not a motor reflex). And `hunt_mob`'s
kill inference (vanished at melee range ⇒ dead) became falsifiable by a mid-fight LOS break.

- **Disambiguation rule (shared)**: raycast to the last known position. Last spot **visible
  and empty ⇒ really gone** (dead/despawned/walked off — you watched it happen, no cue).
  **Ray blocked ⇒ went behind cover.**
- **`LostSight { what, dir, dist }` GameEvent** (tick thread, `collect_lost_sight`): emitted
  for hostile mobs and players that leave the snapshot behind cover. Renders as
  `lost sight of Creeper — slipped behind cover NE7`. Ranks at `World` — above ambient
  chatter, below directed chat and the survival cluster. Per-target 10s cooldown
  (`LOST_SIGHT_CD`) so a pillar-strafing mob can't flap the event at 20 Hz. Animals/items
  excluded as noise. It wakes the model; it never acts — reflexes stay survival-only.
- **`hunt_mob` fix**: the melee-range kill inference now requires the last position to be
  visible; behind-cover vanishes keep hunting until the 15s lose timeout ("escaped") instead
  of reporting a false `killed {Kind} (no drops in reach)`.

### Mid-turn event injection (amendment 2026-07-19 #3, IMPLEMENTED)

**Why amended**: the observation was built once per turn, so anything that happened during a
long tool chain (a chat, a threat, a LostSight) waited a whole turn. A chat-shaped API allows
exactly one injection point: between tool rounds. This closes most of the perceived-latency
gap without cancelled requests and with the prefix cache intact — the streaming-input
question resolves to *granularity*, not a new architecture.

- **Plumbing**: `Shared.event_buf` now holds pending events; the mpsc channel is a pure
  waker. `Shared::drain_events()` is called at turn start (observation events list, as
  before) and between tool rounds — each event is seen exactly once, never both places.
- **lc-agent hook** (vendored crate, our copy): `Agent::set_midturn_injector(f)` — called
  once per tool round after all the round's results are in history; a `Some` return is
  appended to the round's LAST tool-result message (inside the tool_result, so the
  call/result pairing the API requires stays valid).
- **Render**: same `summarize_events` coalesce/rank/cap as the turn-start path, one
  `\n[meanwhile] <line>` per event line, e.g.
  `arrived\n[meanwhile] <Simon> over here\n[meanwhile] lost sight of Creeper — slipped behind cover NE7`.
  Died/Respawned still get their standalone episode-log rows on both drain paths.
- **Prompt**: system prompt now explains `[meanwhile]` lines (react when they matter;
  players talking always matter).
- **SFT impact**: tool-result strings in future traces may carry `[meanwhile]` suffixes —
  trace generators should treat a tool result as `result core + optional [meanwhile] tail`.
- **Not covered**: an event can still not preempt a round already being generated or a tool
  already walking — that's Phase 6 (interruptible turns), unchanged.

### Amendment 2026-07-20 — Phase 6: the body action queue (movement yields the turn)

The single largest contract change since the freeze. Supersedes every reference to the
per-turn movement budget above (`EMIL_TURN_MOVE_BUDGET_S`, `move_budget_*`,
`"movement budget for this turn is spent"` results) — the budget is DELETED, not tuned.

- **Two action classes.** Movement tools — `goto`, `follow_player`, `hunt_player`,
  `hunt_mob`, `mine_block` — are now ASYNC: the call validates args exactly as before,
  enqueues a body action, and returns an immediate ack
  (`queued: walking to (120, 64, -30) — starting now; you'll wake when the plan finishes
  or something happens…`, later steps `queued: mining 3 OakLog (step 2 of the plan)`).
  The ack is an acceptance, never an outcome. Quick tools — `eat`, `equip`, `craft`,
  `place_block`, `use_block`, `use_chest`, `drop_item`, `chat`, `remember`, `wait` —
  keep awaited semantics and real in-turn results, unchanged.
- **Completion is a wake event.** The tick pump executes the queue sequentially and posts
  `GameEvent::BodyDone { tool, msg, is_error }` per queued action; rendered in events as
  `goto done: arrived` / `mine_block failed: … — plan abandoned, N queued action(s)
  dropped`. A FAILURE flushes the rest of the plan; the model re-plans against reality.
- **Re-plan rule (fixed, dumb — content policy stays in the model).** The first enqueue
  of a NEWER brain turn supersedes the old plan (dropped items summarized in one
  `plan` event). Same-turn enqueues append (that IS the plan, cap 8 — enqueue #9 errors).
  Chat-only turns never touch the queue: answering a question mid-walk leaves the body
  working. An AWAITED action while a queued run is in flight PAUSES the walk (requeued at
  front) and resumes after — eat-then-keep-walking works.
- **Observation.** New `body` field whenever the body is busy:
  `"body": {"doing": "walking to (120, 64, -30) (12s in)", "queued": ["mining 3 OakLog"]}`.
- **Body bounds.** Per-activity timeouts remain (distance-scaled goto timeout, cap
  `EMIL_GOTO_TIMEOUT_CAP_S`); the mine sweep's budget snapshot became a wall-clock cap
  from the same knob (`sweep time cap reached` replaces `movement budget spent` wording).
- **Reflex floor unchanged**, with one fix: `activity::abort` now also flushes the queue
  and its wake fires even when the bot is idle (previously a silent no-op).
- **SFT impact — ERA BOUNDARY.** Pre-amendment episodes teach await-semantics movement
  (results like `arrived` on the goto call itself); post-amendment episodes pair movement
  calls with acks and deliver outcomes as events. Do not mix: bump
  `--episode-min-epoch` to the first post-amendment episode for the next dataset build.
  Ack results are uninformative by definition, so the multi-call merge may merge across
  them freely.

### `use_item` / `interact_entity` — NEW (amendment 2026-07-21, finding H-8, IMPLEMENTED)

**Why amended**: the vocabulary had no way to use an item that isn't a block-placement or a
plain block right-click — buckets, flint & steel, bone meal, shears, fishing rods, ender
pearls, bows — nor any way to right-click an *entity* (mount a boat, trade with a villager,
feed/tame an animal). Surveyed azalea rev c35b57eb for what's actually wired:

- **Use-item/interact packets — supported, with one big caveat azalea's dispatcher hides.**
  `Client::block_interact` (existing) and **`Client::entity_interact`** (new to this batch)
  cover `UseItemOn`/`Interact` cleanly. But `Client::start_use_item` dispatches on the current
  crosshair pick: an entity in pick range becomes a right-click INTERACT, a block in range
  becomes `UseItemOn`, and only a miss sends the actual `ServerboundUseItem` — while vanilla
  runs `Item::use` items (buckets, boats, bows, pearls, rods…) ONLY from `ServerboundUseItem`,
  with a server-side fluid-aware raytrace along the look direction (`Item::useOn` for them is a
  silent PASS). So `use_item` sends `ServerboundUseItem` itself (`send_use_item` in
  activity.rs — look rotation + next prediction sequence number, the same
  `SendGamePacketEvent` primitive as the release below) for bare use and for use()-type items
  aimed at a block; only useOn-type items (flint & steel, bone meal, shears, …) go through
  `block_interact`. Without this, a bucket "filled" at water and a boat "placed" on it were
  silent server-side no-ops reported as success (integration hardening, 2026-07-21).
- **Bow/crossbow release — supported at the packet level, not through a `Client` method.**
  Vanilla's "let go of right-click" is `ServerboundPlayerAction{action: ReleaseUseItem}`; azalea
  has the packet type but no wrapper, so `use_item`'s `hold_ms` path sends it directly via
  `bot.ecs.write().trigger(SendGamePacketEvent::new(...))` (the same primitive azalea's own
  `block_interact`/`entity_interact` use internally). This **reverses** the 2026-07-19 note that
  bows need a release packet azalea doesn't send — it exists, it was just unused.
  Chargeable items (bow/crossbow/trident) ALWAYS get a release, and an unset/0 `hold_ms` is
  floored to a full ~1.1s draw for them — vanilla discards a sub-0.1-charge release entirely,
  so "hold_ms:0 fires a weak instant shot" (the earlier claim here) was wrong: it fired
  nothing and left the bow drawn. No draw-strength feedback in the obs.
- **Villager trading — supported, but azalea's own packet handler is a no-op stub.**
  `ClientboundMerchantOffers` is fully defined (offers, costs, uses, restock) and IS delivered to
  the client, but `azalea_client`'s `merchant_offers()` handler does nothing with it — no
  component, no event. The only way to read it is the generic `Event::Packet` (feature
  `packet-event`, on by default) matched in `main.rs` and flattened into
  `Shared.trade_offers` (owned data — the raw packet holds an unsafe data-component union not
  worth storing across threads). Buying a trade is then implemented exactly like `craft`'s grid
  fill: `ServerboundSelectTrade{item: index}` + `move_stack_into` the cost item(s) into the
  Merchant menu's payment slots 0/1, wait for the result slot (2), shift-click it out, diff the
  inventory. **Not verified against a real server** — reasoned from the packet/menu shapes and
  the same click primitives `craft`/`use_chest` already exercise; smoke-test before relying on it.
- **Mounting boats/minecarts — the interact half works; ride-state is not exposed.** A
  right-click via `entity_interact` mounts (vanilla server behavior), and `ClientboundSetPassengers`
  exists at the protocol level, but azalea (this rev) has no ECS component tracking "am I a
  passenger" for the local player — an explicit `// TODO: when riding entities is implemented`
  marks the gap in `azalea-entity`. `interact_entity` therefore reports mount success as a
  **proximity heuristic** (`MOUNT_CONFIRM_DIST` — our position now tracks the vehicle's), worded
  as unconfirmed when the heuristic doesn't fire. A future azalea upgrade that exposes real
  passenger state should replace this.
- **Dismounting — no dedicated packet in this rev; done via the vanilla crouch trick.**
  `ServerboundPlayerCommand`'s `Action` enum has no `StopRiding`/`LeaveVehicle` variant (removed
  upstream in favor of client-side sneak detection); the real vanilla client dismounts by
  pressing shift while riding, sent as the `shift` flag on `ServerboundPlayerInput`. `dismount`
  toggles `ClientMovementState.trying_to_crouch` true then false (a tap), which the existing
  movement system picks up and sends on its own next input packet — no new packet plumbing
  needed, but also no direct confirmation (same honest-unconfirmed wording as mount).
- **Feeding/taming/breeding — supported, generic.** Vanilla resolves feed/tame/breed entirely
  server-side from (entity kind, held item) on a plain `entity_interact`; `use_item`/`equip`
  already put the right food in the mainhand, so no special-casing is needed. `interact_entity`
  can't observe the outcome (no love-particle/tame signal surfaced anywhere in azalea), so it
  reports the interaction honestly ("may be fed/tamed/bred") rather than claiming success.
- **Water pathfinding — already partially supported, not something to "turn on".** azalea's
  default move set (`basic_move`, always active — no flag) already lets the pathfinder swim
  (water→water, cost `WALK_ONE_IN_WATER_COST`) and enter water by stepping/falling in up to 3
  blocks (`descend_move`, `ENTER_WATER_PENALTY`). What it can't do is step onto water that's
  flush with the surrounding ground (no downward move exists for that case) — the likely real
  cause of the water-blocked failures seen live. Since there's no flag to flip, the fix here is
  the message: it now points at the new tools (`use_item` to place a boat on the water,
  `interact_entity` to board it) instead of the old dead-end "bring a boat" with no boat-bringing
  tool to name.

**`use_item`** `{item, x?,y?,z?, entity?, hold_ms?}` — use a held item (must already be in the
hotbar — hold-first, same model as `place_block`). Block-target mode (`x,y,z` given): the bot
aims at that cell and fires the right packet for the item — useOn-type items (flint & steel,
bone meal, shears) click the block itself, while use()-type items (bucket fill/empty, boat
placement) send the bare use packet after aiming, because the server resolves those by its own
raytrace along the look direction (see the survey note above). For lighting a nether portal:
target an interior air cell **in the bottom two rows** — the fire appears one block ABOVE the
cell you target (azalea's forced-block face is Up), so targeting the top interior row would put
it inside the obsidian cap and nothing lights. Bare mode (no coords): fishing rod cast/reel
(toggle), ender pearl throw, bow/crossbow draw — `entity` aims at a named player/mob first,
`hold_ms` (0..1200) charges the shot before `ReleaseUseItem` fires it; for bow/crossbow/trident
an unset/0 `hold_ms` is floored to a full ~1.1s draw (an uncharged release fires nothing),
everything else defaults to 0. `x/y/z` and `entity` are mutually exclusive; a PARTIAL x/y/z set
is an error, never a silent bare use (a truncated call must not empty a bucket wherever the bot
happens to be looking).
- **Success**: `used FlintAndSteel at (100,64,-32)` (block mode) · `used Bow` (bare mode,
  reports what was used, not what happened downrange — no hit-confirmation exists to report).
  A click that opens a container screen auto-closes and redirects, same convention (and same
  per-station honesty) as `use_block`.
- **Errors**: `"don't have {Item} in your hotbar — equip it first"` ·
  `"too far to use {Item} there ({d}m, reach ~4.5m) — goto closer first"` ·
  `"the entity to aim at is gone"` · `"can't see any '{name}' to aim at"` (bare-use aim
  resolution, at the tool layer) · `"give either a block target (x/y/z) or an entity to aim
  at, not both"` · `"a block target needs all three of x/y/z — got a partial set …"`.
- **Budget**: action (never walks; errors instead — same convention as `craft`/`equip`).

**`interact_entity`** `{name?, radius?, trade_index?, dismount?}` — right-click a named
(exact player username) or nearest-of-kind (e.g. `Villager`, `Boat`, `Cow`, `Minecart`) entity
within `radius` (default 8, cap 32) and interaction reach (~4 blocks). `Boat`/`Raft` are
family names — the registry only has per-species kinds (OakBoat, BambooRaft, …), so the tool
resolves the family via the `AbstractBoat` component scan and reports the concrete species it
boarded (a doc'd example must never be a guaranteed error). `dismount:true` ignores
`name`/targeting and crouch-taps to leave whatever vehicle we're riding. Villager without
`trade_index` lists offers (`[i] costA (+ costB) -> result (uses left)`, call again with an
index to buy); `trade_index` given executes that trade.
- **Success**: `mounted the Boat` (heuristic-confirmed) · `right-clicked the {Kind} — if it's a
  vehicle you may now be riding it (unconfirmed); if it's an animal holding the right food, it
  may be fed/tamed/bred` (unconfirmable case, worded honestly rather than as a guess dressed up
  as fact) · `{Villager} trades — call again with trade_index to buy one:\n[0] 3x Emerald ->
  1x Bread (12/16 uses left)\n...` · `traded 3x Emerald for 1x Bread` · `crouched to dismount —
  check whether you're still riding`.
- **Errors**: `"don't recognize '{name}' as a player or entity kind"` ·
  `"no {Kind} in sight within {radius} blocks — move or look around"` ·
  `"too far from the {Kind} — goto closer first"` ·
  `"trade_index {i} out of range — the {Kind} has {n} offer(s)"` ·
  `"trade [{i}] is out of stock"` · `"trade didn't complete — check you had {cost}"` ·
  `"opened the {Kind} but no trade offers arrived — try again"`.
- **Budget**: action (never walks — errors and asks for a `goto` instead, same convention as
  `craft`).
- **Not implemented (return an honest error, or aren't reachable through this tool at all)**:
  reading a mount/passenger confirmation (proximity heuristic instead, see above); a dedicated
  dismount confirmation; horse/llama inventory or taming progress; villager profession/biome-type
  filtering (any villager, nearest); trading through anything other than the direct
  cost-item-in-inventory path (no "buy N times in one call" — call again per purchase, matching
  `craft`'s "call again to collect" convention).

### `set_plan` + two-speed cognition — NEW (amendment 2026-07-21 #2, IMPLEMENTED)

The minutes-long-statue fix: reasoning is a luxury for safe moments, not a per-block tax.

- **`set_plan {plan}`** — replaces the standing plan (short numbered todo, capped at 1200 chars).
  Persisted write-through to `{diary_dir}/{npc}.plan.txt` and reloaded at startup, so restarts
  keep the day-plan. Rendered into every observation as `plan`; a deterministic `progression`
  hint (coarse inventory-only tech-tree ladder, wood → stone → iron → diamond → obsidian →
  blaze rods → pearls → stronghold) sits beside it as the planner's compass.
- **Two-speed turns** (`EMIL_TWO_SPEED=1` default): per-turn sampling swap via vLLM's
  per-request `chat_template_kwargs.enable_thinking` (SamplingParams.thinking, lc-provider
  passthrough — probed live: no-think tool call = 37 completion tokens, ~1 s decode).
  - **Act turns** (default): thinking OFF, `EMIL_ACT_MAX_TOKENS=1024` — execute the next plan
    step in seconds.
  - **Plan turns**: full reasoning at `LLM_MAX_TOKENS`, only when SAFE (no visible hostiles,
    health ≥ 14, hunger ≥ 8, no damage/death in the drained burst) AND due (plan empty, or
    every `EMIL_PLAN_EVERY=12` turns). The turn gets a "safe moment — think ahead" event; the
    prompt tells the model that turn is for rewriting the todo via `set_plan`.
  - Mode is logged per turn as a `turn_mode` episode event (`plan` / `act` / `act (unsafe)`),
    and the config header stamps `two_speed`/`act_max_tokens`/`plan_every` for provenance.
- Known limits: safety is snapshot-visible danger only (an unseen creeper still lands in an
  act turn — reflexes remain the real emergency path); progression ladder is inventory-only
  (a placed-down furnace doesn't count); models without a switchable think block must run
  `EMIL_TWO_SPEED=0`.

### Honest-world package — amendment 2026-07-22 (IMPLEMENTED)

The live audit (memory: emil-live-audit-2026-07-22) found the harness lying to the model
on four axes — frozen clock, phantom yields, stale inventory, invisible far terrain — and
the model behaving rationally against the lies. This amendment makes the world honest and
the plan checkable. Commits 3f0b678, cc5523c, ecec5ca, 8651203.

- **`plan_step_done {step}` — NEW tool.** Marks one 1-based numbered step of the standing
  plan done (~10 output tokens vs a full `set_plan` rewrite). Result names the next open
  step. Reflective/verbal class: NOT wrapped in the failure circuit breaker.
- **Plan rendering — CHANGED.** Numbered lines carry `[done]` / `[next]` markers; a
  provenance stamp closes the block: `(plan set 26m ago, at (-16,53,22), you've
  disconnected since — check it still applies)`. Persistence moved from plain text to JSON
  (`{plan, meta}` in `{diary_dir}/{npc}.plan.txt`); legacy plain-text files still load.
  `set_plan` clears per-step status and re-stamps provenance.
- **`mine_block` kind+coords = a CLAIM — CHANGED.** Exact-coordinate mining with a `kind`
  attached asserts "that kind is there". On mismatch the world refutes it before breaking
  anything: `no BirchLog at (…) — there is Dirt. If a memory or your plan said … it's
  wrong: note the correction with remember …`. Coords-alone remains the escape hatch.
- **Result inventory deltas — CHANGED.** `place_block`/pillar/`drop_item` results append
  `— <Item> left: N`. Results are the only channel fresher than the turn-start obs; the
  desync loop (obs showed `Dirt x1` already consumed → 4 rational-but-failing places) is
  closed by stating the balance at act time.
- **Mine drop settle — FIXED.** Block drops spawn with a ~10-tick pickup delay; the
  Collect phase settled at 300 ms and reported `got 0` for items that landed a beat later
  (taught the model dirt is unobtainable). Settle is now 800 ms.
- **`goto` stuck detector — CHANGED.** No net movement (< 1 block) for 20 s while the
  pathfinder churns ("No best node found") ends the walk immediately with the classified
  world-sampled reason; the outer timeout also classifies instead of a bare "goto timed
  out". Guarded against pause/resume false trips (run clock restarts on resume).
- **`horizon` — NEW observation field.** Under open sky only (48-block clear column):
  8 compass rays at eye height, 96-block reach, first occluder + distance per direction
  (`"NW: BirchLog ~42m"`, `"E: open 96m+"`). Same occlusion rule as every sight test;
  leaves stay see-through so forests read as trunks. This is what makes "walk 30+ blocks
  toward trees" aimable — `nearby_blocks` stops at 24. Throttled 2 s.
- **Day clock — FIXED.** 26.x sends `SetTime` once with a `rate`; the client must advance
  the clock locally. `Shared::day_time_now()` extrapolates from the anchor (base_ticks +
  20·rate·elapsed). Before this, every obs in a session showed one frozen tick.
- **Disconnect handoff — NEW.** On SIGTERM the bot writes what the body was doing/queued
  to `{diary_dir}/{npc}.handoff.txt` and exits 143; the next login surfaces it as a
  `Notice` event ("you just rejoined after a disconnect — it killed: …. Re-queue it if it
  still matters") and deletes the file. `GameEvent::Notice(String)` — NEW variant,
  verbatim harness notices, ranks at World.
- **Spatial persistence — NEW.** `visited_cols` + `block_sightings` save to
  `{diary_dir}/{npc}.spatial.json` on SIGTERM and load at startup (sightings resume with
  age preserved; >1 h drop). `explored` no longer resets to "nowhere yet" per restart —
  persistence is now symmetric with the plan.
- **Rule-cited errors — CHANGED.** Unknown tool → lists the real tool surface. `hunt_mob`
  miss → cites the obs ("your observation lists no hostile mobs, and it's day: hostiles
  don't spawn in daylight").
- **lc-agent retry — CHANGED.** Reasoning-only retries re-request with an ephemeral nudge
  (never written to history) and a token boost clamped to
  `(context_window + max_tokens) − prompt_estimate` (a blind ×2 overflowed the serve
  window → 400s).
- Prompt: multi-call turns stated as explicitly normal; `horizon` and the plan markers
  documented in the system prompt.

---

## §8 amendment 2026-07-23 — one shape per verb + grammar-constrained calls

Era-2 error audit (320 tool errors over ~5 h live): 12% were *argument-shape*
failures — the model slot-filling mutually-exclusive optional args (`use_item`
with `entity:"none"` **and** x/y/z; `place_block` with `under_self` **and**
x/y/z) — plus an unknown-tool `smelt` cluster and a set_plan backslash
snowball. Root cause is design, not model: XOR arg pairs cannot be expressed in
JSON Schema, so they can neither be prompted nor grammar-enforced, and a small
model fills every slot it sees. Amendment: **every tool has exactly one calling
shape**, and the serve constrains decoding to the schemas.

Total tools: **21**. Changes:

- **`place_block` — CHANGED.** `{item, x, y, z}` all required; placement only.
  `under_self`/`count` removed.
- **`pillar_up` — NEW.** `{item, count?1..4}` — the old under_self pillar mode
  as its own verb. Same `Activity::PlaceBlock{pillar:true}` body.
- **`use_item` — CHANGED.** Bare use only: `{item, hold_ms?}`. No coords, no
  entity.
- **`use_item_on_block` — NEW.** `{item, x, y, z}` all required (bucket, flint
  & steel, bone meal, shears). Same `Activity::UseItem` body, `target` set.
- **`use_item_on_entity` — NEW.** `{item, entity, hold_ms?}`, item+entity
  required (bow/crossbow draw, pearl/potion at a target). Same body, `aim` set.
- **`smelt` — NEW (alias verb).** `{item, count?}` — identical planner to
  `craft` (the recipe table routes by station); exists because the model
  reaches for the verb (`unknown tool 'smelt'` ×3 + 7 "must be smelted" craft
  errors in one night). `craft` still forwards furnace recipes; its description
  now points furnace outputs at `smelt`.
- **`end_turn` — NEW.** `{}` — explicit turn terminator, wired as lc-agent's
  `terminal_tool`. Required by constrained mode (below), honored always.
- **`set_plan` — FIXED.** Literal backslash-escape runs in the plan string are
  collapsed on store (`\\n`→newline; the live 2026-07-23 plan was 16
  backslashes deep and tripping "arguments truncated" errors).

**Constrained decoding — NEW serving contract.** `SamplingParams.tool_choice`
(lc-core) → request `tool_choice` (lc-provider, only when tools are present).
`EMIL_TOOL_CHOICE=required` (the default) makes vLLM grammar-enforce the tool
schemas via xgrammar: a call violating any schema — wrong field combination,
missing required arg — is **unsamplable**. Under `required` the model cannot
emit a tool-free response, so turns end via `end_turn` (or by exhausting the
round cap); the empty/reasoning-only-response retry dance disappears with it.
`EMIL_TOOL_CHOICE=auto` restores unconstrained calls as the A/B arm; all
runtime arg guards were kept for that mode. Verified against vLLM
0.19.2rc-cu130: qwen3_coder parser reports `supports_required_and_named`, so
`required` takes the guided-JSON path, streamed tool-call deltas unchanged.

**SFT note:** synthetic traces and future golden data must emit the new
21-tool surface. Era-2 episodes before this amendment contain the old
`use_item`/`place_block` shapes — the ingest filter should drop or rewrite
those calls rather than train on them.

## Amendment 2026-07-28 — the drowning reflex (`swim_to_air`), IMPLEMENTED

**Why**: drowning is one of the two recurring live deaths, and none of the three
layers that should have caught it could. The model is too slow (a breath is 15 s,
a turn is seconds, and it cannot hold a heading between turns while a current
pushes him). "Swim up" is wrong roughly as often as it is right — straight up is
an overhang, an ice sheet, a flooded cave roof, or the lip of the hole he dug.
And **`goto` cannot do it at all**: azalea's pathfinder only stands on solid
ground (`is_standable` requires a solid block under the feet) and has no vertical
swim move, so it can wade a seabed but never ascend through open water. There is
no flag to turn on — surveyed at rev `c35b57eb`.

- **`swim.rs` (new)** — a uniform-cost search over *feet cells* through water for
  the nearest cell where his head would be in **air**. Up costs less than
  sideways, sideways less than down, so open water resolves in a handful of nodes
  and the fan-out sideways only happens when the ceiling is closed. Two-block
  body: a cell counts only if it and the cell above are both passable. Kelp,
  seagrass and bubble columns are water (a kelp forest is not a wall); an
  **unloaded chunk is not a route** (the sight gate's rule). Bounds: 20 blocks
  sideways, 24 up, 6 down, 4000 nodes. Generic over `percept::WorldView`, so it
  is tested against hand-built worlds — open surface, roofed pool with one hole,
  a one-cell air pocket, a kelp column, sealed in, entombed.
- **`reflexes::drowning`** — engages at `AirSupply ≤ 200` of 300 (~10 s left),
  releases at ≥ 290 (out of water the bar refills +4/tick). While engaged it
  **owns the body**: `activity::abort` clears the in-flight action and the queue,
  and `activity::tick` steps nothing and pops nothing until it lets go
  (`Shared::swimming`; a separate flag from `interrupt`, which the brain clears
  at every turn start — an escape outlives a turn). Perception keeps running.
- **Re-aimed at 2.5 Hz, not once.** Flowing water pushes (azalea implements the
  vanilla fluid push), so the route is re-searched every 400 ms from where he
  actually is. Waypoints he has drifted past are dropped, never swum back to.
- **Vertical is the JUMP KEY.** azalea's water travel takes its heading from the
  yaw alone (`azalea_entity::input_vector` ignores pitch) — looking up and
  walking forward does not rise one block. `set_jumping` is +0.04 y/tick
  (`jump_in_liquid`), crouch the same downward; that is the whole vertical
  control. Forward walk is suppressed when the target is straight up, so he
  doesn't grind into a wall. Every held key is released on the way out.
- **`Snapshot.air: Option<i32>`** (new) — breath left. `Option` deliberately: a
  numeric default is 0, and "0" reads as *drowning* on every fresh snapshot. The
  existing `low_air` hazard tag is unchanged.
- **Events** (`reflex fired: swim_to_air`): `air 200/300, swimming to (x, y, z)`
  on engage; `air N/300, no air within 20 blocks — heading for (x, y, z)` when
  the search finds none (said once, not at 2.5 Hz); `head above water at (x, y,
  z) after N.Ns` on the way out. A death mid-escape reports nothing — the death
  event is the honest line. Sixty-second runaway cap, then a 30 s cooldown
  before it may take the body again — without the cooldown the cap released for
  one tick and re-engaged on the next, capping nothing while still aborting the
  model's plan every minute.
- **Knob**: `EMIL_SWIM_REFLEX=0` restores "the model has ten seconds to notice".
- **Known consequence**: an underwater *crossing* (azalea's pathfinder does wade
  through water, `WALK_ONE_IN_WATER_COST`) is now preempted after ~5 s submerged
  — the escape surfaces him and the goto aborts like any other reflex
  preemption. He makes forward progress each cycle rather than livelocking, and
  the alternative is the drowning this reflex exists to stop.
- **Validated trigger**: `low_air` appears in 12 live observations across 5
  episodes, so the local player's `AirSupply` metadata really is delivered —
  the reflex is not reading a field the server never sends.

## Amendment 2026-07-28 #2 — `set_plan` carries evidence: per-step `done_when`, IMPLEMENTED

- **Problem**: goals ended implicitly or never. "Pillar up" with no endpoint ran
  `use{hand}` 20× with nothing surfacing the non-progress (live 2026-07-28);
  finished steps sat un-checked because checking off cost a call the act lane
  rationally skipped. The research consensus (Voyager's self-verification,
  PIANO, plan-and-execute) is that a goal must end on *evidence* — verified
  completion or explicit replacement — never implicitly.
- **Shape change (hard cut)**: `set_plan{plan: string}` →
  `set_plan{steps: [{text, done_when}]}` (≤10 steps, ≤1200 chars total —
  over-length now refuses instead of truncating, a silent cut would desync
  steps from predicates). `done_when` is one of a closed set the harness can
  check against the snapshot: `reach_y{y}` (direction fixed by where the plan
  was written), `see_block{block}` (visible pass, substring match),
  `have_item{item, count}` (inventory total), `near{x,y,z, within}`. The
  grammar (`EMIL_TOOL_CHOICE=required`) enforces the shape; a step without
  parseable evidence is refused with the missing field named.
- **Verification**: `Shared::verify_plan` runs once per observation build,
  before the render — steps whose evidence holds get stamped `[done]`
  (persisted). Open steps render predicate + current standing as facts:
  `2. Pillar to the surface (done when y≥68; you: y=12)`. `plan_step_done`
  survives as the manual check-off (legacy steps and wrong predicates).
- **Harness-not-oracle line**: the model names the evidence (it knows the
  surface y — it was there); the harness only evaluates it and reports
  standing. The harness never fills in a predicate, never infers "you forgot a
  y" from step text, and never picks the next step. The refusal is the
  feedback.
- **Era note**: model-visible tool-surface change — `tools_controls1.json`
  regenerated in lockstep (dump test enforces it). Episodes before this
  amendment carry the old `set_plan{plan}` shape.

## Amendment 2026-07-29 — the climb told him it worked (three lies that seal a hole), IMPLEMENTED

Not a tool-surface change. No call shape moves, no verb is added, and nothing
new is said to the model — three *results* stop claiming things the world did
not do. Live `ep-1785267612` is the whole case file.

**What it looked like.** Emil dug down, could not get back up, and spent a day
in two different holes. He was not confused about Minecraft: he named his own
problem in chat ("I'm in a 1x1 hole so I keep breaking the block I just
placed"), named the nerd-pole technique, set a correct plan with a `reach_y`
predicate, and located the accessible dirt to the east. He tried to climb out
**1311 times**. The harness told him he was succeeding.

**Lie 1 — the pillar (`use{intent:"hand", target:"underfoot"}`).** `pillared`
was a count of non-air cells above the start, which cannot tell a block he just
placed from rock that was always there. Inside a capped shaft it counted the
ceiling. ~1166 calls returned, byte for byte:

```json
{"ok":true,"pillared":6,"item":"CobbledDeepslate","now":[-24,-60,2],"left":91,"wanted":8,"place_clicks":8}
```

`now` never moved; `left` never dropped. The report had both facts in hand and
checked neither. `pillared` is now the measured **rise** (`activity::pillar_rise`)
against the feet cell the climb started from, and a climb that moved him nowhere
is `ok:false, cause:"no_effect"` carrying `now` and `left`. When blocks left the
inventory without a rise, `placed_elsewhere` says so — that is a different fact
than nothing having happened.

**The lid.** `base_foot` advanced one cell per *click*, whether or not the body
had risen. After one jump that failed to clear, every later click aimed above
his own head — the climb tool built the ceiling that made the climb impossible.
It is now re-derived from the grounded body each layer (captured before the
jump, when the position still names the floor). A failed jump now clicks the
same solid floor and the server refuses it: a no-op instead of a lid.

**Lie 2 — `hit` with an empty `broke` list.** `hit_report` only failed when a
cause was named, so "nothing broke, no reason" rendered `{"ok":true,"broke":[],
"got":0}` — 55 consecutive times on one block. Nothing broke; that is a failure.

**Lie 3 — `wrong_tool_tier` on a legal dig.** `dig_budget` already modelled the
tier divisor (the 2026-07-27/28 fix), but not vanilla's *environmental*
divisors: eyes-in-water ÷5 and off-ground ÷5, both of which azalea applies
inside `get_mine_progress`, so the body really does dig 5–25× slower. Submerged
and bare-handed, Andesite is 7.5 s × 5 = 37.5 s of real mining against a 20 s
budget — every escape swing expired and was classified `wrong_tool_tier`, 202
times, which reads as *you cannot break this*. Four hours of chat-begging
followed. `activity::dig_slowdown` now scales the budget (and its ceiling, under
an absolute `MINE_DIG_HARD_CAP`) by the same factor the body uses.

**`Cause::WrongToolTier` is deleted.** It survived only as a dig-timeout cause,
and the tier rule governs DROPS, not whether a block breaks — the distinction
`dig_budget` was already written around. A dig that runs out of budget reports
`no_effect` with the facts (`broke` empty, `got:0`, `still_there`). The drop
fact was always `got:0` and still is. `controls::Cause::ALL` is 13 variants;
the wiring gate (`every_cause_is_constructed_outside_this_module_and_tests`) is
what caught it.

**Why the loop never broke.** The repeated-call breaker counts *failures*. All
three lies rendered `ok:true` or a wrong-but-plausible refusal, so the breaker
never armed — a success-shaped result is invisible to it. Making the three
results honest is what re-arms it; no change to the breaker was needed, and a
general "no observable change" breaker was deliberately **not** added, since it
would also block legitimately-repeating calls (`wait`, `end_turn`, `ping`).

**Harness-not-oracle line.** Nothing here tells him how to get out of a hole.
He knows. The fix is that the harness stops reporting success for a climb that
did not happen and stops refusing a dig the game permits.

---

## Amendment 2026-07-29b — no word for "down", a corpus that names no tools, a death that stays on file. IMPLEMENTED

The amendment above made the harness stop lying about the climb. It did not
touch the three things that made digging straight down the cheapest move he
had. Those are, in the order they were fixed:

### 1. `underfoot` is deleted from the target surface (MODEL-VISIBLE, era cut)

`target` used to accept `underfoot | down | below | under | feet`. All five are
gone; the forms are now `#3`, `x,y,z`, and a mob/player name.

Two properties made it the path of least resistance, and only the first is
obvious:

- **It named a direction, and every other target names a place.** It also never
  had to resolve against anything: plain Stone and Deepslate are not notable
  kinds, so they never enter the `objects` layer, so `#N` cannot name the wall
  of a stone shaft. In `ep-1785267612` `underfoot` had the LOWEST failure rate
  of any addressing form (15%, vs 59% for coords and 68% for names), and in the
  two shorter episodes it was 93–94% of every `hit` call.
- **It was the only target that fanned one call out into sixteen.** Coordinates
  ignore `count` — `TargetSyntax::Coords(at) => positions: vec![at]` — so a
  coordinate has always been one block. `underfoot` enumerated a column, which
  means `hit{target:"underfoot",count:16}` was sixteen breaks committed with no
  observation between them. Break into a cave on the seventh and the body keeps
  swinging at eight through sixteen, because the decision was already made. A
  player holding left-click gets sixteen chances to stop; he got one.

The second property is the real one, and it is why the replacement is a
coordinate rather than a renamed keyword. Pinned by
`a_coordinate_is_one_block_whatever_the_count_says`.

**Climbing still works, and is now read off the geometry.** A `use{intent:hand}`
placement whose target coordinate is the cell his feet occupy is a pillar move —
you cannot put a block where you are standing without leaving first — so the
body jumps and places. Nothing in the call names the technique; the coordinate
implies it. `use`'s `count` went with `underfoot` (it existed only to serve it),
so a placement is one block and one block of height.

Rejected: adding an `above`/`overhead` form for symmetry. It answers a question
he was not stuck on, and it reintroduces exactly the abstraction being removed.

### 2. The knowledge corpus may not name tools (`the_knowledge_corpus_names_no_tools`)

`data/datasets/knowledge/vertical-movement-escape.md` told him, verbatim:

> As Emil, this is the tool call: `place_block{item: Dirt, under_self: true, count: N}`

`place_block` was deleted in the 2026-07-26 controls overhaul. The sheet was
retrieved into **3318 of 6287 recalls (53%)** of the 2026-07-28 real-server run —
including the hours he spent sealed in a shaft trying to climb out. It also
contradicted itself: "*Descending a pillar: mine the block you stand on
repeatedly — safe because you fall exactly 1 block per mined block*" three
sections above "*Digging straight DOWN … the classic avoidable death*". The
first claim is false (you fall one block only if there is a block under the
one you broke; that is the whole failure mode) and it is the one that reads as
permission.

This is the same rot the `hint` channel was retired for, one layer out: prose
naming the surface by hand, with nothing that tests prose. The rule is now
total rather than a denylist of names already dead — **a sheet describes the
technique, never the call.** The gate scans every `.md` in the corpus for a
live tool name in a code span and for the `word{...}` call shape, and it found
four more offenders (`` `remember` `` in the four build sheets) on its first
run. The tool spec remains the only place a tool is named, and it is generated
from `skills.rs` and pinned by `tools_controls1_dump_matches_live_surface`.

The sheet itself was rewritten: never-dig-straight-down first and without a
"safe version", stair-mining as the default both ways, using existing caves,
and the straddled two-block descent stated with the budget it actually costs
(ladders crafted first and descend only as far as you have ladders; a spare
pickaxe or the materials for one) — "do not begin a descent you have no return
trip for". That budget is game knowledge and lives in the corpus. It is **not**
enforced by the harness: refusing `hit` for want of ladders would be the
retired tier-hint in enforcement form, inventing a rule the game does not have.

### 3. A death now stays on file (`Shared::note_death_record`)

The cause of a death had a lifetime of one turn. `GameEvent::Died` states it
once; `DeathSite` expires with the five-minute item-despawn clock and dropped
the cause on the floor anyway (`obs["death"]` rendered where and how long ago,
never what); and the only durable channel — his own memory — is written by the
`remember` tool, which he called **once in 4549 actions**. That one call read:

> "I just died at (-24,-59,12) and respawned at (3,68,6) with NO inventory. I
> lost all my gear. I need wood to craft a pickaxe to recover my stuff."

Where he landed and what he lost. No cause. Nothing in it would fire again the
next time he considered digging down — and the next thing he did was dig down
again.

Three changes:

- `GameEvent::Died` carries `doing`, read at the death tick **before**
  `activity::abort` clears the slot. `Activity::doing_phrase` names an awaited
  activity too — the block that opens the floor is at arm's length, so it
  dispatches in-turn and has no queue label.
- `obs["death"]` states the cause for as long as the pointer lives.
- `obs["deaths"]` — a durable ledger at `<diary_dir>/<name>.deaths.jsonl`,
  loaded at startup, last three rendered newest-first, absent until he has died
  once. Where, what the server said, what the body was mid-way through.

**Not written into his memory, deliberately.** A17
(`harness_authors_no_first_person_memory_entries`) reserves that store for his
own voice; a harness-authored "I died…" comes back to him as something he
thinks he remembered. The ledger is the harness's record, in the harness's
voice, in the observation where the harness's facts belong.

And it draws no lesson — pinned by
`the_death_ledger_states_deaths_and_draws_no_lesson`. "We die once like this
and not do it again" needs the death to be attributable, not annotated. The
harness's job is to stop the fact evaporating; the conclusion is his.

---

## Amendment 2026-07-29c — three more lies of the same family, found by watching him. IMPLEMENTED

The first restart on the 2026-07-29b binary surfaced four defects in ~20
minutes of live play. Three were harness lies; the fourth was the same
success-shaped `ok:true` as the pillar climb, in a verb nobody had looked at.

### `compass` called the cell he was standing in "up"

`compass(dx,dy,dz)` falls through to `if dy >= 0 { "up" }` only when
`dx == dz == 0` — directly above, directly below, or **the same cell**. So an
object in his own feet cell rendered as `#1 Water (17,8,-1) 1m up` beside
`pos: [17,8,-1]`. He noticed, spent a whole reasoning turn trying to reconcile
the label with the coordinate, wrote "let me not overthink this", and ended the
turn. `dy == 0` is now `"here"`, and `heard_where` gained the matching arm
("right where you are") so the audio channel does not say "to the here".

### A placement into his own body was refused as "not in sight"

Aiming a placement at the cell his head occupies ran the full `PlacePhase::Look`
and timed out into `los_refusal` — `no_target: "not in sight"`. That is false;
he can see it perfectly well. The eye simply cannot settle on a face of a cell
it is inside. Seven calls in the flooded shaft, all while trying to climb, all
told the wrong reason.

`PlacePhase::Plan` now checks his own feet and head cells up front and reports
the actual obstruction:

```json
{"ok":false,"at":[17,10,-1],"occupied_by":"you","you":[17,9,-1],"cause":"no_effect"}
```

Note what this is NOT: it is not advice to aim one lower. The feet cell is the
pillar move and the head cell is his own body — both facts, and which one he
wants is his call.

### The drowning reflex preempted the only escape from drowning

`breath()` decides from the air gauge alone, and that was treated as the whole
decision. Sealed in a flooded shaft the sequence was: engage → abort the dig
("preempted: out of air") → search → **nothing reachable** → hold the body for
the full 60 s `MAX_ESCAPE` → give up → 30 s `GIVEUP_COOLDOWN` → engage again.

The arithmetic makes it a live-lock, not just waste. A legal underwater
bare-handed Stone dig is ~37.5 s (vanilla's ÷5 for eyes-in-water — the
`dig_slowdown` fix from §Amendment 2026-07-29). The longest uninterrupted window
the reflex ever left him was 30 s. **The dig could not fit between two escapes**:
7 of his 26 `hit` calls returned `interrupted`, and none of the rest could ever
have completed either.

The reflex now runs `swim::escape` BEFORE taking the body and declines when the
result is not `to_air` — swimming to the shallowest cell of a sealed shaft
changes nothing about his breathing, so the abort buys nothing and costs him the
dig that would open it. The gate is the search's own conclusion rather than a
timer, so it re-arms by itself the instant he breaks through to air; the
cooldown now only throttles the re-search, which no longer steals the body.
Pinned by `a_sealed_in_escape_is_not_worth_taking_the_body_for`.

### A click on a bed is not sleeping in it

`use{intent:"focus"}` on a bed rendered `{"ok":true,"used":"WhiteBed",
"verified":false}` — **11 times out of 14 calls**, in daylight, while ExamplePlayer
typed "nonono stop" and "we already slept its day".

This is the pillar lie exactly, one verb over. `verified:false` is honest about
the uncertainty, but the `ok:true` in front of it is what the repeated-call
breaker reads, so a bed loop is invisible to it in precisely the way a pillar
loop was.

A bed does not need to be unverifiable: vanilla puts the answer on his own
entity as `SleepingPos` (`AbstractLivingMetadataBundle`), set to the bed's cell
while asleep. `use_block_step` now branches on the server-dumped `beds` tag and
reports the read:

```json
{"ok":false,"bed":"WhiteBed","at":[-1,71,-34],"asleep":false,"cause":"no_effect"}
```

The refusal names no reason. Daytime, a monster within 8 blocks, range and
obstruction are vanilla's rules and his to know — and the clock is already in
every observation he reads. Pinned by
`a_bed_click_that_did_not_put_him_to_sleep_is_not_ok` and, for the tag it keys
on, `the_beds_tag_covers_every_bed_in_the_dump`.

**The generic case is deliberately left alone.** Other blocks still report
`verified:false` when the click opened no screen and changed no state, because
for a bell or a note block the client genuinely cannot read the outcome. The
rule this amendment applies is narrower and worth stating: *where a
postcondition IS readable, the report reads it.* Beds have one. That is why
they get a verdict and a note block does not.

## Amendment 2026-07-29d — the one verb that refused to walk, IMPLEMENTED

Every other block-addressing activity in the harness walks to what it was aimed
at. `hit` has `MinePhase::Reach`; `use{intent:"focus"}` on a block and the chest
share `reach_block_step`. Targeted placement did not: `place_targeted_step`
measured the distance in its `Plan` phase and returned

```json
{"ok":false,"cause":"out_of_reach","dist_m":7,"reach_m":4.5}
```

with the body standing exactly where it had been. The fact was true and the
behaviour was wrong — a player who wants a block one step further away takes the
step. Emil's only recourse was to spend a second call on `goto`, and the live
episodes say he mostly did not: he re-issued the same placement instead.

The louder symptom was not `out_of_reach` at all (0 occurrences — the pre-check
fires only past 5 m and he rarely aims that far). It was **`no_target` "not in
sight", 78×**, from the `Look` phase timing out: an angle that buries every face
of the target cell in its neighbours is a fact about *where he is standing*, and
the eye alone cannot fix it.

`PlacePhase` gains `Reach`, between `Plan` and `Look`:

- **Plan** keeps its position-independent checks (item held, cell empty, a face
  to place against) and then routes on distance — `place_entry_phase`. A target
  already inside arm's reach still goes straight to `Look`. That inverse rule is
  the expensive one: routing everything through the pathfinder is what made the
  mine sweep break nothing eight rounds running (bench-20260726-121722), and it
  is pinned by its own assertion.
- **Reach** walks to `ReachBlockPosGoal(against)` — **the face, not the cell**.
  The goal succeeds when a raycast from the candidate standing spot *hits* the
  goal block, and a placement target is air by definition, so aiming the walk at
  the target satisfies the goal only via its head-adjacency shortcut: it would
  walk his head into the cell he meant to fill. The solid neighbour is a real
  block. `Look` accepts any face bordering the target, so arriving at this one
  does not commit the click to it.
- **Look**, on timeout, hands control back to `Reach` **once** (`started_nav`,
  never cleared) instead of refusing from where it stands.

Arrival is `place_arrived`: in reach **and** `sees_from_here`. Distance alone
live-locks — `Look` bounces back into `Reach`, and from a spot already close
enough a distance-only test returns him instantly to the phase that just failed:
walk, aim, fail, walk, with no step ever taken.

Two of `Plan`'s world reads are re-run on arrival, because walking toward a cell
is one of the ways to end up standing in it, and because the world may have
filled it while he walked.

The give-up report says which half failed. Next to the cell with its faces
hidden is a sight fact (`no_target`); nowhere near it is a route fact
(`unreachable`, "no route reached it"). Neither is `out_of_reach`, which claimed
only that his arm was too short — that cause no longer reaches this path.

Pinned by `a_placement_out_of_reach_walks_instead_of_refusing`,
`arrival_needs_sight_not_just_distance`, and `the_walk_into_reach_is_not_an_aim`
— the last because a body walking into reach has aimed at nothing yet and must
stay interruptible by the defensive-swing reflex (C19), or the walk to a
placement is a window in which he cannot defend himself.

**The tool surface is unchanged.** `use`'s description never claimed a reach
limit, so nothing it says became false; documenting the new walk would change
the model-visible bytes, which is an era concern and is deliberately not done
here.

## Amendment 2026-07-31 — `sneak`: the shift key joins the surface, IMPLEMENTED

The controls cut kept "one shape per verb, a player's controls" and then left
one player key with no verb at all. Shift is not only mechanism (the
place-suppressor the body already performs): a player holds it *deliberately* —
to work at a cliff edge without walking off it, and to get OUT of a boat. Both
were impossible. Mounting shipped with `use{intent:"focus"}` ("mount a boat" is
in its spec) while the only dismount path, `interact_entity{dismount:true}`'s
crouch-tap, lost its last caller in the same cut — boarding a vehicle was a
one-way door, and nothing in the observation even said "riding" (azalea this
rev exposes no local passenger state, so it still doesn't).

`sneak {on}` is the key, not a macro. `on:true` holds shift until `on:false`
releases it; the result reports the key state (`sneaking`) and nothing more,
because the key state is all the client can attest. Everything the key *does*
is the game's own semantics, not harness behavior:

- azalea's vanilla physics implements the edge-guard from this exact state
  (`maybe_back_off_from_edge` keys off `trying_to_crouch`), so "will not walk
  off an edge" is client physics, not a harness promise;
- the same state rides out as the `shift` flag on `ServerboundPlayerInput`,
  and the **server** dismounts a ridden vehicle on it — the crouch-tap trick
  the dead `dismount` branch performed, now reachable as the key itself.

Held state lives in `Shared::sneak_held` (the brain task never touches the
ECS); `activity::tick` applies it each tick when no reflex holds the body.
Three existing writers used to slam the crouch to `false` and would have
silently eaten a held key — the activity-end unconditional release, the
per-tick mechanism sneak of `use{intent:"hand"}`/placement, and the reflex
`release()`. All three now route through the floor: mechanism ORs on top of
the held key, releases drop *to* it, reflexes override it while they hold the
body and restore it after (survival outranks the key; the key outlives the
emergency).

The observation carries `you.sneaking: true` while held, absent otherwise — a
player feels their own shift key, and without the fact a forgotten sneak is a
half-speed walk with no visible cause.

Surface count 17 → 18; `data/mc/tools_controls1.json` regenerated in lockstep.
Pinned by `the_sneak_key_and_its_release_are_described` (prompt) and the T0/T5
dump tests. Repeating `sneak{on:true}` while already held is `no_effect`, not
`ok:true` (the 2026-07-30 rule: a call that changed nothing may not claim it
did), so the identical-call breaker sees repeats for what they are.

## Amendment 2026-08-01 — `wait` v2: a body-side yield with fact-conditions, IMPLEMENTED

The §2 line "`wait` `{seconds:int 1..60}` — idle, wake early on any event. Instant, no
budget" is superseded. v1 was brain-side and blocking: it held the LLM turn open in a 200ms
poll, capped at 60 wall-seconds, and woke on *any* pending event however trivial — a night
is ~10 real minutes, so it could not express "wait out the night", and it was as unused as
`remember`. Design + scenario protocol: `DOJO_PLAN.md`.

- **Shape**: `{until:"morning"|"chat"}` OR `{seconds:int 1..600}` — exactly one, enforced
  in the tool (`bad_call` otherwise; a schema `oneOf` would leave grammar-land). Nothing is
  `required` at the schema level. v1 calls (`{seconds:N}`) stay valid: strict superset, so
  `tool_surface` remains `controls-1` — no era cut.
- **Dispatch**: always queued (the `goto` pattern applied to time). The ack is the standard
  queue ack; the body owns the wait (`Activity::Wait`); `body.doing` shows
  `waiting for morning` / `waiting for a reply` / `waiting (~Ns)`. Idle wakes (~45s) still
  fire — those reconsideration turns are the skill under training, and ending the turn
  again continues the wait.
- **Conditions are facts**: morning = day clock enters [0,12000) (already daytime →
  `cause:"no_effect"` with the `day_time` fact, nothing queued — the sneak rule: a call
  that changed nothing may not claim it did, and the old immediate `ok` cleared the
  repeated-call breaker on every re-issue); chat = any chat line after the wait STARTS
  (`Shared::chat_epoch` — whether it *answers* him is his call on the wake turn); `seconds`
  are GAME seconds, measured wrap-aware off `day_time_now` so a fast-ticking server
  compresses the wait. A frozen day clock (`doDaylightCycle false` anchors rate 0) is
  detected at 100 consecutive zero-delta body ticks (~5 s at the 20 Hz body tick — a live
  clock advances ~1/tick, so zero-deltas past that are not jitter) and from the crossing
  pays wall-equivalent time, detection window credited in full, until a nonzero delta
  re-anchors it (`activity::wait_ticks_credit`; before this, `wait{seconds:N}` under a
  frozen clock hung for the whole wall cap).
- **Baselines date from the first body tick, not the ack** (`WaitState`, created by
  `activity::step`): chat epoch, day-clock reading and the wall-cap deadline all belong to
  when the wait actually starts. Snapshotted at enqueue, a wait queued behind a two-minute
  goto completed instantly with `ok:true, waited_s:120`, and a chat line that arrived
  while it sat queued — already visible in his obs — counted as the wake; the wait waits
  for the NEXT one.
- **Every end names its wake reason**: `woke: morning|chat|done|gave_up` + `waited_s`, all
  `ok:true`; a reflex cut renders the standard `cause:"interrupted", by:<holder>` (breaker-
  exempt at `types.rs` note_call_outcome). `gave_up` is the `EMIL_WAIT_CAP_S` hang net
  (default 720 wall-s, absolute from the wait's actual start — pause/resume via
  `install_with` cannot stretch it) with the unmet condition stated (`still night` /
  `no one spoke` / `the asked seconds had not passed`).
- **Breaker**: wake results are successes and clear streaks; the exact-args repeat breaker
  still guards spam-waiting. State rides in the `Activity` variant, so a paused wait
  resumes with its accumulated game time intact.
- Prompt line rewritten (`prompt.rs` `{focus}` block); dump regenerated; pins:
  `test_tool_table_lockstep.py` (`seconds (1,600)`, `until ["morning","chat"]`,
  `required []`).

## Amendment 2026-08-01 #2 — `use{intent:"hand"}`: durability is the third witness, IMPLEMENTED

Not a tool-surface change — no call shape moves and no spec text changes. Two halves of one
missing witness in the hand path's verdict (`activity::use_item_report`):

- **A durability-only effect false-failed.** Flint & steel used on a ground block creates
  fire in the cell ADJACENT to the clicked one, so the block re-read at the target saw
  nothing and the held (kind, count) was unchanged — a legal, working use reported
  `cause:"no_effect"`. The held snapshot (`activity::held_witness`) now carries the item's
  `Damage` component: a durability tick is an effect, and the result stays the click
  (`ok:true, verified:false`) exactly like a count delta.
- **The no-target arm still lied.** Bare `use{intent:"hand"}` holding a pickaxe returned
  `ok:true, verified:false` — the live 2026-07-28 pillar-loop pattern, 20×, each rep
  clearing the breaker (§Amendment 2026-07-29 closed the cell-target half only). The
  no-target case now runs the same verdict: block witness absent, held (kind, count) AND
  durability unchanged renders `{"ok":false,"held":<item>,"cause":"no_effect",
  "note":"nothing changed"}` — `held`, not `used`, because nothing verifiably left the
  hand. The verdict flips ONLY when every witness is silent: a pearl thrown, a bite
  finished or a durability tick still reports the click, unverified where the world effect
  cannot be read (a rod cast moves nothing readable and accepts the `no_effect` verdict —
  the facts in the result are true either way).

Pinned by `hand_use_with_all_witnesses_silent_is_no_effect` and
`a_durability_tick_is_an_effect_witness`.

## Amendment 2026-08-01 #3 — `player_locator`: the locator bar joins perception; `follow` accepts a locator-known target, IMPLEMENTED

Perception parity, not a feature: vanilla gives every player a HUD locator bar —
colored dots showing the horizontal direction of other players, through walls,
no distance or position, with an up/down hint for large vertical offsets — plus
through-wall name tags closer in. Emil had neither: entity perception is
LOS-gated, so a player stepping behind a corner vanished from the observation,
`follow` bounced on `no_target`, and following broke at exactly the places a
vanilla player would shrug at (drill-design skill, "Perception parity before
difficulty" — the channel had to land before any follow drill may lean on it).

- **The source is the server's own transmission.** The vendored azalea rev
  decodes `ClientboundWaypoint` (the packet feed behind the vanilla bar) but its
  client handler is a no-op stub — the `merchant_offers` situation — so main.rs
  hooks the packet and flattens it into `Shared::player_waypoints`
  (`types::WaypointPoint`: an exact position near, a chunk farther out, an
  azimuth-only angle far — stored as sent, never upgraded). Range and exclusions
  are therefore the GAME's own: a sneaking player stops transmitting and is
  untracked, so who is hidden from the bar is never a harness rule and can never
  drift from vanilla. A server with the locator gamerule off simply feeds
  nothing and the channel stays absent.
- **Rendered as the bar shows it.** `Snapshot::locator` (built on the tick
  thread by `activity::build_locator`, uuid→name via the client's tab list, own
  uuid excluded) renders as `player_locator`: `"ExamplePlayer to the NE, above you"`
  — name + 8-way direction in the `sounds` hearing vocabulary, an above/below
  marker only past ±10 blocks (`observe::LOCATOR_VERTICAL_HINT_DY`), NO
  coordinates, NO distance, nothing else. Players already in `players_nearby`
  are skipped — sight renders them richer, and the channel exists for the
  unseen ones. Not ledger-ranked (players stay social-first). The transmitted
  exact position, when there is one, rides the snapshot body-side only.
- **`follow` accepts a locator-known target.** Resolution
  (`skills::follow_target`) is sight first, else a locator entry that carried an
  exact position; the tracking walk's re-aim reads the same fix
  (activity.rs Goto arm), so a follow now survives corners instead of ending at
  where the player was last seen. A far transmission is a stated miss ("your
  locator shows X to the S but no closer fix"); a name in neither channel reads
  "no player named X in sight or on your locator". **Combat is deliberately
  untouched**: `hit`/`hunt` resolution (`named_entity_in`) stays sight-only —
  you can't swing at what you can't see.
- **The lost-sight wake is unchanged.** Slipping behind cover still raises
  `LostSight` even while the locator carries the player: the bar keeps a target
  addressable, it does not un-lose sight (`activity::lost_sight_events`, now the
  pure testable half of `collect_lost_sight`).

Spec text updated (follow accepts "someone on your locator");
`data/mc/tools_controls1.json` regenerated in lockstep — a model-visible change
(era-cut rules, HARNESS_FIXPLAN §0). The v2 prompt names the channel and its
sneak exclusion. Pinned by
`the_locator_lists_unseen_players_and_skips_the_seen`,
`an_untracked_player_leaves_the_locator`,
`losing_sight_of_a_locator_known_player_still_raises_the_wake` (activity),
`unseen_players_render_on_the_locator_without_coordinates`,
`locator_vertical_marker_bands` (observe), and
`follow_resolves_a_locator_known_unseen_player_combat_does_not` (skills).

## Amendment 2026-08-01 #2 — the two verbs a farmer needs, IMPLEMENTED

Found by `train/stages/probe_mechanics.sh`, which drives one scripted body
through every verb the new mine/farm/husbandry drill families need. Two of them
had never been exercised in anger, and both were broken in ways that would have
been read as the model's failure.

### 1. `use{intent:"hand"}` at a block refused instead of walking

`use{intent:"hand", item:"WoodenHoe", target:"166,70,-134"}` at 6 m came back
`out_of_reach` with the body standing still — for the hoe, the seeds, the bone
meal, every one of them. Meanwhile the system prompt promises the opposite, in
so many words: *"something you have to walk to (goto, follow, hunt, and a hit,
use or transfer aimed at a block farther away) QUEUES"*. `hit` has
`MinePhase::Reach`, `use{intent:"focus"}` and `transfer` share
`reach_block_step`, and applying an item to a block was the one block-addressing
path with no walk at all — the same class of gap as the 2026-07-29 `place_block`
finding ("out of reach is a distance, not a verdict").

Fixed at both layers, matching the verbs that already work:

- `Activity::UseItem` gains `UseItemPhase::Reach` + `started_nav`, running the
  shared `reach_block_step` (LOS gate, one walk attempt, `unreachable` when the
  route fails) before it looks and clicks.
- `skills::use_held` dispatches on distance like `operate_focus` — in reach it
  is awaited and returns the real result; beyond it, the call answers the
  standard queue ack (`using WoodenHoe at (162,70,-132)`) and the body owns the
  walk. Entity aims (feeding a cow, drawing a bow) and bare uses have no block
  to walk to and stay awaited.

A farmer cannot till a sixteen-square field from one standing spot; before this
he would have had to `goto` between every square, and the corpus contains no
such trajectory because nobody has ever farmed.

### 2. A block set down on the ground could not be aimed at

`use{intent:"hand", item:"Torch", target:"159,71,-137"}` — a torch on flat
ground two blocks away — came back `no_target: "not in sight"`. The cause was
the crosshair, not the eye: `PlacePhase::Look` aimed at the CENTRE OF THE EMPTY
TARGET CELL, so the ray flew straight through it and landed on whatever stood
behind, which is not adjacent to the target, so the face test failed and the
placement was reported as unseen. Placements whose support sits *behind* the
cell (a wall extended away from him) happened to work; placements whose support
is *underneath* — a torch, a sapling, anything set down — could not be aimed at
all. Now the look goes to the FACE of the `against` block that borders the
target (its centre plus half a block toward the target), which is where a
player's crosshair is.

Neither fix changes a tool's shape, so `tool_surface` stays `controls-1` and no
episode era is cut; both change what the body does, which `bot_built` stamps.
The prompt sentence that promised the walk is now true instead of aspirational.

## Amendment 2026-08-01 #3 — right-clicking a creature has never worked, OPEN

The husbandry drills' probe (`train/stages/probe_mechanics.sh`) walked a bot up
to a cow with wheat in hand and fed it. Nothing happened. The finding is bigger
than feeding:

| call | reply | world |
|---|---|---|
| `use{intent:"hand", item:"Wheat", target:"Cow"}` | `ok:true, verified:false` | no wheat eaten, no love mode |
| `use{intent:"hand", item:"Shears", target:"Sheep"}` | `ok:true, verified:false` | no wool |
| `use{intent:"hand", item:"Bucket", target:"Cow"}` | `ok:true, verified:false` | no milk |
| `use{intent:"focus", target:"Cow"}` | `ok:true, clicked:"Cow", verified:false` | nothing |

The last row is the one that matters: `intent:"focus"` on an entity is the OLD
path — `Activity::InteractEntity`, the same call that mounts a boat and opens a
villager trade. It fails identically. So this is not a farm-family regression;
**no entity right-click in this harness has ever landed**, which is the missing
half of the 2026-07-30 "boats are unaddressable" finding: even a boat named
correctly could not have been boarded.

What has been ruled out, in order:

- **Not targeting.** The animal resolves (`clicked:"Cow"`), and the observation
  lists it (`animals: ["Cow E2", …]`).
- **Not reach.** `use` now walks to the creature before clicking (`UseItemPhase::Reach`,
  entity arm) and the interact fires from ~2 m.
- **Not the item.** The same slot-selection path tills and sows correctly, so
  the held item is what the server thinks it is.
- **Not the packet's absence.** `Client::entity_interact` triggers
  `EntityInteractEvent` → `ServerboundInteract`, sent twice as vanilla does.
- **Not the interaction offset alone.** azalea fills the packet's `location`
  with a WORLD position where vanilla sends an offset relative to the entity;
  sending a proper relative offset (`Vec3(0, 0.5, 0)`, `interact_at_entity`)
  changed nothing, so the offset is wrong AND something else is.
- **Not a server refusal we can see.** Paper logs nothing for these packets.

Next suspect to test (not done): whether this protocol generation splits
attack/interact into separate packet ids and azalea's flattened
`ServerboundInteract` is landing on the wrong one — compare a captured vanilla
client packet against ours. Until then the five `husbandry` stages are written,
runner-validated and `enabled: false`; the reproducer is one command:

    ./train/stages/probe_mechanics.sh --side a --run-s 480

`interact_at_entity` stays in the code with its reasoning: the relative offset
is correct regardless, and the next person should not have to re-derive it.

## Amendment 2026-08-01 #4 — the half-felled tree, IMPLEMENTED

Reported from the real server ("he keeps leaving half chopped trees in the
air") and reproduced by `chop_clean_t1` on its first batch: both rollouts ended
with `logs_taken` FULL (15 of 15 logs mined) and a whole trunk still standing —
10/15 and 5/15 cells clear. Every counter said the job was done. The world said
otherwise, which is why the drill's completion is a `blocks_clear` predicate and
not a count.

The cause was one line in the mine sweep. Per target, `MinePhase::Reach` walks;
if the walk settles short (or times out), the target was **removed from the
list and never revisited**:

```rust
targets.remove(0);   // couldn't get there — drop it, try the next
```

For a stack of blocks that rule is exactly backwards. **The top of a trunk is
out of reach precisely until the logs beneath it are gone**, so the one pass
discards the canopy, breaks the reachable half, and returns. Worse, the dropped
members left the list entirely — so `hit_report`'s `left` was empty and
`still_there` said nothing. The report read `{"ok":true,"broke":[3 cells],
"got":3}`: a clean success covering two logs hanging in the air. The
success-shaped-lie family again (TOOLS.md 2026-07-29), in a new place.

Both halves are fixed:

- **Unreachable members rotate to the back of the list instead of being
  dropped**, so the sweep comes back to them after the geometry has changed.
  Bounded by `MINE_DEFER_CAP` (6 second chances across a run) with the sweep's
  wall-clock cap as the outer bound; when the budget runs out the sweep stops
  and reports rather than cycling.
- **Nothing is ever removed from the target list**, so a partial break's report
  names every member still standing (`still_there`) with `stopped:
  "unreachable"` saying why it quit. "Broke 3, got 3" can no longer be the whole
  story of a tree that is still up there.

The tool's contract is unchanged — `count` on an object still means "the whole
object" — this is the body finally keeping it. Pinned by
`a_partly_felled_trunk_names_the_logs_left_standing`.

What is NOT fixed, and is the model's job rather than the body's: after a
partial fell the remnant is a new connected component with a NEW object id, so
re-issuing the old `#7` answers `no_target: "#7 isn't in view"`. That is true —
that object is gone — but it reads like "done". The remnant is right there in
the next observation as its own object; going back to it is the behaviour
`chop_clean_t1` exists to train.
