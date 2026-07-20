### Prerequisites: Wood-to-Stone Age Bridge
- Requires at minimum: 1 crafting table, 1 wooden pickaxe (from the wood age) to mine stone/cobblestone and coal ore.
- Goal sequence: mine cobblestone with wooden pickaxe -> craft stone tools + furnace -> mine coal ore or make charcoal -> craft torches -> light-proof a base.
- Stone tools require a crafting table (3x3 grid); furnace also requires a crafting table to craft.
- A wooden or better pickaxe is mandatory to mine cobblestone, stone, coal ore, and deepslate coal ore; mining any of these by hand yields nothing.
- Source: https://minecraft.wiki/w/Furnace

### Mining Cobblestone and Coal Ore
- Cobblestone/stone requires a wooden pickaxe or better; mined without a pickaxe drops nothing.
- Coal ore requires any pickaxe (wooden tier is sufficient); mined without a pickaxe drops nothing.
- Coal ore drops 1 coal per block when mined normally (no Fortune).
- With Fortune enchantment on the pickaxe, coal ore drops up to 4 coal at Fortune III (Fortune increases the drop count, capped at 4).
- Deepslate coal ore behaves identically to coal ore for drops (1 coal base, up to 4 with Fortune III) but is a deepslate-tier block found deeper underground.
- Coal ore is one of the most common ores and generates at a wide range of depths, making it typically the first ore an agent encounters while digging for stone/cobblestone.
- Source: https://minecraft.wiki/w/Coal

### Stone Tool Crafting Recipes
- All stone tools require a crafting table and use cobblestone (or stone/blackstone/cobbled deepslate) + stick, same layout pattern as wooden tools.
- Stone Pickaxe, 3x3 grid: [cobblestone][cobblestone][cobblestone] / [empty][stick][empty] / [empty][stick][empty] -> yields 1 stone pickaxe.
- Stone Axe, 3x3 grid: [cobblestone][cobblestone][empty] / [cobblestone][stick][empty] / [empty][stick][empty] -> yields 1 stone axe.
- Stone Shovel, 3x3 grid: [empty][cobblestone][empty] / [empty][stick][empty] / [empty][stick][empty] -> yields 1 stone shovel.
- Stone Sword, 3x3 grid: [empty][cobblestone][empty] / [empty][cobblestone][empty] / [empty][stick][empty] -> yields 1 stone sword.
- Stone Hoe, 3x3 grid: [cobblestone][cobblestone][empty] / [empty][stick][empty] / [empty][stick][empty] -> yields 1 stone hoe.
- Stone tools have higher durability and mining speed than wooden tools; a stone pickaxe is required to mine iron ore (wooden pickaxe cannot mine iron ore).
- These recipes are unchanged from long-standing Minecraft mechanics; no version deltas expected in 26.2.
- Source: https://minecraft.wiki/w/Furnace

### Furnace Crafting and Block Properties
- Furnace crafting recipe, 3x3 grid: [cobblestone][cobblestone][cobblestone] / [cobblestone][empty][cobblestone] / [cobblestone][cobblestone][cobblestone] -> yields 1 furnace (8 stone-tier blocks around an empty center).
- Acceptable crafting materials include cobblestone, blackstone, and cobbled deepslate (any mix of these stone-tier blocks works).
- Furnace block hardness: 3.5; blast resistance: 3.5.
- Light level emitted when lit/active: 13 (unlit furnace emits no light).
- Requires a pickaxe (wooden or better) to mine and retrieve the furnace block itself.
- Furnace stacks to 64 as an item.
- Source: https://minecraft.wiki/w/Furnace

### Furnace Smelting Mechanics and Timing
- Base smelting speed: 1 item smelted every 200 game ticks = 10 seconds per item = 6 items per minute, under normal (non-hopper-boosted) conditions.
- Fuel is consumed from the fuel slot as soon as smelting starts; that unit of fuel then burns for its full duration regardless of whether more smeltable items remain queued.
- If fuel runs out mid-item, the partial smelting progress on the current item is retained until more fuel is added (progress does not reset immediately, though it decays over time if left unfueled).
- Furnace accumulates experience internally as items are smelted; XP is released to the player only when the output slot is manually collected (not when a hopper extracts items automatically).
- A stone pickaxe (crafted in the prior stage) is required before this stage to mine iron ore for the next progression step after coal/torches.
- Source: https://minecraft.wiki/w/Furnace

### Fuel Values (Burn Duration and Items Smelted)
- 1 coal or 1 charcoal: burns 80 seconds, smelts up to 8 items (both fuels are identical in burn duration and smelt count).
- 1 block of coal (9 coal): burns 800 seconds, smelts up to 80 items -- exactly 10x a single coal, making it more efficient for bulk smelting (saves furnace "restarts").
- Coal/charcoal fuel value is described as lasting "more than 5 times longer" than wood planks or logs used as fuel.
- Coal and charcoal are the only fuels accepted by furnace minecarts; each unit provides 3 minutes (180 seconds) of minecart transit.
- Wood planks, wood logs, and sticks are valid but low-value furnace fuels (short burn time relative to coal/charcoal); saplings and wooden tools/items are also valid low-value fuels.
- Source: https://minecraft.wiki/w/Coal

### Coal vs Charcoal
- Coal is mined directly from coal ore or deepslate coal ore (an item drop, not smelted).
- Charcoal cannot be mined or found as a natural item; it is produced only by smelting logs (any log/wood type) in a furnace.
- Coal and charcoal are functionally identical for fuel purposes (80 seconds burn, 8 items smelted each) and for crafting torches.
- Charcoal cannot be used to craft beacons or in recipes that specifically require coal (block of coal, fire charge is fine with either); coal has minor uses charcoal lacks, e.g. some legacy trading contexts.
- Charcoal is the practical bridge fuel/torch material when no coal ore has been found yet, since it only requires wood (already available from the wood age) + furnace + any fuel to smelt.
- Source: https://minecraft.wiki/w/Coal

### Torch Crafting and Light Output
- Torch crafting recipe, 2x1 (shapeless-adjacent, vertical stack): [coal or charcoal] on top of [stick] -> yields 4 torches per craft.
- Coal and charcoal are fully interchangeable in this recipe.
- Torches emit light level 14, one of the brightest light sources in the game.
- Torches are non-solid, have no collision box, can be placed on top of or on the sides of most solid blocks.
- A torch is destroyed (drops as item) if its attachment block is removed, moved, or destroyed, or if water/lava flows into its space (torches cannot be placed in or survive contact with fluid flow).
- Soul torches (crafted with soul soil/soul sand instead of a normal block, plus the same coal/stick pattern conceptually via soul fire) emit a lower light level than regular torches and are used primarily for aesthetics/piglin repelling, not for primary spawn-proofing.
- Source: https://minecraft.wiki/w/Torch

### Mob Spawning: Light-Level Suppression Mechanics
- Overworld surface hostile mob spawning uses internal sky light level; spawning is checked against a random number between 0 and 7 (spawn occurs only if the light level is less than or equal to that random roll), so any light level of 8 or higher blocks surface spawns entirely, and even light levels 1-7 only allow spawning probabilistically.
- Caves (Overworld) and enclosed/roofed spaces use block light level instead of sky light; the same "less than or equal to random(0,7)" check applies, so block light level 8+ fully prevents hostile spawns in caves and structures.
- Practical rule for base/mine spawn-proofing: keep block light level at 8 or higher everywhere mobs could spawn (torches at light level 14 easily satisfy this).
- Nether hostile mob spawning uses block light level only (sky light is always 0 in the Nether); spawns are allowed at block light level 11 or below, meaning Nether spawn-proofing requires a higher light level than the Overworld (12+ recommended, torches at 14 still suffice).
- The End uses block light level and requires it to be exactly 0 for hostile spawns, with the same random(0,7) check applied.
- Surface daylight cycle detail: the "dark enough to spawn" sky-light condition on the Overworld surface occurs during roughly 8 of the 20 in-game minutes of the day/night cycle (i.e., true night), reflecting the sky-light component dropping low enough.
- Version note: since the 1.18 Caves & Cliffs light-engine changes, block light and sky light are tracked and used separately in these checks; pretrained knowledge from pre-1.18 sources describing a single unified "light level < 8" rule everywhere is imprecise -- apply block light indoors/underground and sky light outdoors/surface.
- Source: https://minecraft.wiki/w/Mob_spawning

### Actionable Progression Checklist (Stone-Coal-Torch Stage)
- Step 1: With a wooden pickaxe, mine at least 8 cobblestone (for a furnace) plus extra for stone tools (each tool needs 2-3 cobblestone).
- Step 2: Craft a furnace (8 cobblestone, empty center) at a crafting table.
- Step 3: Craft stone pickaxe, axe, shovel, sword as needed (each also needs 2 sticks, except pickaxe/hoe/axe use 2 sticks and sword uses 1 stick).
- Step 4: If no coal ore found yet, smelt any spare logs into charcoal (1 log -> 1 charcoal per smelt, 10 seconds each, needs any fuel to start, e.g. wood planks/sticks/sapling).
- Step 5: Craft torches from coal/charcoal + stick (1:1 ratio, yields 4 torches per craft) -- stockpile at least 8-16 torches for initial base lighting and mine entrance lighting.
- Step 6: Place torches at intervals ensuring block light level 8+ in all enclosed/dug spaces to fully suppress hostile mob spawns; light level 14 (a placed torch) covers a multi-block radius before falling below 8, so torches every ~6-7 blocks along a corridor keep it fully spawn-proofed.
- Precondition satisfied after this stage: agent has a furnace, stone tool set, and reliable light source, unlocking safe nighttime operation and iron-ore mining (requires stone pickaxe) as the next stage.
- Source: https://minecraft.wiki/w/Furnace
