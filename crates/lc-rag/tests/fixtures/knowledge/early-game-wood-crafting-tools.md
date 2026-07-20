# Early-Game Wood Crafting and Tool Progression (Minecraft 26.2 "Chaos Cubed")

### Version note: 26.2 versioning switch and scope
- Minecraft Java Edition switched from `1.21.x` semantic versioning to `YY.r` (year.drop) versioning in December 2025.
- Version `26.2` ("Chaos Cubed") is a full release, dated 2026-06-16.
- 26.2 adds a sulfur-caves underground biome, sulfur/cinnabar block families (regular, polished, bricks, chiseled), "potent sulfur" blocks that create geysers in water, sulfur spikes (stalactite/stalagmite analogues), and a passive sulfur cube mob that splits into smaller cubes when killed.
- 26.2 also adds an experimental Vulkan renderer option and switches beds/signs from entity models to block models (rendering-only change, no gameplay effect).
- Core crafting, mining-speed, and durability mechanics are unchanged from the 1.21.x era in 26.2 — all facts below (logs, planks, sticks, crafting table, wood/stone/iron/diamond/netherite tool stats) apply directly to a 26.2 server.
- One real delta vs. pre-2025 pretrained knowledge: Java 1.21.9 "The Copper Age" (2025-09-30, a drop that shipped before 26.2) added a permanent copper tool tier (pickaxe/axe/shovel/sword/hoe) that sits between stone and iron — see the tier table below. This tier did not exist in older training data and must not be omitted from tool-tier reasoning.
- Source: https://minecraft.wiki/w/Java_Edition_26.2 ; https://minecraft.wiki/w/The_Copper_Age

### Punching trees for logs (starting resource acquisition)
- A player with an empty hand (no tool) can break any log or wood block; empty-hand break time for logs is slower than with an axe but logs do not require a tool to drop — they always drop themselves regardless of tool used.
- Each broken log block drops 1 log item (oak, spruce, birch, jungle, acacia, dark oak, mangrove, cherry, or pale oak log — species is cosmetic only for crafting purposes at this stage).
- Minimum viable start: punch a tree for at least 4 logs to bootstrap planks -> crafting table -> stick -> wooden tools.
- All log/wood-derived plank types are functionally interchangeable in every recipe below ("any planks" ingredient).
- Source: https://minecraft.wiki/w/Crafting

### Wood planks recipe
- 3x3 grid (only 1 input cell needed, position irrelevant): `[log] [empty] [empty] / [empty] [empty] [empty] / [empty] [empty] [empty]`
- Input: 1 log (any species) -> Output: 4 planks of the matching wood type.
- Craftable in the player's own 2x2 inventory crafting grid (no crafting table required).
- Source: https://minecraft.wiki/w/Crafting

### Stick recipe
- 3x3 grid (2x2 sub-area used, craftable in inventory grid): `[plank] [empty] [empty] / [plank] [empty] [empty] / [empty] [empty] [empty]` — i.e. 2 planks stacked vertically in the same column.
- Input: 2 planks (any wood type, can mix types) -> Output: 4 sticks.
- Craftable in the player's own 2x2 inventory crafting grid (no crafting table required).
- Source: https://minecraft.wiki/w/Crafting

### Crafting table recipe
- 2x2 grid, all 4 cells filled: `[plank] [plank] / [plank] [plank]`
- Input: 4 planks (any wood type, can mix types) -> Output: 1 crafting table.
- Craftable in the player's own 2x2 inventory crafting grid (no crafting table required to make the table itself).
- Placing the crafting table and right-clicking it opens the 3x3 crafting grid required for all tool recipes below.
- Source: https://minecraft.wiki/w/Crafting_Table

### Wooden tool recipes (require 3x3 crafting-table grid)
- Wooden pickaxe: `[plank][plank][plank] / [empty][stick][empty] / [empty][stick][empty]` — 3 planks + 2 sticks -> 1 pickaxe.
- Wooden axe: `[plank][plank][empty] / [plank][stick][empty] / [empty][stick][empty]` — 3 planks + 2 sticks -> 1 axe.
- Wooden shovel: `[empty][plank][empty] / [empty][stick][empty] / [empty][stick][empty]` — 1 plank + 2 sticks -> 1 shovel.
- Wooden sword: `[empty][plank][empty] / [empty][plank][empty] / [empty][stick][empty]` — 2 planks + 1 stick -> 1 sword.
- Wooden hoe: `[plank][plank][empty] / [empty][stick][empty] / [empty][stick][empty]` — 2 planks + 2 sticks -> 1 hoe.
- All wooden tools require the 3x3 crafting table grid (layouts exceed the 2x2 inventory grid).
- Source: https://minecraft.wiki/w/Crafting

### Tool tier mining-speed and harvest-level progression
- Mining speed ranking, worst to best: wood < stone < copper < iron < diamond < netherite < gold (gold is fastest but has the lowest durability of any tier).
- Efficiency (break-speed multiplier) by tier, applies to pickaxe/axe/shovel: wood 2, stone 4, copper 5, iron 6, diamond 8, netherite 9, gold 12.
- Harvest-level tiers (what a pickaxe of that material can successfully mine and get drops from): wood/gold pickaxe = tier 1 (stone, coal ore — cannot get drops from iron ore or better); stone/copper pickaxe = tier 2 (adds iron ore, copper ore, lapis ore); iron pickaxe = tier 3 (adds diamond ore, redstone ore, emerald ore, gold ore); diamond/netherite pickaxe = tier 4 (adds obsidian, ancient debris, crying obsidian).
- Practical implication: a stone or copper pickaxe (crafted from cobblestone/copper ingots, requires only a wooden pickaxe to mine stone first) is the minimum tier needed to mine iron ore; wooden/gold pickaxes cannot progress past stone-tier ores.
- Source: https://minecraft.wiki/w/Tiers ; https://minecraft.wiki/w/Copper_Pickaxe

### Tool durability by tier (uses before breaking; identical across pickaxe/axe/shovel/sword/hoe of the same material)
- Wood: 59 uses.
- Gold: 32 uses (lowest durability of any tier despite being craftable relatively late via smelting).
- Stone: 131 uses.
- Copper: 190 uses (Java Edition; 191 in Bedrock) — higher durability than stone, lower mining speed and damage than iron.
- Iron: 250 uses.
- Diamond: 1561 uses.
- Netherite: 2031 uses (highest durability, also fire/lava-immune as a dropped item).
- Durability ranking worst to best: gold < wood < stone < copper < iron < diamond < netherite.
- Source: https://minecraft.wiki/w/Tiers ; https://minecraft.wiki/w/Copper_Pickaxe

### Tool attack damage by tier (pickaxe values confirmed; sword/axe are the primary melee tools)
- Pickaxe attack damage: wood 2, gold 2, stone 3, copper 3, iron 4, diamond 5, netherite 6.
- Sword base attack damage (total, includes 1 base fist damage): wood 4, gold 4, stone 5, copper 5, iron 6, diamond 7, netherite 8.
- Axe base attack damage: wood 7, gold 7, stone 9, copper 9, iron 9, diamond 9, netherite 10 (axes deal high burst damage but attack much slower than swords).
- Copper tools deal identical damage to stone tools of the same type but last longer (190 vs 131 uses) — a viable stone/iron gap-filler while iron is unavailable.
- Netherite tools/armor also do not burn in lava and are the only tier immune to fire/lava item destruction if dropped.
- Source: https://minecraft.wiki/w/Tiers ; https://minecraft.wiki/w/Copper_Axe ; https://minecraft.wiki/w/Copper_Sword

### Wood-to-stone-to-iron progression path (early-game tool upgrade order)
- Step order: punch logs (bare hand) -> craft planks -> craft crafting table -> craft sticks -> craft wooden pickaxe -> mine cobblestone (stone-tier or below, harvest tier 1) -> craft stone tools (same recipes as wood, substitute cobblestone for planks) -> mine iron ore with stone pickaxe (requires harvest tier 2+) -> smelt iron ore in furnace to get iron ingots -> craft iron tools (same recipe shapes, substitute iron ingot for planks) -> mine diamond ore with iron pickaxe (requires harvest tier 3+). Copper (smelted from raw copper ore, same furnace recipe pattern, substitute copper ingot for planks) is an optional side-branch tier between stone and iron with higher durability than stone but no harvest-level improvement over stone/copper.
- Furnace (required to smelt iron ore into ingots) recipe: 3x3 grid, 8 cobblestone filling all cells except the center: `[cobble][cobble][cobble] / [cobble][empty][cobble] / [cobble][cobble][cobble]` -> 1 furnace.
- Netherite upgrade requires a diamond tool + netherite ingot combined in a smithing table (not a crafting-grid recipe); netherite ingots are crafted from 4 netherite scrap + 4 gold ingots, and netherite scrap comes from smelting ancient debris found in the Nether.
- Source: https://minecraft.wiki/w/Tool
