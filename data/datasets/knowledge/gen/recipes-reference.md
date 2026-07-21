# Crafting Recipe Reference (key progression items)

Version note: generated directly from the Minecraft 26.2 server's own jar data (data/mc/recipes.json), extracted by scripts/extract_mc_data.py from server/data/cache/mojang_<ver>.jar — see data/mc/VERSION. This is exact ground truth for the version Emil actually plays, not a minecraft-data/wiki approximation, and the bot loads this same file at startup (bot/src/recipes.rs), so this sheet cannot drift from the body's live recipe table.


### Notes
- Ingredient counts are per single craft; `makes N` is the yield.
- **`OakPlanks` stands for any wood species' planks; `Cobblestone` for any stone-tier cobble** (cobblestone / cobbled deepslate / blackstone). The recipe accepts any member of that family — oak/cobblestone are shown because that's what the bot's curated recipe table uses.
- Names are in the bot's PascalCase form. `craft` in the tool vocabulary only knows a small curated recipe table (early/mid game); recipes here beyond that table document the goal even when the agent must gather/smelt/trade the result instead of crafting it directly.

| Item | Ingredients | Makes |
| --- | --- | --- |
| OakPlanks | 1× OakLog | 4 |
| Stick | 2× OakPlanks | 4 |
| CraftingTable | 4× OakPlanks | 1 |
| Furnace | 8× Cobblestone | 1 |
| Chest | 8× OakPlanks | 1 |
| Torch | 1× Charcoal/Coal + 1× Stick | 4 |
| Ladder | 7× Stick | 3 |
| WoodenPickaxe | 3× OakPlanks + 2× Stick | 1 |
| StonePickaxe | 3× Cobblestone + 2× Stick | 1 |
| IronPickaxe | 3× IronIngot + 2× Stick | 1 |
| DiamondPickaxe | 3× Diamond + 2× Stick | 1 |
| WoodenAxe | 3× OakPlanks + 2× Stick | 1 |
| StoneAxe | 3× Cobblestone + 2× Stick | 1 |
| IronAxe | 3× IronIngot + 2× Stick | 1 |
| WoodenSword | 2× OakPlanks + 1× Stick | 1 |
| StoneSword | 2× Cobblestone + 1× Stick | 1 |
| IronSword | 2× IronIngot + 1× Stick | 1 |
| DiamondSword | 2× Diamond + 1× Stick | 1 |
| Shield | 6× OakPlanks + 1× IronIngot | 1 |
| Bucket | 3× IronIngot | 1 |
| FlintAndSteel | 1× Flint + 1× IronIngot | 1 |
| Shears | 2× IronIngot | 1 |
| Bow | 3× Stick + 3× String | 1 |
| Arrow | 1× Feather + 1× Flint + 1× Stick | 4 |
| IronHelmet | 5× IronIngot | 1 |
| IronChestplate | 8× IronIngot | 1 |
| IronLeggings | 7× IronIngot | 1 |
| IronBoots | 4× IronIngot | 1 |
| IronBlock | 9× IronIngot | 1 |
| BrewingStand | 3× Cobblestone + 1× BlazeRod | 1 |
| BlazePowder | 1× BlazeRod | 2 |
| EnderEye | 1× BlazePowder + 1× EnderPearl | 1 |
| EnderChest | 8× Obsidian + 1× EnderEye | 1 |
| EnchantingTable | 4× Obsidian + 2× Diamond + 1× Book | 1 |
| Bookshelf | 6× OakPlanks + 3× Book | 1 |
| Book | 3× Paper + 1× Leather | 1 |
| Anvil | 4× IronIngot + 3× IronBlock | 1 |
| WhiteBed | 3× OakPlanks + 3× WhiteWool | 1 |
| Hopper | 5× IronIngot + 1× Chest | 1 |
| Composter | 7× OakSlab | 1 |
| Cauldron | 7× IronIngot | 1 |
| Campfire | 3× OakLog + 3× Stick + 1× Charcoal/Coal | 1 |
| EndCrystal | 7× Glass + 1× EnderEye + 1× GhastTear | 1 |
| Glass | 1× RedSand/Sand | 1 |
| SmoothStone | 1× Stone | 1 |
