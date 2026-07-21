# Loot Table Reference (mob drops + key chest loot)

Version note: generated directly from the Minecraft 26.2 server's own jar data (data/mc/loot_tables.json), extracted by scripts/extract_mc_data.py from server/data/cache/mojang_<ver>.jar — see data/mc/VERSION. This is exact ground truth for the version Emil actually plays, not a minecraft-data/wiki approximation.


### How to read this
- **Chance** is the probability of that item from a *single roll* of its pool (item weight ÷ the pool's total weight, times any explicit random-chance condition on the pool/entry). Multiple rolls per pool and the Looting enchantment's bonus rolls are NOT compounded into one number here — read it as per-roll odds, and expect roughly +1 to the count max and a small chance bump per Looting level on top.
- No `(...%)` suffix at all = **guaranteed** every time (the pool's only entry, no gate).
- **(situational)** = drops only under a specific condition this sheet doesn't reduce to a flat percentage (e.g. "only if riding a chicken", "only from a charged creeper explosion") — see data/mc/loot_tables.json for the exact predicate.
- Sheep are collapsed to one row (`Sheep`, any color) — only the wool color differs across the 16 per-color loot tables.
- Chest loot below is the top-level chest tables only (nether fortress = `nether_bridge`). Village per-profession loot (14 tables) and Trial Chambers reward tiers (13 tables) exist in the full dump (data/mc/loot_tables.json, keys `chests/village/*` / `chests/trial_chambers/*`) but aren't enumerated here.

### Mob drops

| Mob | Drops |
| --- | --- |
| Allay | no direct drops (special mechanic) |
| Armadillo | no direct drops (special mechanic) |
| ArmorStand | no direct drops (special mechanic) |
| Axolotl | no direct drops (special mechanic) |
| Bat | no direct drops (special mechanic) |
| Bee | no direct drops (special mechanic) |
| Blaze | BlazeRod 0-1 |
| Bogged | Arrow 0-2; Bone 0-2; TippedArrow 0-1 |
| Breeze | BreezeRod 1-2 |
| Camel | no direct drops (special mechanic) |
| CamelHusk | RottenFlesh 2-3 |
| Cat | String 0-2 |
| CaveSpider | String 0-2; SpiderEye 0-1 |
| Chicken | Feather 0-2; Chicken |
| Cod | Cod; BoneMeal (5.0%) |
| CopperGolem | CopperIngot 1-3 |
| Cow | Leather 0-2; Beef 1-3 |
| Creaking | no direct drops (special mechanic) |
| Creeper | Gunpowder 0-2 |
| Dolphin | Cod 0-1 |
| Donkey | Leather 0-2 |
| Drowned | RottenFlesh 0-2; CopperIngot (11.0%) |
| ElderGuardian | PrismarineShard 0-2; Cod (50.0%), PrismarineCrystals (33.3%); WetSponge; TideArmorTrimSmithingTemplate (20.0%) |
| EnderDragon | no direct drops (special mechanic) |
| Enderman | EnderPearl 0-1 |
| Endermite | no direct drops (special mechanic) |
| Evoker | TotemOfUndying; Emerald 0-1 |
| Fox | no direct drops (special mechanic) |
| Frog | no direct drops (special mechanic) |
| Ghast | GhastTear 0-1; Gunpowder 0-2; MusicDiscTears (situational) |
| Giant | no direct drops (special mechanic) |
| GlowSquid | GlowInkSac 1-3 |
| Goat | no direct drops (special mechanic) |
| Guardian | PrismarineShard 0-2; Cod (40.0%), PrismarineCrystals (40.0%) |
| HappyGhast | no direct drops (special mechanic) |
| Hoglin | Porkchop 2-4; Leather 0-1 |
| Horse | Leather 0-2 |
| Husk | RottenFlesh 0-2; RabbitFoot 0-1 (situational); IronIngot (0.8%), Carrot (0.8%), Potato (0.8%) |
| Illusioner | no direct drops (special mechanic) |
| IronGolem | Poppy 0-2; IronIngot 3-5 |
| Llama | Leather 0-2 |
| MagmaCube | MagmaCream 0-1 (situational), PearlescentFroglight (situational), VerdantFroglight (situational), OchreFroglight (situational) |
| Mannequin | no direct drops (special mechanic) |
| Mooshroom | Leather 0-2; Beef 1-3 |
| Mule | Leather 0-2 |
| Nautilus | NautilusShell (5.0%) |
| Ocelot | no direct drops (special mechanic) |
| Panda | Bamboo |
| Parched | Arrow 0-2; Bone 0-2; TippedArrow 0-1 |
| Parrot | Feather 1-2 |
| Phantom | PhantomMembrane 0-1 |
| Pig | Porkchop 1-3 |
| Piglin | no direct drops (special mechanic) |
| PiglinBrute | no direct drops (special mechanic) |
| Pillager | OminousBottle (situational) |
| Player | no direct drops (special mechanic) |
| PolarBear | Cod 0-2 (75.0%), Salmon 0-2 (25.0%) |
| Pufferfish | Pufferfish; BoneMeal (5.0%) |
| Rabbit | RabbitHide 0-1; Rabbit; RabbitFoot (10.0%) |
| Ravager | Saddle |
| Salmon | Salmon; BoneMeal (5.0%) |
| Sheep | Mutton 1-2; WhiteWool |
| Shulker | ShulkerShell (50.0%) |
| Silverfish | no direct drops (special mechanic) |
| Skeleton | Arrow 0-2; Bone 0-2 |
| SkeletonHorse | Bone 0-2 |
| Slime | SlimeBall 0-2 (situational), SlimeBall (situational) |
| Sniffer | no direct drops (special mechanic) |
| SnowGolem | Snowball 0-15 |
| Spider | String 0-2; SpiderEye 0-1 |
| Squid | InkSac 1-3 |
| Stray | Arrow 0-2; Bone 0-2; TippedArrow 0-1 |
| Strider | String 2-5 |
| SulfurCube | no direct drops (special mechanic) |
| Tadpole | no direct drops (special mechanic) |
| TraderLlama | Leather 0-2 |
| TropicalFish | TropicalFish; BoneMeal (5.0%) |
| Turtle | Seagrass 0-2; Bowl (situational) |
| Vex | no direct drops (special mechanic) |
| Villager | no direct drops (special mechanic) |
| Vindicator | Emerald 0-1 |
| WanderingTrader | no direct drops (special mechanic) |
| Warden | SculkCatalyst |
| Witch | GlowstoneDust 0-2 (14.3%), Sugar 0-2 (14.3%), SpiderEye 0-2 (14.3%), GlassBottle 0-2 (14.3%), Gunpowder 0-2 (14.3%), Stick 0-2 (28.6%); Redstone 4-8 |
| Wither | no direct drops (special mechanic) |
| WitherSkeleton | Coal 0-1; Bone 0-2; WitherSkeletonSkull (2.5%) |
| Wolf | no direct drops (special mechanic) |
| Zoglin | RottenFlesh 1-3 |
| Zombie | RottenFlesh 0-2; RedMushroom 0-1 (situational); IronIngot (0.8%), Carrot (0.8%), Potato (0.8%); MusicDiscLavaChicken (situational) |
| ZombieHorse | RottenFlesh 2-3 |
| ZombieNautilus | RottenFlesh 0-3 |
| ZombieVillager | RottenFlesh 0-2; IronIngot (0.8%), Carrot (0.8%), Potato (0.8%) |
| ZombifiedPiglin | RottenFlesh 0-1; GoldNugget 0-1; GoldIngot (2.5%) |

### Key chest loot (structures)

| Structure | Loot |
| --- | --- |
| AbandonedMineshaft | GoldenApple (28.2%), EnchantedGoldenApple (1.4%), NameTag (42.3%), Book (14.1%), IronPickaxe (7.0%); IronIngot 1-5 (10.2%), GoldIngot 1-3 (5.1%), Redstone 4-9 (5.1%), LapisLazuli 4-9 (5.1%), Diamond 1-2 (3.1%), Coal 3-8 (10.2%), Bread 1-3 (15.3%), GlowBerries 3-6 (15.3%), MelonSeeds 2-4 (10.2%), PumpkinSeeds 2-4 (10.2%), BeetrootSeeds 2-4 (10.2%); Rail 4-8 (33.3%), PoweredRail 1-4 (8.3%), DetectorRail 1-4 (8.3%), ActivatorRail 1-4 (8.3%), Torch 1-16 (25.0%), MusicDiscBounce (situational) |
| AncientCity | EnchantedGoldenApple 1-2 (1.2%), MusicDiscOtherside (1.2%), Compass (2.4%), SculkCatalyst 1-2 (2.4%), DiamondHoe (2.4%), Lead (2.4%), DiamondHorseArmor (2.4%), Leather 1-5 (2.4%), MusicDisc13 (2.4%), MusicDiscCat (2.4%), DiamondLeggings (2.4%), Book (9.5%), Sculk 4-10 (3.6%), SculkSensor 1-3 (3.6%), Candle 1-4 (3.6%), AmethystShard 1-15 (3.6%), ExperienceBottle 1-3 (3.6%), GlowBerries 1-15 (3.6%), IronLeggings (3.6%), EchoShard 1-3 (4.8%), DiscFragment5 1-3 (4.8%), Potion 1-3 (6.0%), Book 3-10 (6.0%), Bone 1-15 (6.0%), SoulTorch 1-15 (6.0%), Coal 6-15 (8.3%); WardArmorTrimSmithingTemplate (5.0%), SilenceArmorTrimSmithingTemplate (1.2%) |
| AncientCityIceBox | SuspiciousStew 2-6 (11.1%), GoldenCarrot 1-10 (11.1%), BakedPotato 1-10 (11.1%), PackedIce 2-6 (22.2%), Snowball 2-6 (44.4%) |
| BastionBridge | Lodestone; Crossbow (7.7%), SpectralArrow 10-28 (7.7%), GildedBlackstone 8-12 (7.7%), CryingObsidian 3-8 (7.7%), GoldBlock (7.7%), GoldIngot 4-9 (7.7%), IronIngot 4-9 (7.7%), GoldenSword (7.7%), GoldenChestplate (7.7%), GoldenHelmet (7.7%), GoldenLeggings (7.7%), GoldenBoots (7.7%), GoldenAxe (7.7%); String 1-6 (20.0%), Leather 1-3 (20.0%), Arrow 5-17 (20.0%), IronNugget 2-6 (20.0%), GoldNugget 2-6 (20.0%); SnoutArmorTrimSmithingTemplate (8.3%); NetheriteUpgradeSmithingTemplate (10.0%) |
| BastionHoglinStable | DiamondShovel (15.0%), DiamondPickaxe (12.0%), NetheriteScrap (8.0%), AncientDebris (12.0%), AncientDebris 2 (5.0%), Saddle (12.0%), GoldBlock 2-4 (16.0%), GoldenCarrot 8-17 (10.0%), GoldenApple (10.0%); GoldenAxe (7.1%), CryingObsidian 1-5 (7.1%), Glowstone 3-6 (7.1%), GildedBlackstone 2-5 (7.1%), SoulSand 2-7 (7.1%), CrimsonNylium 2-7 (7.1%), GoldNugget 2-8 (7.1%), Leather 1-3 (7.1%), Arrow 5-17 (7.1%), String 3-8 (7.1%), Porkchop 2-5 (7.1%), CookedPorkchop 2-5 (7.1%), CrimsonFungus 2-7 (7.1%), CrimsonRoots 2-7 (7.1%); SnoutArmorTrimSmithingTemplate (8.3%); NetheriteUpgradeSmithingTemplate (10.0%) |
| BastionOther | DiamondPickaxe (6.7%), DiamondShovel (6.7%), Crossbow (6.7%), AncientDebris (13.5%), NetheriteScrap (4.5%), SpectralArrow 10-22 (11.2%), PiglinBannerPattern (10.1%), MusicDiscPigstep (5.6%), GoldenCarrot 6-17 (13.5%), GoldenApple (10.1%), Book (11.2%); IronSword (10.0%), IronBlock (10.0%), GoldenBoots (10.0%), GoldenAxe (5.0%), GoldBlock (10.0%), Crossbow (5.0%), GoldIngot 1-6 (10.0%), IronIngot 1-6 (10.0%), GoldenSword (5.0%), GoldenChestplate (5.0%), GoldenHelmet (5.0%), GoldenLeggings (5.0%), CryingObsidian 1-5 (10.0%); GildedBlackstone 1-5 (15.4%), IronChain 2-10 (7.7%), MagmaCream 2-6 (15.4%), BoneBlock 3-6 (7.7%), IronNugget 2-8 (7.7%), Obsidian 4-6 (7.7%), GoldNugget 2-8 (7.7%), String 4-6 (7.7%), Arrow 5-17 (15.4%), CookedPorkchop (7.7%); SnoutArmorTrimSmithingTemplate (8.3%); NetheriteUpgradeSmithingTemplate (10.0%) |
| BastionTreasure | NetheriteIngot (13.4%), AncientDebris (8.9%), NetheriteScrap (7.1%), AncientDebris 2 (3.6%), DiamondSword (10.7%), DiamondSpear (10.7%), DiamondChestplate (9.8%), DiamondHelmet (9.8%), DiamondLeggings (9.8%), DiamondBoots (9.8%), Diamond 2-6 (4.5%), EnchantedGoldenApple (1.8%); SpectralArrow 12-25 (11.1%), GoldBlock 2-5 (11.1%), IronBlock 2-5 (11.1%), GoldIngot 3-9 (11.1%), IronIngot 3-9 (11.1%), CryingObsidian 3-5 (11.1%), Quartz 8-23 (11.1%), GildedBlackstone 5-15 (11.1%), MagmaCream 3-8 (11.1%); SnoutArmorTrimSmithingTemplate (8.3%); NetheriteUpgradeSmithingTemplate |
| BuriedTreasure | HeartOfTheSea; IronIngot 1-4 (57.1%), GoldIngot 1-4 (28.6%), Tnt 1-2 (14.3%); Emerald 4-8 (33.3%), Diamond 1-2 (33.3%), PrismarineCrystals 1-5 (33.3%); LeatherChestplate (33.3%), IronSword (33.3%), IronSpear (33.3%); CookedCod 2-4 (50.0%), CookedSalmon 2-4 (50.0%); Potion; CopperNautilusArmor (10.8%), IronNautilusArmor (5.4%), GoldenNautilusArmor (2.7%), DiamondNautilusArmor (1.1%) |
| DesertPyramid | Diamond 1-3 (2.0%), IronIngot 1-5 (6.1%), GoldIngot 2-7 (6.1%), Emerald 1-3 (6.1%), Bone 4-6 (10.1%), SpiderEye 1-3 (10.1%), RottenFlesh 3-7 (10.1%), Leather 1-5 (8.1%), CopperHorseArmor (6.1%), IronHorseArmor (6.1%), GoldenHorseArmor (4.0%), DiamondHorseArmor (2.0%), Book (8.1%), GoldenApple (8.1%), EnchantedGoldenApple (0.8%); Bone 1-8 (20.0%), Gunpowder 1-8 (20.0%), RottenFlesh 1-8 (20.0%), String 1-8 (20.0%), Sand 1-8 (20.0%); DuneArmorTrimSmithingTemplate 2 (14.3%) |
| EndCityTreasure | Diamond 2-7 (5.6%), IronIngot 4-8 (11.2%), GoldIngot 2-7 (16.9%), Emerald 2-6 (2.2%), BeetrootSeeds 1-10 (5.6%), Saddle (3.4%), CopperHorseArmor (1.1%), IronHorseArmor (1.1%), GoldenHorseArmor (1.1%), DiamondHorseArmor (1.1%), DiamondSword (3.4%), DiamondSpear (3.4%), DiamondBoots (3.4%), DiamondChestplate (3.4%), DiamondLeggings (3.4%), DiamondHelmet (3.4%), DiamondPickaxe (3.4%), DiamondShovel (3.4%), IronSword (3.4%), IronBoots (3.4%), IronChestplate (3.4%), IronLeggings (3.4%), IronHelmet (3.4%), IronPickaxe (3.4%), IronShovel (3.4%); SpireArmorTrimSmithingTemplate (6.7%) |
| IglooChest | Apple 1-3 (23.8%), Coal 1-4 (23.8%), GoldNugget 1-3 (15.9%), StoneAxe (3.2%), RottenFlesh (15.9%), Emerald (1.6%), Wheat 2-3 (15.9%); GoldenApple |
| JungleTemple | Diamond 1-3 (3.4%), IronIngot 1-5 (11.2%), GoldIngot 2-7 (16.9%), Bamboo 1-3 (16.9%), Emerald 1-3 (2.2%), Bone 4-6 (22.5%), RottenFlesh 3-7 (18.0%), Leather 1-5 (3.4%), CopperHorseArmor (1.1%), IronHorseArmor (1.1%), GoldenHorseArmor (1.1%), DiamondHorseArmor (1.1%), Book (1.1%); WildArmorTrimSmithingTemplate 2 (33.3%) |
| JungleTempleDispenser | Arrow 2-7 |
| NetherBridge | Diamond 1-3 (6.4%), IronIngot 1-5 (6.4%), GoldIngot 1-3 (19.2%), GoldenSword (6.4%), GoldenChestplate (6.4%), FlintAndSteel (6.4%), NetherWart 3-7 (6.4%), Saddle (12.8%), GoldenHorseArmor (10.3%), CopperHorseArmor (6.4%), IronHorseArmor (6.4%), DiamondHorseArmor (3.8%), Obsidian 2-4 (2.6%); RibArmorTrimSmithingTemplate (6.7%) |
| PillagerOutpost | Crossbow; Wheat 3-5 (41.2%), Potato 2-5 (29.4%), Carrot 3-5 (29.4%); DarkOakLog 2-3; ExperienceBottle (31.8%), String 1-6 (18.2%), Arrow 2-7 (18.2%), TripwireHook 1-3 (13.6%), IronIngot 1-3 (13.6%), Book (4.5%); GoatHorn; SentryArmorTrimSmithingTemplate 2 (25.0%) |
| RuinedPortal | Obsidian 1-2 (10.1%), Flint 1-4 (10.1%), IronNugget 9-18 (10.1%), FlintAndSteel (10.1%), FireCharge (10.1%), GoldenApple (3.8%), GoldNugget 4-24 (3.8%), GoldenSword (3.8%), GoldenAxe (3.8%), GoldenHoe (3.8%), GoldenShovel (3.8%), GoldenPickaxe (3.8%), GoldenBoots (3.8%), GoldenChestplate (3.8%), GoldenHelmet (3.8%), GoldenLeggings (3.8%), GlisteringMelonSlice 4-12 (1.3%), GoldenHorseArmor (1.3%), LightWeightedPressurePlate (1.3%), GoldenCarrot 4-12 (1.3%), Clock (1.3%), GoldIngot 2-8 (1.3%), Bell (0.3%), EnchantedGoldenApple (0.3%), GoldBlock 1-2 (0.3%); Lodestone 1-2 (66.7%) |
| ShipwreckMap | Map; Compass (2.6%), Map (2.6%), Clock (2.6%), Paper 1-10 (52.6%), Feather 1-5 (26.3%), Book 1-5 (13.2%); CoastArmorTrimSmithingTemplate 2 (16.7%); CopperNautilusArmor (10.8%), IronNautilusArmor (5.4%), GoldenNautilusArmor (2.7%), DiamondNautilusArmor (1.1%) |
| ShipwreckSupply | Paper 1-12 (9.5%), Potato 2-6 (8.3%), MossBlock 1-4 (8.3%), PoisonousPotato 2-6 (8.3%), Carrot 4-8 (8.3%), Wheat 8-21 (8.3%), SuspiciousStew (11.9%), Coal 2-8 (7.1%), RottenFlesh 5-24 (6.0%), Pumpkin 1-3 (2.4%), Bamboo 1-3 (2.4%), Gunpowder 1-5 (3.6%), Tnt 1-2 (1.2%), LeatherHelmet (3.6%), LeatherChestplate (3.6%), LeatherLeggings (3.6%), LeatherBoots (3.6%); CoastArmorTrimSmithingTemplate 2 (16.7%); CopperNautilusArmor (10.8%), IronNautilusArmor (5.4%), GoldenNautilusArmor (2.7%), DiamondNautilusArmor (1.1%) |
| ShipwreckTreasure | IronIngot 1-5 (60.0%), GoldIngot 1-5 (6.7%), Emerald 1-5 (26.7%), Diamond (3.3%), ExperienceBottle (3.3%); IronNugget 1-10 (62.5%), GoldNugget 1-10 (12.5%), LapisLazuli 1-10 (25.0%); CoastArmorTrimSmithingTemplate 2 (16.7%); CopperNautilusArmor (10.8%), IronNautilusArmor (5.4%), GoldenNautilusArmor (2.7%), DiamondNautilusArmor (1.1%) |
| SimpleDungeon | Leather 1-5 (13.9%), GoldenApple (10.4%), EnchantedGoldenApple (1.4%), MusicDiscOtherside (1.4%), MusicDisc13 (10.4%), MusicDiscCat (10.4%), NameTag (13.9%), GoldenHorseArmor (6.9%), CopperHorseArmor (10.4%), IronHorseArmor (10.4%), DiamondHorseArmor (3.5%), Book (6.9%); IronIngot 1-4 (8.0%), GoldIngot 1-4 (4.0%), Bread (16.0%), Wheat 1-4 (16.0%), Bucket (8.0%), Redstone 1-4 (12.0%), Coal 1-4 (12.0%), MelonSeeds 2-4 (8.0%), PumpkinSeeds 2-4 (8.0%), BeetrootSeeds 2-4 (8.0%); Bone 1-8 (25.0%), Gunpowder 1-8 (25.0%), RottenFlesh 1-8 (25.0%), String 1-8 (25.0%) |
| SpawnBonusChest | StoneAxe (25.0%), WoodenAxe (75.0%); StonePickaxe (25.0%), WoodenPickaxe (75.0%); Apple 1-2 (45.5%), Bread 1-2 (27.3%), Salmon 1-2 (27.3%); Stick 1-12 (24.4%), OakPlanks 1-12 (24.4%), OakLog 1-3 (7.3%), SpruceLog 1-3 (7.3%), BirchLog 1-3 (7.3%), JungleLog 1-3 (7.3%), AcaciaLog 1-3 (7.3%), DarkOakLog 1-3 (7.3%), MangroveLog 1-3 (7.3%) |
| StrongholdCorridor | EnderPearl (9.9%), Diamond 1-3 (3.0%), IronIngot 1-5 (9.9%), GoldIngot 1-3 (5.0%), Redstone 4-9 (5.0%), Bread 1-3 (14.9%), Apple 1-3 (14.9%), IronPickaxe (5.0%), IronSword (5.0%), IronChestplate (5.0%), IronHelmet (5.0%), IronLeggings (5.0%), IronBoots (5.0%), GoldenApple (1.0%), Leather 1-5 (1.0%), CopperHorseArmor (1.0%), IronHorseArmor (1.0%), GoldenHorseArmor (1.0%), DiamondHorseArmor (1.0%), MusicDiscOtherside (1.0%), Book (1.0%); EyeArmorTrimSmithingTemplate (10.0%) |
| StrongholdCrossing | IronIngot 1-5 (16.1%), GoldIngot 1-3 (8.1%), Redstone 4-9 (8.1%), Coal 3-8 (16.1%), Bread 1-3 (24.2%), Apple 1-3 (24.2%), IronPickaxe (1.6%), Book (1.6%) |
| StrongholdLibrary | Book 1-3 (38.5%), Paper 2-7 (38.5%), Map (1.9%), Compass (1.9%), Book (19.2%); EyeArmorTrimSmithingTemplate |
| UnderwaterRuinBig | Coal 1-4 (30.3%), GoldNugget 1-3 (30.3%), Emerald (3.0%), StoneSpear (6.1%), Wheat 2-3 (30.3%); GoldenApple (4.3%), Book (21.7%), LeatherChestplate (4.3%), GoldenHelmet (4.3%), FishingRod (21.7%), Map (43.5%); CopperNautilusArmor (10.8%), IronNautilusArmor (5.4%), GoldenNautilusArmor (2.7%), DiamondNautilusArmor (1.1%) |
| UnderwaterRuinSmall | Coal 1-4 (33.3%), StoneAxe (6.7%), StoneSpear (6.7%), RottenFlesh (16.7%), Emerald (3.3%), Wheat 2-3 (33.3%); LeatherChestplate (8.3%), GoldenHelmet (8.3%), FishingRod (41.7%), Map (41.7%); CopperNautilusArmor (10.8%), IronNautilusArmor (5.4%), GoldenNautilusArmor (2.7%), DiamondNautilusArmor (1.1%) |
| WoodlandMansion | Lead (18.7%), GoldenApple (14.0%), EnchantedGoldenApple (1.9%), MusicDisc13 (14.0%), MusicDiscCat (14.0%), ChainmailChestplate (9.3%), DiamondHoe (14.0%), DiamondChestplate (4.7%), Book (9.3%); IronIngot 1-4 (5.7%), GoldIngot 1-4 (2.9%), Bread (11.4%), Wheat 1-4 (11.4%), Bucket (5.7%), Redstone 1-4 (8.6%), Coal 1-4 (8.6%), MelonSeeds 2-4 (5.7%), PumpkinSeeds 2-4 (5.7%), BeetrootSeeds 2-4 (5.7%), ResinClump 2-4 (28.6%); Bone 1-8 (25.0%), Gunpowder 1-8 (25.0%), RottenFlesh 1-8 (25.0%), String 1-8 (25.0%); VexArmorTrimSmithingTemplate (50.0%) |
