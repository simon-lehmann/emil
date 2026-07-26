//! Full crafting parity: parse the server's own recipe + item-tag data into
//! the runtime `Recipe` table.
//!
//! `scripts/extract_mc_data.py` digs `data/minecraft/recipe/*.json` and
//! `data/minecraft/tags/item/**.json` out of the server jar into one combined
//! dump (`data/mc/recipes.json`); `init` loads it at startup and installs the
//! result via `skills::install_recipes`. Crafting knowledge therefore comes
//! from the server version Emil actually plays on — never from hand-authored
//! code (the oak-only table walled off the tech tree in a birch forest,
//! 2026-07-21). The curated table in `skills.rs` remains only as the fallback
//! when the dump is missing.
//!
//! Loadable types: `crafting_shaped`, `crafting_shapeless`, `smelting` — the
//! three the body can drive (2×2/3×3 grid clicks, furnace). Stonecutting,
//! smithing, and the `crafting_special_*`/`transmute`/`dye` families have no
//! fixed grid pattern or need stations the body doesn't handle; they are
//! counted and skipped.

use std::collections::HashMap;
use std::str::FromStr;

use azalea::registry::builtin::ItemKind;
use serde_json::Value;

use crate::skills::{install_recipes, install_wood_tags, Ingredient, Recipe, WoodTags};
use crate::types::Station;

/// Load counters for the startup log line.
#[derive(Debug, Default)]
pub struct LoadStats {
    pub version: String,
    pub shaped: usize,
    pub shapeless: usize,
    pub smelting: usize,
    /// Recipe types the body has no station for (stonecutter, smithing, …).
    pub other_type: usize,
    /// Recipes dropped because an item id is unknown to the pinned azalea rev.
    pub unknown_item: usize,
    /// `#minecraft:logs` members (every species; log/wood/stripped forms) —
    /// installed as the real `is_log` family via `install_wood_tags`.
    pub logs: Vec<ItemKind>,
    /// `#minecraft:planks` members (every species).
    pub planks: Vec<ItemKind>,
    /// `#minecraft:wooden_slabs` members (every species).
    pub slabs: Vec<ItemKind>,
    /// `#minecraft:non_flammable_wood` members — the fireproof nether woods
    /// (stems/hyphae/stripped forms, planks, slabs, …) that `fuel_matches`
    /// must exclude from every fuel family. Sourced from the same dump that
    /// widens `is_log`, so family and exclusion can't drift apart.
    pub fireproof: Vec<ItemKind>,
}

impl LoadStats {
    pub fn usable(&self) -> usize {
        self.shaped + self.shapeless + self.smelting
    }
}

/// Parse the dump at `path` and install the table. Call once, before the
/// brain starts. On any error the caller logs and the curated fallback serves.
pub fn init(path: &str) -> Result<LoadStats, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (recipes, stats) = parse(&raw)?;
    if !install_recipes(recipes) {
        return Err("recipe table already installed".into());
    }
    if stats.logs.is_empty()
        || stats.planks.is_empty()
        || stats.slabs.is_empty()
        || stats.fireproof.is_empty()
    {
        // install_wood_tags substitutes the hand-authored static for each
        // empty family, so this warning is accurate: the fallback really does
        // serve for the missing families (an empty list must never be
        // installed — it would make the matching is_* predicate false for
        // every item while this line claims the opposite).
        tracing::warn!(
            "recipe dump is missing logs/planks/wooden_slabs/non_flammable_wood tag data — \
             the empty families fall back to the hand-authored species table"
        );
    }
    if !install_wood_tags(WoodTags {
        logs: stats.logs.clone(),
        planks: stats.planks.clone(),
        slabs: stats.slabs.clone(),
        fireproof: stats.fireproof.clone(),
    }) {
        tracing::warn!("wood tag families already installed — ignoring this dump's copy");
    }
    Ok(stats)
}

fn parse(raw: &str) -> Result<(Vec<Recipe>, LoadStats), String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("bad JSON: {e}"))?;
    let tag_values = v["tags"].as_object().ok_or("no tags object")?;
    let recipes_in = v["recipes"].as_object().ok_or("no recipes object")?;
    let mut stats = LoadStats {
        version: v["version"].as_str().unwrap_or("?").to_string(),
        ..Default::default()
    };

    // Resolve tags → member kinds, following nested `#minecraft:x` refs.
    // Unknown item ids inside a tag are dropped (the tag still works for the
    // members this azalea rev knows).
    let mut tags: HashMap<&str, Vec<ItemKind>> = HashMap::new();
    fn resolve<'a>(
        name: &'a str,
        tag_values: &'a serde_json::Map<String, Value>,
        done: &mut HashMap<&'a str, Vec<ItemKind>>,
        depth: usize,
    ) -> Vec<ItemKind> {
        if let Some(v) = done.get(name) {
            return v.clone();
        }
        if depth > 16 {
            return vec![]; // cyclic tag data — impossible in vanilla, stay safe
        }
        let mut out = vec![];
        for entry in tag_values.get(name).and_then(|v| v.as_array()).into_iter().flatten() {
            match entry.as_str() {
                Some(t) if t.starts_with('#') => {
                    out.extend(resolve(bare(t), tag_values, done, depth + 1));
                }
                Some(id) => out.extend(parse_item(id)),
                None => {}
            }
        }
        dedup_kinds(&mut out);
        done.insert(name, out.clone());
        out
    }
    for name in tag_values.keys() {
        resolve(name, tag_values, &mut tags, 0);
    }
    stats.logs = tags.get("logs").cloned().unwrap_or_default();
    stats.planks = tags.get("planks").cloned().unwrap_or_default();
    stats.slabs = tags.get("wooden_slabs").cloned().unwrap_or_default();
    stats.fireproof = tags.get("non_flammable_wood").cloned().unwrap_or_default();

    let mut out = vec![];
    for (name, r) in recipes_in {
        let ty = r["type"].as_str().unwrap_or("");
        let parsed = match ty {
            "minecraft:crafting_shaped" => shaped(r, &tags),
            "minecraft:crafting_shapeless" => shapeless(r, &tags),
            "minecraft:smelting" => smelting(r, &tags),
            _ => {
                stats.other_type += 1;
                continue;
            }
        };
        match parsed {
            Some(recipe) => {
                match ty {
                    "minecraft:crafting_shaped" => stats.shaped += 1,
                    "minecraft:crafting_shapeless" => stats.shapeless += 1,
                    _ => stats.smelting += 1,
                }
                out.push(recipe);
            }
            None => {
                stats.unknown_item += 1;
                tracing::debug!("recipe {name}: skipped (unknown item or shape)");
            }
        }
    }
    Ok((out, stats))
}

/// `minecraft:oak_log` / `#minecraft:planks` → bare name.
fn bare(id: &str) -> &str {
    id.trim_start_matches('#').trim_start_matches("minecraft:")
}

/// Order-preserving de-duplication (C17). `Vec::dedup` removes only ADJACENT
/// repeats, and a member reached through two nested tag refs arrives with
/// other kinds in between — so `#logs_that_burn` = `[#oak_logs, …, oak_log]`
/// kept OakLog twice, inflating every ingredient-count that walked `any`.
/// First occurrence wins, so tag-declared order (which labels and tests pin)
/// is preserved.
fn dedup_kinds(v: &mut Vec<ItemKind>) {
    let mut seen = std::collections::HashSet::new();
    v.retain(|k| seen.insert(*k));
}

fn parse_item(id: &str) -> Option<ItemKind> {
    ItemKind::from_str(id)
        .ok()
        .or_else(|| ItemKind::from_str(bare(id)).ok())
}

/// One ingredient spec: `"minecraft:stick"`, `"#minecraft:planks"`, a list of
/// either, or the legacy `{"item": …}` object. None if nothing resolves.
fn ingredient(spec: &Value, tags: &HashMap<&str, Vec<ItemKind>>) -> Option<Ingredient> {
    match spec {
        Value::String(s) if s.starts_with('#') => {
            let any = tags.get(bare(s)).cloned().unwrap_or_default();
            (!any.is_empty()).then(|| Ingredient::tagged(bare(s), any))
        }
        Value::String(s) => parse_item(s).map(Ingredient::one),
        Value::Array(specs) => {
            let mut any = vec![];
            for s in specs {
                any.extend(ingredient(s, tags).map(|i| i.any).unwrap_or_default());
            }
            dedup_kinds(&mut any);
            match any.len() {
                0 => None,
                1 => Some(Ingredient::one(any[0])),
                n => {
                    let label = format!("{:?} (or {} others)", any[0], n - 1);
                    Some(Ingredient { any, label })
                }
            }
        }
        Value::Object(o) => o.get("item").and_then(|i| ingredient(i, tags)),
        _ => None,
    }
}

fn result(r: &Value) -> Option<(ItemKind, u32)> {
    let kind = parse_item(r["result"]["id"].as_str()?)?;
    let count = r["result"]["count"].as_u64().unwrap_or(1) as u32;
    Some((kind, count))
}

/// Station + padded row-major cell grid for a `w`×`h` shape: 2×2 (4 cells,
/// in-inventory) when it fits, else 3×3 (9 cells, crafting table). Vanilla
/// shaped recipes are placement-invariant, so anchoring top-left is valid.
fn grid(w: usize, h: usize) -> (Station, usize) {
    if w <= 2 && h <= 2 {
        (Station::Inventory2x2, 2)
    } else {
        (Station::Table3x3, 3)
    }
}

fn shaped(r: &Value, tags: &HashMap<&str, Vec<ItemKind>>) -> Option<Recipe> {
    let (output, yield_) = result(r)?;
    let key = r["key"].as_object()?;
    let rows: Vec<&str> = r["pattern"].as_array()?.iter().filter_map(|v| v.as_str()).collect();
    let w = rows.iter().map(|s| s.chars().count()).max()?;
    let h = rows.len();
    if w > 3 || h > 3 || w == 0 || h == 0 {
        return None;
    }
    let (station, gw) = grid(w, h);
    let mut pattern = vec![None; gw * gw];
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            if ch == ' ' {
                continue;
            }
            let spec = key.get(&ch.to_string())?;
            pattern[y * gw + x] = Some(ingredient(spec, tags)?);
        }
    }
    Some(Recipe { output, yield_, station, pattern })
}

fn shapeless(r: &Value, tags: &HashMap<&str, Vec<ItemKind>>) -> Option<Recipe> {
    let (output, yield_) = result(r)?;
    let specs = r["ingredients"].as_array()?;
    if specs.is_empty() || specs.len() > 9 {
        return None;
    }
    let (station, gw) = if specs.len() <= 4 {
        (Station::Inventory2x2, 2)
    } else {
        (Station::Table3x3, 3)
    };
    let mut pattern = vec![None; gw * gw];
    for (i, spec) in specs.iter().enumerate() {
        pattern[i] = Some(ingredient(spec, tags)?);
    }
    Some(Recipe { output, yield_, station, pattern })
}

fn smelting(r: &Value, tags: &HashMap<&str, Vec<ItemKind>>) -> Option<Recipe> {
    let (output, yield_) = result(r)?;
    let input = ingredient(&r["ingredient"], tags)?;
    Some(Recipe { output, yield_, station: Station::Furnace, pattern: vec![Some(input)] })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ItemKind as I;

    const SAMPLE: &str = r####"{
        "version": "test",
        "tags": {
            "planks": ["minecraft:oak_planks", "minecraft:birch_planks"],
            "birch_logs": ["minecraft:birch_log"],
            "logs_that_burn": ["#minecraft:birch_logs", "minecraft:oak_log"],
            "with_unknown": ["minecraft:oak_planks", "minecraft:not_a_real_item"]
        },
        "recipes": {
            "stick": {"type": "minecraft:crafting_shaped",
                "key": {"#": "#minecraft:planks"}, "pattern": ["#", "#"],
                "result": {"count": 4, "id": "minecraft:stick"}},
            "birch_planks": {"type": "minecraft:crafting_shapeless",
                "ingredients": ["#minecraft:birch_logs"],
                "result": {"count": 4, "id": "minecraft:birch_planks"}},
            "charcoal": {"type": "minecraft:smelting",
                "ingredient": "#minecraft:logs_that_burn",
                "result": {"id": "minecraft:charcoal"}},
            "furnace": {"type": "minecraft:crafting_shaped",
                "key": {"#": "minecraft:cobblestone"},
                "pattern": ["###", "# #", "###"],
                "result": {"id": "minecraft:furnace"}},
            "ghost": {"type": "minecraft:crafting_shapeless",
                "ingredients": ["minecraft:not_a_real_item"],
                "result": {"id": "minecraft:stick"}},
            "cut_copper": {"type": "minecraft:stonecutting",
                "ingredient": "minecraft:copper_block",
                "result": {"count": 4, "id": "minecraft:cut_copper"}}
        }
    }"####;

    #[test]
    fn parses_shaped_shapeless_smelt_and_skips_the_rest() {
        let (recipes, stats) = parse(SAMPLE).unwrap();
        assert_eq!((stats.shaped, stats.shapeless, stats.smelting), (2, 1, 1));
        assert_eq!(stats.other_type, 1, "stonecutting is counted, not loaded");
        assert_eq!(stats.unknown_item, 1, "unknown-item recipe dropped");
        assert_eq!(recipes.len(), 4);
    }

    #[test]
    fn shaped_tag_cells_expand_and_pad_to_the_grid() {
        let (recipes, _) = parse(SAMPLE).unwrap();
        let stick = recipes.iter().find(|r| r.output == I::Stick).unwrap();
        // 1×2 shape → 2×2 grid, column anchored top-left: [X, ., X, .]
        assert_eq!(stick.station, Station::Inventory2x2);
        assert_eq!(stick.pattern.len(), 4);
        let cell = stick.pattern[0].as_ref().unwrap();
        assert_eq!(cell.any, vec![I::OakPlanks, I::BirchPlanks]);
        assert_eq!(cell.label, "planks");
        assert!(stick.pattern[1].is_none() && stick.pattern[3].is_none());
        assert!(stick.pattern[2].is_some());
        assert_eq!(stick.yield_, 4);

        let furnace = recipes.iter().find(|r| r.output == I::Furnace).unwrap();
        assert_eq!(furnace.station, Station::Table3x3);
        assert!(furnace.pattern[4].is_none(), "hollow center survives");
    }

    #[test]
    fn nested_tags_resolve_and_unknown_members_drop() {
        let (recipes, _) = parse(SAMPLE).unwrap();
        let charcoal = recipes.iter().find(|r| r.output == I::Charcoal).unwrap();
        assert_eq!(charcoal.station, Station::Furnace);
        let input = charcoal.pattern[0].as_ref().unwrap();
        assert_eq!(input.any, vec![I::BirchLog, I::OakLog], "nested #birch_logs expanded");
    }

    /// C17: a member reached through a nested tag ref AND directly arrives
    /// with other kinds in between, so adjacent-only `Vec::dedup` kept it
    /// twice. The set-based dedup collapses it while preserving first-seen
    /// order (which the labels and the tests above pin).
    #[test]
    fn tag_members_arriving_twice_via_nested_refs_collapse_to_one() {
        let sample = r####"{
            "version": "test",
            "tags": {
                "oaks": ["minecraft:oak_log"],
                "burny": ["#minecraft:oaks", "minecraft:birch_log", "minecraft:oak_log"]
            },
            "recipes": {
                "charcoal": {"type": "minecraft:smelting",
                    "ingredient": "#minecraft:burny",
                    "result": {"id": "minecraft:charcoal"}},
                "torch_like": {"type": "minecraft:crafting_shapeless",
                    "ingredients": [["minecraft:oak_log", "minecraft:birch_log", "#minecraft:oaks"]],
                    "result": {"id": "minecraft:stick"}}
            }
        }"####;
        let (recipes, _) = parse(sample).unwrap();
        let charcoal = recipes.iter().find(|r| r.output == I::Charcoal).unwrap();
        let input = charcoal.pattern[0].as_ref().unwrap();
        assert_eq!(input.any, vec![I::OakLog, I::BirchLog], "OakLog appears exactly once");
        // The array-of-specs path collapses the same way.
        let stick = recipes.iter().find(|r| r.output == I::Stick).unwrap();
        let cell = stick.pattern[0].as_ref().unwrap();
        assert_eq!(cell.any, vec![I::OakLog, I::BirchLog]);
    }

    #[test]
    fn real_server_dump_loads_with_full_coverage() {
        // The committed dump extracted from the live server jar. If this fails
        // after a server upgrade, re-run scripts/extract_mc_data.py.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/recipes.json");
        let raw = std::fs::read_to_string(path).expect("data/mc/recipes.json missing");
        let (recipes, stats) = parse(&raw).unwrap();
        assert!(stats.usable() > 1000, "expected >1000 usable recipes, got {stats:?}");
        assert!(
            stats.unknown_item < 40,
            "azalea rev drifted far from server version: {stats:?}"
        );
        // The chain that was walled off on 2026-07-21, end to end:
        for out in [I::BirchPlanks, I::Stick, I::CraftingTable, I::WoodenPickaxe, I::Furnace] {
            assert!(recipes.iter().any(|r| r.output == out), "no recipe for {out:?}");
        }
        // Wooden pickaxe heads accept any plank species via the tag.
        let pick = recipes.iter().find(|r| r.output == I::WoodenPickaxe).unwrap();
        let head = pick.pattern[0].as_ref().unwrap();
        assert!(head.matches(I::BirchPlanks) && head.matches(I::CherryPlanks));
    }

    #[test]
    fn dump_fireproof_tag_covers_every_nether_member_of_the_fuel_families() {
        // M-9 regression pin (2026-07-21): the tag-driven `is_log` includes
        // stripped/hyphae nether forms, so the fireproof exclusion must be at
        // least as wide — otherwise `fuel_matches(OakLog, StrippedCrimsonStem)`
        // returns true and the furnace loader stuffs a non-burnable item into
        // the fuel slot.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/recipes.json");
        let raw = std::fs::read_to_string(path).expect("data/mc/recipes.json missing");
        let (_, stats) = parse(&raw).unwrap();
        assert!(!stats.fireproof.is_empty(), "non_flammable_wood tag missing from dump");
        for k in stats.logs.iter().chain(&stats.planks).chain(&stats.slabs) {
            let name = format!("{k:?}").to_lowercase();
            if name.contains("crimson") || name.contains("warped") {
                assert!(
                    stats.fireproof.contains(k),
                    "{k:?} is nether wood but not in the dump's non_flammable_wood tag"
                );
            }
        }
        // The static fallback must stay as wide as the dump for every member
        // that can actually appear in a fuel family.
        for k in &stats.fireproof {
            if stats.logs.contains(k) || stats.planks.contains(k) || stats.slabs.contains(k) {
                assert!(
                    crate::skills::FIREPROOF_FALLBACK.contains(k),
                    "{k:?} missing from skills::FIREPROOF_FALLBACK — keep it in sync"
                );
            }
        }
    }
}
