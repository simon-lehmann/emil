//! Block → drop-item map, parsed from the server's own loot tables.
//!
//! `scripts/extract_mc_data.py` dumps `data/minecraft/loot_table/blocks/*.json`
//! out of the server jar into `data/mc/loot_tables.json`; `init` loads it at
//! startup. It answers exactly one question: *when Emil breaks block X with an
//! ordinary unenchanted tool, which items land in the inventory?*
//!
//! It exists because the mine sweep used to report progress as a whole-
//! inventory delta (`inv_total(after) - inv_total(before)`), so breaking one
//! spruce log that also shed two sticks reported "got 3". The model was told it
//! had three logs when it had one, moved on to crafting, and every later call
//! failed with "not enough / you don't have any" — the errors that dominated
//! every bench error table were rational responses to false feedback
//! (calibration 2026-07-25). A naive fix — count stacks of the block's own name
//! — is wrong just as often, because the drop is frequently a *different* item:
//! Stone→Cobblestone, IronOre→RawIron, GrassBlock→Dirt. Only the server's loot
//! tables know the mapping, so that is where it comes from.
//!
//! Emil has no enchantments and the body never equips shears, so entries gated
//! behind Silk Touch or shears are dropped: `Stone` yields `cobblestone`, not
//! `stone`; `OakLeaves` yields `oak_sapling`/`stick`/`apple`, not the leaf
//! block. Chance-gated entries (flint from gravel, saplings from leaves) are
//! kept — the set is "what could arrive", which is the right basis for a
//! counter that must not miss a real drop.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::Value;

/// Load counters for the startup log line.
#[derive(Debug, Default)]
pub struct LoadStats {
    pub version: String,
    /// `blocks/*` tables parsed.
    pub blocks: usize,
    /// Of those, tables that yield nothing to an unenchanted tool (ice, most
    /// glass, spawners) — a real answer, not a parse failure.
    pub no_drop: usize,
}

static DROPS: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();

/// Drops for a block, keyed by azalea's snake_case name (`fold_name` form).
/// `None` means "no loot table for this block" — the caller must fall back
/// rather than assume nothing drops.
pub fn drops_for(block_snake: &str) -> Option<&'static [String]> {
    DROPS.get()?.get(block_snake).map(Vec::as_slice)
}

/// Parse the dump at `path` and install the map. Call once, before the brain
/// starts. On error the caller logs and the sweep falls back to the (lossy)
/// whole-inventory delta.
pub fn init(path: &str) -> Result<LoadStats, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (map, stats) = parse(&raw)?;
    DROPS
        .set(map)
        .map_err(|_| "drop table already installed".to_string())?;
    Ok(stats)
}

fn parse(raw: &str) -> Result<(HashMap<String, Vec<String>>, LoadStats), String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("bad JSON: {e}"))?;
    let tables = v["loot_tables"].as_object().ok_or("no loot_tables object")?;
    let mut stats = LoadStats {
        version: v["version"].as_str().unwrap_or("?").to_string(),
        ..Default::default()
    };
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for (key, table) in tables {
        let Some(block) = key.strip_prefix("blocks/") else {
            continue;
        };
        let mut out: Vec<String> = Vec::new();
        for pool in table["pools"].as_array().into_iter().flatten() {
            // A whole pool can be gated on the tool (the leaf-block pool).
            if tool_gated(pool.get("conditions")) {
                continue;
            }
            for entry in pool["entries"].as_array().into_iter().flatten() {
                walk(entry, &mut out);
            }
        }
        out.sort();
        out.dedup();
        stats.blocks += 1;
        if out.is_empty() {
            stats.no_drop += 1;
        }
        map.insert(block.to_string(), out);
    }
    if map.is_empty() {
        return Err("dump contains no blocks/* loot tables".into());
    }
    Ok((map, stats))
}

/// Collect the item names an entry can yield to an unenchanted, shears-less
/// break. Entry containers (`alternatives`, `group`, `sequence`) are recursed;
/// `tag`/`dynamic`/`loot_table` entries name no concrete item and are skipped.
fn walk(entry: &Value, out: &mut Vec<String>) {
    if tool_gated(entry.get("conditions")) {
        return;
    }
    match entry["type"].as_str().unwrap_or("") {
        "minecraft:item" => {
            if let Some(name) = entry["name"].as_str() {
                out.push(name.trim_start_matches("minecraft:").to_string());
            }
        }
        "minecraft:alternatives" | "minecraft:group" | "minecraft:sequence" => {
            for child in entry["children"].as_array().into_iter().flatten() {
                walk(child, out);
            }
        }
        _ => {}
    }
}

/// True when these conditions can only be satisfied by a tool Emil never
/// carries — Silk Touch or shears. `any_of`/`all_of` count only when *every*
/// term is such a check (leaves gate their block drop on
/// `any_of[shears, silk_touch]`); an `inverted` term is the no-tool branch and
/// is deliberately kept.
fn tool_gated(conditions: Option<&Value>) -> bool {
    let Some(conds) = conditions.and_then(Value::as_array) else {
        return false;
    };
    conds.iter().any(one_gated)
}

fn one_gated(cond: &Value) -> bool {
    match cond["condition"].as_str().unwrap_or("") {
        "minecraft:match_tool" => {
            let p = &cond["predicate"];
            let items = p["items"].to_string();
            let ench = p["predicates"]["minecraft:enchantments"].to_string();
            items.contains("shears") || ench.contains("silk_touch")
        }
        "minecraft:any_of" | "minecraft:all_of" => {
            let terms = cond["terms"].as_array();
            terms.is_some_and(|t| !t.is_empty() && t.iter().all(one_gated))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real() -> HashMap<String, Vec<String>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/loot_tables.json");
        let raw = std::fs::read_to_string(path).expect("data/mc/loot_tables.json missing");
        parse(&raw).unwrap().0
    }

    #[test]
    fn drop_is_the_item_not_the_block() {
        let m = real();
        // The whole point: the drop is frequently a different item.
        assert_eq!(m["stone"], vec!["cobblestone"]);
        assert_eq!(m["deepslate"], vec!["cobbled_deepslate"]);
        assert_eq!(m["iron_ore"], vec!["raw_iron"]);
        assert_eq!(m["grass_block"], vec!["dirt"]);
        assert_eq!(m["redstone_ore"], vec!["redstone"]);
        // …and just as often is not.
        assert_eq!(m["spruce_log"], vec!["spruce_log"]);
        assert_eq!(m["cobblestone"], vec!["cobblestone"]);
    }

    #[test]
    fn silk_and_shears_branches_are_dropped() {
        let m = real();
        // Silk-only self-drops must not appear: a pickaxe on stone never
        // yields `stone`, and counting it would resurrect the false "got N".
        assert!(!m["stone"].contains(&"stone".to_string()));
        // Leaves: the block itself is shears/silk-gated; the chance drops are
        // the honest answer for a bot that punches leaves.
        let leaves = &m["oak_leaves"];
        assert!(!leaves.contains(&"oak_leaves".to_string()));
        assert!(leaves.contains(&"oak_sapling".to_string()));
        assert!(leaves.contains(&"stick".to_string()));
        // Chance-gated alternatives are kept: gravel yields either.
        let gravel = &m["gravel"];
        assert!(gravel.contains(&"flint".to_string()) && gravel.contains(&"gravel".to_string()));
    }

    #[test]
    fn dump_covers_the_early_game_chain() {
        let m = real();
        assert!(m.len() > 900, "expected >900 block tables, got {}", m.len());
        for b in ["oak_log", "birch_log", "stone", "cobblestone", "coal_ore", "sand"] {
            assert!(!m[b].is_empty(), "{b} parsed as dropping nothing");
        }
    }
}
