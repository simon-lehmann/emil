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
    /// Tables left OUT of the map because an entry named something this parser
    /// cannot enumerate (a `tag` absent from the item-tag dump, `dynamic`
    /// block-entity payloads, nested `loot_table` refs). Those blocks answer
    /// `None` and the sweep falls back to the inventory delta — an incomplete
    /// allowlist would read as "drops nothing" and pin `got:0` onto real
    /// pickups forever.
    pub unresolved: usize,
}

static DROPS: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();

/// Drops for a block, keyed by azalea's snake_case name (`fold_name` form).
/// `None` means "no loot table for this block, or one whose drops could not be
/// fully enumerated" — the caller must fall back rather than assume nothing
/// drops. An empty slice is only ever the real "yields nothing" answer.
pub fn drops_for(block_snake: &str) -> Option<&'static [String]> {
    DROPS.get()?.get(block_snake).map(Vec::as_slice)
}

/// Parse the dump at `path` and install the map. Call once, before the brain
/// starts. On error the caller logs and the sweep falls back to the (lossy)
/// whole-inventory delta.
pub fn init(path: &str) -> Result<LoadStats, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (map, stats) = parse(&raw, &sibling_item_tags(path))?;
    DROPS
        .set(map)
        .map_err(|_| "drop table already installed".to_string())?;
    Ok(stats)
}

/// Item tags for resolving `minecraft:tag` loot entries, from the recipes dump
/// the same extractor writes beside the loot dump (`data/mc/recipes.json`).
/// Best-effort: with no dump, tag-entry tables become `None` (fallback), never
/// an empty allowlist.
fn sibling_item_tags(loot_path: &str) -> HashMap<String, Vec<String>> {
    let Some(dir) = std::path::Path::new(loot_path).parent() else {
        return HashMap::new();
    };
    match std::fs::read_to_string(dir.join("recipes.json")) {
        Ok(raw) => parse_item_tags(&raw),
        Err(_) => HashMap::new(),
    }
}

/// `{tag → [bare item ids]}` out of the recipes dump's `tags` object, nested
/// `#minecraft:x` refs resolved (same rules as `recipes.rs`).
fn parse_item_tags(raw: &str) -> HashMap<String, Vec<String>> {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return HashMap::new();
    };
    let Some(vals) = v["tags"].as_object() else {
        return HashMap::new();
    };
    fn resolve(name: &str, vals: &serde_json::Map<String, Value>, depth: usize, out: &mut Vec<String>) {
        if depth > 16 {
            return; // cyclic tag data — impossible in vanilla, stay safe
        }
        for e in vals.get(name).and_then(Value::as_array).into_iter().flatten() {
            match e.as_str() {
                Some(t) if t.starts_with('#') => resolve(bare(t), vals, depth + 1, out),
                Some(id) => out.push(bare(id).to_string()),
                None => {}
            }
        }
    }
    let mut map = HashMap::new();
    for name in vals.keys() {
        let mut out = vec![];
        resolve(name, vals, 0, &mut out);
        out.sort();
        out.dedup();
        map.insert(name.clone(), out);
    }
    map
}

/// `minecraft:oak_log` / `#minecraft:sherds` → bare name.
fn bare(id: &str) -> &str {
    id.trim_start_matches('#').trim_start_matches("minecraft:")
}

fn parse(
    raw: &str,
    item_tags: &HashMap<String, Vec<String>>,
) -> Result<(HashMap<String, Vec<String>>, LoadStats), String> {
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
        let mut complete = true;
        for pool in table["pools"].as_array().into_iter().flatten() {
            // A whole pool can be gated on the tool (the leaf-block pool).
            if tool_gated(pool.get("conditions")) {
                continue;
            }
            for entry in pool["entries"].as_array().into_iter().flatten() {
                complete &= walk(entry, item_tags, &mut out);
            }
        }
        stats.blocks += 1;
        // A table with un-enumerable entries gets NO map entry: `drops_for`
        // answers `None` and the sweep counts by inventory delta instead.
        if !complete {
            stats.unresolved += 1;
            continue;
        }
        out.sort();
        out.dedup();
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
/// `tag` entries expand through the item-tag dump. Returns `false` when the
/// entry names something it cannot enumerate — an unresolvable `tag`,
/// `dynamic`, `loot_table`, or an unknown future type — in which case the
/// caller must discard the whole table rather than install a partial
/// allowlist.
fn walk(entry: &Value, item_tags: &HashMap<String, Vec<String>>, out: &mut Vec<String>) -> bool {
    if tool_gated(entry.get("conditions")) {
        // A branch Emil can never trigger: skipping it is a complete answer.
        return true;
    }
    match entry["type"].as_str().unwrap_or("") {
        "minecraft:item" => {
            if let Some(name) = entry["name"].as_str() {
                out.push(bare(name).to_string());
            }
            true
        }
        "minecraft:alternatives" | "minecraft:group" | "minecraft:sequence" => {
            let mut complete = true;
            for child in entry["children"].as_array().into_iter().flatten() {
                complete &= walk(child, item_tags, out);
            }
            complete
        }
        "minecraft:tag" => match entry["name"].as_str().map(bare).and_then(|n| item_tags.get(n)) {
            Some(members) if !members.is_empty() => {
                out.extend(members.iter().cloned());
                true
            }
            _ => false,
        },
        "minecraft:empty" => true,
        _ => false,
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
        parse(&raw, &sibling_item_tags(path)).unwrap().0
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

    /// C22: an entry the parser cannot enumerate (`tag` without a dump entry,
    /// `dynamic`, `loot_table`, unknown types) must remove the WHOLE table —
    /// `drops_for` then answers `None` and the sweep counts by inventory
    /// delta. A partial or empty allowlist reads as "drops nothing" and pinned
    /// `got:0` onto every real pickup.
    #[test]
    fn unresolvable_entries_yield_none_never_an_empty_allowlist() {
        let dump = r##"{
            "version": "test",
            "loot_tables": {
                "blocks/jukebox": {"pools": [{"entries": [
                    {"type": "minecraft:item", "name": "minecraft:jukebox"},
                    {"type": "minecraft:tag", "name": "minecraft:sherds", "expand": true}
                ]}]},
                "blocks/decorated_pot": {"pools": [{"entries": [
                    {"type": "minecraft:alternatives", "children": [
                        {"type": "minecraft:dynamic", "name": "minecraft:sherds"},
                        {"type": "minecraft:item", "name": "minecraft:decorated_pot"}
                    ]}
                ]}]},
                "blocks/plain": {"pools": [{"entries": [
                    {"type": "minecraft:item", "name": "minecraft:cobblestone"}
                ]}]}
            }
        }"##;
        // With the tag resolvable, the allowlist carries the real members: a
        // tag-dropping block reports real pickups.
        let tags = HashMap::from([(
            "sherds".to_string(),
            vec!["angler_pottery_sherd".to_string(), "brick".to_string()],
        )]);
        let (m, stats) = parse(dump, &tags).unwrap();
        let jukebox = &m["jukebox"];
        assert!(jukebox.contains(&"jukebox".to_string()));
        assert!(jukebox.contains(&"angler_pottery_sherd".to_string()));
        // `dynamic` is never enumerable: no entry, not an empty one.
        assert!(!m.contains_key("decorated_pot"));
        assert_eq!(stats.unresolved, 1);
        assert_eq!(m["plain"], vec!["cobblestone"]);

        // Without the tag dump the jukebox table is incomplete too — dropped
        // whole, never installed as the partial ["jukebox"].
        let (m, stats) = parse(dump, &HashMap::new()).unwrap();
        assert!(!m.contains_key("jukebox"));
        assert_eq!(stats.unresolved, 2);
        assert!(m.values().all(|v| v.iter().all(|i| !i.is_empty())));
    }

    /// The one un-enumerable table in the committed dump: decorated_pot's
    /// `dynamic` sherds. It must be absent (→ inventory-delta fallback), and
    /// nested item-tag refs must resolve through the sibling recipes dump.
    #[test]
    fn real_dump_excludes_the_dynamic_pot_and_keeps_everything_else() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/loot_tables.json");
        let raw = std::fs::read_to_string(path).expect("data/mc/loot_tables.json missing");
        let (m, stats) = parse(&raw, &sibling_item_tags(path)).unwrap();
        assert!(!m.contains_key("decorated_pot"), "dynamic sherds are not enumerable");
        assert_eq!(stats.unresolved, 1, "only the pot is expected unresolved: {stats:?}");
        // The sibling item-tag dump parses and resolves nested refs.
        let tags = sibling_item_tags(path);
        assert!(!tags.is_empty(), "data/mc/recipes.json tags missing");
        assert!(tags["logs"].contains(&"oak_log".to_string()));
    }
}
