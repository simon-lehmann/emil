//! Block tag families, parsed from the server's own tag data.
//!
//! `scripts/extract_mc_data.py` dumps `data/minecraft/tags/block/**.json` out of
//! the server jar into `data/mc/block_tags.json`; `init` loads it at startup.
//! It answers one question for `controls.rs`: *which family does this block
//! belong to?* — which is what decides what a right-click can do to it
//! (`doors`/`trapdoors`/`buttons`/`fence_gates` are activatable, `dirt` is
//! tillable, `crops` are fertilizable, `cauldrons` hold fluid).
//!
//! It exists because the alternative is a hand-kept list of block names per
//! interaction, which is the same failure shape as the old noun-catalogue tool
//! surface: it grows with the game and rots on every server upgrade
//! (CONTROLS_OVERHAUL.md §1a). A tag dump moves with the server instead.
//!
//! What is deliberately NOT here: whether a block opens a *screen*. That is a
//! code-level property in vanilla (`MenuProvider`), carried by no datapack tag,
//! so `controls::opens_a_screen` keeps its own short list and says so.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::OnceLock;

use azalea::registry::builtin::BlockKind;
use serde_json::Value;

/// Load counters for the startup log line.
#[derive(Debug, Default)]
pub struct LoadStats {
    pub version: String,
    /// Tags parsed (including the `mineable/*` subdir ones).
    pub tags: usize,
    /// Tag members dropped because the id is unknown to the pinned azalea rev.
    pub unknown_blocks: usize,
}

static TAGS: OnceLock<HashMap<String, Vec<BlockKind>>> = OnceLock::new();

/// Members of one tag, by its bare dump key (`"doors"`, `"mineable/pickaxe"`).
/// `None` means the tag is absent — no dump loaded, or a server version that
/// doesn't ship it. Callers must treat that as "unknown", never as "empty".
pub fn members(tag: &str) -> Option<&'static [BlockKind]> {
    TAGS.get()?.get(tag).map(Vec::as_slice)
}

/// Whether `kind` is in `tag`. `false` when the tag is unknown, so a missing
/// dump degrades to "this block affords nothing special" rather than to a
/// confident wrong answer.
pub fn has(tag: &str, kind: BlockKind) -> bool {
    members(tag).is_some_and(|m| m.contains(&kind))
}

/// Whether any tag data is loaded at all — the honest input to a startup
/// warning, since every `has` call answers `false` without it.
pub fn loaded() -> bool {
    TAGS.get().is_some()
}

/// Parse the dump at `path` and install the families. Call once, before the
/// brain starts.
pub fn init(path: &str) -> Result<LoadStats, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (map, stats) = parse(&raw)?;
    TAGS.set(map).map_err(|_| "block tags already installed".to_string())?;
    Ok(stats)
}

fn parse(raw: &str) -> Result<(HashMap<String, Vec<BlockKind>>, LoadStats), String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("bad JSON: {e}"))?;
    let tag_values = v["tags"].as_object().ok_or("no tags object")?;
    let mut stats = LoadStats {
        version: v["version"].as_str().unwrap_or("?").to_string(),
        ..Default::default()
    };
    let mut done: HashMap<String, Vec<BlockKind>> = HashMap::new();
    for name in tag_values.keys() {
        resolve(name, tag_values, &mut done, &mut stats.unknown_blocks, 0);
    }
    if done.is_empty() {
        return Err("dump contains no block tags".into());
    }
    stats.tags = done.len();
    Ok((done, stats))
}

/// Resolve one tag to its member kinds, following nested `#minecraft:x` refs.
/// Depth-guarded (vanilla data is acyclic; a hand-edited datapack may not be)
/// and memoized, so the whole dump resolves in one pass over the keys.
fn resolve(
    name: &str,
    tag_values: &serde_json::Map<String, Value>,
    done: &mut HashMap<String, Vec<BlockKind>>,
    unknown: &mut usize,
    depth: usize,
) -> Vec<BlockKind> {
    if let Some(v) = done.get(name) {
        return v.clone();
    }
    if depth > 16 {
        return vec![];
    }
    let mut out: Vec<BlockKind> = vec![];
    for entry in tag_values.get(name).and_then(|v| v.as_array()).into_iter().flatten() {
        // A member may be a bare id, a `#tag` ref, or an object form
        // ({"id": …, "required": false}) — vanilla uses all three.
        let id = match entry {
            Value::String(s) => Some(s.as_str()),
            Value::Object(o) => o.get("id").and_then(Value::as_str),
            _ => None,
        };
        let Some(id) = id else { continue };
        let bare = id.trim_start_matches('#').trim_start_matches("minecraft:");
        if id.starts_with('#') {
            out.extend(resolve(bare, tag_values, done, unknown, depth + 1));
        } else if let Ok(k) = BlockKind::from_str(bare) {
            out.push(k);
        } else {
            *unknown += 1;
        }
    }
    out.sort_by_key(|k| format!("{k:?}"));
    out.dedup();
    done.insert(name.to_string(), out.clone());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real() -> HashMap<String, Vec<BlockKind>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/block_tags.json");
        let raw = std::fs::read_to_string(path).expect("data/mc/block_tags.json missing");
        parse(&raw).unwrap().0
    }

    #[test]
    fn interaction_families_come_from_the_dump() {
        let m = real();
        // The families `use {intent}` decides affordances from. Every one of
        // these was a candidate for a hand-kept list.
        assert!(m["doors"].contains(&BlockKind::OakDoor));
        assert!(m["trapdoors"].contains(&BlockKind::OakTrapdoor));
        assert!(m["buttons"].contains(&BlockKind::StoneButton));
        assert!(m["fence_gates"].contains(&BlockKind::OakFenceGate));
        assert!(m["beds"].contains(&BlockKind::RedBed));
        assert!(m["crops"].contains(&BlockKind::Wheat));
        assert!(m["dirt"].contains(&BlockKind::Dirt) && m["dirt"].contains(&BlockKind::CoarseDirt));
        assert!(m["cauldrons"].contains(&BlockKind::WaterCauldron));
    }

    #[test]
    fn nested_tag_refs_resolve() {
        let m = real();
        // `mineable/axe` is mostly `#minecraft:logs`/`#minecraft:planks` refs —
        // if refs didn't resolve this family would be a fraction of its size.
        let axe = &m["mineable/axe"];
        assert!(axe.contains(&BlockKind::OakLog), "logs ref did not resolve");
        assert!(axe.contains(&BlockKind::BirchPlanks), "planks ref did not resolve");
        assert!(axe.len() > 200, "mineable/axe resolved to only {} members", axe.len());
        // The tier families the hit pre-check reasons about.
        assert!(m["needs_stone_tool"].contains(&BlockKind::IronOre));
        assert!(m["needs_iron_tool"].contains(&BlockKind::DiamondOre));
        assert!(m["needs_diamond_tool"].contains(&BlockKind::Obsidian));
        // `incorrect_for_stone_tool` is nothing BUT refs.
        let inc = &m["incorrect_for_stone_tool"];
        assert!(inc.contains(&BlockKind::DiamondOre) && inc.contains(&BlockKind::Obsidian));
    }

    #[test]
    fn a_missing_tag_is_unknown_not_empty() {
        // `has` degrades to false, and `members` distinguishes the two cases —
        // the difference between "this block affords nothing" and "we can't say".
        let m = real();
        assert!(m.get("no_such_tag").is_none());
        assert!(members("no_such_tag").is_none() || !has("no_such_tag", BlockKind::Stone));
    }
}
