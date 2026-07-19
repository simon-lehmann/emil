//! Dump the pinned azalea rev's item/block/entity registries as one JSON
//! object on stdout: `{"items":[...],"blocks":[...],"entities":[...]}`, each
//! entry the bare snake_case id (`minecraft:` prefix stripped).
//!
//! The iteration mirrors `skills.rs::enumerate` (a bin target can't reach that
//! `pub(crate)` fn): registry ids are contiguous `0..=max` (the derive macro
//! sets `protocol_id = index`), so `from_u32` returns `None` exactly past the
//! last variant — break at the first gap. `Display` yields the resource
//! location (`minecraft:oak_log`), so every name here is the id `FromStr`
//! round-trips, drift-free against the pinned rev.

use azalea::registry::Registry;
use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
use serde_json::json;

/// Every variant of an azalea registry enum as its bare snake_case id.
fn enumerate<R: Registry + std::fmt::Display>() -> Vec<String> {
    let mut names = Vec::new();
    let mut id = 0u32;
    while let Some(v) = R::from_u32(id) {
        let full = format!("{v}");
        names.push(full.strip_prefix("minecraft:").unwrap_or(full.as_str()).to_string());
        id += 1;
    }
    names
}

fn main() {
    let out = json!({
        "items": enumerate::<ItemKind>(),
        "blocks": enumerate::<BlockKind>(),
        "entities": enumerate::<EntityKind>(),
    });
    println!("{out}");
}
