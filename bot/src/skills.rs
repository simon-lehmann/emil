use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use std::str::FromStr;

use async_trait::async_trait;
use azalea::registry::Registry;
use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
use azalea::{BlockPos, Client, Vec3};
use lc_core::{MemoryWriter, NewMemory, Tool, ToolCx, ToolResult, ToolSpec};
use serde_json::{Value, json};

use crate::activity;
use crate::types::{
    Activity, ChestPhase, CraftPhase, EatPhase, EquipPhase, InteractPhase, MinePhase, PlacePhase,
    Shared, Station, UseItemPhase, UsePhase,
};

/// Everything a skill needs to act on the world. Instant skills (chat, wait)
/// run inline; anything that touches the world installs a tick-driven Activity
/// and awaits its outcome — the brain task never touches the ECS (cross-task
/// ECS locking deadlocks the client).
#[derive(Clone)]
pub struct SkillCx {
    pub bot: Client,
    pub shared: Shared,
    pub log: Arc<crate::episode::EpisodeLog>,
}

/// Fold the model-facing PascalCase item/block name (the `{:?}` Debug string it
/// reads in `holding`/`inventory`/`nearby_blocks`) to the snake_case form
/// azalea's `FromStr` expects, e.g. `OakLog` → `oak_log`. Idempotent on names
/// already in snake_case, so matching is effectively case-insensitive.
pub(crate) fn fold_name(s: &str) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i != 0 && !out.ends_with('_') {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// Canonicalize a model-typed item/block name to azalea's snake_case identifier
/// form, tolerating the spacing/hyphen drift a small model produces. Like
/// `fold_name` it inserts word breaks at PascalCase boundaries and lowercases,
/// but it also collapses any run of space/`-`/`_` to a single `_` and trims
/// stray edge underscores, so `canon("Grass Block") == "grass_block"` (where
/// `fold_name` yields the un-parseable `"grass _block"`). Idempotent on names
/// already in snake_case. `fold_name` is left untouched — equip/place_block and
/// activity.rs:330 depend on its exact behavior.
pub(crate) fn canon(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c == ' ' || c == '-' || c == '_' {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else if c.is_ascii_uppercase() {
            if !out.is_empty() && !out.ends_with('_') {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out.trim_matches('_').to_string()
}

/// Enumerate every variant of an azalea registry enum as its bare snake_case id
/// (the `minecraft:` prefix stripped). Registry ids are contiguous `0..=max`
/// (the derive macro sets `protocol_id = index`), so `from_u32` returns `None`
/// exactly past the last variant — break at the first gap. Every name yielded is
/// one `from_str` round-trips, so this is a drift-free candidate set for fuzzy
/// matching (no dependency on data/ingest/item_names.json, which can diverge
/// from the pinned azalea rev).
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

/// Cached snake_case candidate list for every `ItemKind`. Built once.
fn item_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(enumerate::<ItemKind>)
}

/// Cached snake_case candidate list for every `BlockKind`. Built once.
fn block_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(enumerate::<BlockKind>)
}

/// A registry enum the name-normalizer can repair against: exact parse plus the
/// cached candidate list. One impl per registry lets `resolve_name` serve both
/// `craft` (ItemKind) and `mine_block` (BlockKind) from one code path.
pub(crate) trait Named: Copy + std::fmt::Debug {
    /// Exact parse of an already-canonicalized snake_case id.
    fn parse(snake: &str) -> Option<Self>;
    /// The cached snake_case candidate list, for fuzzy matching.
    fn names() -> &'static [String];
}

impl Named for ItemKind {
    fn parse(snake: &str) -> Option<Self> {
        ItemKind::from_str(snake).ok()
    }
    fn names() -> &'static [String] {
        item_names()
    }
}

impl Named for BlockKind {
    fn parse(snake: &str) -> Option<Self> {
        BlockKind::from_str(snake).ok()
    }
    fn names() -> &'static [String] {
        block_names()
    }
}

/// Which repair layer turned the model's raw name into a registry hit. `None`
/// in `NameHit::Kind` means the input was already canonical (PascalCase Debug
/// form or exact snake_case) — nothing to log.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum RepairKind {
    /// case/space/hyphen drift collapsed by `canon` ("Grass Block" → GrassBlock)
    Normalized,
    /// singular⇄plural morphology (OakPlank → OakPlanks)
    Plural,
    /// hand-curated alias table (WheatCrop → Wheat)
    Alias,
    /// unique edit-distance-1 typo (Cobblstone → Cobblestone)
    Edit1,
}

impl RepairKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            RepairKind::Normalized => "normalized",
            RepairKind::Plural => "plural",
            RepairKind::Alias => "alias",
            RepairKind::Edit1 => "edit1",
        }
    }
}

/// Outcome of resolving a model-typed name against a registry: a confident hit
/// (with the repair layer that produced it, if any), an actionable suggestion,
/// or an outright miss. Callers keep their own miss wording while sharing the
/// repair logic.
pub(crate) enum NameHit<K> {
    Kind(K, Option<RepairKind>),
    DidYouMean(String),
    Miss,
}

/// Stale/wrong-word fixups fuzzy matching can't bridge — the model's MC
/// knowledge predates some block renames. Keys are canonical snake_case; each
/// value must itself parse. Consulted after morphology, before edit-distance.
/// Hand-curated drift fixups, not derived from any data dump — revisit this
/// list by hand on every server/version upgrade (new renames need new pairs;
/// old ones may stop parsing and start silently no-op'ing).
const ALIASES: &[(&str, &str)] = &[("wheat_crop", "wheat")];

/// Repair a model-typed item/block name into a registry variant, layered
/// cheapest-first so a canonical call never scans the enum:
///   1. exact parse of `canon(input)` (rescues correct/case/spacing-drifted calls);
///   2. singular⇄plural morphology, guarded by parse so it can only ever return
///      a name that actually exists (`OakPlank` → `OakPlanks`);
///   3. a hand-checked alias table for stale names (`WheatCrop` → `Wheat`);
///   4. bounded edit-distance: a unique ≤1-edit typo auto-corrects, a near miss
///      within a small cap becomes a suggestion, anything looser is a miss.
/// Pure — no ECS, no shared locks beyond the one-shot name-cache init — so it can
/// never hang the turn or the tick thread.
pub(crate) fn resolve_name<K: Named>(input: &str) -> NameHit<K> {
    let base = canon(input);
    if let Some(k) = K::parse(&base) {
        // Canonical already if the model typed the Debug form (OakLog) or the
        // exact snake id (oak_log); anything else (spacing/hyphens/mixed case)
        // was drift worth logging.
        let repair = if input == base || input == format!("{k:?}") {
            None
        } else {
            Some(RepairKind::Normalized)
        };
        return NameHit::Kind(k, repair);
    }
    // Morphology: add or strip a single trailing `s`, accepting only a form that
    // parses — this can never invent a name.
    if let Some(k) = K::parse(&format!("{base}s")) {
        return NameHit::Kind(k, Some(RepairKind::Plural));
    }
    if let Some(singular) = base.strip_suffix('s') {
        if let Some(k) = K::parse(singular) {
            return NameHit::Kind(k, Some(RepairKind::Plural));
        }
        // -es plurals ("torches" → "torch"): only after plain -s missed, and
        // still parse-guarded so it can never invent a name.
        if let Some(singular) = singular.strip_suffix('e') {
            if let Some(k) = K::parse(singular) {
                return NameHit::Kind(k, Some(RepairKind::Plural));
            }
        }
    }
    // Stale/wrong-word aliases fuzzy can't reach.
    for &(from, to) in ALIASES {
        if base == from {
            if let Some(k) = K::parse(to) {
                return NameHit::Kind(k, Some(RepairKind::Alias));
            }
        }
    }
    // Bounded edit-distance fallback over the cached candidate set. A UNIQUE
    // one-edit typo auto-applies: at distance 1 with no tie the intended name is
    // near-certain, the tool result notes the interpretation, and the repair row
    // feeds the flywheel so the crutch trains away. The hazard (a real MC concept
    // one edit from a different registry entry, e.g. mine_block "Coal" → "Coral")
    // is contained by the note + the model's next-round correction; if flywheel
    // stats show edit1 repairs correlating with errored follow-ups, demote this
    // back to a suggestion. Ties and distance ≥ 2 stay suggestions — the model
    // remains the decider.
    let cap = base.len().div_ceil(4).max(2);
    match nearest(&base, K::names(), cap) {
        Some((name, d, unique)) => match K::parse(name) {
            Some(k) if d == 1 && unique => NameHit::Kind(k, Some(RepairKind::Edit1)),
            Some(k) => NameHit::DidYouMean(format!("{k:?}")),
            None => NameHit::Miss,
        },
        None => NameHit::Miss,
    }
}

/// Nearest candidate to `target` within `cap` edits: returns the best candidate
/// name, its distance, and whether it is *uniquely* closest (no other candidate
/// ties). Only candidates within `cap` are considered; `None` means nothing is
/// close. A length pre-filter and a tightening early-exit band keep the scan
/// sub-millisecond over the ~1.5k short registry names, even on the miss path.
fn nearest<'a>(target: &str, cands: &'a [String], cap: usize) -> Option<(&'a str, usize, bool)> {
    let tlen = target.len();
    let mut best: Option<&'a str> = None;
    let mut best_d = cap + 1; // only distances ≤ cap are of interest
    let mut ties = 0usize;
    for c in cands {
        let limit = best_d.min(cap);
        // Edit distance ≥ |len difference|, so a length gap over `limit` can't win.
        if c.len().abs_diff(tlen) > limit {
            continue;
        }
        let d = levenshtein(target, c, limit);
        if d < best_d {
            best_d = d;
            best = Some(c.as_str());
            ties = 1;
        } else if d == best_d {
            ties += 1;
        }
    }
    best.map(|name| (name, best_d, ties == 1))
}

/// Levenshtein edit distance between `a` and `b`, capped: if the true distance
/// exceeds `limit` the result may be any value `> limit` (the row DP exits
/// early), so callers must read a result `> limit` as "farther than limit".
/// Two rolling rows over the ASCII bytes of the canonical (snake_case) names.
fn levenshtein(a: &str, b: &str, limit: usize) -> usize {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let m = b.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        let mut row_min = cur[0];
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            row_min = row_min.min(cur[j]);
        }
        if row_min > limit {
            return limit + 1;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m]
}

/// One crafting/smelting recipe. The live table is loaded at startup from the
/// server's own datapack dump (`bot/src/recipes.rs` ← `data/mc/recipes.json`,
/// extracted by `scripts/extract_mc_data.py`), so crafting matches the exact
/// server version Emil plays on. `fallback_recipes()` below is the curated
/// emergency set, used only when the dump is missing. `pattern` is the exact
/// grid layout so shaped recipes (pickaxe, torch, shield) place ingredients in
/// the right cells: 4 cells row-major for a 2×2 grid, 9 cells for a 3×3, and a
/// single `[Some(input)]` for a smelt (fuel is auto-picked, not in the pattern).
pub(crate) struct Recipe {
    pub output: ItemKind,
    /// How many `output` items one batch produces.
    pub yield_: u32,
    pub station: Station,
    pub pattern: Vec<Option<Ingredient>>,
}

/// One pattern cell: any listed kind satisfies it — vanilla tag ingredients
/// (`#minecraft:planks` in the stick recipe) become the tag's member set.
/// `label` is the message-facing name: the tag's bare name with spaces for tag
/// cells ("planks"), the item's Debug name for single-kind cells.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Ingredient {
    pub any: Vec<ItemKind>,
    pub label: String,
}

impl Ingredient {
    pub fn one(k: ItemKind) -> Self {
        Self { any: vec![k], label: format!("{k:?}") }
    }
    pub fn tagged(tag: &str, any: Vec<ItemKind>) -> Self {
        Self { any, label: tag.replace('_', " ") }
    }
    pub fn matches(&self, k: ItemKind) -> bool {
        self.any.contains(&k)
    }
}

impl Recipe {
    /// Per-batch ingredient totals `(ingredient, count)`, folded from the pattern.
    pub fn ingredients(&self) -> Vec<(Ingredient, u32)> {
        let mut v: Vec<(Ingredient, u32)> = Vec::new();
        for cell in self.pattern.iter().flatten() {
            if let Some(e) = v.iter_mut().find(|(i, _)| i == cell) {
                e.1 += 1;
            } else {
                v.push((cell.clone(), 1));
            }
        }
        v
    }
}

// Shorthand for readable pattern literals.
use ItemKind as I;

/// log/stem → its planks (species-exact, as in vanilla) and the planks yield.
/// Drives the fallback planks recipes always, and the `is_planks`/`is_log`
/// families only when the server tag dump (`recipes::init` →
/// `install_wood_tags`) hasn't installed the real `#minecraft:logs`/
/// `#minecraft:planks` membership — i.e. the dump is missing. Keep this list
/// in sync with vanilla species by hand; it's the emergency fallback, not the
/// source of truth.
const LOG_TO_PLANKS: &[(ItemKind, ItemKind, u32)] = &[
    (I::OakLog, I::OakPlanks, 4),
    (I::SpruceLog, I::SprucePlanks, 4),
    (I::BirchLog, I::BirchPlanks, 4),
    (I::JungleLog, I::JunglePlanks, 4),
    (I::AcaciaLog, I::AcaciaPlanks, 4),
    (I::DarkOakLog, I::DarkOakPlanks, 4),
    (I::MangroveLog, I::MangrovePlanks, 4),
    (I::CherryLog, I::CherryPlanks, 4),
    (I::PaleOakLog, I::PaleOakPlanks, 4),
    (I::CrimsonStem, I::CrimsonPlanks, 4),
    (I::WarpedStem, I::WarpedPlanks, 4),
    (I::BambooBlock, I::BambooPlanks, 2),
];

/// Wood-species slabs (`#minecraft:wooden_slabs`) — burn as furnace fuel like
/// their species' planks. Static fallback list (mirrors `LOG_TO_PLANKS`'
/// species plus bamboo/cherry, which the dump's tag also carries), used only
/// when `install_wood_tags` hasn't installed the real tag membership.
const WOODEN_SLABS_FALLBACK: &[ItemKind] = &[
    I::OakSlab,
    I::SpruceSlab,
    I::BirchSlab,
    I::JungleSlab,
    I::AcaciaSlab,
    I::DarkOakSlab,
    I::MangroveSlab,
    I::CherrySlab,
    I::PaleOakSlab,
    I::CrimsonSlab,
    I::WarpedSlab,
    I::BambooSlab,
];

/// Fireproof nether-wood items (`#minecraft:non_flammable_wood`, restricted to
/// the kinds that can appear in a fuel family): none of these burn in a
/// furnace. Static fallback list, used only when the dump's own
/// `non_flammable_wood` tag wasn't installed. Must cover EVERY nether member
/// of the log/planks/slab families above — including stripped and hyphae
/// forms, which the server's `#minecraft:logs` tag carries (the 2026-07-21
/// tag-driven `is_log` widened the family; this exclusion list must stay as
/// wide).
pub(crate) const FIREPROOF_FALLBACK: &[ItemKind] = &[
    I::CrimsonStem,
    I::StrippedCrimsonStem,
    I::CrimsonHyphae,
    I::StrippedCrimsonHyphae,
    I::WarpedStem,
    I::StrippedWarpedStem,
    I::WarpedHyphae,
    I::StrippedWarpedHyphae,
    I::CrimsonPlanks,
    I::WarpedPlanks,
    I::CrimsonSlab,
    I::WarpedSlab,
];

/// Tag-derived wood families, installed once at startup from the server's own
/// `#minecraft:logs`/`#minecraft:planks`/`#minecraft:wooden_slabs`/
/// `#minecraft:non_flammable_wood` dump (`recipes::init`).
/// `is_planks`/`is_log`/`is_wooden_slab`/`is_fireproof_wood` fall back to the
/// hand-authored statics above when nothing was installed (dump missing).
pub(crate) struct WoodTags {
    pub logs: Vec<ItemKind>,
    pub planks: Vec<ItemKind>,
    pub slabs: Vec<ItemKind>,
    pub fireproof: Vec<ItemKind>,
}

static WOOD_TAGS: OnceLock<WoodTags> = OnceLock::new();

/// Install the tag-derived wood families. First call wins, mirroring
/// `install_recipes`; returns false if something already installed (should
/// not happen — `recipes::init` calls this once, before the brain starts).
///
/// Per-family fallback: any EMPTY family in the dump (truncated extraction,
/// datapack-stripped tag) is replaced with the hand-authored static before
/// installing. Installing an empty list wholesale would make the matching
/// `is_*` predicate false for every item — silently killing wood-family fuel
/// matching — while the startup log claims the fallback serves (it couldn't:
/// `wood_tags()` is `get_or_init`, so a successful `set` forecloses the
/// fallback closure forever).
pub(crate) fn install_wood_tags(mut tags: WoodTags) -> bool {
    let fb = fallback_wood_tags();
    if tags.logs.is_empty() {
        tags.logs = fb.logs;
    }
    if tags.planks.is_empty() {
        tags.planks = fb.planks;
    }
    if tags.slabs.is_empty() {
        tags.slabs = fb.slabs;
    }
    if tags.fireproof.is_empty() {
        tags.fireproof = fb.fireproof;
    }
    WOOD_TAGS.set(tags).is_ok()
}

/// The hand-authored emergency families (dump missing or a family empty).
fn fallback_wood_tags() -> WoodTags {
    WoodTags {
        logs: LOG_TO_PLANKS.iter().map(|&(l, _, _)| l).collect(),
        planks: LOG_TO_PLANKS.iter().map(|&(_, p, _)| p).collect(),
        slabs: WOODEN_SLABS_FALLBACK.to_vec(),
        fireproof: FIREPROOF_FALLBACK.to_vec(),
    }
}

fn wood_tags() -> &'static WoodTags {
    WOOD_TAGS.get_or_init(fallback_wood_tags)
}

/// Any plank species (the `#minecraft:planks` family).
pub(crate) fn is_planks(k: ItemKind) -> bool {
    wood_tags().planks.contains(&k)
}

/// Any log/stem species (the `#minecraft:logs` family — includes stripped and
/// `_wood`/`_hyphae` forms when the tag dump is installed; the static
/// fallback only knows the bare log/stem).
pub(crate) fn is_log(k: ItemKind) -> bool {
    wood_tags().logs.contains(&k)
}

/// Any wood-species slab (the `#minecraft:wooden_slabs` family).
fn is_wooden_slab(k: ItemKind) -> bool {
    wood_tags().slabs.contains(&k)
}

/// `bamboo_block`/`stripped_bamboo_block` burn like planks but live in their
/// own `#minecraft:bamboo_blocks` tag, not `#minecraft:logs` — called out
/// separately so fuel matching still covers them once `is_log` switches to
/// the real (bamboo-free) server tag.
fn is_bamboo_block(k: ItemKind) -> bool {
    matches!(k, I::BambooBlock | I::StrippedBambooBlock)
}

/// Wooden tools/weapons — last-resort fuel (burns like one plank), no
/// covering vanilla tag at all. Kept as its own family purely so
/// `fuel_matches` can equate the wanted/held tool kinds.
fn is_wooden_tool(k: ItemKind) -> bool {
    matches!(
        k,
        I::WoodenSword | I::WoodenPickaxe | I::WoodenAxe | I::WoodenShovel | I::WoodenHoe
    )
}

/// Whether inventory item `have` satisfies fuel-priority entry `want`: each
/// priority entry stands for its whole family — minus the nether woods (logs,
/// planks, *and* slabs, in every stripped/hyphae form), which are fireproof
/// and don't burn in a furnace. The exclusion comes from the server's own
/// `#minecraft:non_flammable_wood` tag when the dump is installed (the same
/// source that widens `is_log` to stripped/hyphae forms), or the static
/// `FIREPROOF_FALLBACK` otherwise — the two sources can't drift apart.
pub(crate) fn fuel_matches(want: ItemKind, have: ItemKind) -> bool {
    let fireproof = wood_tags().fireproof.contains(&have);
    want == have
        || (!fireproof
            && ((is_planks(want) && is_planks(have))
                || (is_log(want) && is_log(have))
                || (is_wooden_slab(want) && is_wooden_slab(have))
                || (is_bamboo_block(want) && is_bamboo_block(have))
                || (is_wooden_tool(want) && is_wooden_tool(have))))
}

/// Fuel priority for smelting, best-first. Coal/charcoal/dried kelp
/// block/blaze rod are singleton picks; the wood-family entries are
/// representatives — `fuel_matches` expands each to its whole
/// species/family. Burn *durations* aren't in the server-jar dump (no
/// recipe or tag carries them, only crafting/smelting inputs), so this order
/// is a hand-authored best-to-worst preference, not measured from data —
/// re-check it by hand if vanilla changes fuel values.
pub(crate) const FUEL_PRIORITY: &[ItemKind] = &[
    ItemKind::Coal,
    ItemKind::Charcoal,
    ItemKind::DriedKelpBlock,
    ItemKind::BlazeRod,
    // 80 smelts — the best common fuel, but bulkier than loose coal, so it
    // ranks below the granular singletons and above burning wood stock.
    ItemKind::CoalBlock,
    ItemKind::OakPlanks,
    ItemKind::OakLog,
    ItemKind::OakSlab,
    ItemKind::BambooBlock,
    ItemKind::Stick,
    ItemKind::LavaBucket,
    ItemKind::WoodenPickaxe,
    ItemKind::WoodenAxe,
    ItemKind::WoodenShovel,
    ItemKind::WoodenHoe,
    ItemKind::WoodenSword,
];

/// The recipe table. Installed once at startup from the server's datapack dump
/// (`recipes::init`); anything running without an install — tests, or a
/// missing dump — sees the curated fallback.
static TABLE: std::sync::OnceLock<Vec<Recipe>> = std::sync::OnceLock::new();

/// Set once, at startup, if `data/mc/recipes.json` failed to load — main.rs
/// logs a `tracing::error!` and calls `mark_fallback_recipes_active`. The
/// `craft` tool then appends a visible warning to every result it returns, so
/// the old failure mode (dump silently missing, stale oak-only table serving
/// unnoticed) can never happen again quietly.
static FALLBACK_RECIPES_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn mark_fallback_recipes_active() {
    FALLBACK_RECIPES_ACTIVE.store(true, Ordering::SeqCst);
}

pub(crate) fn fallback_recipes_active() -> bool {
    FALLBACK_RECIPES_ACTIVE.load(Ordering::SeqCst)
}

/// Install the startup-loaded table. First call wins; returns false if a table
/// was already in place (the fallback got queried first — should not happen in
/// the bot, which installs before the brain starts).
pub(crate) fn install_recipes(recipes: Vec<Recipe>) -> bool {
    TABLE.set(recipes).is_ok()
}

fn table() -> &'static [Recipe] {
    TABLE.get_or_init(fallback_recipes)
}

/// First recipe producing `item` (existence check / primary shortage report).
pub(crate) fn recipe_for(item: ItemKind) -> Option<&'static Recipe> {
    table().iter().find(|r| r.output == item)
}

/// Every recipe producing `item`, grid recipes before smelts — the craft
/// planner takes the first satisfiable grid recipe and falls back to the
/// furnace path (an output like IronIngot has both nugget-craft and smelt).
pub(crate) fn recipes_for(item: ItemKind) -> Vec<&'static Recipe> {
    let mut v: Vec<&'static Recipe> = table().iter().filter(|r| r.output == item).collect();
    v.sort_by_key(|r| r.station == Station::Furnace);
    v
}

/// Plan the sub-crafts that turn the current inventory into `wanted`×`target`,
/// walking the loaded (dump-derived) recipe graph — the in-game recipe book's
/// auto-fill, as a body skill. Judgment stays with the model: the chain only
/// CONVERTS what is already held (logs→planks→sticks→…); it never gathers.
///
/// Post-order: `out` receives `(kind, count)` crafts to execute before the
/// caller's own craft of `target`; `inv` is debited/credited as the virtual
/// plan progresses. `Err` = no path (a base ingredient is truly missing) —
/// callers fall back to the single-craft path and its teaching error.
pub(crate) fn plan_craft_chain(
    target: ItemKind,
    wanted: u32,
    inv: &mut std::collections::HashMap<ItemKind, u32>,
    depth: usize,
    out: &mut Vec<(ItemKind, u32)>,
) -> Result<(), String> {
    if depth > 4 {
        return Err("recipe chain too deep".into());
    }
    let recipe = recipes_for(target)
        .into_iter()
        // The chain drives grid recipes only — a furnace sub-step (smelt time,
        // fuel) is a real activity the model should own, not a silent detour.
        .find(|r| r.station != Station::Furnace)
        .ok_or_else(|| format!("no grid recipe for {target:?}"))?;
    let batches = wanted.div_ceil(recipe.yield_);
    for (ing, per) in recipe.ingredients() {
        let mut need = per * batches;
        // Consume what's already held (any member of a tag family counts).
        for k in &ing.any {
            if need == 0 {
                break;
            }
            if let Some(have) = inv.get_mut(k) {
                let take = need.min(*have);
                *have -= take;
                need -= take;
            }
        }
        if need == 0 {
            continue;
        }
        // Craft the deficit: first family member with a satisfiable chain wins
        // (tried against clones so a dead end doesn't corrupt the real plan).
        let mut made = false;
        for k in &ing.any {
            let mut inv2 = inv.clone();
            let mut out2 = out.clone();
            if plan_craft_chain(*k, need, &mut inv2, depth + 1, &mut out2).is_ok() {
                // The recursion credited its full batch yield; this cell now
                // CONSUMES `need` of it (without this debit, sub-craft output
                // double-counts and the plan under-buys logs).
                let have = inv2.entry(*k).or_insert(0);
                *have = have.saturating_sub(need);
                *inv = inv2;
                *out = out2;
                made = true;
                break;
            }
        }
        if !made {
            return Err(format!("no way to make {} from what you hold", ing.label));
        }
    }
    let produced = batches * recipe.yield_;
    *inv.entry(target).or_insert(0) += produced;
    out.push((target, wanted));
    Ok(())
}

/// Logs needed to reach "crafting table + wooden pickaxe" from bare hands —
/// derived by probing the chain planner against the loaded recipe table, so a
/// server-version recipe change moves the number instead of rotting a literal.
pub(crate) fn logs_for_wood_stage() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        for n in 1..=8u32 {
            let mut inv = std::collections::HashMap::from([(ItemKind::OakLog, n)]);
            let mut steps = vec![];
            if plan_craft_chain(ItemKind::CraftingTable, 1, &mut inv, 0, &mut steps).is_ok()
                && plan_craft_chain(ItemKind::WoodenPickaxe, 1, &mut inv, 0, &mut steps).is_ok()
            {
                return n;
            }
        }
        3
    })
}

/// Cobblestone needed for "furnace + stone pickaxe" (sticks assumed on hand) —
/// same dump-derived probe as `logs_for_wood_stage`.
pub(crate) fn cobble_for_stone_stage() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        for n in 1..=16u32 {
            let mut inv = std::collections::HashMap::from([
                (ItemKind::Cobblestone, n),
                (ItemKind::Stick, 8),
            ]);
            let mut steps = vec![];
            if plan_craft_chain(ItemKind::Furnace, 1, &mut inv, 0, &mut steps).is_ok()
                && plan_craft_chain(ItemKind::StonePickaxe, 1, &mut inv, 0, &mut steps).is_ok()
            {
                return n;
            }
        }
        11
    })
}

/// Snapshot inventory (`Debug`-name strings) → kind-keyed counts for the chain
/// planner. Unknown names (shouldn't happen) are skipped.
pub(crate) fn inv_by_kind(inv: &[(String, i32)]) -> std::collections::HashMap<ItemKind, u32> {
    let mut m = std::collections::HashMap::new();
    for (name, n) in inv {
        if *n > 0 {
            if let Ok(k) = ItemKind::from_str(&fold_name(name)) {
                *m.entry(k).or_insert(0) += *n as u32;
            }
        }
    }
    m
}

/// Curated emergency fallback — the load-bearing beat-the-game set, used ONLY
/// when `data/mc/recipes.json` is missing (the loader logs a warning). The
/// real table comes from the server's own data; keep this list short.
pub(crate) fn fallback_recipes() -> Vec<Recipe> {
    use Station::{Furnace as F, Inventory2x2 as S2, Table3x3 as S3};
    let o = |k: ItemKind| Some(Ingredient::one(k));
    let p = || {
        Some(Ingredient::tagged(
            "planks",
            LOG_TO_PLANKS.iter().map(|&(_, p, _)| p).collect(),
        ))
    };
    let n = || None;
    let r = |output, yield_, station, pattern| Recipe { output, yield_, station, pattern };
    let mut v = vec![
        // --- 2×2 (player inventory grid, no station) ---
        r(I::Stick, 4, S2, vec![p(), n(), p(), n()]),
        r(I::CraftingTable, 1, S2, vec![p(), p(), p(), p()]),
        r(I::Torch, 4, S2, vec![o(I::Coal), n(), o(I::Stick), n()]),
        // --- 3×3 (crafting table) ---
        r(I::Furnace, 1, S3, vec![
            o(I::Cobblestone), o(I::Cobblestone), o(I::Cobblestone),
            o(I::Cobblestone), n(),               o(I::Cobblestone),
            o(I::Cobblestone), o(I::Cobblestone), o(I::Cobblestone)]),
        r(I::Chest, 1, S3, vec![
            p(), p(), p(),
            p(), n(), p(),
            p(), p(), p()]),
        r(I::Bread, 1, S3, vec![
            n(), n(), n(),
            o(I::Wheat), o(I::Wheat), o(I::Wheat),
            n(), n(), n()]),
        r(I::Shield, 1, S3, vec![
            p(), o(I::IronIngot), p(),
            p(), p(),             p(),
            n(), p(),             n()]),
        // pickaxes: 3 heads across the top, 2 sticks down the middle
        r(I::WoodenPickaxe, 1, S3, vec![
            p(), p(), p(),
            n(), o(I::Stick), n(),
            n(), o(I::Stick), n()]),
        r(I::StonePickaxe, 1, S3, vec![
            o(I::Cobblestone), o(I::Cobblestone), o(I::Cobblestone),
            n(), o(I::Stick), n(),
            n(), o(I::Stick), n()]),
        r(I::IronPickaxe, 1, S3, vec![
            o(I::IronIngot), o(I::IronIngot), o(I::IronIngot),
            n(), o(I::Stick), n(),
            n(), o(I::Stick), n()]),
        // axes: 2×2 head block (top-left) + 2 sticks down the middle
        r(I::WoodenAxe, 1, S3, vec![
            p(), p(), n(),
            p(), o(I::Stick), n(),
            n(), o(I::Stick), n()]),
        r(I::StoneAxe, 1, S3, vec![
            o(I::Cobblestone), o(I::Cobblestone), n(),
            o(I::Cobblestone), o(I::Stick), n(),
            n(), o(I::Stick), n()]),
        r(I::IronAxe, 1, S3, vec![
            o(I::IronIngot), o(I::IronIngot), n(),
            o(I::IronIngot), o(I::Stick), n(),
            n(), o(I::Stick), n()]),
        // swords: 2 heads stacked over a stick, middle column
        r(I::WoodenSword, 1, S3, vec![
            n(), p(), n(),
            n(), p(), n(),
            n(), o(I::Stick), n()]),
        r(I::StoneSword, 1, S3, vec![
            n(), o(I::Cobblestone), n(),
            n(), o(I::Cobblestone), n(),
            n(), o(I::Stick), n()]),
        r(I::IronSword, 1, S3, vec![
            n(), o(I::IronIngot), n(),
            n(), o(I::IronIngot), n(),
            n(), o(I::Stick), n()]),
        // --- smelting (furnace) ---
        r(I::IronIngot, 1, F, vec![o(I::RawIron)]),
        r(I::CookedBeef, 1, F, vec![o(I::Beef)]),
        r(I::CookedPorkchop, 1, F, vec![o(I::Porkchop)]),
    ];
    // Planks: one entry per wood species (species-exact — a birch log makes
    // birch planks, live regression 2026-07-21).
    for &(log, planks, yield_) in LOG_TO_PLANKS {
        v.push(r(planks, yield_, S2, vec![o(log), n(), n(), n()]));
    }
    v
}

impl SkillCx {
    /// Resolve a model-typed item/block name through `resolve_name`, logging
    /// every non-exact outcome as a `repair` episode row. On an auto-applied
    /// repair (anything beyond bare normalization) also returns a note for the
    /// tool result, so the model sees the canonical name it should have used.
    /// Suggestion/miss outcomes are logged with `applied:false`; the caller
    /// keeps its own error wording.
    pub(crate) fn resolve_logged<K: Named>(&self, tool: &str, raw: &str) -> (NameHit<K>, Option<String>) {
        let hit = resolve_name::<K>(raw);
        match &hit {
            NameHit::Kind(k, Some(repair)) => {
                let canonical = format!("{k:?}");
                self.log.repair(tool, raw, Some(&canonical), repair.as_str(), true);
                let note = if *repair == RepairKind::Normalized {
                    None // pure case/spacing drift; the name the model meant
                } else {
                    Some(format!("(interpreted '{raw}' as {canonical})"))
                };
                (hit, note)
            }
            NameHit::Kind(_, None) => (hit, None),
            NameHit::DidYouMean(n) => {
                let n = n.clone();
                self.log.repair(tool, raw, Some(&n), "suggested", false);
                (hit, None)
            }
            NameHit::Miss => {
                self.log.repair(tool, raw, None, "miss", false);
                (hit, None)
            }
        }
    }

    /// Awaited body actions that may involve a SHORT walk (place/use/chest):
    /// still block the turn for their real result. Long movement goes through
    /// `enqueue_body` instead (Phase 6: movement yields the turn).
    async fn run_activity(&self, kind: Activity) -> ToolResult {
        let rx = activity::install(&self.shared, kind);
        Self::await_outcome(rx).await
    }

    /// Enqueue an async body action and return the immediate ack (Phase 6).
    /// The real outcome arrives later as a `BodyDone` wake event; the ack tells
    /// the model the plan is accepted, not that anything happened yet.
    fn enqueue_body(&self, kind: Activity, tool: &'static str, label: String) -> ToolResult {
        match activity::enqueue(&self.shared, kind, tool, label.clone()) {
            Ok(activity::Ack::Queued(0)) => ToolResult::ok(format!(
                "queued: {label} — starting now; you'll wake when the plan finishes \
                 or something happens. Queue it ONCE: re-issuing it next turn restarts \
                 it from scratch. You can keep talking or end the turn."
            )),
            Ok(activity::Ack::Queued(n)) => {
                ToolResult::ok(format!("queued: {label} (step {} of the plan)", n + 1))
            }
            Ok(activity::Ack::AlreadyRunning(secs)) => ToolResult::ok(format!(
                "already doing that: {label} ({secs}s in) — it continues; end your turn \
                 and you'll wake when it finishes"
            )),
            Ok(activity::Ack::AlreadyQueued) => ToolResult::ok(format!(
                "already queued: {label} — no need to repeat it; end your turn"
            )),
            Err(e) => ToolResult::err(e),
        }
    }

    /// Like `run_activity` but for non-movement body actions (eat/craft/equip):
    /// never gated by nor charged against the movement budget.
    async fn run_action(&self, kind: Activity) -> ToolResult {
        let rx = activity::install_action(&self.shared, kind);
        Self::await_outcome(rx).await
    }

    async fn await_outcome(
        rx: tokio::sync::oneshot::Receiver<(String, bool)>,
    ) -> ToolResult {
        match rx.await {
            Ok((msg, false)) => ToolResult::ok(msg),
            Ok((msg, true)) => ToolResult::err(msg),
            Err(_) => ToolResult::err("activity was dropped"),
        }
    }
}

/// Distance-scaled `goto` timeout: ~1.5 s/block plus 15 s slack, floored at
/// 10 s and capped at `cap_s`. Unknown distance (no snapshot position yet)
/// falls back to the cap so we never under-budget a blind walk.
fn goto_timeout_s(dist: Option<f64>, cap_s: u64) -> u64 {
    match dist {
        Some(d) => (((d * 1.5 + 15.0).max(10.0)).ceil() as u64).min(cap_s),
        None => cap_s,
    }
}

/// The NPC's full action vocabulary, as lc-core tools for the agent loop.
/// `writer` is the diary's write side, wired into the `remember` tool.
/// World-acting tools are wrapped in the identical-failure circuit breaker
/// (`Shared::check_call_blocked`); the reflective/verbal ones (chat, set_plan,
/// remember, wait) stay unguarded — repeating those is cheap and sometimes
/// exactly right.
pub fn all(cx: &SkillCx, writer: Arc<dyn MemoryWriter>) -> Vec<Box<dyn Tool>> {
    let g = |t: Box<dyn Tool>| -> Box<dyn Tool> { Box::new(Guarded { inner: t, shared: cx.shared.clone() }) };
    vec![
        Box::new(Chat(cx.clone())),
        g(Box::new(HuntPlayer(cx.clone()))),
        g(Box::new(HuntMob(cx.clone()))),
        g(Box::new(Goto(cx.clone()))),
        g(Box::new(FollowPlayer(cx.clone()))),
        Box::new(Wait(cx.clone())),
        g(Box::new(MineBlock(cx.clone()))),
        g(Box::new(Eat(cx.clone()))),
        g(Box::new(Craft(cx.clone()))),
        g(Box::new(Smelt(cx.clone()))),
        g(Box::new(Equip(cx.clone()))),
        g(Box::new(PlaceBlock(cx.clone()))),
        g(Box::new(PillarUp(cx.clone()))),
        g(Box::new(UseBlock(cx.clone()))),
        g(Box::new(UseChest(cx.clone()))),
        g(Box::new(DropItem(cx.clone()))),
        g(Box::new(UseItem(cx.clone()))),
        g(Box::new(UseItemOnBlock(cx.clone()))),
        g(Box::new(UseItemOnEntity(cx.clone()))),
        g(Box::new(InteractEntity(cx.clone()))),
        Box::new(Remember(writer)),
        Box::new(SetPlan(cx.clone())),
        Box::new(PlanStepDone(cx.clone())),
        Box::new(EndTurn),
    ]
}

/// Circuit-breaker wrapper: refuses an exact (tool, args) call that has
/// already failed ≥3 times with the bot's position and inventory unchanged
/// since the last failure, instead of executing it again. The safe-turn plan
/// escalation can't fire during unsafe (night/combat) turns — this breaker is
/// what stops a 485-call identical-failure loop at the source (live, 2026-07-22).
struct Guarded {
    inner: Box<dyn Tool>,
    shared: Shared,
}

#[async_trait]
impl Tool for Guarded {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    async fn run(&self, input: Value, cx: &ToolCx) -> ToolResult {
        let name = self.inner.spec().name;
        if let Some(msg) = self.shared.check_call_blocked(&name, &input) {
            return ToolResult::err(msg);
        }
        if let Some(msg) = self.shared.check_error_blocked(&name, &input) {
            return ToolResult::err(msg);
        }
        let res = self.inner.run(input.clone(), cx).await;
        self.shared.note_call_outcome(&name, &input, &res.content, res.is_error);
        res
    }
}

struct SetPlan(SkillCx);

#[async_trait]
impl Tool for SetPlan {
    fn spec(&self) -> ToolSpec {
        spec(
            "set_plan",
            "Replace your standing plan: a short numbered todo list (≤10 lines) of concrete next \
             steps toward your current goal. It appears in every observation — keep it current: \
             rewrite when a step completes, priorities shift, or the plan runs dry.",
            json!({"type":"object","properties":{
                "plan":{"type":"string","description":"the full new plan, numbered lines"}
            },"required":["plan"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let plan = input["plan"].as_str().unwrap_or_default().trim();
        if plan.is_empty() {
            return ToolResult::err("give the new plan text");
        }
        let plan = unescape_plan(plan);
        // Executable-first-step lint: with a completely empty inventory, a
        // plan whose step 1 is a possession verb (craft/smelt/place/equip)
        // is guaranteed dead on arrival — and it then drives act turns into
        // the missing-materials error loop AND pulls later-stage docs into
        // recall. Bounce it with the concrete alternative instead of storing
        // it (bench-20260723-160952: 'craft sticks' as step 1 while owning
        // nothing, with a mineable SpruceLog 2 m away).
        {
            let inv_empty = {
                let snap = self.0.shared.snapshot.lock();
                snap.inventory.iter().all(|(_, n)| *n <= 0)
            };
            let step1 = plan
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .to_lowercase();
            let possessive = ["craft", "smelt", "place", "equip"]
                .iter()
                .any(|v| step1.contains(v));
            let gathers = ["mine", "punch", "chop", "gather", "collect", "goto", "walk", "find", "explore"]
                .iter()
                .any(|v| step1.contains(v));
            if inv_empty && possessive && !gathers {
                return ToolResult::err(
                    "plan rejected: step 1 needs items and you own NOTHING yet. A plan must \
                     start with something you can do right now — gather what you can see \
                     (mine_block a visible block; check nearby_blocks and progression), \
                     then build from it. Rewrite with the gathering step first",
                );
            }
        }
        // A plan longer than ~1200 chars stops being a todo list and starts
        // being a context tax on every future turn.
        let plan: String = plan.chars().take(1200).collect();
        if plan == self.0.shared.plan() {
            return ToolResult::ok(
                "plan unchanged — it's already set; work on the next step instead",
            );
        }
        let pos = {
            let snap = self.0.shared.snapshot.lock();
            snap.pos.map(|p| {
                let b = azalea::BlockPos::from(p);
                (b.x, b.y, b.z)
            })
        };
        self.0.shared.set_plan(&plan, pos);
        ToolResult::ok("plan updated")
    }
}

/// Check off one numbered plan step — progress without the token cost of a
/// full `set_plan` rewrite (at multi-minute turn latency the model rationally
/// skipped rewrites, so the plan drifted and finished steps were re-executed).
struct PlanStepDone(SkillCx);

#[async_trait]
impl Tool for PlanStepDone {
    fn spec(&self) -> ToolSpec {
        spec(
            "plan_step_done",
            "Mark ONE numbered step of your standing plan as done. Much cheaper than rewriting \
             the whole plan with set_plan — use it the moment a step completes. The next open \
             step shows as [next] in your observation.",
            json!({"type":"object","properties":{
                "step":{"type":"integer","description":"the step number to check off"}
            },"required":["step"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let Some(step) = input["step"].as_u64().and_then(|s| u32::try_from(s).ok()) else {
            return ToolResult::err("give the step number to check off, e.g. {\"step\": 2}");
        };
        match self.0.shared.mark_plan_step_done(step) {
            Ok(Some(next)) => ToolResult::ok(format!("step {step} done — next: {next}")),
            Ok(None) => ToolResult::ok(format!(
                "step {step} done — that was the last one; set a new plan with set_plan"
            )),
            Err(e) => ToolResult::err(e),
        }
    }
}

/// Collapse literal backslash-escape runs into the characters they mean.
/// The model sometimes writes "\n" as literal backslash-n inside the plan
/// string; the stored plan then shows the backslashes in the observation, the
/// next rewrite re-escapes them, and the plan snowballs (16 backslashes deep
/// by live 2026-07-23, blowing the arg budget → "set_plan truncated" errors).
/// Any run of backslashes followed by 'n' becomes one newline; runs before
/// '"' or '\\' collapse to the bare character.
fn unescape_plan(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        while chars.peek() == Some(&'\\') {
            chars.next();
        }
        match chars.peek() {
            Some('n') => {
                chars.next();
                out.push('\n');
            }
            Some(&q @ ('"' | '\'')) => {
                chars.next();
                out.push(q);
            }
            // Lone backslash run before anything else: keep a single one.
            _ => out.push('\\'),
        }
    }
    out
}

/// Explicit turn terminator. Under tool_choice:"required" the model can never
/// emit the tool-free response that used to end a turn — this is its named
/// replacement (lc-agent's terminal_tool). Also ends the empty-response retry
/// dance: "nothing to do" is now a samplable, first-class action.
struct EndTurn;

#[async_trait]
impl Tool for EndTurn {
    fn spec(&self) -> ToolSpec {
        spec(
            "end_turn",
            "Nothing more to do right now — end your turn. Queued body work (walking, mining) keeps running; you wake on its result, on any event, or after ~45s anyway.",
            json!({"type":"object","properties":{}}),
        )
    }

    async fn run(&self, _input: Value, _cx: &ToolCx) -> ToolResult {
        ToolResult::ok("turn ended")
    }
}

fn spec(name: &str, description: &str, parameters: Value) -> ToolSpec {
    ToolSpec { name: name.into(), description: description.into(), parameters }
}

/// Append an auto-repair note ("(interpreted 'X' as Y)") to a finished tool
/// result — success or error, the model should always learn the canonical name.
fn with_note(mut res: ToolResult, note: Option<String>) -> ToolResult {
    if let Some(n) = note {
        if res.content.is_empty() {
            res.content = n;
        } else {
            res.content = format!("{} {n}", res.content);
        }
    }
    res
}

struct Chat(SkillCx);

#[async_trait]
impl Tool for Chat {
    fn spec(&self) -> ToolSpec {
        spec(
            "chat",
            "Say something in game chat. Short, casual player-style messages.",
            json!({"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let msg = input["message"].as_str().unwrap_or_default();
        if msg.is_empty() {
            return ToolResult::err("empty message");
        }
        if self.0.shared.is_repeat_chat(msg) {
            return ToolResult::err(
                "not sent — that's nearly identical to something you just said. \
                 Don't repeat yourself; stay quiet or go act on your plan instead.",
            );
        }
        self.0.bot.chat(msg);
        ToolResult::ok("said it")
    }
}

struct HuntPlayer(SkillCx);

#[async_trait]
impl Tool for HuntPlayer {
    fn spec(&self) -> ToolSpec {
        spec(
            "hunt_player",
            "Hunt a player: chase them and attack until they die, they escape, or you are in danger. Reports the outcome.",
            json!({"type":"object","properties":{"name":{"type":"string","description":"exact player username"}},"required":["name"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let target = input["name"].as_str().unwrap_or_default().to_string();
        if target.is_empty() {
            return ToolResult::err("missing player name");
        }
        let label = format!("hunting player {target}");
        self.0.enqueue_body(
            Activity::Hunt {
                target,
                last_seen: Instant::now(),
                last_goto: None,
                swings: 0,
            },
            "hunt_player",
            label,
        )
    }
}

struct HuntMob(SkillCx);

#[async_trait]
impl Tool for HuntMob {
    fn spec(&self) -> ToolSpec {
        spec(
            "hunt_mob",
            "Fight the nearest mob of a kind: chase and attack until it dies, escapes, or you are endangered. Picks up drops in reach and reports them.",
            json!({"type":"object","properties":{
                "kind":{"type":"string","description":"mob kind, e.g. Blaze, Enderman, Zombie"},
                "radius":{"type":"integer","minimum":1,"maximum":32,"description":"search radius, default 16"}
            },"required":["kind"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let kind = input["kind"].as_str().unwrap_or_default();
        if kind.is_empty() {
            return ToolResult::err("name a mob kind to hunt, e.g. Blaze or Zombie");
        }
        let radius = input["radius"].as_i64().unwrap_or(16).clamp(1, 32);
        let folded = fold_name(kind);
        // Target selection on the snapshot (the tick thread owns the ECS): the
        // nearest live mob of the kind within radius. `monsters` is sorted
        // nearest-first, so the first match is the nearest.
        let target = {
            let snap = self.0.shared.snapshot.lock();
            snap.monsters
                .iter()
                .find(|m| fold_name(&format!("{:?}", m.kind)) == folded && m.dist.round() as i64 <= radius)
                .map(|m| (m.entity, format!("{:?}", m.kind)))
        };
        let Some((entity, kind_display)) = target else {
            // Echo the canonical PascalCase kind name (the Debug form the model
            // was taught), falling back to the raw input if it doesn't resolve.
            let kind_label = EntityKind::from_str(&folded)
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|_| kind.to_string());
            // Cite the observation's own evidence: a model hunting phantom
            // threats (hunt_mob Zombie ×3 in broad daylight, live 2026-07-22)
            // needs the rule, not just the miss.
            let (no_hostiles, is_day) = {
                let snap = self.0.shared.snapshot.lock();
                (
                    snap.monsters.is_empty(),
                    snap.day_time.is_some_and(|t| (t % 24000) < 12000),
                )
            };
            let cite = if no_hostiles && is_day {
                " — your observation lists no hostile mobs, and it's day: hostiles don't spawn in daylight"
            } else if no_hostiles {
                " — your observation lists no hostile mobs at all right now"
            } else {
                ""
            };
            return ToolResult::err(format!(
                "no {kind_label} in sight within {radius} blocks{cite} — move or look around"
            ));
        };
        let label = format!("hunting the {kind_display}");
        self.0.enqueue_body(
            Activity::HuntMob {
                target: entity,
                kind_display,
                last_seen: Instant::now(),
                last_goto: None,
                swings: 0,
                last_dist: f64::MAX,
                last_pos: None,
                inv_before: None,
                kill_at: None,
            },
            "hunt_mob",
            label,
        )
    }
}

struct Goto(SkillCx);

#[async_trait]
impl Tool for Goto {
    fn spec(&self) -> ToolSpec {
        spec(
            "goto",
            "Walk to block coordinates (pathfinds around obstacles and cliffs). One call is \
             enough: the walk continues after your turn ends and you wake on arrival — do NOT \
             re-issue it while body.doing already shows the walk (that restarts it from \
             scratch). Only reaches places you could walk to; a spot inside the ground is \
             mine_block territory.",
            json!({"type":"object","properties":{
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
                "allow_break":{"type":"boolean","description":"may break blocks in the way (default true)"}
            },"required":["x","y","z"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let (x, y, z) = (
            input["x"].as_i64().unwrap_or(0) as f64,
            input["y"].as_i64().unwrap_or(64) as f64,
            input["z"].as_i64().unwrap_or(0) as f64,
        );
        // Default true (azalea already digs by default); the arg only lets the
        // model opt out. Absent in old traces ⇒ preserves today's behavior.
        let allow_break = input["allow_break"].as_bool().unwrap_or(true);
        let pos = Vec3::new(x + 0.5, y, z + 0.5);
        // Scale the timeout to the straight-line distance so short hops fail
        // fast and only long treks get the full headroom.
        let dist = self.0.shared.snapshot.lock().pos.map(|p| p.distance_to(pos));
        // Already standing on/next to the target block: a queued walk would
        // report "arrived" having done nothing — say so now and save the turn.
        // Threshold is ~one block: a 2-block sidestep is a legitimate
        // repositioning move (line of sight past an edge), not a no-op.
        if dist.is_some_and(|d| d <= 1.2) {
            return ToolResult::ok(format!(
                "you're already at ({}, {}, {}) — no walk needed (reach is ~4.5m; act directly)",
                x as i64, y as i64, z as i64
            ));
        }
        // Same destination already walking/queued: re-issuing restarts the
        // pathfinder from scratch — the observed back-and-forth oscillation
        // that never arrives (live, 2026-07-22). Acknowledge and keep walking.
        let already_going = {
            let same = |p: &Vec3| p.distance_to(pos) <= 1.5;
            let slot = self.0.shared.activity.lock();
            let running = slot.as_ref().is_some_and(|run| {
                run.from_queue.is_some()
                    && matches!(&run.kind, Activity::Goto { pos: p, .. } if same(p))
            });
            running
                || self.0.shared.body_queue.lock().iter().any(
                    |b| matches!(&b.kind, Activity::Goto { pos: p, .. } if same(p)),
                )
        };
        if already_going {
            return ToolResult::ok(format!(
                "already walking to ({}, {}, {}) — the walk is in progress; end your turn \
                 and you'll wake when it finishes",
                x as i64, y as i64, z as i64
            ));
        }
        let timeout_s = goto_timeout_s(dist, self.0.shared.goto_cap_s());
        let label = format!("walking to ({}, {}, {})", x as i64, y as i64, z as i64);
        // Short hops are precise repositioning (sidestep for line of sight, a
        // one-block ledge): path to the exact block. Long treks keep the loose
        // radius — "near there" is the intent and exact-block goals make the
        // pathfinder grind on cluttered terrain.
        let radius = if dist.is_some_and(|d| d < 6.0) { 0.5 } else { 2.0 };
        self.0.enqueue_body(
            Activity::Goto {
                pos,
                radius,
                started_nav: false,
                timeout_s,
                allow_break,
                saw_partial: false,
                progress: None,
            },
            "goto",
            label,
        )
    }
}

struct FollowPlayer(SkillCx);

#[async_trait]
impl Tool for FollowPlayer {
    fn spec(&self) -> ToolSpec {
        spec(
            "follow_player",
            "Walk to a player and stand near them (one-shot approach; call again to keep following).",
            json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let name = input["name"].as_str().unwrap_or_default();
        let target = {
            let snap = self.0.shared.snapshot.lock();
            snap.players.iter().find(|p| p.name == name).map(|p| p.pos)
        };
        let Some(pos) = target else {
            return ToolResult::err(format!("can't see any player named {name}"));
        };
        let label = format!("walking to {name}");
        self.0.enqueue_body(
            Activity::Goto {
                pos,
                radius: 2.5,
                started_nav: false,
                timeout_s: 30,
                allow_break: true,
                saw_partial: false,
                progress: None,
            },
            "follow_player",
            label,
        )
    }
}

struct Wait(SkillCx);

#[async_trait]
impl Tool for Wait {
    fn spec(&self) -> ToolSpec {
        spec(
            "wait",
            "Do nothing for up to N seconds (you wake early on any event). Use when there is nothing to do.",
            json!({"type":"object","properties":{"seconds":{"type":"integer","minimum":1,"maximum":60}},"required":["seconds"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let secs = input["seconds"].as_u64().unwrap_or(10).min(60);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(secs) {
            if self.0.shared.interrupt.load(Ordering::Relaxed)
                || self.0.shared.event_pending.load(Ordering::Relaxed)
            {
                return ToolResult::ok("wait cut short by an event");
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        ToolResult::ok("waited")
    }
}

struct MineBlock(SkillCx);

#[async_trait]
impl Tool for MineBlock {
    fn spec(&self) -> ToolSpec {
        spec(
            "mine_block",
            "Mine ONE block at exact x,y,z (best when you can see it in nearby_blocks), OR mine up to count blocks of a kind within radius (e.g. kind=OakLog, count=3). Give coordinates alone, or a kind with a count; count defaults to 1. Auto-picks the best tool in your hotbar and collects the drops. Reports what you actually got. One call is enough — the mining continues after your turn ends; wait for the result instead of re-issuing it.",
            json!({"type":"object","properties":{
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
                "kind":{"type":"string","description":"block kind, e.g. OakLog, Stone, IronOre"},
                "count":{"type":"integer","minimum":1,"maximum":16},
                "radius":{"type":"integer","minimum":1,"maximum":32,"description":"kind mode only, default 16"}
            }}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let has_xyz = input.get("x").is_some() && input.get("y").is_some() && input.get("z").is_some();
        let has_kind = input["kind"].as_str().is_some_and(|s| !s.is_empty());
        let has_count = input.get("count").is_some();

        // Sweep wall-clock cap from the goto ceiling — the body's own bound now
        // that the per-turn movement budget is gone (Phase 6).
        let cap_ms = self.0.shared.goto_cap_s().saturating_mul(1000);
        let mut repair_note: Option<String> = None;
        // Mode inference — a strict superset of the old two-branch guard. An
        // explicit `count` is a request for a QUANTITY of a kind, which only kind
        // mode delivers, so kind+count wins even when a stray coordinate rides
        // along (the model naming one visible OakLog's coords while asking for 8
        // must still mine 8, not silently mine the single block at that voxel).
        // Otherwise full coordinates are the most specific signal and mine the one
        // named block; a kind alone mines by kind with count defaulting to 1. The
        // old both/neither error only survives as the clearer true-neither message.
        let label;
        let kind_activity = if has_xyz && !(has_kind && has_count) {
            let (x, y, z) = (
                input["x"].as_i64().unwrap_or(0) as i32,
                input["y"].as_i64().unwrap_or(0) as i32,
                input["z"].as_i64().unwrap_or(0) as i32,
            );
            label = format!("mining the block at ({x}, {y}, {z})");
            // A kind riding along with exact coords is a claim about what's
            // there (usually a remembered fact) — carry it so the world can
            // confirm or refute it.
            let expect = input["kind"]
                .as_str()
                .filter(|s| !s.is_empty())
                .and_then(|k| BlockKind::from_str(&fold_name(k)).ok())
                .map(|k| format!("{k:?}"));
            Activity::Mine {
                expect,
                kind_display: String::new(),
                exact: true,
                targets: vec![BlockPos::new(x, y, z)],
                wanted: 1,
                mined: 0,
                radius: 0,
                got_before: None,
                dig_base: None,
                phase: MinePhase::Reach,
                started_nav: false,
                phase_start: Instant::now(),
                cap_ms,
            }
        } else if let Some(kind_str) = input["kind"].as_str().filter(|s| !s.is_empty()) {
            let (hit, note) = self.0.resolve_logged::<BlockKind>("mine_block", kind_str);
            let k = match hit {
                NameHit::Kind(k, _) => k,
                NameHit::DidYouMean(n) => {
                    return ToolResult::err(format!(
                        "don't recognize block kind '{kind_str}' — did you mean {n}?"
                    ));
                }
                NameHit::Miss => {
                    return ToolResult::err(format!(
                        "don't recognize block kind '{kind_str}' — copy an exact name like OakLog or Stone"
                    ));
                }
            };
            repair_note = note;
            let count = (input["count"].as_i64().unwrap_or(1).clamp(1, 16)) as usize;
            let radius = input["radius"].as_i64().unwrap_or(16).clamp(1, 32) as i32;
            label = format!("mining {count} {k:?}");
            Activity::Mine {
                expect: None,
                // Canonical PascalCase: activity.rs re-resolves this via
                // `fold_name` + `from_str`, so it must round-trip to `k`.
                kind_display: format!("{k:?}"),
                exact: false,
                targets: vec![],
                wanted: count,
                mined: 0,
                radius,
                got_before: None,
                dig_base: None,
                phase: MinePhase::Plan,
                started_nav: false,
                phase_start: Instant::now(),
                cap_ms,
            }
        } else {
            return ToolResult::err(
                "say which block: give x,y,z coordinates, or a kind like OakLog (I'll mine 1 by default; add count for more)",
            );
        };
        with_note(self.0.enqueue_body(kind_activity, "mine_block", label), repair_note)
    }
}

struct Eat(SkillCx);

#[async_trait]
impl Tool for Eat {
    fn spec(&self) -> ToolSpec {
        spec(
            "eat",
            "Eat food to restore hunger. Auto-picks the best food in your hotbar, or eats a specific one if you name it.",
            json!({"type":"object","properties":{"item":{"type":"string","description":"optional; a specific food, else auto-picks"}}}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let raw = input["item"].as_str().filter(|s| !s.is_empty());
        let mut note = None;
        let want = match raw {
            None => None,
            Some(raw) => {
                let (hit, n) = self.0.resolve_logged::<ItemKind>("eat", raw);
                note = n;
                match hit {
                    NameHit::Kind(k, _) => Some(format!("{k:?}")),
                    NameHit::DidYouMean(n) => {
                        return ToolResult::err(format!("unknown food '{raw}' — did you mean {n}?"));
                    }
                    NameHit::Miss => {
                        return ToolResult::err(format!("unknown food '{raw}'"));
                    }
                }
            }
        };
        let display = want.clone().unwrap_or_default();
        let res = self.0
            .run_action(Activity::Eat {
                want,
                display,
                phase: EatPhase::Select,
                hunger_before: 0,
                use_at: None,
            })
            .await;
        with_note(res, note)
    }
}

struct Craft(SkillCx);

#[async_trait]
impl Tool for Craft {
    fn spec(&self) -> ToolSpec {
        spec(
            "craft",
            "Make N of an item on the crafting grid (tools, planks, sticks, a furnace...) — uses a crafting table in reach when the recipe needs one. Furnace recipes (charcoal, ingots, cooked food) belong to smelt, though this tool forwards them.",
            json!({"type":"object","properties":{
                "item":{"type":"string","description":"output item, e.g. Stick, WoodenPickaxe, Furnace"},
                "count":{"type":"integer","minimum":1,"maximum":64}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, cx: &ToolCx) -> ToolResult {
        let res = self.run_inner(input, cx).await;
        // Every craft result — success, teaching error, or unknown-item miss —
        // carries this note while the dump is missing, so the old silent-stale-
        // recipe-table failure mode can never return unnoticed.
        if fallback_recipes_active() {
            with_note(
                res,
                Some("(using minimal fallback recipe table — server dump missing)".into()),
            )
        } else {
            res
        }
    }
}

impl Craft {
    async fn run_inner(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        craft_impl(&self.0, input, "craft").await
    }
}

/// The furnace verb the model keeps reaching for (unknown-tool 'smelt' +
/// "Charcoal must be smelted" errors, live 2026-07-23). Same planner as craft —
/// the recipe table routes by station — under the name that matches the
/// model's prior for the action.
struct Smelt(SkillCx);

#[async_trait]
impl Tool for Smelt {
    fn spec(&self) -> ToolSpec {
        spec(
            "smelt",
            "Smelt or cook N of an item in a furnace within reach: Charcoal from logs, IronIngot from RawIron, CookedBeef from Beef. Needs the furnace placed nearby and fuel (planks/sticks/coal) in your inventory. Call again to collect finished output.",
            json!({"type":"object","properties":{
                "item":{"type":"string","description":"the OUTPUT you want, e.g. Charcoal, IronIngot, CookedBeef"},
                "count":{"type":"integer","minimum":1,"maximum":64}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let res = craft_impl(&self.0, input, "smelt").await;
        if fallback_recipes_active() {
            with_note(res, Some("(using minimal fallback recipe table — server dump missing)".into()))
        } else {
            res
        }
    }
}

/// One craft as an Activity, station taken from the item's first recipe.
fn craft_activity(kind: ItemKind, wanted: u32, station: Station) -> Activity {
    Activity::Craft {
        output: kind,
        recipe_i: None,
        // Canonical name so downstream display/logging stays consistent
        // even when the model typed a singular/misspelled variant.
        output_display: format!("{kind:?}"),
        wanted,
        station,
        station_pos: None,
        made_before: None,
        collected_msg: None,
        phase: CraftPhase::Plan,
        opened: false,
        phase_start: Instant::now(),
        fill_i: 0,
        fill_b: 0,
    }
}

/// Try to place `station` (CraftingTable / Furnace) from the inventory onto a
/// free spot beside the bot's feet — chain-crafting it first if it's missing
/// but derivable. Returns the "placed your …" note on success; `None` means
/// the caller keeps its original teaching error.
async fn place_station_nearby(cx: &SkillCx, station: ItemKind) -> Option<String> {
    let inv = cx.shared.snapshot.lock().inventory.clone();
    let mut have = inv_by_kind(&inv);
    if have.get(&station).copied().unwrap_or(0) == 0 {
        // Not held — derivable from inventory? (table from planks/logs,
        // furnace from held cobblestone; the chain never gathers).
        let mut steps = vec![];
        plan_craft_chain(station, 1, &mut have.clone(), 0, &mut steps).ok()?;
        for (k, n) in steps {
            let st = recipes_for(k).into_iter().find(|r| r.station != Station::Furnace)?.station;
            let res = cx.run_action(craft_activity(k, n, st)).await;
            if res.is_error {
                return None;
            }
        }
    }
    let pos = cx.shared.snapshot.lock().pos?;
    let (bx, by, bz) = (pos.x.floor() as i32, pos.y.floor() as i32, pos.z.floor() as i32);
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)] {
        let target = BlockPos::new(bx + dx, by, bz + dz);
        let res = cx
            .run_activity(Activity::PlaceBlock {
                item: station,
                display: format!("{station:?}"),
                pillar: false,
                target,
                against: None,
                wanted: 1,
                placed: 0,
                base_foot: None,
                phase: PlacePhase::Plan,
                phase_start: Instant::now(),
                acted: false,
            })
            .await;
        if !res.is_error {
            return Some(format!(
                "(placed your {station:?} at ({},{},{}) first) ",
                target.x, target.y, target.z
            ));
        }
    }
    None
}

async fn craft_impl(cx: &SkillCx, input: Value, tool: &str) -> ToolResult {
    {
        let item = input["item"].as_str().unwrap_or_default();
        if item.is_empty() {
            return ToolResult::err("unknown item '' — check spelling/case (e.g. OakPlanks)");
        }
        // Resolve the model-facing name to an ItemKind through the shared
        // normalizer (the same path mine_block uses), then to a recipe.
        let (hit, note) = cx.resolve_logged::<ItemKind>(tool, item);
        let kind = match hit {
            NameHit::Kind(k, _) => k,
            NameHit::DidYouMean(n) => {
                return ToolResult::err(format!("unknown item '{item}' — did you mean {n}?"));
            }
            NameHit::Miss => {
                return ToolResult::err(format!(
                    "unknown item '{item}' — check spelling/case (e.g. OakPlanks)"
                ));
            }
        };
        let recipes = recipes_for(kind);
        let Some(recipe) = recipes.first() else {
            return ToolResult::err(format!("no recipe known for {kind:?}"));
        };
        let wanted = input["count"].as_i64().unwrap_or(1).clamp(1, 64) as u32;

        // Prerequisite chain (dump-derived; EMIL_CRAFT_CHAIN=0 disables): the
        // recipe book's auto-fill as a body skill. "craft WoodenPickaxe" with
        // only logs held runs logs→planks→sticks first and says so. The chain
        // only converts held items; a truly-missing base falls through to the
        // single-craft path and its teaching error.
        let mut chain_note = String::new();
        if std::env::var("EMIL_CRAFT_CHAIN").map(|v| v != "0").unwrap_or(true) {
            let inv = cx.shared.snapshot.lock().inventory.clone();
            let mut have = inv_by_kind(&inv);
            let mut steps = vec![];
            if plan_craft_chain(kind, wanted, &mut have, 0, &mut steps).is_ok() && steps.len() > 1 {
                let mut made: Vec<String> = vec![];
                for &(k, n) in steps.iter().take(steps.len() - 1) {
                    let Some(st) =
                        recipes_for(k).into_iter().find(|r| r.station != Station::Furnace).map(|r| r.station)
                    else {
                        break;
                    };
                    let res = cx.run_action(craft_activity(k, n, st)).await;
                    if res.is_error {
                        return with_note(
                            ToolResult::err(format!(
                                "(while auto-crafting the {k:?} this needs) {}",
                                res.content
                            )),
                            note,
                        );
                    }
                    made.push(format!("{n}x {k:?}"));
                }
                if !made.is_empty() {
                    chain_note = format!("(first crafted {}) ", made.join(", "));
                }
            }
        }

        let mut res = cx.run_action(craft_activity(kind, wanted, recipe.station)).await;
        // Station bootstrap: the craft is blocked only on a station that the
        // inventory (or the chain) can provide — place it beside us and retry
        // once. Mirrors what any player does; the model still chose the craft.
        if res.is_error {
            let station_item = if res.content.contains("needs a crafting table") {
                Some(ItemKind::CraftingTable)
            } else if res.content.contains("no furnace within reach") {
                Some(ItemKind::Furnace)
            } else {
                None
            };
            if let Some(si) = station_item {
                if let Some(pnote) = place_station_nearby(cx, si).await {
                    res = cx.run_action(craft_activity(kind, wanted, recipe.station)).await;
                    res.content = format!("{pnote}{}", res.content);
                }
            }
        }
        if !chain_note.is_empty() {
            res.content = format!("{chain_note}{}", res.content);
        }
        with_note(res, note)
    }
}

struct Equip(SkillCx);

#[async_trait]
impl Tool for Equip {
    fn spec(&self) -> ToolSpec {
        spec(
            "equip",
            "Equip an item: hold a tool/weapon/block, wear an armor piece, or hold a shield — resolved to the right slot automatically. With no item, auto-equips the best armor you have. Also how you move an item from your backpack into your hotbar.",
            json!({"type":"object","properties":{"item":{"type":"string"}}}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let raw = input["item"].as_str().filter(|s| !s.is_empty());
        let mut note = None;
        let (want, display) = match raw {
            None => (None, String::new()),
            Some(raw) => {
                let (hit, n) = self.0.resolve_logged::<ItemKind>("equip", raw);
                note = n;
                match hit {
                    NameHit::Kind(k, _) => {
                        let canonical = format!("{k:?}");
                        (Some(fold_name(&canonical)), canonical)
                    }
                    NameHit::DidYouMean(n) => {
                        return ToolResult::err(format!("don't recognize '{raw}' — did you mean {n}?"));
                    }
                    NameHit::Miss => {
                        return ToolResult::err(format!("don't recognize item '{raw}'"));
                    }
                }
            }
        };
        let res = self.0
            .run_action(Activity::Equip {
                want,
                display,
                result: None,
                phase: EquipPhase::Act,
                phase_start: Instant::now(),
            })
            .await;
        with_note(res, note)
    }
}

struct PlaceBlock(SkillCx);

#[async_trait]
impl Tool for PlaceBlock {
    fn spec(&self) -> ToolSpec {
        spec(
            "place_block",
            "Place a block from your hotbar at exact x,y,z (torches, dirt, crafting table, furnace — anything placeable). Hold the block in your hotbar first (see equip). To build a column under your own feet use pillar_up instead.",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"}
            },"required":["item","x","y","z"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let (kind, note) = match resolve_place_item(&self.0, "place_block", &input) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let (Some(x), Some(y), Some(z)) =
            (input["x"].as_i64(), input["y"].as_i64(), input["z"].as_i64())
        else {
            return ToolResult::err("give the x/y/z to place at (to pillar under yourself, use pillar_up)");
        };
        let activity = Activity::PlaceBlock {
            item: kind,
            display: format!("{kind:?}"),
            pillar: false,
            target: BlockPos::new(x as i32, y as i32, z as i32),
            against: None,
            wanted: 1,
            placed: 0,
            base_foot: None,
            phase: PlacePhase::Plan,
            phase_start: Instant::now(),
            acted: false,
        };
        with_note(self.0.run_activity(activity).await, note)
    }
}

/// Shared hotbar-item resolution for place_block/pillar_up: the model-facing
/// name must land on an ItemKind, or it is by definition not a block in the
/// hotbar.
fn resolve_place_item(
    cx: &SkillCx,
    tool: &str,
    input: &Value,
) -> Result<(ItemKind, Option<String>), ToolResult> {
    let item = input["item"].as_str().filter(|s| !s.is_empty());
    let Some(item) = item else {
        return Err(ToolResult::err(
            "name a block to place — hold it in your hotbar first (see equip)",
        ));
    };
    let (hit, note) = cx.resolve_logged::<ItemKind>(tool, item);
    match hit {
        NameHit::Kind(k, _) => Ok((k, note)),
        NameHit::DidYouMean(n) => Err(ToolResult::err(format!(
            "don't recognize '{item}' — did you mean {n}? Hold it in your hotbar first (see equip)"
        ))),
        NameHit::Miss => Err(ToolResult::err(format!(
            "don't have {item} in your hotbar — equip it first"
        ))),
    }
}

/// The old `place_block under_self:true` pillar mode as its own verb. The
/// combined tool's mutually-exclusive shape (under_self XOR x/y/z) was a
/// standing slot-filling trap — the model kept sending both and erroring
/// (live 2026-07-22/23); one calling shape per tool ends that, and lets
/// tool_choice:"required" grammar-enforce each shape.
struct PillarUp(SkillCx);

#[async_trait]
impl Tool for PillarUp {
    fn spec(&self) -> ToolSpec {
        spec(
            "pillar_up",
            "Jump and place blocks under your own feet to climb straight up `count` blocks (escape a pit, scout, reach height). Costs one block per meter — hold them in your hotbar first (see equip). The reverse (descending) is mining the block you stand on.",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "count":{"type":"integer","minimum":1,"maximum":4,"description":"blocks to climb, default 1"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let (kind, note) = match resolve_place_item(&self.0, "pillar_up", &input) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let wanted = input["count"].as_i64().unwrap_or(1).clamp(1, 4) as u32;
        let activity = Activity::PlaceBlock {
            item: kind,
            display: format!("{kind:?}"),
            pillar: true,
            target: BlockPos::default(),
            against: None,
            wanted,
            placed: 0,
            base_foot: None,
            phase: PlacePhase::Pillar,
            phase_start: Instant::now(),
            acted: false,
        };
        with_note(self.0.run_activity(activity).await, note)
    }
}

struct UseBlock(SkillCx);

#[async_trait]
impl Tool for UseBlock {
    fn spec(&self) -> ToolSpec {
        spec(
            "use_block",
            "Right-click a block you can see: open/close doors and gates, flip levers, press buttons, sleep in a bed. Walks into reach first. For chests use use_chest.",
            json!({"type":"object","properties":{
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"}
            },"required":["x","y","z"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let (Some(x), Some(y), Some(z)) =
            (input["x"].as_i64(), input["y"].as_i64(), input["z"].as_i64())
        else {
            return ToolResult::err("give the x/y/z of the block to use");
        };
        self.0
            .run_activity(Activity::UseBlock {
                pos: BlockPos::new(x as i32, y as i32, z as i32),
                display: String::new(),
                phase: UsePhase::Reach,
                started_nav: false,
                phase_start: Instant::now(),
            })
            .await
    }
}

/// Parse a use_chest transfer list (`[{item, count?}]`) into folded
/// `(kind, count)` pairs, validating (and repairing) every item name up front
/// through the shared resolver. Collects repair notes into `notes`.
fn parse_transfer(
    cx: &SkillCx,
    v: &Value,
    side: &str,
    notes: &mut Vec<String>,
) -> Result<Vec<(String, u32)>, String> {
    let Some(arr) = v.as_array() else { return Ok(vec![]) };
    let mut out = Vec::new();
    for e in arr {
        let name = e["item"].as_str().unwrap_or_default();
        if name.is_empty() {
            return Err(format!("each {side} entry needs an item name"));
        }
        let (hit, note) = cx.resolve_logged::<ItemKind>("use_chest", name);
        let kind = match hit {
            NameHit::Kind(k, _) => k,
            NameHit::DidYouMean(n) => {
                return Err(format!("unknown item '{name}' in {side} — did you mean {n}?"));
            }
            NameHit::Miss => return Err(format!("unknown item '{name}' in {side}")),
        };
        notes.extend(note);
        let count = e["count"].as_i64().unwrap_or(i64::MAX).clamp(1, 2304) as u32;
        out.push((fold_name(&format!("{kind:?}")), count));
    }
    Ok(out)
}

struct UseChest(SkillCx);

#[async_trait]
impl Tool for UseChest {
    fn spec(&self) -> ToolSpec {
        spec(
            "use_chest",
            "Open a chest (or barrel, or a slot-driven station like a brewing stand/anvil/smithing table/grindstone) you can see and move whole stacks: put stores items in (they route to the right slots), take pulls items out; either may be empty (just looking reports the contents). Reports what moved and what the container holds.",
            json!({"type":"object","properties":{
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
                "put":{"type":"array","items":{"type":"object","properties":{
                    "item":{"type":"string"},"count":{"type":"integer","minimum":1}},"required":["item"]}},
                "take":{"type":"array","items":{"type":"object","properties":{
                    "item":{"type":"string"},"count":{"type":"integer","minimum":1}},"required":["item"]}}
            },"required":["x","y","z"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let (Some(x), Some(y), Some(z)) =
            (input["x"].as_i64(), input["y"].as_i64(), input["z"].as_i64())
        else {
            return ToolResult::err("give the x/y/z of the chest");
        };
        let mut notes = Vec::new();
        let put = match parse_transfer(&self.0, &input["put"], "put", &mut notes) {
            Ok(v) => v,
            Err(e) => return ToolResult::err(e),
        };
        let take = match parse_transfer(&self.0, &input["take"], "take", &mut notes) {
            Ok(v) => v,
            Err(e) => return ToolResult::err(e),
        };
        let note = if notes.is_empty() { None } else { Some(notes.join(" ")) };
        let res = self.0
            .run_activity(Activity::Chest {
                pos: BlockPos::new(x as i32, y as i32, z as i32),
                put,
                take,
                phase: ChestPhase::Reach,
                started_nav: false,
                opened: false,
                phase_start: Instant::now(),
                inv_before: None,
            })
            .await;
        with_note(res, note)
    }
}

struct DropItem(SkillCx);

#[async_trait]
impl Tool for DropItem {
    fn spec(&self) -> ToolSpec {
        spec(
            "drop_item",
            "Toss items from your inventory onto the ground in front of you — to give them to a player, or to make room.",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "count":{"type":"integer","minimum":1,"description":"default: the whole stack"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let item = input["item"].as_str().unwrap_or_default();
        if item.is_empty() {
            return ToolResult::err("name an item to drop");
        }
        let (hit, note) = self.0.resolve_logged::<ItemKind>("drop_item", item);
        let kind = match hit {
            NameHit::Kind(k, _) => k,
            NameHit::DidYouMean(n) => {
                return ToolResult::err(format!("unknown item '{item}' — did you mean {n}?"));
            }
            NameHit::Miss => return ToolResult::err(format!("unknown item '{item}'")),
        };
        let display = format!("{kind:?}");
        let wanted = input["count"].as_i64().unwrap_or(64).clamp(1, 2304) as u32;
        let res = self.0
            .run_action(Activity::DropItem {
                want: fold_name(&display),
                display,
                wanted,
                dropped: 0,
                done_at: None,
            })
            .await;
        with_note(res, note)
    }
}

/// Shared core of the three use_item_* verbs. The old single `use_item` packed
/// three actions behind mutually-exclusive optional args (bare XOR x/y/z XOR
/// entity) — the single biggest malformed-call source in era-2 episodes (the
/// model slot-filled `entity:"none"` next to coordinates, 29+ errors/night).
/// One verb per calling shape, every field required, grammar-enforceable.
async fn use_item_impl(
    cx: &SkillCx,
    tool: &str,
    input: &Value,
    target: Option<BlockPos>,
    aim_name: Option<&str>,
) -> ToolResult {
    let item = input["item"].as_str().filter(|s| !s.is_empty());
    let Some(item) = item else {
        return ToolResult::err("name the item to use — hold it in your hotbar first (see equip)");
    };
    let (hit, note) = cx.resolve_logged::<ItemKind>(tool, item);
    let kind = match hit {
        NameHit::Kind(k, _) => k,
        NameHit::DidYouMean(n) => {
            return ToolResult::err(format!("don't recognize '{item}' — did you mean {n}?"));
        }
        NameHit::Miss => {
            return ToolResult::err(format!("don't have {item} in your hotbar — equip it first"));
        }
    };
    let display = format!("{kind:?}");
    let aim = match aim_name {
        Some(name) => {
            let snap = cx.shared.snapshot.lock();
            let e = snap
                .players
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.entity)
                .or_else(|| {
                    let folded = fold_name(name);
                    snap.monsters
                        .iter()
                        .find(|m| fold_name(&format!("{:?}", m.kind)) == folded)
                        .map(|m| m.entity)
                        .or_else(|| {
                            snap.animals
                                .iter()
                                .find(|a| fold_name(&format!("{:?}", a.kind)) == folded)
                                .map(|a| a.entity)
                        })
                });
            match e {
                Some(e) => Some(e),
                None => return ToolResult::err(format!("can't see any '{name}' to aim at")),
            }
        }
        None => None,
    };
    // Bow/crossbow/trident need a real draw; the per-verb schemas default to 0.
    let hold_ms = input["hold_ms"].as_u64().unwrap_or(0).min(1200);
    let res = cx
        .run_activity(Activity::UseItem {
            item: kind,
            display,
            target,
            aim,
            hold_ms,
            phase: UseItemPhase::Plan,
            phase_start: Instant::now(),
            acted: false,
        })
        .await;
    with_note(res, note)
}

struct UseItem(SkillCx);

#[async_trait]
impl Tool for UseItem {
    fn spec(&self) -> ToolSpec {
        spec(
            "use_item",
            "Use a held item with NO target: fishing rod cast/reel, throw an ender pearl where \
             you're looking, drink a potion. Hold the item in your hotbar first (see equip). \
             To use it on a specific block see use_item_on_block; to aim at a player/mob see \
             use_item_on_entity.",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "hold_ms":{"type":"integer","minimum":0,"maximum":1200,"description":"charge time before releasing (bow draw power); bow/crossbow/trident need ~1100, default 0"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        use_item_impl(&self.0, "use_item", &input, None, None).await
    }
}

struct UseItemOnBlock(SkillCx);

#[async_trait]
impl Tool for UseItemOnBlock {
    fn spec(&self) -> ToolSpec {
        spec(
            "use_item_on_block",
            "Use a held item ON the block at x,y,z: bucket fill/empty, flint & steel, bone meal \
             a crop, shear a beehive. Hold the item in your hotbar first (see equip). NOT for \
             placing blocks (place_block) or breaking them (mine_block).",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"}
            },"required":["item","x","y","z"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        // All three coords are in `required`; the guard survives for unconstrained
        // (tool_choice:auto) serves, where a truncated call could drop one — a
        // partial set must error, never silently degrade into a bare use ( `{x,y}`
        // would otherwise empty a bucket wherever the bot happens to be looking).
        let (Some(x), Some(y), Some(z)) =
            (input["x"].as_i64(), input["y"].as_i64(), input["z"].as_i64())
        else {
            return ToolResult::err("give all three of x/y/z — the block to use the item on");
        };
        let target = Some(BlockPos::new(x as i32, y as i32, z as i32));
        use_item_impl(&self.0, "use_item_on_block", &input, target, None).await
    }
}

struct UseItemOnEntity(SkillCx);

#[async_trait]
impl Tool for UseItemOnEntity {
    fn spec(&self) -> ToolSpec {
        spec(
            "use_item_on_entity",
            "Aim a held item at a player or mob and use it: draw and release a bow/crossbow \
             (hold_ms = charge), throw an ender pearl or splash potion at them. Hold the item \
             in your hotbar first (see equip). To feed/tame/trade, use interact_entity instead.",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "entity":{"type":"string","description":"exact player username, or a mob kind like Zombie, Cow"},
                "hold_ms":{"type":"integer","minimum":0,"maximum":1200,"description":"charge time before releasing; bow/crossbow/trident need ~1100, default 0"}
            },"required":["item","entity"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let Some(name) = input["entity"].as_str().filter(|s| !s.is_empty()) else {
            return ToolResult::err("say who to aim at — a player name or mob kind you can see");
        };
        let name = name.to_string();
        use_item_impl(&self.0, "use_item_on_entity", &input, None, Some(&name)).await
    }
}

struct InteractEntity(SkillCx);

#[async_trait]
impl Tool for InteractEntity {
    fn spec(&self) -> ToolSpec {
        spec(
            "interact_entity",
            "Right-click a named/nearest entity: mount a boat or minecart, open villager trading \
             (lists offers; pass trade_index to buy one), or feed/tame an animal (equip the food \
             first, see equip). Set dismount:true (name not needed) to hop off whatever you're riding.",
            json!({"type":"object","properties":{
                "name":{"type":"string","description":"exact player username, or an entity kind like Villager, Boat, Cow, Minecart (Boat matches the nearest boat/raft of any wood species)"},
                "radius":{"type":"integer","minimum":1,"maximum":32,"description":"default 8"},
                "trade_index":{"type":"integer","minimum":0,"description":"buy this villager trade offer (0-based, from a prior call's list)"},
                "dismount":{"type":"boolean"}
            }}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let dismount = input["dismount"].as_bool().unwrap_or(false);
        let name = input["name"].as_str().unwrap_or_default().to_string();
        if !dismount && name.is_empty() {
            return ToolResult::err("name a player or entity kind to interact with, or set dismount:true");
        }
        let radius = input["radius"].as_i64().unwrap_or(8).clamp(1, 32) as f64;
        let trade_index = input["trade_index"].as_i64().map(|i| i.max(0) as u32);
        self.0
            .run_activity(Activity::InteractEntity {
                query: name,
                radius,
                trade_index,
                dismount,
                target: None,
                display: String::new(),
                phase: InteractPhase::Plan,
                phase_start: Instant::now(),
                acted: false,
                offers: None,
                result_before: 0,
            })
            .await
    }
}

/// Write a lasting diary memory. No activity — a direct `MemoryWriter` call,
/// same instant register as `chat`; recall is automatic (CombinedMemory pulls
/// the diary back into context each turn). Holds the diary's write side.
struct Remember(Arc<dyn MemoryWriter>);

#[async_trait]
impl Tool for Remember {
    fn spec(&self) -> ToolSpec {
        spec(
            "remember",
            "Write a lasting diary memory — people, places, promises, deaths, discoveries. It will come back to you in future moments when relevant.",
            json!({"type":"object","properties":{
                "name":{"type":"string","description":"short title, e.g. 'Simon's tower location'"},
                "body":{"type":"string","description":"the memory itself, 1-3 sentences"}
            },"required":["name","body"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let name = input["name"].as_str().unwrap_or_default().trim();
        let body = input["body"].as_str().unwrap_or_default().trim();
        if name.is_empty() || body.is_empty() {
            return ToolResult::err("give both name and body");
        }
        let m = NewMemory {
            name: name.to_string(),
            // The title doubles as the recall-relevance description.
            description: name.to_string(),
            kind: "diary".to_string(),
            body: body.to_string(),
        };
        match self.0.remember(m) {
            Some(_) => ToolResult::ok(format!("remembered \"{name}\"")),
            None => ToolResult::err("give both name and body"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::goto_timeout_s;
    use super::fold_name;
    use super::{canon, resolve_name, NameHit, RepairKind};
    use super::{fallback_recipes, recipe_for, Ingredient};
    use crate::types::Station;
    use azalea::registry::builtin::{BlockKind, ItemKind};
    use std::str::FromStr;

    #[test]
    fn timeout_scales_with_distance_and_caps() {
        // 15 s slack dominates a zero-distance hop (floored above 10 s).
        assert_eq!(goto_timeout_s(Some(0.0), 120), 15);
        // 10 blocks → 10*1.5 + 15 = 30 s.
        assert_eq!(goto_timeout_s(Some(10.0), 120), 30);
        // Long trek is clamped to the cap (100*1.5 + 15 = 165 → 120).
        assert_eq!(goto_timeout_s(Some(100.0), 120), 120);
        // A lower cap wins.
        assert_eq!(goto_timeout_s(Some(100.0), 60), 60);
        // Unknown distance falls back to the cap.
        assert_eq!(goto_timeout_s(None, 120), 120);
    }

    #[test]
    fn craft_chain_plans_pickaxe_from_bare_logs() {
        use super::plan_craft_chain;
        use std::collections::HashMap;
        // 3 logs → planks → sticks → pickaxe, in execution order, all from the
        // recipe table (fallback here; the dump-loaded table drives the same
        // code live). Judgment boundary: nothing is gathered, only converted.
        let mut inv = HashMap::from([(ItemKind::BirchLog, 3u32)]);
        let mut steps = vec![];
        plan_craft_chain(ItemKind::WoodenPickaxe, 1, &mut inv, 0, &mut steps)
            .expect("3 logs suffice for a wooden pickaxe");
        let kinds: Vec<ItemKind> = steps.iter().map(|(k, _)| *k).collect();
        let pos = |k| kinds.iter().position(|x| *x == k).unwrap_or_else(|| panic!("{k:?} missing in {kinds:?}"));
        assert!(pos(ItemKind::BirchPlanks) < pos(ItemKind::Stick), "planks before sticks");
        assert!(pos(ItemKind::Stick) < pos(ItemKind::WoodenPickaxe), "sticks before pickaxe");
        // Nothing held at all → no path; the single-craft teaching error owns it.
        let mut empty = HashMap::new();
        let mut steps = vec![];
        assert!(plan_craft_chain(ItemKind::WoodenPickaxe, 1, &mut empty, 0, &mut steps).is_err());
        // A furnace-only output (Charcoal) is never silently chained.
        let mut logs = HashMap::from([(ItemKind::BirchLog, 8u32)]);
        let mut steps = vec![];
        assert!(plan_craft_chain(ItemKind::Charcoal, 1, &mut logs, 0, &mut steps).is_err());
    }

    #[test]
    fn stage_cost_probes_match_vanilla() {
        // Dump-derived hint numbers: vanilla says 3 logs to table+pickaxe and
        // 11 cobblestone to furnace+stone pickaxe. If a server version shifts
        // a recipe these move WITH it — this test pins today's expectation.
        assert_eq!(super::logs_for_wood_stage(), 3);
        assert_eq!(super::cobble_for_stone_stage(), 11);
    }

    #[test]
    fn unescape_plan_collapses_backslash_runs() {
        use super::unescape_plan;
        // The live 2026-07-23 failure shape: each rewrite doubled the run.
        assert_eq!(unescape_plan("1. mine\\n2. craft"), "1. mine\n2. craft");
        assert_eq!(unescape_plan("1. mine\\\\\\\\n2. craft"), "1. mine\n2. craft");
        // Escaped quotes collapse to the bare character.
        assert_eq!(unescape_plan("say \\\"hi\\\""), "say \"hi\"");
        // Real newlines and plain text pass through untouched.
        assert_eq!(unescape_plan("a\nb"), "a\nb");
        // A lone backslash before anything else survives as one.
        assert_eq!(unescape_plan("a\\b"), "a\\b");
        // Idempotent: a clean plan is a fixed point.
        let clean = "1. mine\n2. craft";
        assert_eq!(unescape_plan(&unescape_plan(clean)), clean);
    }

    #[test]
    fn fold_name_matches_azalea_fromstr_form() {
        assert_eq!(fold_name("OakLog"), "oak_log");
        assert_eq!(fold_name("IronOre"), "iron_ore");
        assert_eq!(fold_name("CraftingTable"), "crafting_table");
        // Already snake_case is idempotent (case-insensitive matching).
        assert_eq!(fold_name("oak_log"), "oak_log");
        // A leading capital doesn't produce a leading underscore.
        assert_eq!(fold_name("Stone"), "stone");
    }

    #[test]
    fn canon_collapses_spacing_and_case() {
        // Spacing/hyphen drift that fold_name mangles is repaired here.
        assert_eq!(canon("Grass Block"), "grass_block");
        assert_eq!(canon("OakLog"), "oak_log");
        assert_eq!(canon("Crafting-Table"), "crafting_table");
        // Idempotent on snake_case; no leading/trailing underscore.
        assert_eq!(canon("oak_log"), "oak_log");
        assert_eq!(canon(" Stone "), "stone");
    }

    #[test]
    fn resolve_exact_forms_carry_no_repair() {
        // Canonical inputs (Debug form or exact snake) are not "repairs" — they
        // must not generate repair rows.
        assert!(matches!(
            resolve_name::<BlockKind>("OakLog"),
            NameHit::Kind(BlockKind::OakLog, None)
        ));
        assert!(matches!(
            resolve_name::<BlockKind>("oak_log"),
            NameHit::Kind(BlockKind::OakLog, None)
        ));
    }

    #[test]
    fn resolve_fixes_singular_plural() {
        // Morphology, and it can only ever return a name that parses.
        assert!(matches!(
            resolve_name::<ItemKind>("OakPlank"),
            NameHit::Kind(ItemKind::OakPlanks, Some(RepairKind::Plural))
        ));
        assert!(matches!(
            resolve_name::<ItemKind>("SprucePlank"),
            NameHit::Kind(ItemKind::SprucePlanks, Some(RepairKind::Plural))
        ));
        // -es plural ("Torches" — 8 unknown-item craft errors in one night,
        // live 2026-07-22).
        assert!(matches!(
            resolve_name::<ItemKind>("Torches"),
            NameHit::Kind(ItemKind::Torch, Some(RepairKind::Plural))
        ));
    }

    #[test]
    fn resolve_fixes_spacing_for_blocks() {
        assert!(matches!(
            resolve_name::<BlockKind>("Grass Block"),
            NameHit::Kind(BlockKind::GrassBlock, Some(RepairKind::Normalized))
        ));
        assert!(matches!(
            resolve_name::<BlockKind>("Oak Log"),
            NameHit::Kind(BlockKind::OakLog, Some(RepairKind::Normalized))
        ));
    }

    #[test]
    fn resolve_alias_reaches_stale_name() {
        // Fuzzy can't bridge WheatCrop → Wheat; the alias table does.
        assert!(matches!(
            resolve_name::<BlockKind>("WheatCrop"),
            NameHit::Kind(BlockKind::Wheat, Some(RepairKind::Alias))
        ));
    }

    #[test]
    fn resolve_gibberish_misses() {
        assert!(matches!(resolve_name::<ItemKind>("zzzxqqwv"), NameHit::Miss));
    }

    #[test]
    fn resolve_unique_one_edit_typo_auto_applies() {
        // A unique single-char typo now auto-applies (flagged Edit1 so it's
        // logged and the result carries an "(interpreted …)" note). Cobblstone
        // has exactly one candidate at distance 1.
        assert!(matches!(
            resolve_name::<BlockKind>("Cobblstone"),
            NameHit::Kind(BlockKind::Cobblestone, Some(RepairKind::Edit1))
        ));
    }

    #[test]
    fn resolve_two_edit_near_miss_stays_a_suggestion() {
        // Two edits away ("Cobblstne") is a did-you-mean, never silent.
        assert!(matches!(
            resolve_name::<BlockKind>("Cobblstne"),
            NameHit::DidYouMean(n) if n == "Cobblestone"
        ));
    }

    /// Pin the documented Edit1 hazard: mine_block "Coal" (an ItemKind concept,
    /// not a BlockKind) is one edit from "coral". Whatever this resolves to must
    /// be a conscious choice — today `coal` isn't a block, `coral` is not unique
    /// at distance 1? Document the actual behavior so a registry bump that
    /// changes it fails loudly.
    #[test]
    fn resolve_coal_vs_coral_edge_is_pinned() {
        match resolve_name::<BlockKind>("Coal") {
            // If unique-d1 finds a single candidate it will auto-apply — record it.
            NameHit::Kind(k, Some(RepairKind::Edit1)) => {
                assert_eq!(format!("{k:?}"), "CoalOre".to_string(), "unexpected Edit1 target");
            }
            NameHit::Kind(k, r) => panic!("unexpected hit: {k:?} via {r:?}"),
            // Tie or >1 edit: suggestion/miss are both acceptable, model decides.
            NameHit::DidYouMean(_) | NameHit::Miss => {}
        }
    }

    /// mine_block writes `format!("{k:?}")` into kind_display and craft into
    /// output_display; activity.rs re-resolves via `fold_name` + `from_str`.
    /// Guard that the Debug→fold_name→from_str round-trip holds for a sample.
    #[test]
    fn debug_folds_back_to_fromstr() {
        for k in [
            BlockKind::OakLog,
            BlockKind::Stone,
            BlockKind::IronOre,
            BlockKind::GrassBlock,
            BlockKind::Cobblestone,
        ] {
            assert_eq!(BlockKind::from_str(&fold_name(&format!("{k:?}"))).unwrap(), k);
        }
        for k in [
            ItemKind::OakPlanks,
            ItemKind::SprucePlanks,
            ItemKind::WoodenPickaxe,
            ItemKind::IronIngot,
            ItemKind::CraftingTable,
        ] {
            assert_eq!(ItemKind::from_str(&fold_name(&format!("{k:?}"))).unwrap(), k);
        }
    }

    /// The model passes PascalCase names; folding + `FromStr` must land on the
    /// same `ItemKind` the recipe table is keyed by.
    #[test]
    fn recipe_lookup_via_folded_name() {
        let kind = ItemKind::from_str(&fold_name("WoodenPickaxe")).unwrap();
        let r = recipe_for(kind).expect("wooden pickaxe has a recipe");
        assert_eq!(r.output, ItemKind::WoodenPickaxe);
        assert_eq!(r.station, Station::Table3x3);
        assert_eq!(r.yield_, 1);
    }

    #[test]
    fn every_wood_species_has_a_planks_recipe() {
        // Live 2026-07-21: Emil spawned in a birch forest and "craft
        // BirchPlanks" answered "no recipe known" — the table was oak-only,
        // walling off the whole tech tree in any non-oak biome.
        use super::{is_log, is_planks};
        for (log, planks) in [
            (ItemKind::OakLog, ItemKind::OakPlanks),
            (ItemKind::SpruceLog, ItemKind::SprucePlanks),
            (ItemKind::BirchLog, ItemKind::BirchPlanks),
            (ItemKind::JungleLog, ItemKind::JunglePlanks),
            (ItemKind::AcaciaLog, ItemKind::AcaciaPlanks),
            (ItemKind::DarkOakLog, ItemKind::DarkOakPlanks),
            (ItemKind::MangroveLog, ItemKind::MangrovePlanks),
            (ItemKind::CherryLog, ItemKind::CherryPlanks),
            (ItemKind::PaleOakLog, ItemKind::PaleOakPlanks),
            (ItemKind::CrimsonStem, ItemKind::CrimsonPlanks),
            (ItemKind::WarpedStem, ItemKind::WarpedPlanks),
            (ItemKind::BambooBlock, ItemKind::BambooPlanks),
        ] {
            let r = recipe_for(planks).unwrap_or_else(|| panic!("no recipe for {planks:?}"));
            assert_eq!(
                r.ingredients(),
                vec![(Ingredient::one(log), 1)],
                "{planks:?} crafts from its own log"
            );
            assert!(is_log(log) && is_planks(planks));
        }
    }

    #[test]
    fn planks_are_interchangeable_as_ingredients_but_logs_are_not() {
        // Any species fills a planks-family cell (sticks, table, tools).
        let stick = recipe_for(ItemKind::Stick).unwrap();
        let cell = stick.pattern[0].as_ref().unwrap();
        assert!(cell.matches(ItemKind::BirchPlanks) && cell.matches(ItemKind::BambooPlanks));
        // But a planks recipe is species-exact: an OakLog must never fill a
        // BirchPlanks grid (the crafted result would be OakPlanks).
        let birch = recipe_for(ItemKind::BirchPlanks).unwrap();
        let cell = birch.pattern[0].as_ref().unwrap();
        assert!(cell.matches(ItemKind::BirchLog) && !cell.matches(ItemKind::OakLog));
    }

    #[test]
    fn planks_is_a_2x2_shapeless_recipe() {
        let r = recipe_for(ItemKind::OakPlanks).unwrap();
        assert_eq!(r.station, Station::Inventory2x2);
        assert_eq!(r.yield_, 4);
        // one log in, four planks out
        assert_eq!(r.ingredients(), vec![(Ingredient::one(ItemKind::OakLog), 1)]);
    }

    #[test]
    fn sticks_need_two_planks_for_four() {
        let r = recipe_for(ItemKind::Stick).unwrap();
        assert_eq!(r.station, Station::Inventory2x2);
        assert_eq!(r.yield_, 4);
        let ings = r.ingredients();
        assert_eq!(ings.len(), 1);
        assert_eq!(ings[0].1, 2, "two planks per batch");
        assert_eq!(ings[0].0.label, "planks");
    }

    #[test]
    fn pickaxe_ingredients_fold_from_pattern() {
        let r = recipe_for(ItemKind::StonePickaxe).unwrap();
        // 3 cobblestone across the top + 2 sticks down the middle
        assert_eq!(
            r.ingredients(),
            vec![
                (Ingredient::one(ItemKind::Cobblestone), 3),
                (Ingredient::one(ItemKind::Stick), 2)
            ]
        );
        assert_eq!(r.pattern.len(), 9);
    }

    #[test]
    fn smelts_are_furnace_recipes_with_one_input() {
        for (out, inp) in [
            (ItemKind::IronIngot, ItemKind::RawIron),
            (ItemKind::CookedBeef, ItemKind::Beef),
            (ItemKind::CookedPorkchop, ItemKind::Porkchop),
        ] {
            let r = recipe_for(out).unwrap();
            assert_eq!(r.station, Station::Furnace);
            assert_eq!(r.ingredients(), vec![(Ingredient::one(inp), 1)]);
        }
    }

    #[test]
    fn unknown_item_has_no_recipe() {
        assert!(recipe_for(ItemKind::Diamond).is_none());
    }

    /// Grid patterns must be exactly 2×2 or 3×3; smelts are a single input cell.
    #[test]
    fn recipe_patterns_are_well_formed() {
        for r in fallback_recipes() {
            match r.station {
                Station::Inventory2x2 => assert_eq!(r.pattern.len(), 4, "{:?}", r.output),
                Station::Table3x3 => assert_eq!(r.pattern.len(), 9, "{:?}", r.output),
                Station::Furnace => {
                    assert_eq!(r.pattern.len(), 1, "{:?}", r.output);
                    assert!(r.pattern[0].is_some());
                }
            }
            assert!(r.yield_ >= 1);
        }
    }

    /// No two fallback recipes share an output — the fallback keeps the old
    /// one-recipe-per-output shape (the loaded table may have several; the
    /// craft planner selects by inventory).
    #[test]
    fn fallback_recipe_outputs_are_unique() {
        let all = fallback_recipes();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a.output, b.output, "duplicate recipe for {:?}", a.output);
            }
        }
    }
}
