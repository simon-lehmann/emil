use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::Instant;

use std::str::FromStr;

use async_trait::async_trait;
use azalea::registry::Registry;
use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
use azalea::{BlockPos, Client, Vec3};
use azalea::inventory::default_components::get_default_component;
use lc_core::{MemoryWriter, NewMemory, Tool, ToolCx, ToolResult, ToolSpec};
use serde_json::{Value, json};

use crate::activity;
use crate::controls;
use crate::types::{
    Activity, ChestPhase, CraftPhase, DoneWhen, EatPhase, EquipPhase, InteractPhase, MinePhase,
    PlacePhase, Shared, Station, UseItemPhase, UsePhase, WaitUntil,
};

/// Everything a skill needs to act on the world. Instant skills (chat)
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
/// already in snake_case. `fold_name` is left untouched — equip/placement and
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
/// `craft` (ItemKind) and `hit` (BlockKind) from one code path.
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
///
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
        if let Some(singular) = singular.strip_suffix('e')
            && let Some(k) = K::parse(singular) {
                return NameHit::Kind(k, Some(RepairKind::Plural));
            }
    }
    // Stale/wrong-word aliases fuzzy can't reach.
    for &(from, to) in ALIASES {
        if base == from
            && let Some(k) = K::parse(to) {
                return NameHit::Kind(k, Some(RepairKind::Alias));
            }
    }
    // Bounded edit-distance fallback over the cached candidate set. A UNIQUE
    // one-edit typo auto-applies: at distance 1 with no tie the intended name is
    // near-certain, the tool result notes the interpretation, and the repair row
    // feeds the flywheel so the crutch trains away. The hazard (a real MC concept
    // one edit from a different registry entry, e.g. "Coal" → "Coral")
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
/// forms, which the server's `#minecraft:logs` tag carries; this exclusion
/// list must stay as wide as that family.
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

/// Every recipe producing `item`, grid recipes before smelts — the craft
/// planner takes the first satisfiable grid recipe and falls back to the
/// furnace path (an output like IronIngot has both nugget-craft and smelt).
pub(crate) fn recipes_for(item: ItemKind) -> Vec<&'static Recipe> {
    let mut v: Vec<&'static Recipe> = table().iter().filter(|r| r.output == item).collect();
    v.sort_by_key(|r| r.station == Station::Furnace);
    v
}

/// One auto-chain step, priced: `4x BirchPlanks from 1x birch logs`. The same
/// shape the terminal craft reports for itself (activity.rs `craft_report`), so
/// a chained craft states every material it spends rather than only the ones
/// the model asked for by name.
fn craft_step_cost(r: &Recipe, made_kind: ItemKind, made: u32) -> String {
    let batches = (made / r.yield_.max(1)).max(1);
    let from = r
        .ingredients()
        .iter()
        .map(|(ing, per)| format!("{}x {}", per * batches, ing.label))
        .collect::<Vec<_>>()
        .join(" + ");
    format!("{made}x {made_kind:?} from {from}")
}

/// The recipes a verb may run (C18): `smelt` owns the furnace family, every
/// other verb (`craft`) the grid family. An item whose recipes all live in the
/// other family is a bad call for this verb, not a silent forward.
pub(crate) fn recipes_for_verb(item: ItemKind, tool: &str) -> Vec<&'static Recipe> {
    let want_furnace = tool == "smelt";
    recipes_for(item)
        .into_iter()
        .filter(|r| (r.station == Station::Furnace) == want_furnace)
        .collect()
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

/// Snapshot inventory (`Debug`-name strings) → kind-keyed counts for the chain
/// planner. Unknown names (shouldn't happen) are skipped.
pub(crate) fn inv_by_kind(inv: &[(String, i32)]) -> std::collections::HashMap<ItemKind, u32> {
    let mut m = std::collections::HashMap::new();
    for (name, n) in inv {
        if *n > 0
            && let Ok(k) = ItemKind::from_str(&fold_name(name)) {
                *m.entry(k).or_insert(0) += *n as u32;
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
    // birch planks).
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
    /// `args` is the call's own input, carried into the queue so that when the
    /// body reports a FAILURE the breaker can attribute it to this exact call
    /// (activity.rs). An ack is not an outcome, so the ack itself deliberately
    /// tells the breaker nothing.
    fn enqueue_body(
        &self,
        kind: Activity,
        tool: &'static str,
        label: String,
        args: &Value,
    ) -> ToolResult {
        let ack = activity::enqueue(&self.shared, kind, tool, label.clone(), args.clone());
        let (json, is_error) = ack_outcome(ack, label).render();
        if is_error { ToolResult::err(json) } else { ToolResult::ok(json) }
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
            Ok((msg, is_error)) => as_result(msg, is_error),
            Err(_) => as_result("activity was dropped".into(), true),
        }
    }
}

/// The single boundary where a body outcome becomes a tool result.
///
/// EVERY result the model reads is JSON, without exception — a turn that shows
/// two shapes is a mixed signal, and "mostly JSON" is the worst of both.
/// Outcomes that already built a
/// `controls::Outcome` pass through untouched; the activities that still speak
/// prose are wrapped as `{"ok":…,"note":"…"}`.
///
/// `note` is deliberately named for what it is: a sentence, not a fact. Lifting
/// each family's facts out of it (`crafted`, `placed`, `arrived`, …) is the
/// remaining half of P3 — this function is what makes that an incremental,
/// per-family change instead of a flag day, because the shape stops moving now
/// and only the contents get richer.
pub(crate) fn as_result(msg: String, is_error: bool) -> ToolResult {
    let body = if msg.starts_with('{')
        && msg.ends_with('}')
        && (msg.contains("\"ok\":") || msg.contains("\"ack\":"))
    {
        msg
    } else {
        let out = if is_error {
            controls::Outcome::unclassified_failure()
        } else {
            controls::Outcome::ok()
        };
        let (json, _) = out.note(msg).render();
        json
    };
    if is_error { ToolResult::err(body) } else { ToolResult::ok(body) }
}

/// The queue ack as facts (C11). An ack is NOT an outcome, and the shape says
/// so structurally: `{"ack":"<kind>","task":…}` with NO `ok` field — the
/// model's standing failure mode was reading the ack's `ok:true` as the
/// outcome, so the success token is gone from the shape entirely.
fn ack_outcome(ack: Result<activity::Ack, &'static str>, label: String) -> controls::Outcome {
    match ack {
        // The slim shape the prompt documents: `{"ack":"queued","task":…}`.
        // `position` survives only when it carries information: the task
        // queued BEHIND something.
        Ok(activity::Ack::Queued(0)) => controls::Outcome::ack("queued", label),
        Ok(activity::Ack::Queued(n)) => {
            controls::Outcome::ack("queued", label).fact("position", n as i64)
        }
        Ok(activity::Ack::AlreadyRunning(secs)) => {
            controls::Outcome::ack("already_running", label).fact("seconds_in", secs as i64)
        }
        Ok(activity::Ack::AlreadyQueued) => controls::Outcome::ack("already_queued", label),
        Err(e) => controls::Outcome::unclassified_failure().note(e),
    }
}

/// Where a body action's result comes from — the ONE movement policy (C10).
/// Every distance-taking tool decides the same way: a target inside its reach
/// envelope executes awaited (the real result comes back in-turn); beyond it
/// the work queues (the ack says nothing happened yet; the result wakes you).
/// Which envelope applies is the family's own reach, passed in — blocks and
/// walks use `REACH_DIST`, an entity swing uses `HIT_ENTITY_BOUND`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dispatch {
    Awaited,
    Queued,
}

pub(crate) fn dispatch_for(dist: Option<f64>, reach: f64) -> Dispatch {
    match dist {
        // Unknown distance never blocks the turn on a blind walk.
        Some(d) if d <= reach => Dispatch::Awaited,
        _ => Dispatch::Queued,
    }
}

/// Whether a walk to (within ~1.5 m of) `pos` is already running or queued —
/// the shared dedupe for `goto` AND `follow` (C10): re-issuing a walk restarts
/// the pathfinder from scratch, the observed oscillation that never arrives.
pub(crate) fn walk_already_going(shared: &Shared, pos: Vec3) -> bool {
    let same = |p: &Vec3| p.distance_to(pos) <= 1.5;
    let slot = shared.activity.lock();
    let running = slot.as_ref().is_some_and(|run| {
        run.from_queue.is_some()
            && matches!(&run.kind, Activity::Goto { pos: p, .. } if same(p))
    });
    running
        || shared
            .body_queue
            .lock()
            .iter()
            .any(|b| matches!(&b.kind, Activity::Goto { pos: p, .. } if same(p)))
}

/// The one shape a target-resolution miss takes, whichever tool it came from:
/// the resolver's factual sentence (already shared by every tool) under the
/// one `no_target` cause. `hit` used to return the bare prose while `use`
/// wrapped it in a hint — two shapes for one failure (C6).
fn no_target_err(e: String) -> ToolResult {
    let (json, _) = controls::Outcome::fail(controls::Cause::NoTarget).note(e).render();
    ToolResult::err(json)
}

/// The bare-coordinate form of a `goto` call: all three of x/y/z, as integers
/// (C16). The brain task cannot read the world to resolve a surface height
/// (world access is tick-thread-only), so an underspecified destination is
/// refused as `bad_call` rather than invented: the model reads heights off
/// its own observation.
fn goto_coords(input: &Value) -> Result<(f64, f64, f64), ToolResult> {
    let axis = |k: &str| -> Result<f64, ToolResult> {
        match input.get(k).map(|v| v.as_i64()) {
            Some(Some(n)) => Ok(n as f64),
            _ => {
                let (json, _) = controls::Outcome::fail_phrased(controls::Cause::BadCall)
                    .fact("missing", k)
                    .render();
                Err(ToolResult::err(json))
            }
        }
    };
    Ok((axis("x")?, axis("y")?, axis("z")?))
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
///
/// **Controls, not nouns.** `hit` is left-click and
/// `use` is right-click, so a new interactable block in the game can never imply
/// a new tool — the surface went from 24 tools, nine of them variants of
/// right-click-something, to 16. The body macros below are deliberately NOT
/// controls: pathfinding, a chase loop and the recipe book are real affordances
/// a player has without steering them keypress by keypress.
///
/// `writer` is the diary's write side, wired into the `remember` tool.
/// World-acting tools are wrapped in the identical-failure circuit breaker
/// (`Shared::check_call_blocked`); the reflective/verbal ones (chat, set_plan,
/// remember, wait) stay unguarded — repeating those is cheap and sometimes
/// exactly right.
pub fn all(cx: &SkillCx, writer: Arc<dyn MemoryWriter>) -> Vec<Box<dyn Tool>> {
    let g = |t: Box<dyn Tool>| -> Box<dyn Tool> { Box::new(Guarded { inner: t, shared: cx.shared.clone() }) };
    let tools: Vec<Box<dyn Tool>> = vec![
        // --- controls: the two clicks, and the inventory ---
        g(Box::new(Hit(cx.clone()))),
        g(Box::new(Use(cx.clone()))),
        g(Box::new(Equip(cx.clone()))),
        g(Box::new(Drop(cx.clone()))),
        g(Box::new(Transfer(cx.clone()))),
        g(Box::new(Sneak(cx.clone()))),
        // --- body macros ---
        g(Box::new(Goto(cx.clone()))),
        g(Box::new(Follow(cx.clone()))),
        g(Box::new(Hunt(cx.clone()))),
        g(Box::new(Craft(cx.clone()))),
        g(Box::new(Smelt(cx.clone()))),
        // --- no world effect ---
        Box::new(Chat(cx.clone())),
        Box::new(Wait(cx.clone())),
        Box::new(Remember(writer)),
        Box::new(SetPlan(cx.clone())),
        Box::new(PlanStepDone(cx.clone())),
        Box::new(PlanStepImpossible(cx.clone())),
        Box::new(EndTurn),
    ];
    // EVERY result the model reads is JSON, enforced in one place rather than at
    // ~40 `ToolResult::err` sites. Idempotent: a tool that already built a
    // `controls::Outcome` passes through untouched, so per-family fact-lifting
    // can proceed one family at a time without the shape ever moving again.
    tools.into_iter().map(|t| Box::new(Shaped(t)) as Box<dyn Tool>).collect()
}

/// Applies the JSON result shape to whatever the inner tool returned.
///
/// Outermost wrapper on purpose — outside `Guarded`, so even the circuit
/// breaker's refusals are shaped. See `as_result`.
struct Shaped(Box<dyn Tool>);

#[async_trait]
impl Tool for Shaped {
    fn spec(&self) -> ToolSpec {
        self.0.spec()
    }

    async fn run(&self, input: Value, cx: &ToolCx) -> ToolResult {
        let res = self.0.run(input, cx).await;
        as_result(res.content, res.is_error)
    }
}

/// Circuit-breaker wrapper: refuses an exact (tool, args) call that has
/// already failed ≥3 times with the bot's position and inventory unchanged
/// since the last failure, instead of executing it again. The safe-turn plan
/// escalation can't fire during unsafe (night/combat) turns — this breaker is
/// what stops an identical-failure loop at the source.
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
        // The breaker refuses BEFORE any activity runs, so its results never
        // pass through `as_result` — they get the shape here instead.
        // `repeated_call` is its own cause (C6): the call is well-formed —
        // `bad_call` was a lie — it has just been proven not to work from this
        // exact state. The breaker's own message rides as the note.
        if let Some(msg) = self.shared.check_call_blocked(&name, &input) {
            let (json, _) =
                controls::Outcome::fail(controls::Cause::RepeatedCall).note(msg).render();
            return ToolResult::err(json);
        }
        if let Some(msg) = self.shared.check_error_blocked(&name, &input) {
            let (json, _) =
                controls::Outcome::fail(controls::Cause::RepeatedCall).note(msg).render();
            return ToolResult::err(json);
        }
        let res = self.inner.run(input.clone(), cx).await;
        // An ack is not an outcome, so it may neither arm the breaker nor
        // disarm it — it says the body accepted a plan, and the plan can still
        // fail. Counting it as a success is what made re-issuing a failing
        // queued call free: the ack cleared the streak every time, and the
        // failure that arrived a second later had nothing to attribute itself
        // to (activity.rs feeds it in when the body reports).
        if !controls::is_queue_ack(&res.content) {
            self.shared.note_call_outcome(&name, &input, &res.content, res.is_error);
        }
        res
    }
}

struct SetPlan(SkillCx);

#[async_trait]
impl Tool for SetPlan {
    fn spec(&self) -> ToolSpec {
        spec(
            "set_plan",
            "Replace your standing plan: up to 10 concrete steps toward your current goal. Each \
             step names its completion evidence (done_when); the step is marked [done] the moment \
             that evidence holds in the world. The plan appears in every observation.",
            json!({"type":"object","properties":{
                "steps":{"type":"array","minItems":1,"maxItems":10,
                    "description":"the full new plan, in order",
                    "items":{"type":"object","properties":{
                        "text":{"type":"string","description":"one concrete step"},
                        "done_when":{"type":"object",
                            "description":"the world evidence that completes this step",
                            "properties":{
                                "kind":{"type":"string","enum":["reach_y","see_block","have_item","near"]},
                                "y":{"type":"integer","description":"reach_y: target foot level; near: target y"},
                                "block":{"type":"string","description":"see_block: block name"},
                                "item":{"type":"string","description":"have_item: item name"},
                                "count":{"type":"integer","description":"have_item: how many (default 1)"},
                                "x":{"type":"integer","description":"near: target x"},
                                "z":{"type":"integer","description":"near: target z"},
                                "within":{"type":"number","description":"near: blocks (default 3)"}
                            },"required":["kind"]}
                    },"required":["text","done_when"]}}
            },"required":["steps"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let Some(raw_steps) = input["steps"].as_array() else {
            return ToolResult::err("give steps: a list of {text, done_when}");
        };
        if raw_steps.is_empty() {
            return ToolResult::err("give steps: a list of {text, done_when}");
        }
        if raw_steps.len() > 10 {
            return ToolResult::err(format!(
                "not stored: {} steps — the cap is 10",
                raw_steps.len()
            ));
        }
        let mut lines: Vec<String> = Vec::new();
        let mut done_when: std::collections::BTreeMap<u32, DoneWhen> = Default::default();
        for (i, s) in raw_steps.iter().enumerate() {
            let n = (i + 1) as u32;
            let text = s["text"].as_str().unwrap_or_default();
            let text = strip_plan_render(&unescape_plan(text));
            // The model's most natural text is the rendered line it just read —
            // strip a leading number (renumbered here) and an echoed
            // "(done when …)" fact suffix (re-derived fresh every render).
            let text = text.trim();
            let text = match text.find(" (done ") {
                Some(p) if text.ends_with(')') => &text[..p],
                _ => text,
            };
            let text = text
                .trim_start_matches(|c: char| c.is_ascii_digit())
                .trim_start_matches(['.', ')', ':'])
                .trim();
            if text.is_empty() {
                return ToolResult::err(format!("step {n}: empty text"));
            }
            match parse_done_when(&s["done_when"]) {
                Ok(p) => done_when.insert(n, p),
                Err(e) => return ToolResult::err(format!("step {n} done_when: {e}")),
            };
            lines.push(format!("{n}. {text}"));
        }
        let plan = lines.join("\n");
        // Executable-first-step lint: with a completely empty inventory, a
        // plan whose step 1 is a possession verb (craft/smelt/place/equip)
        // is guaranteed dead on arrival — and it then drives act turns into
        // the missing-materials error loop AND pulls later-stage docs into
        // recall. Bounce it with the concrete alternative instead of storing
        // it.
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
                // The refusal is the feedback; the message is the two facts it
                // rests on.
                return ToolResult::err(
                    "not stored: step 1 needs items and your inventory is empty",
                );
            }
        }
        // A plan longer than ~1200 chars stops being a todo list and starts
        // being a context tax on every future turn. Refuse rather than
        // truncate — a silent cut would desync steps from their predicates.
        if plan.chars().count() > 1200 {
            return ToolResult::err(format!(
                "not stored: {} chars of step text — the cap is 1200",
                plan.chars().count()
            ));
        }
        if plan == self.0.shared.plan()
            && done_when == self.0.shared.plan_meta.lock().done_when
        {
            return ToolResult::ok(
                "plan unchanged — it was already set",
            );
        }
        let pos = {
            let snap = self.0.shared.snapshot.lock();
            snap.pos.map(|p| {
                let b = azalea::BlockPos::from(p);
                (b.x, b.y, b.z)
            })
        };
        self.0.shared.set_plan(&plan, pos, done_when);
        ToolResult::ok("plan updated")
    }
}

/// Parse one step's `done_when` object into a predicate, or the factual
/// refusal naming what is missing. The refusal is the feedback — no filled-in
/// defaults for the evidence itself (a harness-invented y would be the oracle).
fn parse_done_when(v: &Value) -> Result<DoneWhen, String> {
    let kind = v["kind"].as_str().unwrap_or_default();
    match kind {
        "reach_y" => match v["y"].as_i64() {
            Some(y) => Ok(DoneWhen::ReachY { y: y as i32 }),
            None => Err("kind reach_y needs y".to_string()),
        },
        "see_block" => match v["block"].as_str().map(str::trim) {
            Some(b) if !b.is_empty() => Ok(DoneWhen::SeeBlock { block: b.to_string() }),
            _ => Err("kind see_block needs block".to_string()),
        },
        "have_item" => {
            let Some(item) = v["item"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                return Err("kind have_item needs item".to_string());
            };
            let count = v["count"].as_i64().unwrap_or(1);
            if count < 1 {
                return Err(format!("count {count} — needs ≥1"));
            }
            Ok(DoneWhen::HaveItem { item: item.to_string(), count: count as i32 })
        }
        "near" => {
            let (x, y, z) = match (v["x"].as_i64(), v["y"].as_i64(), v["z"].as_i64()) {
                (Some(x), Some(y), Some(z)) => (x as i32, y as i32, z as i32),
                _ => return Err("kind near needs x, y, z".to_string()),
            };
            let within = v["within"].as_f64().unwrap_or(3.0);
            Ok(DoneWhen::Near { x, y, z, within })
        }
        other => Err(format!(
            "kind \"{other}\" — kinds are reach_y, see_block, have_item, near"
        )),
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
            "Mark ONE numbered step of your standing plan as done. The next open step shows \
             as [next] in your observation.",
            json!({"type":"object","properties":{
                "step":{"type":"integer","description":"the step number to check off"}
            },"required":["step"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let Some(step) = input["step"].as_u64().and_then(|s| u32::try_from(s).ok()) else {
            return ToolResult::err("no step number given");
        };
        match self.0.shared.mark_plan_step_done(step) {
            Ok(Some(next)) => ToolResult::ok(format!("step {step} done — next: {next}")),
            Ok(None) => ToolResult::ok(format!(
                "step {step} done — that was the last open step"
            )),
            Err(e) => ToolResult::err(e),
        }
    }
}

/// Abandon one numbered plan step. The counterpart to `plan_step_done`: a step
/// can end because it was finished OR because the world refuted its premise,
/// and until this existed only the first could be said. Without it a refuted
/// step leaves the plan only via a full `set_plan` rewrite, which re-derives
/// from the same memories and puts the step straight back.
struct PlanStepImpossible(SkillCx);

#[async_trait]
impl Tool for PlanStepImpossible {
    fn spec(&self) -> ToolSpec {
        spec(
            "plan_step_impossible",
            "Drop ONE numbered step of your standing plan that you cannot complete. It stops \
             being [next] and shows as [dropped] with your reason. The steps after it are \
             unaffected.",
            json!({"type":"object","properties":{
                "step":{"type":"integer","description":"the step number to drop"},
                "why":{"type":"string","description":"why it can't be completed"}
            },"required":["step","why"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let Some(step) = input["step"].as_u64().and_then(|s| u32::try_from(s).ok()) else {
            return ToolResult::err("no step number given");
        };
        let why = input["why"].as_str().unwrap_or_default().trim();
        if why.is_empty() {
            return ToolResult::err("say why the step can't be completed");
        }
        match self.0.shared.mark_plan_step_impossible(step, why) {
            Ok(Some(next)) => ToolResult::ok(format!("step {step} dropped — next: {next}")),
            Ok(None) => {
                ToolResult::ok(format!("step {step} dropped — no open steps left in the plan"))
            }
            Err(e) => ToolResult::err(e),
        }
    }
}

/// Collapse literal backslash-escape runs into the characters they mean.
/// The model sometimes writes "\n" as literal backslash-n inside the plan
/// string; the stored plan then shows the backslashes in the observation, the
/// next rewrite re-escapes them, and the plan snowballs, blowing the arg
/// budget into "set_plan truncated" errors.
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

/// Strip the render artifacts back out of a plan the model echoed at us: the
/// `[done]`/`[next]` status prefixes and the `(plan set …)` provenance line that
/// `Shared::plan_rendered` adds for the observation. Re-sending the plan it just
/// read is the model's most natural way to rewrite it, and every round-trip
/// would otherwise bake another stamp line into the stored plan, re-rendered
/// into every future observation.
fn strip_plan_render(plan: &str) -> String {
    let lines: Vec<&str> = plan
        .lines()
        .filter(|l| {
            let t = l.trim();
            !(t.starts_with("(plan ") && t.ends_with(')'))
        })
        .collect();
    lines
        .iter()
        .map(|l| {
            let t = l.trim_end();
            let lead: String = t.chars().take_while(|c| c.is_whitespace()).collect();
            let body = t.trim_start();
            match body.strip_prefix("[done]").or_else(|| body.strip_prefix("[next]")) {
                Some(rest) => format!("{lead}{}", rest.trim_start()),
                None => t.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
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

/// Fold an auto-repair note ("(interpreted 'X' as Y)") into a finished tool
/// result — success or error, the model should always learn the canonical name.
/// The result stays ONE flat JSON object: a shaped result gains a `repair`
/// field in place, and prose is shaped here with the repair alongside it —
/// never glued after a closing brace (which re-wrapped the whole object as an
/// escaped `note` string, JSON nested in JSON).
fn with_note(mut res: ToolResult, note: Option<String>) -> ToolResult {
    let Some(n) = note else { return res };
    if res.content.starts_with('{') {
        res.content = controls::merge_repair(res.content, &n);
        return res;
    }
    let mut out = if res.is_error {
        controls::Outcome::unclassified_failure()
    } else {
        controls::Outcome::ok()
    };
    if !res.content.is_empty() {
        out = out.note(std::mem::take(&mut res.content));
    }
    res.content = out.repair(n).render().0;
    res
}

/// Fold a plain factual sentence into a finished result, same flatness rule as
/// `with_note` but under `note` — for sentences that are not name repairs.
fn with_plain_note(mut res: ToolResult, n: &str) -> ToolResult {
    res.content = controls::merge_note(res.content, n);
    res
}

struct Chat(SkillCx);

#[async_trait]
impl Tool for Chat {
    fn spec(&self) -> ToolSpec {
        spec(
            "chat",
            "Say something in game chat. Short, casual player-style messages. To answer a \
             message waiting in your observation's `chat` list, pass its id as reply_to — \
             answering clears it from the list.",
            json!({"type":"object","properties":{
                "message":{"type":"string"},
                "reply_to":{"type":"string","description":"id of the chat message this answers, e.g. c3"}
            },"required":["message"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let msg = input["message"].as_str().unwrap_or_default();
        if msg.is_empty() {
            return ToolResult::err("empty message");
        }
        // Resolve the reply target BEFORE the repeat guard: answering a dead
        // id is its own fact, and a refused send must not clear anything.
        let reply_to = match input.get("reply_to").and_then(|v| v.as_str()) {
            Some(s) => match parse_msg_id(s) {
                Some(id) => Some(id),
                None => {
                    return ToolResult::err(format!(
                        "reply_to {s:?} is not a message id (they look like c3)"
                    ));
                }
            },
            None => None,
        };
        if self.0.shared.is_repeat_chat(msg) {
            // The fact and nothing else — no harness-issued orders (C-O2).
            return ToolResult::err(
                "not sent — nearly identical to something you just said",
            );
        }
        if let Some(id) = reply_to {
            // Clearing is the reply's effect on his own view, so it happens
            // exactly when the send happens — never on a refused call.
            if !self.0.shared.clear_inbox_msg(id) {
                return ToolResult::err(format!(
                    "no message c{id} is waiting (already answered, or it scrolled off)"
                ));
            }
            self.0.bot.chat(msg);
            return ToolResult::ok(format!("said it — answered c{id}"));
        }
        self.0.bot.chat(msg);
        ToolResult::ok("said it")
    }
}

/// Parse the id of a chat-inbox message from the forms the model actually
/// writes back: `c3`, `#c3`, `[c3]`, or the bare `3` — the decorations are
/// ours (the rendered line starts `[c3]`), so they must all resolve.
fn parse_msg_id(s: &str) -> Option<u64> {
    let t = s.trim().trim_start_matches(['[', '#']).trim_end_matches(']');
    let t = t.strip_prefix(['c', 'C']).unwrap_or(t);
    if t.is_empty() || !t.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    t.parse().ok()
}

/// Chase and fight, until it dies, escapes, or Emil is in danger. A body macro,
/// not a control: a chase-and-swing loop is the kind of sustained thing a player
/// does with held keys, and steering it keypress by keypress from the brain would
/// cost a turn per swing. `hit` is the single swing at something already in
/// reach; this is the pursuit.
struct Hunt(SkillCx);

#[async_trait]
impl Tool for Hunt {
    fn spec(&self) -> ToolSpec {
        spec(
            "hunt",
            "Chase down a player or mob and fight it until it dies, escapes, or you are in \
             danger. Name something your observation lists — a player username, or a mob kind \
             like Zombie. Picks up drops in reach and reports the outcome. For one swing at \
             something already next to you, use hit instead.",
            json!({"type":"object","properties":{
                "target":{"type":"string","description":"a player username or mob kind you can see"}
            },"required":["target"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let raw = input["target"].as_str().unwrap_or_default().trim().to_string();
        if raw.is_empty() {
            return ToolResult::err("no target given");
        }
        // A player is hunted by NAME (they reconnect, respawn, move between
        // chunks — the name survives all of it); a mob by entity, since mobs
        // have no name to re-find them by.
        let is_player = {
            let snap = self.0.shared.snapshot.lock();
            snap.players.iter().any(|p| p.name == raw)
        };
        if is_player {
            let label = format!("hunting player {raw}");
            return self.0.enqueue_body(
                Activity::Hunt {
                    target: raw,
                    last_seen: Instant::now(),
                    last_goto: None,
                    swings: 0,
                },
                "hunt",
                label,
                &input,
            );
        }
        match resolve_hit_target(&self.0, &raw, Some(1)) {
            Ok(Target::Entity { entity, display }) => {
                // Combat engine (EMIL_COMBAT_ENGINE): `hunt` at a HOSTILE mob
                // is the same engagement order `hit` gives — by the surface's
                // own semantics hunt is the verb for a target beyond reach,
                // and it is the verb the model reaches for at distance. Same verified
                // start before the ack, same `engaging` ack shape, same
                // BodyDone completion — attributed to THIS call, tool name
                // "hunt", since that is the call the model made. Animals
                // (hunt's bread and butter), players, and anything not in the
                // monster snapshot keep the existing chase untouched.
                if self.0.shared.combat_engine() {
                    let hostile = {
                        let snap = self.0.shared.snapshot.lock();
                        snap.monsters.iter().any(|m| m.entity == entity)
                    };
                    if hostile {
                        let rx = crate::combat::request_engage(crate::combat::EngageOrder {
                            target: entity,
                            display,
                            tool: "hunt",
                            args: input.clone(),
                        });
                        return SkillCx::await_outcome(rx).await;
                    }
                }
                // Same standing fact as `hit`: the body keeps blast
                // distance from creepers, so a pursuit of one cannot be
                // walked (the engine branch above still fights them in
                // drills — its flinch owns the spacing there).
                let is_creeper = {
                    let snap = self.0.shared.snapshot.lock();
                    snap.monsters.iter().any(|m| {
                        m.entity == entity
                            && matches!(m.kind, azalea::registry::builtin::EntityKind::Creeper)
                    })
                };
                if is_creeper {
                    let (json, _) = controls::Outcome::fail(controls::Cause::Unreachable)
                        .fact("target", display)
                        .note("the body keeps blast distance from a creeper")
                        .render();
                    return ToolResult::err(json);
                }
                let label = format!("hunting the {display}");
                self.0.enqueue_body(
                    Activity::HuntMob {
                        target: entity,
                        kind_display: display,
                        last_seen: Instant::now(),
                        last_goto: None,
                        swings: 0,
                        last_dist: f64::MAX,
                        last_pos: None,
                        inv_before: None,
                        kill_at: None,
                        // Pursuit-until-dead: no swing cap, no hit bound.
                        max_swings: None,
                        approach_from: None,
                        crit_jump_at: None,
                    },
                    "hunt",
                    label,
                    &input,
                )
            }
            Ok(Target::Blocks { label, .. }) => ToolResult::err(format!(
                "{label} is a block, not something to hunt"
            )),
            Err(e) => no_target_err(e),
        }
    }
}


struct Goto(SkillCx);

#[async_trait]
impl Tool for Goto {
    fn spec(&self) -> ToolSpec {
        spec(
            "goto",
            "Walk to block coordinates (pathfinds around obstacles and cliffs). One call is \
             enough: the walk continues after your turn ends and you wake on arrival; \
             re-issuing the same destination is acknowledged, not restarted. Only reaches \
             places you could walk to.",
            json!({"type":"object","properties":{
                "target":{"type":"string","description":"where to walk: \"#3\" | a `see` cell like \"G2u-24.20\" | \"x,y,z\" | a player name you can see"},
                "x":{"type":"integer"},
                "y":{"type":"integer","description":"required with x/z — the height is part of the destination"},
                "z":{"type":"integer"},
                "allow_break":{"type":"boolean","description":"may break blocks in the way (default true)"}
            }}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        // ONE target syntax across the whole surface: `"#3"`, `"x,y,z"`, and
        // names all resolve the same way for hit/use/hunt/transfer/goto. A
        // model that learns a syntax from one tool will use it on the next one.
        let mut referenced: Option<crate::percept::Object> = None;
        let (x, y, z) = match input["target"].as_str().filter(|s| !s.trim().is_empty()) {
            Some(raw) => match resolve_hit_target(&self.0, raw, Some(1)) {
                Ok(Target::Blocks { positions, .. }) => {
                    let Some(p) = positions.first().copied() else {
                        return no_target_err(format!("nothing to walk to at {raw}"));
                    };
                    // Keep the object for the label/radius decision below.
                    referenced = self.0.shared.snapshot.lock().visible.object_by_ref(raw).cloned();
                    (p.x as f64, p.y as f64, p.z as f64)
                }
                // Walking to a creature is a moving target: take its position
                // now and let the walk end where it stood, exactly as
                // `follow` does. Chasing is `hunt`. The position comes from
                // the SAME unified lookup that resolved the entity (C4) — a
                // private re-search here can drop entity kinds the unified
                // lookup covers, desyncing "resolved" from "still visible".
                Ok(Target::Entity { entity, display }) => {
                    let at = {
                        let snap = self.0.shared.snapshot.lock();
                        activity::snap_entity_pos(&snap, entity).map(|(pos, _)| pos)
                    };
                    let Some(at) = at else {
                        return no_target_err(format!("lost sight of {display}"));
                    };
                    (at.x, at.y, at.z)
                }
                Err(e) => return no_target_err(e),
            },
            None => match goto_coords(&input) {
                Ok(v) => v,
                Err(res) => return res,
            },
        };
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
        //
        // The note carries the DISTANCE, because "you're already at (57,42,16)"
        // alone was answered 391 times in one episode by re-issuing the same
        // walk: it names the destination he asked for, and says nothing about
        // the target being under his own feet.
        if let Some(d) = dist.filter(|d| *d <= activity::ARRIVED_DIST) {
            return ToolResult::ok(format!(
                "({}, {}, {}) is {:.1} m away — you are already standing there",
                x as i64, y as i64, z as i64, d
            ));
        }
        // Same destination already walking/queued: re-issuing restarts the
        // pathfinder from scratch — the observed back-and-forth oscillation
        // that never arrives. Acknowledge and keep walking.
        if walk_already_going(&self.0.shared, pos) {
            return ToolResult::ok(format!(
                "already walking to ({}, {}, {})",
                x as i64, y as i64, z as i64
            ));
        }
        let timeout_s = goto_timeout_s(dist, self.0.shared.goto_cap_s());
        let label = match &referenced {
            Some(o) => format!("walking to #{} ({})", o.id, o.label),
            None => format!("walking to ({}, {}, {})", x as i64, y as i64, z as i64),
        };
        // Short hops are precise repositioning (sidestep for line of sight, a
        // one-block ledge): path to the exact block. Long treks keep the loose
        // radius — "near there" is the intent and exact-block goals make the
        // pathfinder grind on cluttered terrain.
        //
        // A referenced object is a SOLID block: standing on it is not a goal.
        // "Get within reach of it" is what the reference means.
        let radius = if referenced.is_some() {
            2.0
        } else if dist.is_some_and(|d| d < 6.0) {
            0.5
        } else {
            2.0
        };
        let act = Activity::Goto {
            pos,
            radius,
            started_nav: false,
            timeout_s,
            allow_break,
            saw_partial: false,
            progress: None,
            track_player: None,
        };
        // The one movement policy (C10): a sidestep inside arm's reach settles
        // within the turn; a real walk queues and wakes you on arrival.
        match dispatch_for(dist, activity::REACH_DIST) {
            Dispatch::Awaited => self.0.run_activity(act).await,
            Dispatch::Queued => self.0.enqueue_body(act, "goto", label, &input),
        }
    }
}

struct Follow(SkillCx);

/// How `follow` finds its target: the visible players list first (sight has
/// the freshest fix), else the locator channel — the bar keeps a non-sneaking
/// player addressable through walls (`Snapshot::locator`), which is exactly
/// what lets a follow continue around a corner instead of bouncing on
/// `no_target`. Combat stays sight-only on purpose: you can't swing at what
/// you can't see, so `hit`/`hunt` resolution (`named_entity_in`) is untouched.
///
/// Returns the walk goal and, when the own position is known, the distance.
/// A far-range locator entry (chunk/azimuth transmission) carries no exact
/// position — nothing concrete to walk to, stated as the miss it is.
pub(crate) fn follow_target(
    snap: &crate::types::Snapshot,
    name: &str,
) -> Result<(Vec3, Option<f64>), String> {
    if let Some(p) = snap.players.iter().find(|p| p.name == name) {
        return Ok((p.pos, snap.pos.map(|me| me.distance_to(p.pos))));
    }
    if let Some(l) = snap.locator.iter().find(|l| l.name == name) {
        return match l.pos {
            Some(p) => Ok((p, snap.pos.map(|me| me.distance_to(p)))),
            None => Err(format!(
                "your locator shows {name} {} but no closer fix",
                crate::percept::heard_where(&l.dir)
            )),
        };
    }
    Err(format!("no player named {name} in sight or on your locator"))
}

#[async_trait]
impl Tool for Follow {
    fn spec(&self) -> ToolSpec {
        spec(
            "follow",
            "Walk to a player and stand near them — someone you can see, or someone on your \
             locator (the walk keeps aiming at them while they move; ends on arrival — call \
             again to keep following).",
            json!({"type":"object","properties":{
                "target":{"type":"string","description":"a player name — in sight or on your locator"}
            },"required":["target"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        // `follow` IS a walk to where the player stands, and it behaves like
        // one (C10): the same `target` argument the rest of the surface takes,
        // goto's distance-scaled timeout instead of a flat 30 s (a far player
        // used to time the walk out by construction), goto's dedupe, and the
        // same awaited/queued split.
        let name = input["target"].as_str().unwrap_or_default().trim();
        if name.is_empty() {
            return no_target_err("no target given".into());
        }
        let (pos, dist) = {
            let snap = self.0.shared.snapshot.lock();
            match follow_target(&snap, name) {
                Ok(t) => t,
                Err(e) => return no_target_err(e),
            }
        };
        if dist.is_some_and(|d| d <= 2.5) {
            return ToolResult::ok(format!("you're already next to {name}"));
        }
        if walk_already_going(&self.0.shared, pos) {
            return ToolResult::ok(format!("already walking to {name}"));
        }
        let timeout_s = goto_timeout_s(dist, self.0.shared.goto_cap_s());
        let act = Activity::Goto {
            pos,
            radius: 2.5,
            started_nav: false,
            timeout_s,
            allow_break: true,
            saw_partial: false,
            progress: None,
            // Track the player while walking — the goal re-aims as they move
            // (a one-shot walk to where they stood arrives next to nobody).
            track_player: Some(name.to_string()),
        };
        match dispatch_for(dist, activity::REACH_DIST) {
            Dispatch::Awaited => self.0.run_activity(act).await,
            Dispatch::Queued => {
                self.0.enqueue_body(act, "follow", format!("walking to {name}"), &input)
            }
        }
    }
}

struct Wait(SkillCx);

#[async_trait]
impl Tool for Wait {
    fn spec(&self) -> ToolSpec {
        spec(
            "wait",
            "Deliberately do nothing until something is worth reacting to: until:\"morning\" (day breaks), until:\"chat\" (someone says something), or seconds:N of game time — give exactly one. The wait runs in your body like a walk does: the ack is not the wake, the result says why it ended, and anything that happens to you still wakes you early.",
            json!({"type":"object","properties":{
                "until":{"type":"string","enum":["morning","chat"]},
                "seconds":{"type":"integer","minimum":1,"maximum":600}}}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let until = input["until"].as_str();
        let secs = input["seconds"].as_u64();
        let (until, label) = match (until, secs) {
            (Some(_), Some(_)) | (None, None) => {
                let (json, _) = controls::Outcome::fail_phrased(controls::Cause::BadCall)
                    .note("give exactly one of until / seconds")
                    .render();
                return ToolResult::err(json);
            }
            (Some("morning"), None) => {
                // Already daytime: nothing to wait out — `no_effect`, the
                // `sneak` precedent (a call that changed nothing may not
                // claim it did). The old ok:true no-op cleared the repeated-
                // call breaker on every re-issue. `day_time` is the fact;
                // day breaks at tick 0, so at tick 11900 "already morning"
                // would be false.
                if let Some(t) = self.0.shared.day_time_now().filter(|t| *t < 12000) {
                    let (json, _) = controls::Outcome::fail(controls::Cause::NoEffect)
                        .fact("day_time", t)
                        .note("it is daytime")
                        .render();
                    return ToolResult::err(json);
                }
                (WaitUntil::Morning, "waiting for morning".to_string())
            }
            (Some("chat"), None) => (WaitUntil::Chat, "waiting for a reply".to_string()),
            (Some(other), None) => {
                let (json, _) = controls::Outcome::fail_phrased(controls::Cause::BadCall)
                    .fact("until", other)
                    .note("until is \"morning\" or \"chat\"")
                    .render();
                return ToolResult::err(json);
            }
            (None, Some(n)) => {
                let n = n.clamp(1, 600);
                (WaitUntil::GameSeconds(n), format!("waiting (~{n}s)"))
            }
        };
        // Baselines (chat epoch, day clock, wall cap) are captured on the
        // wait's FIRST body tick, not here: a wait can sit queued behind a
        // minutes-long walk, and enqueue-time baselines made it complete the
        // moment it started (`ok:true, waited_s:120` behind a 2-minute goto)
        // and let a chat line he had already seen count as the wake.
        self.0.enqueue_body(Activity::Wait { until, state: None }, "wait", label, &input)
    }
}

/// A resolved `hit`/`use` target: a list of block positions, or an entity.
///
/// One string field, several syntaxes that cannot overlap — that is what keeps
/// the call one shape (grammar-enforceable under `tool_choice:"required"`) while
/// still letting the model name the thing it is actually looking at. Every form
/// REFERS to something the observation already showed; none of them searches.
pub(crate) enum Target {
    Blocks {
        /// Front-first order the body should work through.
        positions: Vec<BlockPos>,
        /// PascalCase kind for messages; empty when only coordinates were given
        /// (the body reads the kind off the block it is pointed at).
        display: String,
        /// Short label for the queue/observation ("#3 (SpruceTree)").
        label: String,
    },
    Entity {
        entity: azalea::ecs::entity::Entity,
        display: String,
    },
}

/// Resolve a `target` string. The forms, in resolution order:
///
///   `"#3"`        — a numbered object from the observation's `objects` layer.
///   `"12,68,-4"`  — bare coordinates: ONE cell, named by where it is.
///   `"Zombie"` / `"Simon"` — a mob kind or player name the observation listed.
///
/// There is no word for "down" here, and that is deliberate. The
/// old `"underfoot"` form was the only target that named a DIRECTION rather
/// than a place, and it was also the only one that fanned a single call out
/// into a column of up to sixteen cells. Both properties pushed the same way:
/// it was the cheapest thing to write, it never had to resolve against
/// anything (plain Stone is not a notable object, so `#N` cannot name the wall
/// of a stone shaft), and one call committed to sixteen breaks with no
/// observation between them — so the body could open into a cave on block
/// seven and keep going. A coordinate is one cell and one decision; the
/// direction is his to hold, not a token the surface hands him.
///
/// `Err` carries what IS in view, which is information rather than a failed
/// search: a by-name query refused against a positive observation otherwise
/// leaves asking again as the only move.
pub(crate) fn resolve_hit_target(
    cx: &SkillCx,
    raw: &str,
    count: Option<usize>,
) -> Result<Target, String> {
    match target_syntax(raw) {
        TargetSyntax::Empty => Err(
            // No target, and no restatement of the schema: that is in the tool
            // spec he was given. Echoing it here teaches him he need not read it
            // (.claude/skills/harness-not-oracle).
            "no target given"
                .into(),
        ),
        TargetSyntax::Object => resolve_object(cx, raw.trim(), count),
        TargetSyntax::Coords(at) => Ok(Target::Blocks {
            positions: vec![at],
            display: String::new(),
            label: format!("({},{},{})", at.x, at.y, at.z),
        }),
        TargetSyntax::Pano => resolve_pano(cx, raw.trim()),
        TargetSyntax::Name => resolve_named_entity(cx, raw.trim()),
    }
}

/// A `see` cell token, resolved against the frame the observation actually
/// rendered (`Shared::pano_rendered`) — never against a fresher sweep, so the
/// id keeps meaning the block he read. The kind check lives in
/// `PanoFrame::resolve`: a token whose kind code doesn't match its cell
/// refuses rather than hitting a different block.
fn resolve_pano(cx: &SkillCx, raw: &str) -> Result<Target, String> {
    let frame = cx.shared.pano_rendered.lock().clone();
    let Some(frame) = frame else {
        return Err(format!("{raw} isn't in view"));
    };
    match frame.resolve(raw) {
        Some((pos, kind)) => Ok(Target::Blocks {
            positions: vec![pos],
            display: format!("{kind:?}"),
            label: format!("{raw} ({kind:?})"),
        }),
        None => Err(format!("{raw} isn't in view")),
    }
}

/// Which addressing form a `target` string is, decided WITHOUT touching the
/// world. Pure and total, so the dispatch itself is testable — the forms must
/// not overlap, and a silent reclassification (a coordinate read as a mob name)
/// would send a call somewhere the model never meant.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TargetSyntax {
    Empty,
    /// `"#3"` or a bare `"3"` — the model drops the hash sooner or later.
    Object,
    Coords(BlockPos),
    /// `"T8sw-6.15"` / `"6.15"` / `"up"` / `"down"` — a cell of the `see`
    /// panorama, resolved against the frame the observation rendered.
    Pano,
    /// A mob kind or player name the observation listed.
    Name,
}

pub(crate) fn target_syntax(raw: &str) -> TargetSyntax {
    let raw = raw.trim();
    if raw.is_empty() {
        return TargetSyntax::Empty;
    }
    let lower = raw.to_ascii_lowercase();
    // Coordinates FIRST: "12,68,-4" or "12 68 -4". All three must parse as
    // integers, so a player called "Ada" or a kind like "Zombie" can never be
    // read as one. Order matters — the object form below also accepts digits
    // followed by whitespace, so checking it first would swallow "12 68 -4" as
    // object #12 (caught by `target_syntaxes_do_not_overlap`).
    let parts: Vec<&str> =
        raw.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).collect();
    if parts.len() == 3 {
        let nums: Vec<i32> = parts.iter().filter_map(|s| s.parse::<i32>().ok()).collect();
        if nums.len() == 3 {
            return TargetSyntax::Coords(BlockPos::new(nums[0], nums[1], nums[2]));
        }
    }
    // `"#3"`, a bare `"3"`, or the whole rendered line copied back
    // (`"#1 CraftingTable"`) — see `VisibleSet::object_by_ref`.
    let after_hash = lower.trim_start_matches('#');
    let digits: String = after_hash.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !digits.is_empty() {
        let rest = &after_hash[digits.len()..];
        if rest.is_empty() || rest.starts_with(char::is_whitespace) {
            return TargetSyntax::Object;
        }
    }
    // A `see` cell token: `"T8sw-6.15"`, bare `"6.15"`, `"up"`/`"down"`.
    // After Object (a bare "3" stays an object ref — no '.'), and its own
    // syntax can't collide with coordinates (no ',') or names (no '.').
    if crate::pano::is_cell_token(raw) {
        return TargetSyntax::Pano;
    }
    TargetSyntax::Name
}

/// The cell Emil's own feet occupy, if his position is known. A placement
/// aimed HERE is a pillar move — there is no way to put a block where you are
/// standing without leaving the cell first — so the body owes it a jump. This
/// is read off the coordinate, not off a keyword: the surface names places,
/// and the technique follows from the geometry.
pub(crate) fn feet_cell(cx: &SkillCx) -> Option<BlockPos> {
    cx.shared.snapshot.lock().pos.map(BlockPos::from)
}

/// A numbered object from the observation's `objects` layer, resolved against
/// the SAME visibility pass the model read.
fn resolve_object(cx: &SkillCx, raw: &str, count: Option<usize>) -> Result<Target, String> {
    let snap = cx.shared.snapshot.lock();
    // A miss states the miss and stops — listing what IS in view would be the
    // harness volunteering perception; looking is `ping`'s job. That would
    // also make the refusal a substitute for perceiving, the dependency this
    // harness is trying not to train (.claude/skills/harness-not-oracle).
    let Some(o) = snap.visible.object_by_ref(raw) else {
        return Err(format!("{raw} isn't in view"));
    };
    let o = o.clone();
    let mut positions: Vec<BlockPos> =
        snap.visible.blocks.iter().filter(|b| b.object == o.id).map(|b| b.pos).collect();
    drop(snap);
    // Default: take the whole thing (chop the tree, clear the vein). An explicit
    // count still wins — a player may want three logs.
    let n = count.unwrap_or_else(|| positions.len().max(1)).clamp(1, 16);
    positions.truncate(n);
    Ok(Target::Blocks {
        display: format!("{:?}", o.kind),
        label: format!("#{} ({})", o.id, o.label),
        positions,
    })
}

/// A player name (exact) or an entity kind (nearest of that kind) the
/// observation listed.
fn resolve_named_entity(cx: &SkillCx, raw: &str) -> Result<Target, String> {
    let snap = cx.shared.snapshot.lock();
    named_entity_in(&snap, raw)
}

/// Pure core of `resolve_named_entity`: ONE lookup over every entity list the
/// snapshot carries — players (exact name), then monsters, animals, villagers
/// and vehicles by kind. The observation renders all five lists, so a name it
/// showed must resolve from any of them (D-trade).
pub(crate) fn named_entity_in(snap: &crate::types::Snapshot, raw: &str) -> Result<Target, String> {
    if let Some(p) = snap.players.iter().find(|p| p.name == raw) {
        return Ok(Target::Entity { entity: p.entity, display: p.name.clone() });
    }
    // `Sheep#2` names THIS animal, not the nearest of its kind — the handle
    // the animals percept renders (H-P). Only a non-empty kind prefix takes
    // this path: a bare "#3" is an object ref and never reaches here.
    if let Some((kind_raw, num)) = raw.rsplit_once('#')
        && !kind_raw.trim().is_empty()
            && let Ok(h) = num.trim().parse::<u32>() {
                let kf = fold_name(kind_raw.trim());
                for group in [&snap.animals, &snap.villagers, &snap.vehicles] {
                    if let Some(a) = group.iter().find(|a| {
                        a.handle == Some(h) && fold_name(&format!("{:?}", a.kind)) == kf
                    }) {
                        return Ok(Target::Entity {
                            entity: a.entity,
                            display: format!("{:?}#{h}", a.kind),
                        });
                    }
                }
                return Err(format!("no '{raw}' in sight"));
            }
    let folded = fold_name(raw);
    let same = |k: &EntityKind| fold_name(&format!("{k:?}")) == folded;
    if let Some(m) = snap.monsters.iter().find(|m| same(&m.kind)) {
        return Ok(Target::Entity { entity: m.entity, display: format!("{:?}", m.kind) });
    }
    // Each list is nearest-first, so `find` is the nearest of the kind.
    for group in [&snap.animals, &snap.villagers, &snap.vehicles] {
        if let Some(a) = group.iter().find(|a| same(&a.kind)) {
            return Ok(Target::Entity { entity: a.entity, display: format!("{:?}", a.kind) });
        }
    }
    // Same rule as `resolve_object`: the miss is the whole answer.
    Err(format!("no '{raw}' in sight"))
}

/// LEFT-CLICK. One control, no intent: the crosshair decides whether the swing
/// breaks a block or hits an entity, exactly as in vanilla.
struct Hit(SkillCx);

#[async_trait]
impl Tool for Hit {
    fn spec(&self) -> ToolSpec {
        spec(
            "hit",
            "Left-click: break a block, or strike a mob/player. Say WHAT to hit — \
             target=\"#3\" for a numbered object in your observation (\"#3\" means exactly \
             the object the observation numbered), target=\"T8sw-6.15\" for a cell of your \
             `see` panorama (the token as shown; it names exactly that block), \
             target=\"12,68,-4\" for one specific block by its \
             coordinates, or a name you can see like target=\"Zombie\". A cell or coordinate breaks \
             THAT ONE block and reports back, so you see what is behind it before you swing \
             again. The body equips the best tool you are CARRYING (backpack included) before \
             swinging and picks up what drops. On a mob or player it lands `count` swings \
             (default 1), walking in first when the target is beyond arm's reach — the call \
             queues then, like any other walk. A target that flees beyond where it stood ends \
             the hit with out_of_reach and the swings that landed; running one down until it \
             dies is hunt. \
             One call is enough — it continues after your turn ends; wait for the result.",
            json!({"type":"object","properties":{
                "target":{"type":"string","description":"\"#3\" | a `see` cell like \"T8sw-6.15\" | \"x,y,z\" | a mob kind or player name you can see"},
                "count":{"type":"integer","minimum":1,"maximum":16,"description":"how much of a \"#3\" object to take, or swings to land on a mob/player (cap 16); default: the whole object, or 1 swing. A coordinate is always one block."}
            },"required":["target"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let raw = input["target"].as_str().unwrap_or_default();
        let count = input["count"].as_i64().map(|n| n.clamp(1, 16) as usize);
        let target = match resolve_hit_target(&self.0, raw, count) {
            Ok(t) => t,
            Err(e) => return no_target_err(e),
        };
        match target {
            Target::Blocks { positions, display, label } => {
                if positions.is_empty() {
                    return no_target_err(format!("nothing to break at {label}"));
                }
                let wanted = positions.len();
                let cap_ms = self.0.shared.goto_cap_s().saturating_mul(1000);
                // The farthest target decides the dispatch: a sweep whose every
                // block is at arm's length (the single underfoot dig, the vein
                // beside you) settles in-turn; one that has to walk queues.
                let farthest = {
                    let snap = self.0.shared.snapshot.lock();
                    snap.pos.map(|p| {
                        positions
                            .iter()
                            .map(|b| p.distance_to(b.center()))
                            .fold(0.0f64, f64::max)
                    })
                };
                let act = Activity::Mine {
                    kind_display: display,
                    targets: positions,
                    broke: vec![],
                    wanted,
                    mined: 0,
                    tool: None,
                    got_before: None,
                    dig_base: None,
                    // Straight to Reach: the targets came out of the same
                    // visibility pass the model read, so re-planning them
                    // would be re-deriving a fact already established.
                    phase: MinePhase::Reach,
                    started_nav: false,
                    phase_start: Instant::now(),
                    dig_started: None,
                    dig_starts: 0,
                    cap_ms,
                    // Bare coordinates never came out of the visibility pass,
                    // and a panorama cell may be a turn stale (the body moves
                    // between render and act) — both must pass the same sight
                    // gate `use` runs (C9).
                    require_los: matches!(
                        target_syntax(raw),
                        TargetSyntax::Coords(_) | TargetSyntax::Pano
                    ),
                    deferred: 0,
                };
                match dispatch_for(farthest, activity::REACH_DIST) {
                    Dispatch::Awaited => self.0.run_activity(act).await,
                    Dispatch::Queued => {
                        self.0.enqueue_body(act, "hit", format!("breaking {label}"), &input)
                    }
                }
            }
            Target::Entity { entity, display } => {
                // Combat engine (EMIL_COMBAT_ENGINE): with
                // the engine on, `hit` at a HOSTILE mob is an engagement order
                // — the body sustains the whole fight at reflex timescale
                // (cooldown-timed swings, spacing, the creeper flinch) until
                // the target is down/lost or the brain issues a new body
                // action. The ack is verified on the tick thread before it is
                // sent ("engaging X" only if the engagement actually started),
                // and the real outcome arrives later as a BodyDone wake,
                // attributed to this call. Players and passive animals keep
                // the bounded-swing path either way — the engine fights mobs
                // the brain names, nothing else.
                if self.0.shared.combat_engine() {
                    let hostile = {
                        let snap = self.0.shared.snapshot.lock();
                        snap.monsters.iter().any(|m| m.entity == entity)
                    };
                    if hostile {
                        let rx = crate::combat::request_engage(crate::combat::EngageOrder {
                            target: entity,
                            display,
                            tool: "hit",
                            args: input.clone(),
                        });
                        return SkillCx::await_outcome(rx).await;
                    }
                }
                // Entities fall under the ONE movement rule (2026-08-10, the
                // goto parity fix): in reach the swings settle within the
                // turn (C10); farther, the call QUEUES and the body walks in
                // to a swing position first — beyond-the-bound used to refuse
                // outright, and blind combat spent whole single-call turns on
                // those refusals while the mob closed. What stays `hunt`'s
                // alone is pursuit: a target that flees beyond where it stood
                // ends the hit (`activity::hit_bail_bound`).
                let (dist, is_creeper) = {
                    let snap = self.0.shared.snapshot.lock();
                    (
                        activity::snap_entity_pos(&snap, entity).map(|(_, d)| d),
                        snap.monsters.iter().any(|m| {
                            m.entity == entity
                                && matches!(m.kind, azalea::registry::builtin::EntityKind::Creeper)
                        }),
                    )
                };
                let Some(dist) = dist else {
                    return no_target_err(format!("no {display} in sight"));
                };
                // The body keeps blast distance from creepers (the
                // `creeper_distance` reflex): an order to close on one would
                // be walked right back out, so it is refused with the
                // standing fact instead of churning.
                if is_creeper {
                    let (json, _) = controls::Outcome::fail(controls::Cause::Unreachable)
                        .fact("target", display)
                        .fact("dist_m", dist.round() as i64)
                        .note("the body keeps blast distance from a creeper")
                        .render();
                    return ToolResult::err(json);
                }
                let act = |approach_from: Option<f64>| Activity::HuntMob {
                    target: entity,
                    kind_display: display.clone(),
                    last_seen: Instant::now(),
                    last_goto: None,
                    swings: 0,
                    last_dist: f64::MAX,
                    last_pos: None,
                    inv_before: None,
                    kill_at: None,
                    max_swings: Some(count.unwrap_or(1) as u32),
                    approach_from,
                    crit_jump_at: None,
                };
                match dispatch_for(Some(dist), activity::HIT_ENTITY_BOUND) {
                    Dispatch::Awaited => self.0.run_activity(act(None)).await,
                    Dispatch::Queued => {
                        let label = format!("moving in to hit the {display}");
                        self.0.enqueue_body(act(Some(dist)), "hit", label, &input)
                    }
                }
            }
        }
    }
}

struct Craft(SkillCx);

#[async_trait]
impl Tool for Craft {
    fn spec(&self) -> ToolSpec {
        spec(
            "craft",
            "Make N of an item on the crafting grid (tools, planks, sticks, a furnace...) — uses a crafting table in reach when the recipe needs one. Grid recipes only; furnace recipes belong to smelt.",
            json!({"type":"object","properties":{
                "item":{"type":"string","description":"output item, e.g. Stick, WoodenPickaxe, Furnace"},
                "count":{"type":"integer","minimum":1,"maximum":64,"description":"output items to make (default 1, cap 64)"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, cx: &ToolCx) -> ToolResult {
        let res = self.run_inner(input, cx).await;
        // Every craft result — success, teaching error, or unknown-item miss —
        // carries this note while the dump is missing, so the old silent-stale-
        // recipe-table failure mode can never return unnoticed.
        if fallback_recipes_active() {
            with_plain_note(res, "(using minimal fallback recipe table — server dump missing)")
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
/// "Charcoal must be smelted" errors). Same planner as craft —
/// the recipe table routes by station — under the name that matches the
/// model's prior for the action.
struct Smelt(SkillCx);

#[async_trait]
impl Tool for Smelt {
    fn spec(&self) -> ToolSpec {
        spec(
            "smelt",
            "Smelt or cook N of an item in a furnace within reach, loading input and fuel from \
             your inventory. Furnace recipes only; grid recipes belong to craft. Call again to \
             collect finished output.",
            json!({"type":"object","properties":{
                "item":{"type":"string","description":"the OUTPUT you want, not the input"},
                "count":{"type":"integer","minimum":1,"maximum":64,"description":"output items to smelt (default 1, cap 64)"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let res = craft_impl(&self.0, input, "smelt").await;
        if fallback_recipes_active() {
            with_plain_note(res, "(using minimal fallback recipe table — server dump missing)")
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
    let have = inv_by_kind(&inv);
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
                start_foot: None,
                start_left: None,
                // Auto-placing a station beside us; nothing is aimed at an
                // interactable block, so there is nothing to suppress.
                sneak: false,
                phase: PlacePhase::Plan,
                phase_start: Instant::now(),
                acted: false,
                started_nav: false,
            })
            .await;
        if !res.is_error {
            return Some(format!(
                "(placed your {station:?} at ({},{},{}) first)",
                target.x, target.y, target.z
            ));
        }
    }
    None
}

/// The station a failed craft is blocked on, read STRUCTURALLY off the result
/// (`cause:"missing_station"` + the `station` fact) — never off prose. The
/// bootstrap used to key on "needs a crafting table", a sentence the result no
/// longer contains, so the carried-table retry silently stopped firing when
/// the failure became a machine cause.
fn missing_station_of(content: &str) -> Option<ItemKind> {
    let v: serde_json::Value = serde_json::from_str(content).ok()?;
    (v["cause"] == "missing_station").then(|| match v["station"].as_str() {
        Some("Furnace") => ItemKind::Furnace,
        _ => ItemKind::CraftingTable,
    })
}

async fn craft_impl(cx: &SkillCx, input: Value, tool: &str) -> ToolResult {
    {
        let item = input["item"].as_str().unwrap_or_default();
        if item.is_empty() {
            return ToolResult::err("no item named");
        }
        // Resolve the model-facing name to an ItemKind through the shared
        // normalizer (the same path every item-taking tool uses), then to a
        // recipe.
        let (hit, note) = cx.resolve_logged::<ItemKind>(tool, item);
        let kind = match hit {
            NameHit::Kind(k, _) => k,
            NameHit::DidYouMean(n) => {
                return ToolResult::err(format!("unknown item '{item}' — did you mean {n}?"));
            }
            NameHit::Miss => {
                return ToolResult::err(format!("unknown item '{item}'"));
            }
        };
        // The verb owns its recipe family (C18): `smelt` runs furnace recipes,
        // `craft` runs grid recipes, and the wrong family is a bad call — the
        // old table routed by whatever the item's first recipe happened to be,
        // which made the two verbs cosmetic ("smelt WoodenPickaxe" grid-crafted
        // one).
        let recipes = recipes_for_verb(kind, tool);
        let Some(recipe) = recipes.first() else {
            if !recipes_for(kind).is_empty() {
                let (json, _) = controls::Outcome::fail_phrased(controls::Cause::BadCall)
                    .fact("item", format!("{kind:?}"))
                    .fact(
                        "recipes",
                        if tool == "smelt" { "grid_only" } else { "furnace_only" },
                    )
                    .render();
                return ToolResult::err(json);
            }
            return ToolResult::err(format!("no recipe known for {kind:?}"));
        };
        let wanted = input["count"].as_i64().unwrap_or(1).clamp(1, 64) as u32;

        // Prerequisite chain (dump-derived): the recipe book's auto-fill as a
        // body skill. "craft WoodenPickaxe" with only logs held runs
        // logs→planks→sticks first and says so. The chain only converts held
        // items; a truly-missing base falls through to the single-craft path
        // and its teaching error.
        let mut chain_note = String::new();
        {
            let inv = cx.shared.snapshot.lock().inventory.clone();
            let mut have = inv_by_kind(&inv);
            let mut steps = vec![];
            if plan_craft_chain(kind, wanted, &mut have, 0, &mut steps).is_ok() && steps.len() > 1 {
                let mut made: Vec<String> = vec![];
                for &(k, n) in steps.iter().take(steps.len() - 1) {
                    let Some(step_recipe) =
                        recipes_for(k).into_iter().find(|r| r.station != Station::Furnace)
                    else {
                        break;
                    };
                    let res = cx.run_action(craft_activity(k, n, step_recipe.station)).await;
                    if res.is_error {
                        return with_note(
                            with_plain_note(
                                res,
                                &format!("(while auto-crafting the {k:?} this needs)"),
                            ),
                            note,
                        );
                    }
                    // WHAT THE STEP COST, not just what it produced. The chain
                    // spends materials the model never named — the terminal
                    // craft reports its own inputs, and these silent ones must
                    // too.
                    made.push(craft_step_cost(step_recipe, k, n));
                }
                if !made.is_empty() {
                    chain_note = format!("(first crafted {})", made.join(", "));
                }
            }
        }

        let mut res = cx.run_action(craft_activity(kind, wanted, recipe.station)).await;
        // Station bootstrap: the craft is blocked only on a station that the
        // inventory (or the chain) can provide — place it beside us and retry
        // once. Mirrors what any player does; the model still chose the craft.
        if res.is_error
            && let Some(si) = missing_station_of(&res.content)
                && let Some(pnote) = place_station_nearby(cx, si).await {
                    res = cx.run_action(craft_activity(kind, wanted, recipe.station)).await;
                    res = with_plain_note(res, &pnote);
                }
        if !chain_note.is_empty() {
            res = with_plain_note(res, &chain_note);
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

/// Resolve the item a `use` should act with: the named one, or whatever is in
/// hand. Returns `None` only when nothing is named AND nothing is held.
fn resolve_use_item(
    cx: &SkillCx,
    input: &Value,
) -> Result<(Option<ItemKind>, Option<String>), ToolResult> {
    match input["item"].as_str().filter(|s| !s.trim().is_empty()) {
        Some(raw) => {
            let (hit, note) = cx.resolve_logged::<ItemKind>("use", raw);
            match hit {
                NameHit::Kind(k, _) => Ok((Some(k), note)),
                NameHit::DidYouMean(n) => Err(ToolResult::err(
                    controls::Outcome::fail(controls::Cause::BadCall)
                        .fact("item", raw)
                        .note(format!("don't recognize '{raw}' — did you mean {n}?"))
                        .render()
                        .0,
                )),
                NameHit::Miss => Err(ToolResult::err(
                    controls::Outcome::fail(controls::Cause::MissingItem)
                        .fact("item", raw)
                        .note(format!("don't recognize any item called '{raw}'"))
                        .render()
                        .0,
                )),
            }
        }
        None => {
            // Whatever is held. `held` renders as "IronSword x1", so take the
            // leading name.
            let held = cx.shared.snapshot.lock().held.clone();
            let kind = held
                .as_deref()
                .and_then(|h| h.split_whitespace().next())
                .and_then(|n| ItemKind::from_str(&fold_name(n)).ok());
            Ok((kind, None))
        }
    }
}

/// Whether the block Emil would click intercepts a right-click, and therefore
/// needs a sneak for `intent:"hand"` to reach the item.
///
/// Reads the block at `at` out of the snapshot's own visibility pass when it is
/// there, and otherwise falls back to the ambient focus — both come from the
/// turn the model actually saw.
fn would_intercept(cx: &SkillCx, at: Option<BlockPos>) -> Option<BlockKind> {
    let snap = cx.shared.snapshot.lock();
    let kind = match at {
        Some(p) => snap.visible.blocks.iter().find(|b| b.pos == p).map(|b| b.kind),
        None => snap.focus.as_ref().map(|f| f.kind),
    }?;
    controls::intercepts_hand_use(kind).then_some(kind)
}

/// RIGHT-CLICK. One control; `intent` says which of the two things vanilla could
/// have meant by it.
struct Use(SkillCx);

#[async_trait]
impl Tool for Use {
    fn spec(&self) -> ToolSpec {
        spec(
            "use",
            "Right-click. intent=\"hand\" uses what you are HOLDING — eat food, place a block, \
             fill/empty a bucket, till dirt with a hoe, bone-meal a crop, light a fire, draw a \
             bow. intent=\"focus\" operates the THING YOU ARE LOOKING AT by its own function — \
             open a chest or furnace, flip a lever, open a door, sleep in a bed, mount a boat, \
             see a villager's trades. Both take an optional target (\"#3\", \"x,y,z\", or a \
             mob/player name). With no target, \"focus\" operates whatever the crosshair is \
             on, and \"hand\" applies the held item to your own body — only items usable on \
             yourself have that meaning (eating, drinking); a held block does nothing to your \
             body, so a placement always carries a target: \"x,y,z\" is the cell the placed \
             block ends up in. Placing a block at the coordinates you are standing in makes \
             the body jump and place under itself — one block, one block of height.",
            json!({"type":"object","properties":{
                "intent":{"type":"string","enum":["hand","focus"],"description":"\"hand\" = use the held item; \"focus\" = operate the thing you're aimed at"},
                "item":{"type":"string","description":"hand intent only; defaults to what you're already holding"},
                "target":{"type":"string","description":"\"#3\" | a `see` cell like \"S9w-13.16\" | \"x,y,z\" | a mob/player name; default: whatever is in focus"}
            },"required":["intent"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let raw_intent = input["intent"].as_str().unwrap_or_default();
        let Some(intent) = controls::UseIntent::parse(raw_intent) else {
            // The schema enum is `hand | focus` and nothing else parses (C12):
            // the refusal is the feedback, and it does not restate the schema.
            let (msg, _) = controls::Outcome::fail_phrased(controls::Cause::BadCall)
                .fact("intent", raw_intent)
                .render();
            return ToolResult::err(msg);
        };
        // A target may be named, or left to the ambient focus.
        let raw_target = input["target"].as_str().filter(|s| !s.trim().is_empty());
        // A right-click lands on ONE cell, always — `count` left with the
        // pillar it used to serve.
        let resolved = match raw_target {
            Some(raw) => match resolve_hit_target(&self.0, raw, Some(1)) {
                Ok(t) => Some(t),
                Err(e) => {
                    let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                        .intent(intent.as_str())
                        .note(e)
                        .render();
                    return ToolResult::err(msg);
                }
            },
            None => None,
        };
        match intent {
            controls::UseIntent::Focus => self.operate_focus(resolved, &input).await,
            controls::UseIntent::Hand => self.use_held(input, resolved).await,
        }
    }
}

impl Use {
    /// `intent:"focus"` — operate the thing being looked at, by its own function.
    /// The crosshair must be on it; the body aims for us, which is the nudge in
    /// this direction.
    async fn operate_focus(&self, resolved: Option<Target>, input: &Value) -> ToolResult {
        // No explicit target: use the ambient focus, which is the whole point of
        // having it in the observation.
        let target = match resolved {
            Some(t) => t,
            None => {
                let focus = self.0.shared.snapshot.lock().focus.clone();
                let Some(f) = focus else {
                    let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                        .intent("focus")
                        .fact("focus", "none")
                        .note("your crosshair is not on anything, and no target was named")
                        .render();
                    return ToolResult::err(msg);
                };
                Target::Blocks {
                    positions: vec![f.pos],
                    display: format!("{:?}", f.kind),
                    label: format!("{:?}", f.kind),
                }
            }
        };
        match target {
            Target::Blocks { positions, display, .. } => {
                let Some(&pos) = positions.first() else {
                    let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                        .intent("focus")
                        .render();
                    return ToolResult::err(msg);
                };
                // Refuse when the block has no interaction at all: there is no
                // reading of "operate this" for plain stone, so nothing can be
                // nudged into place and guessing would invent an action.
                let kind = BlockKind::from_str(&fold_name(&display)).ok();
                if let Some(k) = kind
                    && !controls::intercepts_hand_use(k) {
                        // The cause and the block are the whole answer; the old
                        // hint went on to name the verbs to use instead (C-O2).
                        let (msg, _) = controls::Outcome::fail_phrased(controls::Cause::FocusMismatch)
                            .intent("focus")
                            .fact("focus", format!("{k:?}"))
                            .render();
                        return ToolResult::err(msg);
                    }
                let dist = {
                    let snap = self.0.shared.snapshot.lock();
                    snap.pos.map(|p| p.distance_to(pos.center()))
                };
                let label = format!("using the {display}");
                let act = Activity::UseBlock {
                    pos,
                    display,
                    phase: UsePhase::Reach,
                    started_nav: false,
                    phase_start: Instant::now(),
                    state_before: None,
                };
                // Same movement policy as every other verb (C10): operate it
                // now if it is at arm's length, queue the walk if not.
                match dispatch_for(dist, activity::REACH_DIST) {
                    Dispatch::Awaited => self.0.run_activity(act).await,
                    Dispatch::Queued => self.0.enqueue_body(act, "use", label, input),
                }
            }
            Target::Entity { display, .. } => {
                // Mount / trade / talk to: the existing entity interaction,
                // addressed by the name the observation showed.
                self.0
                    .run_activity(Activity::InteractEntity {
                        query: display,
                        radius: 8.0,
                        trade_index: None,
                        dismount: false,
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
    }

    /// `intent:"hand"` — use what is held. The item decides what happens; the
    /// harness only makes sure the focus does not swallow the click.
    async fn use_held(&self, input: Value, resolved: Option<Target>) -> ToolResult {
        let (item, note) = match resolve_use_item(&self.0, &input) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let Some(item) = item else {
            let (msg, _) = controls::Outcome::fail(controls::Cause::MissingItem)
                .intent("hand")
                .note("your hand is empty and no item was named")
                .render();
            return ToolResult::err(msg);
        };
        let display = format!("{item:?}");

        // FOOD goes through the eat activity, which watches the hunger bar —
        // the one postcondition that is not a world read.
        let is_food = get_default_component::<
            azalea::inventory::components::Consumable,
        >(item)
        .is_some();
        if is_food && resolved.is_none() {
            let res = self
                .0
                .run_action(Activity::Eat {
                    want: Some(fold_name(&display)),
                    display: display.clone(),
                    phase: EatPhase::Select,
                    hunger_before: 0,
                    use_at: None,
                })
                .await;
            return with_note(res, note);
        }

        // Where is the click going? An explicit block target, else the focus.
        let at = match &resolved {
            Some(Target::Blocks { positions, .. }) => positions.first().copied(),
            _ => None,
        };
        // THE ONE RULE: if the block the click lands on runs its own
        // interaction, it eats the item use. Sneak suppresses it — vanilla's own
        // mechanism, and exactly what a player does to place a block against a
        // chest. Logged as a repair so the flywheel teaches the aim rather than
        // leaving Emil dependent on the harness.
        let intercepted = would_intercept(&self.0, at);
        if let Some(k) = intercepted {
            self.0.log.repair("use", &format!("focus={k:?}"), Some("sneak"), "nudge", true);
        }
        let sneak = intercepted.is_some();

        // A placeable item plus a target is a placement; anything else is the
        // item being applied. `BlockKind::from_str` IS the placeability test the
        // body applies, so this branch cannot claim something is placeable that
        // the body would then refuse.
        //
        // AN ITEM AIMED AT A CREATURE IS NEVER A PLACEMENT, however placeable it
        // is as a block. Half the food livestock wants is also a crop block —
        // `Wheat`, `Carrot`, `Potato` all parse as `BlockKind` — so without this
        // guard the placement branch would swallow the call and then find no
        // COORDINATE in a target that was an animal.
        let placeable = BlockKind::from_str(&fold_name(&display)).is_ok()
            && !matches!(resolved, Some(Target::Entity { .. }));
        if placeable {
            let feet = feet_cell(&self.0);
            // A `see` cell token names a BLOCK and the faces of it he can see —
            // air is never rendered, so a token can never be the empty cell a
            // block goes into. Placing against a face is the vanilla
            // right-click, and the panorama has been showing those faces all
            // along: the new block lands on the far side of one. Coordinates
            // keep naming the destination cell itself; the two syntaxes stay
            // unambiguous because only one of them can name air.
            let at = match (input["target"].as_str(), at) {
                (Some(raw), Some(anchor)) if matches!(target_syntax(raw), TargetSyntax::Pano) => {
                    match crate::pano::place_cell(raw, anchor, feet) {
                        Some(cell) => Some(cell),
                        None => {
                            let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                                .intent("hand")
                                .fact("item", display)
                                .fact("target", raw)
                                .note("that cell shows no face to place against")
                                .render();
                            return ToolResult::err(msg);
                        }
                    }
                }
                (_, at) => at,
            };
            // A placement aimed at the cell he is STANDING IN is a pillar move,
            // and the geometry says so on its own: you cannot put a block where
            // your own body is without leaving first, so the body jumps. Read
            // off the coordinate rather than a keyword — the surface names
            // places, and the technique follows. One block per call.
            let pillar = at.is_some() && at == feet;
            if pillar {
                // The jump timing is owned by the body: climbing is a
                // technique, not a tool.
                let res = self
                    .0
                    .run_activity(Activity::PlaceBlock {
                        item,
                        display,
                        pillar: true,
                        target: BlockPos::default(),
                        against: None,
                        wanted: 1,
                        placed: 0,
                        base_foot: None,
                        start_foot: None,
                        start_left: None,
                        sneak,
                        phase: PlacePhase::Pillar,
                        phase_start: Instant::now(),
                        acted: false,
                        started_nav: false,
                    })
                    .await;
                return with_note(res, note);
            }
            // Placing against a named object means the free cell above the
            // member the eye is closest to — the one unambiguous face of an
            // arbitrary blob. Bare coordinates name the cell itself; a `see`
            // token already became the cell on the far side of its face above.
            let target = match (&resolved, input["target"].as_str()) {
                (Some(Target::Blocks { positions, label, .. }), Some(raw))
                    if raw.trim().starts_with('#') =>
                {
                    let _ = label;
                    positions.first().map(|p| BlockPos::new(p.x, p.y + 1, p.z))
                }
                _ => at,
            };
            let Some(target) = target else {
                let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                    .intent("hand")
                    .fact("item", display)
                    .note("no target given")
                    .render();
                return ToolResult::err(msg);
            };
            let res = self
                .0
                .run_activity(Activity::PlaceBlock {
                    item,
                    display,
                    pillar: false,
                    target,
                    against: None,
                    wanted: 1,
                    placed: 0,
                    base_foot: None,
                    start_foot: None,
                    start_left: None,
                    sneak,
                    phase: PlacePhase::Plan,
                    phase_start: Instant::now(),
                    acted: false,
                    started_nav: false,
                })
                .await;
            return with_note(res, note);
        }

        // Not placeable: apply the item. Block target (bucket, hoe, bone meal,
        // flint & steel), entity target (feed, bow), or neither (drink, rod).
        let aim = match &resolved {
            Some(Target::Entity { entity, .. }) => Some(*entity),
            _ => None,
        };
        // Where that creature stands right now — read once, for the dispatch
        // decision only (the body re-reads it every tick as it walks).
        let aim_pos = aim.and_then(|e| {
            let ecs = self.0.bot.ecs.write();
            ecs.get::<azalea::entity::Position>(e).map(|p| **p)
        });
        let label = match at {
            Some(p) => format!("using {display} at ({},{},{})", p.x, p.y, p.z),
            None => format!("using {display}"),
        };
        let act = Activity::UseItem {
                item,
                display,
                target: at,
                aim,
                // Bow/crossbow/trident need a real draw. Derived from the item
                // rather than asked for: a charge time is mechanism.
                hold_ms: if matches!(
                    item,
                    ItemKind::Bow | ItemKind::Crossbow | ItemKind::Trident
                ) {
                    1100
                } else {
                    0
                },
                sneak,
                phase: UseItemPhase::Plan,
                phase_start: Instant::now(),
                acted: false,
                started_nav: false,
                state_before: None,
                held_before: None,
        };
        // Same movement policy as every other verb (C10): apply it now if the
        // block is at arm's length, queue the walk if it is not. An entity aim
        // (feeding, a drawn bow) and a bare use have no block to walk to —
        // `dispatch_for` reads a MISSING distance as "far", so they have to be
        // held out of the queue explicitly or the click never lands at all.
        let res = match at {
            // Entity aim: the body may have to walk over, so it yields the turn
            // like any other walk; a bare use (eating, drinking) is instant and
            // stays awaited.
            None if aim.is_some() => {
                let dist = {
                    let snap = self.0.shared.snapshot.lock();
                    match (snap.pos, aim_pos) {
                        (Some(b), Some(t)) => Some(b.distance_to(t)),
                        _ => None,
                    }
                };
                match dispatch_for(dist, activity::ENTITY_REACH) {
                    Dispatch::Awaited => self.0.run_activity(act).await,
                    Dispatch::Queued => self.0.enqueue_body(act, "use", label, &input),
                }
            }
            None => self.0.run_activity(act).await,
            Some(p) => {
                let dist = self.0.shared.snapshot.lock().pos.map(|b| b.distance_to(p.center()));
                match dispatch_for(dist, activity::REACH_DIST) {
                    Dispatch::Awaited => self.0.run_activity(act).await,
                    Dispatch::Queued => self.0.enqueue_body(act, "use", label, &input),
                }
            }
        };
        with_note(res, note)
    }
}

/// Parse a transfer list (`[{item, count?}]`) into folded `(kind, count)` pairs,
/// validating (and repairing) every item name up front through the shared
/// resolver. Collects repair notes into `notes`.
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
        let (hit, note) = cx.resolve_logged::<ItemKind>("transfer", name);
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

/// Move stacks between Emil and a container. The item-movement half of the old
/// `use_chest`; `use {intent:"focus"}` is the looking-inside half.
struct Transfer(SkillCx);

#[async_trait]
impl Tool for Transfer {
    fn spec(&self) -> ToolSpec {
        spec(
            "transfer",
            "Move whole stacks between you and a container you can see (chest, barrel, or a \
             slot-driven station): put stores items in, take pulls items out, and either may be \
             empty (just looking reports the contents). Both together is one trip. Reports what \
             moved and what the container holds.",
            json!({"type":"object","properties":{
                "target":{"type":"string","description":"the container: \"#3\" | a `see` cell | \"x,y,z\"; default: whatever is in focus"},
                "put":{"type":"array","items":{"type":"object","properties":{
                    "item":{"type":"string"},"count":{"type":"integer","minimum":1,"maximum":2304,"description":"items to move (default: every one)"}},"required":["item"]}},
                "take":{"type":"array","items":{"type":"object","properties":{
                    "item":{"type":"string"},"count":{"type":"integer","minimum":1,"maximum":2304,"description":"items to move (default: every one)"}},"required":["item"]}}
            }}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        // Target the named container, or the one in focus.
        let pos = match input["target"].as_str().filter(|s| !s.trim().is_empty()) {
            Some(raw) => match resolve_hit_target(&self.0, raw, Some(1)) {
                Ok(Target::Blocks { positions, .. }) => positions.first().copied(),
                Ok(Target::Entity { display, .. }) => {
                    let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                        .fact("target", display)
                        .note("that's a creature, not a container")
                        .render();
                    return ToolResult::err(msg);
                }
                Err(e) => {
                    let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                        .note(e)
                        .render();
                    return ToolResult::err(msg);
                }
            },
            None => self.0.shared.snapshot.lock().focus.as_ref().map(|f| f.pos),
        };
        let Some(pos) = pos else {
            let (msg, _) = controls::Outcome::fail(controls::Cause::NoTarget)
                .fact("focus", "none")
                .note("no container named and none in focus")
                .render();
            return ToolResult::err(msg);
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
        let dist = {
            let snap = self.0.shared.snapshot.lock();
            snap.pos.map(|p| p.distance_to(pos.center()))
        };
        let act = Activity::Chest {
            pos,
            put,
            take,
            phase: ChestPhase::Reach,
            started_nav: false,
            opened: false,
            phase_start: Instant::now(),
            inv_before: None,
        };
        // Same movement policy as every other verb (C10).
        let res = match dispatch_for(dist, activity::REACH_DIST) {
            Dispatch::Awaited => self.0.run_activity(act).await,
            Dispatch::Queued => self.0.enqueue_body(
                act,
                "transfer",
                format!("moving stacks at ({},{},{})", pos.x, pos.y, pos.z),
                &input,
            ),
        };
        with_note(res, note)
    }
}


/// The shift key as a control. No activity and no ECS: the tool flips
/// `Shared::sneak_held` (the brain task must never touch the ECS) and
/// `activity::tick` applies it on the next tick, exactly like a key press
/// arriving between frames. Everything the key does from there is the game's
/// own semantics — slow careful movement with azalea's vanilla edge-guard
/// (`maybe_back_off_from_edge` keys off this state), and the server dismounting
/// a ridden vehicle on the shift flag — not harness behavior.
struct Sneak(SkillCx);

#[async_trait]
impl Tool for Sneak {
    fn spec(&self) -> ToolSpec {
        spec(
            "sneak",
            "Hold or release SHIFT, your sneak key. \"on\":true holds it until you release it \
             with \"on\":false — while held you move slowly and carefully and will not walk off \
             an edge, and holding it while riding a boat or minecart gets you out. The \
             observation shows `sneaking` while it is held.",
            json!({"type":"object","properties":{
                "on":{"type":"boolean","description":"true = hold the key, false = release it"}
            },"required":["on"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let Some(on) = input["on"].as_bool() else {
            return ToolResult::err("say on: true to hold or false to release");
        };
        let was = self.0.shared.sneak_held.swap(on, Ordering::Relaxed);
        let (json, is_error) = if was == on {
            controls::Outcome::fail(controls::Cause::NoEffect).fact("sneaking", on).render()
        } else {
            controls::Outcome::ok().fact("sneaking", on).render()
        };
        if is_error { ToolResult::err(json) } else { ToolResult::ok(json) }
    }
}

struct Drop(SkillCx);

#[async_trait]
impl Tool for Drop {
    fn spec(&self) -> ToolSpec {
        spec(
            "drop",
            "Toss items from your inventory onto the ground in front of you — to give them to a \
             player, or to make room.",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "count":{"type":"integer","minimum":1,"maximum":2304,"description":"items to toss (default: one stack of 64)"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let item = input["item"].as_str().unwrap_or_default();
        if item.is_empty() {
            return ToolResult::err("no item named");
        }
        let (hit, note) = self.0.resolve_logged::<ItemKind>("drop", item);
        let kind = match hit {
            NameHit::Kind(k, _) => k,
            NameHit::DidYouMean(n) => {
                return ToolResult::err(format!("unknown item '{item}' — did you mean {n}?"));
            }
            NameHit::Miss => return ToolResult::err(format!("unknown item '{item}'")),
        };
        let display = format!("{kind:?}");
        let wanted = input["count"].as_i64().unwrap_or(64).clamp(1, 2304) as u32;
        let res = self
            .0
            .run_action(Activity::DropItem {
                want: fold_name(&display),
                display,
                wanted,
                dropped: 0,
                count_before: None,
                done_at: None,
            })
            .await;
        with_note(res, note)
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
            "Your memory of what HAPPENED, so you still have it later: what you tried and what the world did, what a player told you, what you found and where. Not plans, not intentions — those go in `plan`. `op` picks what to do with the memory called `name`: \"save\" stores a new one (default), \"replace\" overwrites the one you already have under that name, and \"forget\" drops it. Comes back to you when it is relevant. Memories never expire on their own: each comes back independently, so one that has stopped being true keeps coming back beside whatever was saved about it later, until it is replaced or forgotten.",
            json!({"type":"object","properties":{
                "name":{"type":"string","description":"short title, e.g. 'Simon's tower location'"},
                "body":{"type":"string","description":"the memory itself, 1-3 sentences. Not needed to forget."},
                "op":{"type":"string","enum":["save","replace","forget"],"description":"save (default), replace, or forget"}
            },"required":["name"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let name = input["name"].as_str().unwrap_or_default().trim();
        let body = input["body"].as_str().unwrap_or_default().trim();
        let op = input["op"].as_str().unwrap_or("save").trim();
        if name.is_empty() {
            return ToolResult::err("give a name");
        }

        match op {
            // Report the count, not a verdict: 0 means there was nothing under
            // that name, which is a fact about his call and the thing he needs
            // to know — his correction did NOT land.
            "forget" => {
                return match self.0.forget_memory(name) {
                    0 => ToolResult::err(format!("no memory called \"{name}\"")),
                    n => ToolResult::ok(format!("forgot \"{name}\" ({n} entr{})", if n == 1 { "y" } else { "ies" })),
                };
            }
            "replace" => {
                if body.is_empty() {
                    return ToolResult::err("give a body to replace it with");
                }
                return match self.0.replace_memory(name, body) {
                    0 => ToolResult::err(format!("no memory called \"{name}\" — nothing was replaced")),
                    n => ToolResult::ok(format!("replaced \"{name}\" ({n} entr{})", if n == 1 { "y" } else { "ies" })),
                };
            }
            "save" => {}
            other => return ToolResult::err(format!("unknown op \"{other}\" — save, replace or forget")),
        }

        if body.is_empty() {
            return ToolResult::err("give both name and body");
        }
        let m = NewMemory {
            name: name.to_string(),
            // The title doubles as the recall-relevance description.
            description: name.to_string(),
            kind: "memory".to_string(),
            body: body.to_string(),
        };
        match self.0.remember(m) {
            Some(id) => {
                // A duplicate absorbed by the near-duplicate guard must not be
                // answered exactly like a fresh write, or a model writing the
                // same memory twice gets no signal that the second call stored
                // nothing. The id is unchanged on a dedupe, which is what
                // `already` reports.
                if id.starts_with("dup:") {
                    ToolResult::ok(format!(
                        "already remembered \"{name}\" — nothing new stored"
                    ))
                } else {
                    ToolResult::ok(format!("remembered \"{name}\""))
                }
            }
            None => ToolResult::err("give both name and body"),
        }
    }
}

#[cfg(test)]
mod tests {

    /// First recipe producing `item` (existence check / primary shortage
    /// report). Test-only, so it lives here — a mid-file `#[cfg(test)]`
    /// truncates the taxonomy wiring scan in controls.rs, which cuts each
    /// file at its FIRST test marker.
    fn recipe_for(item: ItemKind) -> Option<&'static super::Recipe> {
        super::table().iter().find(|r| r.output == item)
    }
    use super::goto_timeout_s;
    use super::fold_name;
    use super::{canon, resolve_name, NameHit, RepairKind};
    use super::{craft_step_cost, fallback_recipes, recipes_for, Ingredient};
    use crate::types::Station;
    use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
    use std::str::FromStr;

    /// The live tool surface as request bytes (T0): specs from
    /// `all()`, in the order lc-agent sends them (its tool registry is a
    /// BTreeMap keyed by spec name, so requests carry specs name-sorted, not in
    /// registration order), serialized by lc-provider's own `tools_json` — the
    /// function `build_body` itself uses for `body["tools"]`. One serialization
    /// path, so the dump cannot drift from a live request.
    ///
    /// `all()` needs a `SkillCx`; specs never touch the world, so a headless
    /// `Client` over an empty ECS and a throwaway episode log are enough.
    fn render_live_tool_surface() -> String {
        use lc_core::{MemoryWriter, NewMemory};
        use std::sync::Arc;

        struct NoDiary;
        impl MemoryWriter for NoDiary {
            fn remember(&self, _m: NewMemory) -> Option<String> {
                None
            }
        }

        let ecs = Arc::new(parking_lot::RwLock::new(azalea::ecs::world::World::new()));
        let entity = ecs.write().spawn_empty().id();
        // Unique per CALL, not per process: two tests render the surface (the
        // dump lockstep and the corpus gate) and cargo runs them in parallel,
        // so a pid-keyed directory had one of them delete the other's log
        // out from under it mid-construction.
        static NTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "emil-tools-dump-{}-{}",
            std::process::id(),
            NTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let log = crate::episode::EpisodeLog::create(
            dir.to_str().unwrap(),
            "Emil",
            "none",
            "",
            true,
            0,
            serde_json::json!({}),
        )
        .unwrap();
        let cx = super::SkillCx {
            bot: azalea::Client::new(entity, ecs),
            shared: crate::types::Shared::default(),
            log: Arc::new(log),
        };
        let tools = super::all(&cx, Arc::new(NoDiary));
        let _ = std::fs::remove_dir_all(&dir);

        // Same map, same key, same last-wins semantics as Agent::new.
        let by_name: std::collections::BTreeMap<String, lc_core::ToolSpec> =
            tools.into_iter().map(|t| (t.spec().name, t.spec())).collect();
        let specs: Vec<lc_core::ToolSpec> = by_name.into_values().collect();
        let mut out = serde_json::to_string_pretty(&lc_provider::tools_json(&specs)).unwrap();
        out.push('\n');
        out
    }

    fn tool_dump_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/mc/tools_controls1.json")
    }

    /// `reply_to` resolves every decoration the model plausibly copies back
    /// from the rendered `[c3]` — and nothing that isn't an id.
    #[test]
    fn reply_to_ids_parse_from_every_rendered_decoration() {
        for form in ["c3", "C3", "#c3", "[c3]", "3", " c3 "] {
            assert_eq!(super::parse_msg_id(form), Some(3), "{form:?}");
        }
        for junk in ["", "c", "bob", "c3 tree", "3rd", "[c3] <bob> hi"] {
            assert_eq!(super::parse_msg_id(junk), None, "{junk:?}");
        }
    }

    /// T0: regenerates `data/mc/tools_controls1.json` when EMIL_DUMP_TOOLS=1
    /// (never by default — a silent rewrite would let the lockstep test below
    /// pass through any surface change unnoticed) and pins that regeneration
    /// is deterministic: two independent constructions render identical bytes.
    #[test]
    fn dump_tool_schemas() {
        let fresh = render_live_tool_surface();
        assert_eq!(fresh, render_live_tool_surface(), "tool-surface dump is nondeterministic");
        if std::env::var("EMIL_DUMP_TOOLS").is_ok_and(|v| v != "0") {
            std::fs::write(tool_dump_path(), &fresh).unwrap();
        }
    }

    /// Lockstep (T0/T5): the committed dump byte-equals a fresh dump of the
    /// live surface. Fails on any tool added, removed, renamed, or reworded
    /// until the dump is regenerated — the dump is the single source of truth
    /// for the SFT builder and trainer, and a stale one is the "tool table an
    /// era behind the bot" finding all over again.
    #[test]
    fn tools_controls1_dump_matches_live_surface() {
        let on_disk = std::fs::read_to_string(tool_dump_path()).expect(
            "data/mc/tools_controls1.json missing — regenerate: \
             EMIL_DUMP_TOOLS=1 cargo test -p emil-bot dump_tool_schemas",
        );
        assert_eq!(
            on_disk,
            render_live_tool_surface(),
            "data/mc/tools_controls1.json is stale: the live tool surface changed. \
             Regenerate with EMIL_DUMP_TOOLS=1 cargo test -p emil-bot dump_tool_schemas — \
             and remember this is a model-visible change (era-cut rules, HARNESS_FIXPLAN §0)"
        );
    }

    /// THE KNOWLEDGE CORPUS MAY NOT NAME TOOLS. It is game knowledge — what is
    /// true about Minecraft — and the tool surface is a fact about this harness,
    /// which changes underneath it. Nothing tests prose, so a tool call written
    /// by hand into a corpus sheet survives every refactor as a lie that is
    /// retrieved and believed.
    ///
    /// This is not hypothetical: `vertical-movement-escape.md` once told him
    /// `place_block{item: Dirt, under_self: true, count: N}` was "the tool call"
    /// for climbing out of a hole, long after `place_block` was deleted —
    /// and he spent hours sealed in a shaft trying to use it.
    ///
    /// So the rule is total rather than a denylist of names already dead: a
    /// sheet may describe the TECHNIQUE ("jump and place a block in the cell
    /// your feet just left") and never the call. The call is in the tool spec,
    /// which is generated from this file and pinned by the dump test above.
    #[test]
    fn the_knowledge_corpus_names_no_tools() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../data/datasets/knowledge");
        // `data/datasets/` is gitignored — the corpus is a working-tree asset,
        // not a checked-in one. Nothing to gate on a fresh clone; on a box that
        // has it, gate hard.
        if !dir.is_dir() {
            return;
        }
        let live: Vec<String> = serde_json::from_str::<serde_json::Value>(
            &render_live_tool_surface(),
        )
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap().to_string())
        .collect();

        let mut sins: Vec<String> = vec![];
        let mut sheets = 0usize;
        for entry in std::fs::read_dir(&dir).expect("knowledge corpus dir").flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "md") {
                continue;
            }
            sheets += 1;
            let text = std::fs::read_to_string(&path).unwrap();
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            for (n, line) in text.lines().enumerate() {
                // A live tool name inside a code span is the corpus reaching
                // for the surface.
                for t in &live {
                    if line.contains(&format!("`{t}`")) || line.contains(&format!("`{t}{{")) {
                        sins.push(format!("{name}:{}: names the `{t}` tool", n + 1));
                    }
                }
                // `word{` is the shape of a call whatever the word is — this is
                // what catches a tool that no longer exists at all.
                for (i, _) in line.match_indices('{') {
                    let word: String = line[..i]
                        .chars()
                        .rev()
                        .take_while(|c| c.is_ascii_lowercase() || *c == '_')
                        .collect();
                    if word.len() >= 3 {
                        let word: String = word.chars().rev().collect();
                        sins.push(format!("{name}:{}: `{word}{{...}}` is a tool call", n + 1));
                    }
                }
            }
        }
        assert!(sheets > 10, "corpus not found — only {sheets} sheets read from {dir:?}");
        assert!(
            sins.is_empty(),
            "the knowledge corpus is naming tool calls; describe the technique instead:\n  {}",
            sins.join("\n  ")
        );
    }

    /// `hit`/`use`/`hunt`/`transfer` all take ONE `target` string, so the whole
    /// surface depends on these four syntaxes never overlapping. A silent
    /// reclassification — a coordinate read as a mob name, a player called
    /// "Down" read as the block underfoot — sends a call somewhere the model
    /// never meant, and would look like the harness ignoring him.
    #[test]
    fn target_syntaxes_do_not_overlap() {
        use super::{target_syntax, TargetSyntax as T};
        use azalea::BlockPos;

        assert_eq!(target_syntax(""), T::Empty);
        assert_eq!(target_syntax("   "), T::Empty);

        // The direction words are NOT a target form.
        // They fall through to `Name`, which refuses honestly ("no 'down' in
        // sight") and — unlike an `ok:true` — is visible to the repeat breaker.
        // A word for "down" is a word for a direction, and every other target
        // form names a place; keeping it made the one call that fanned out into
        // sixteen unobserved breaks also the cheapest one to write.
        for s in ["underfoot", "UNDERFOOT", " down ", "below", "under", "feet"] {
            assert_eq!(target_syntax(s), T::Name, "{s:?}");
        }

        // Object references, with and without the hash.
        assert_eq!(target_syntax("#3"), T::Object);
        assert_eq!(target_syntax("3"), T::Object);
        assert_eq!(target_syntax("#12"), T::Object);

        // Coordinates, comma- or space-separated, negatives included.
        assert_eq!(target_syntax("12,68,-4"), T::Coords(BlockPos::new(12, 68, -4)));
        assert_eq!(target_syntax("12 68 -4"), T::Coords(BlockPos::new(12, 68, -4)));
        assert_eq!(target_syntax(" -1, 0 , 5 "), T::Coords(BlockPos::new(-1, 0, 5)));

        // `see` panorama cells — the token as rendered, or its bare dotted id.
        // A bare "3" stays an object ref (no dot), a bare "down" stays prose.
        assert_eq!(target_syntax("T8sw-6.15"), T::Pano);
        assert_eq!(target_syntax("13.16"), T::Pano);
        assert_eq!(target_syntax("L5swd/T8sw-6.11"), T::Pano);
        assert_eq!(target_syntax("G1u-down"), T::Pano);
        assert_eq!(target_syntax("S9w-13.16:w"), T::Pano);

        // The whole rendered line, copied back verbatim — the most natural
        // thing for a model to do with a list it was just shown.
        assert_eq!(target_syntax("#1 CraftingTable"), T::Object);
        assert_eq!(target_syntax("#3 BirchTree (28,70,-5) 5m NW"), T::Object);
        assert_eq!(target_syntax("3 SpruceTree"), T::Object);
        // …but an id glued to more word characters is prose, not a reference.
        assert_eq!(target_syntax("3rd tree"), T::Name);

        // A label glued to a position (`"Cobblestone@28,72,-5"`) is NOT
        // accepted, deliberately: it is a made-up syntax, and teaching the
        // harness to swallow it removes the refusal the model would have
        // learned from. The refusal is the feedback.
        assert_eq!(target_syntax("Cobblestone@28,72,-5"), T::Name);

        // Names — and crucially, things that merely LOOK numeric-ish are not
        // coordinates. Two numbers is not a position; a name among numbers is
        // not a position either.
        assert_eq!(target_syntax("Zombie"), T::Name);
        assert_eq!(target_syntax("Simon"), T::Name);
        assert_eq!(target_syntax("12,68"), T::Name);
        assert_eq!(target_syntax("12,68,-4,9"), T::Name);
        assert_eq!(target_syntax("12,sixty,4"), T::Name);
        // A player may legitimately be called this; the exact-match reserved
        // words win, but anything longer stays a name.
        assert_eq!(target_syntax("Downhill"), T::Name);
        assert_eq!(target_syntax("Feetsie"), T::Name);
    }

    /// ONE COORDINATE, ONE BLOCK, ONE DECISION — the property that replaced
    /// `underfoot`.
    ///
    /// The deleted form fanned one call out into a column of up to sixteen
    /// cells, and nothing was observed between them: he could break through
    /// into a cave on the seventh and the body would keep swinging at eight
    /// through sixteen, because the whole column was already committed. A
    /// coordinate cannot do that no matter what `count` says, so the loop is
    /// call → result → look → call, which is where the decision to stop lives.
    #[tokio::test]
    async fn a_coordinate_is_one_block_whatever_the_count_says() {
        use super::{resolve_hit_target, Target};
        let cx = headless_cx("coord-granularity");
        for count in [None, Some(1), Some(8), Some(16)] {
            let t = resolve_hit_target(&cx, "-24,-59,12", count).expect("coords always resolve");
            let Target::Blocks { positions, .. } = t else { panic!("coords are blocks") };
            assert_eq!(
                positions,
                vec![azalea::BlockPos::new(-24, -59, 12)],
                "count={count:?} must not widen a coordinate"
            );
        }
    }

    /// And the direction words no longer resolve to ANYTHING. They fail as
    /// names, which is honest (there is no entity called "down") and — unlike
    /// the `ok:true` climb that started this — visible to the repeat breaker.
    #[tokio::test]
    async fn the_direction_words_no_longer_address_the_world() {
        use super::resolve_hit_target;
        let cx = headless_cx("no-underfoot");
        for s in ["underfoot", "down", "below", "under", "feet"] {
            assert!(resolve_hit_target(&cx, s, None).is_err(), "{s:?} must not resolve");
        }
    }

    /// The invariant `Shaped` exists to hold: every result the model reads is
    /// JSON opening with `ok`, and applying the shape twice changes nothing.
    /// Idempotence is what lets the awaited families be converted to real facts
    /// one at a time without the shape moving under the model again.
    #[test]
    fn every_result_is_json_and_shaping_is_idempotent() {
        use super::as_result;

        // Prose in, JSON out — and the prose is preserved verbatim as a `note`,
        // labelled for what it is: a sentence, not a machine field.
        let r = as_result("placed OakPlanks at (15,68,18)".into(), false);
        assert!(!r.is_error);
        assert_eq!(r.content, r#"{"ok":true,"note":"placed OakPlanks at (15,68,18)"}"#);

        // An unclassified failure carries NO `cause`: nothing determined one,
        // and the bench falls back to its regexes for exactly these rows.
        let e = as_result("no path to (10,64,10)".into(), true);
        assert!(e.is_error);
        assert!(e.content.starts_with(r#"{"ok":false,"#));
        assert!(!e.content.contains("\"cause\""), "must not invent a cause: {}", e.content);

        // Already-shaped results pass through untouched, in both directions.
        let already = r#"{"ok":true,"intent":"hand","at":[1,2,3]}"#;
        assert_eq!(as_result(already.into(), false).content, already);
        let failed = r#"{"ok":false,"cause":"unreachable"}"#;
        assert_eq!(as_result(failed.into(), true).content, failed);
        // …which makes double application a no-op.
        let once = as_result("said it".into(), false);
        let twice = as_result(once.content.clone(), once.is_error);
        assert_eq!(once.content, twice.content);

        // A prose message that merely LOOKS bracketed is still prose — the
        // pass-through test is `ok` at the front, not a leading brace.
        let tricky = as_result("{not json}".into(), false);
        assert_eq!(tricky.content, r#"{"ok":true,"note":"{not json}"}"#);

        // --- noted results (C1) ---
        // A name-repaired failure stays ONE flat JSON object: the repair lands
        // in a `repair` field INSIDE it, `cause` stays machine-readable. The
        // pre-fix concat glued the note after the closing brace, so the next
        // shaping pass wrapped the whole object — quotes escaped — inside a
        // fresh `note` string.
        let (failed, _) = crate::controls::Outcome::fail(crate::controls::Cause::MissingItem)
            .fact("item", "OakPlanks")
            .render();
        let noted = super::with_note(
            lc_core::ToolResult::err(failed),
            Some("(interpreted 'OakPlank' as OakPlanks)".into()),
        );
        let v: serde_json::Value =
            serde_json::from_str(&noted.content).expect("one flat JSON object");
        assert_eq!(v["cause"], "missing_item", "cause intact: {}", noted.content);
        assert_eq!(v["repair"], "(interpreted 'OakPlank' as OakPlanks)");
        // …and re-shaping the noted result is still a no-op.
        assert_eq!(as_result(noted.content.clone(), true).content, noted.content);

        // A second sentence extends the SAME `note` key (a duplicate key is
        // not JSON), still one flat object, still a fixed point.
        let crafted = r#"{"ok":true,"note":"crafted 4x Stick from 2x OakPlanks"}"#;
        let merged =
            crate::controls::merge_note(crafted.into(), "(first crafted 2x BirchPlanks)");
        assert_eq!(
            merged,
            r#"{"ok":true,"note":"crafted 4x Stick from 2x OakPlanks (first crafted 2x BirchPlanks)"}"#
        );
        assert_eq!(as_result(merged.clone(), false).content, merged);

        // The plan-abandoned suffix merges the same way instead of un-shaping
        // the result it rides on.
        let (hit, _) = crate::controls::Outcome::fail(crate::controls::Cause::Unreachable)
            .fact("broke", serde_json::json!([]))
            .fact("got", 0)
            .render();
        let abandoned =
            crate::controls::merge_note(hit, "— plan abandoned, 2 queued action(s) dropped");
        let v: serde_json::Value = serde_json::from_str(&abandoned).expect("flat JSON");
        assert_eq!(v["cause"], "unreachable");
        assert_eq!(v["note"], "— plan abandoned, 2 queued action(s) dropped");
        assert_eq!(as_result(abandoned.clone(), true).content, abandoned);

        // Prose plus a repair is shaped ONCE, with the prose in `note` and the
        // repair beside it — not concatenated into one sentence.
        let noted = super::with_note(
            lc_core::ToolResult::err("activity was dropped"),
            Some("(interpreted 'Torches' as Torch)".into()),
        );
        assert_eq!(
            noted.content,
            r#"{"ok":false,"note":"activity was dropped","repair":"(interpreted 'Torches' as Torch)"}"#
        );
        assert_eq!(as_result(noted.content.clone(), true).content, noted.content);
    }

    /// C5: the station bootstrap keys on `cause:"missing_station"` + the
    /// `station` fact — the structural failure the craft activity actually
    /// emits — never on prose. The old keys ("needs a crafting table", "no
    /// furnace within reach") matched sentences the results no longer contain,
    /// so the carried-table retry had silently stopped firing.
    #[test]
    fn station_bootstrap_keys_on_the_structural_cause_not_prose() {
        use super::missing_station_of;
        use crate::controls::{Cause, Outcome};

        // The exact bytes `activity::station_missing` renders.
        let (table, _) =
            Outcome::fail(Cause::MissingStation).fact("station", "CraftingTable").render();
        assert_eq!(missing_station_of(&table), Some(ItemKind::CraftingTable));
        let (furnace, _) =
            Outcome::fail(Cause::MissingStation).fact("station", "Furnace").render();
        assert_eq!(missing_station_of(&furnace), Some(ItemKind::Furnace));

        // Prose — however station-shaped — no longer keys the retry.
        assert_eq!(missing_station_of("crafting a WoodenPickaxe needs a crafting table"), None);
        // Nor does a different cause that happens to carry a station fact.
        let (other, _) =
            Outcome::fail(Cause::MissingItem).fact("station", "CraftingTable").render();
        assert_eq!(missing_station_of(&other), None);
        // A repair merged into the failure (C1) does not break the key.
        let noted = crate::controls::merge_repair(table, "(interpreted 'stick' as Stick)");
        assert_eq!(missing_station_of(&noted), Some(ItemKind::CraftingTable));
    }

    /// C4 (D-trade): every entity list the snapshot renders is addressable by
    /// the name it was rendered under — villagers and vehicles included. The
    /// old monsters+animals-only search refused `use {intent:"focus",
    /// target:"Villager"}` with "no 'Villager' in sight" against an observation
    /// that listed one, so the wired trade-screen path could never start.
    #[test]
    fn villagers_and_vehicles_resolve_as_named_targets() {
        use super::{named_entity_in, Target};
        use crate::types::{AnimalSnap, MonsterSnap, PlayerSnap, Snapshot};
        use azalea::Vec3;

        let mut world = azalea::ecs::world::World::new();
        let mut spawn = || world.spawn_empty().id();
        let (cow, villager, boat, zombie, simon, sheep_near, sheep_far) =
            (spawn(), spawn(), spawn(), spawn(), spawn(), spawn(), spawn());

        let at = |d: f64| Vec3::new(d, 64.0, 0.0);
        let mut snap = Snapshot::default();
        snap.players.push(PlayerSnap {
            name: "Simon".into(),
            entity: simon,
            pos: at(6.0),
            dist: 6.0,
            alive: true,
            vel: None,
            yaw: None,
        });
        snap.monsters.push(MonsterSnap {
            entity: zombie,
            kind: EntityKind::Zombie,
            pos: at(10.0),
            dist: 10.0,
            vel: Vec3::default(),
            swelling: false,
        });
        snap.animals.push(AnimalSnap { entity: cow, kind: EntityKind::Cow, pos: at(3.0), dist: 3.0, handle: None });
        snap.villagers.push(AnimalSnap {
            entity: villager,
            kind: EntityKind::Villager,
            pos: at(4.0),
            dist: 4.0, handle: None,
        });
        snap.vehicles.push(AnimalSnap {
            entity: boat,
            kind: EntityKind::OakBoat,
            pos: at(5.0),
            dist: 5.0, handle: None,
        });
        // Two sheep for the H-P handle cases below: nearest carries handle 1.
        snap.animals.push(AnimalSnap {
            entity: sheep_near, kind: EntityKind::Sheep, pos: at(2.0), dist: 2.0,
            handle: Some(1),
        });
        snap.animals.push(AnimalSnap {
            entity: sheep_far, kind: EntityKind::Sheep, pos: at(9.0), dist: 9.0,
            handle: Some(2),
        });

        let resolve = |raw: &str| match named_entity_in(&snap, raw) {
            Ok(Target::Entity { entity, display }) => Ok((entity, display)),
            Ok(Target::Blocks { .. }) => panic!("{raw} resolved to blocks"),
            Err(e) => Err(e),
        };
        assert_eq!(resolve("Villager"), Ok((villager, "Villager".into())));
        assert_eq!(resolve("OakBoat"), Ok((boat, "OakBoat".into())));
        assert_eq!(resolve("Cow"), Ok((cow, "Cow".into())));
        assert_eq!(resolve("Zombie"), Ok((zombie, "Zombie".into())));
        assert_eq!(resolve("Simon"), Ok((simon, "Simon".into())));
        // The miss is still the whole answer.
        assert_eq!(resolve("Creeper"), Err("no 'Creeper' in sight".into()));

        // H-P: a handle names THIS animal, not the nearest of its kind. The
        // farther sheep carries handle 2 — "Sheep#2" must land on it while
        // bare "Sheep" keeps resolving nearest-first.
        assert_eq!(resolve("Sheep"), Ok((sheep_near, "Sheep".into())));
        assert_eq!(resolve("Sheep#2"), Ok((sheep_far, "Sheep#2".into())));
        // A handle that matches nothing is a miss, never a nearest-of-kind
        // fallback — falling back would silently swap the animal he named.
        assert_eq!(resolve("Sheep#9"), Err("no 'Sheep#9' in sight".into()));
        // Kind and handle must agree: Cow#2 is not sheep 2.
        assert_eq!(resolve("Cow#2"), Err("no 'Cow#2' in sight".into()));

        // C4 residue: goto's entity branch is the
        // composition resolve → snap_entity_pos. Its old private lookup
        // covered players/monsters/animals only, so a RESOLVED villager or
        // vehicle "lost sight" while rendered in plain view — the position
        // must come back from the same five-list lookup for every entity the
        // resolver can hand out.
        for (raw, want_pos) in [
            ("Villager", at(4.0)),
            ("OakBoat", at(5.0)),
            ("Cow", at(3.0)),
            ("Zombie", at(10.0)),
            ("Simon", at(6.0)),
        ] {
            let (entity, display) = resolve(raw).unwrap();
            let pos = crate::activity::snap_entity_pos(&snap, entity)
                .map(|(pos, _)| pos)
                .unwrap_or_else(|| panic!("goto would report 'lost sight of {display}'"));
            assert_eq!(pos, want_pos, "{raw}");
        }
    }

    /// `follow` accepts a locator-known unseen player (perception parity —
    /// the vanilla bar keeps a non-sneaking player addressable through
    /// walls): sight wins when both channels carry the name, a far
    /// direction-only transmission is a stated miss, an unknown name names
    /// both channels, and combat resolution never reads the locator — you
    /// can't attack what you can't see.
    #[test]
    fn follow_resolves_a_locator_known_unseen_player_combat_does_not() {
        use super::{follow_target, named_entity_in};
        use crate::types::{LocatorSnap, PlayerSnap, Snapshot};
        use azalea::Vec3;
        let mut snap = Snapshot { pos: Some(Vec3::new(0.5, 64.0, 0.5)), ..Default::default() };
        snap.locator.push(LocatorSnap {
            name: "Simon".into(),
            dir: "NE".into(),
            dy: None,
            pos: Some(Vec3::new(20.5, 64.0, -20.5)),
        });
        snap.locator.push(LocatorSnap {
            name: "farhild".into(),
            dir: "S".into(),
            dy: None,
            pos: None, // far range: the server transmitted a direction only
        });

        let (pos, dist) = follow_target(&snap, "Simon").expect("locator-known resolves");
        assert_eq!(pos, Vec3::new(20.5, 64.0, -20.5));
        assert!(dist.is_some_and(|d| (d - 29.0).abs() < 0.01), "{dist:?}");

        // Sight outranks the locator when both carry the name.
        let mut world = azalea::ecs::world::World::new();
        let ent = world.spawn_empty().id();
        snap.players.push(PlayerSnap {
            name: "Simon".into(),
            entity: ent,
            pos: Vec3::new(3.5, 64.0, 0.5),
            dist: 3.0,
            alive: true,
            vel: None,
            yaw: None,
        });
        let (pos, _) = follow_target(&snap, "Simon").unwrap();
        assert_eq!(pos, Vec3::new(3.5, 64.0, 0.5), "the seen fix wins");

        // A direction-only entry is a miss that states the facts it has.
        let err = follow_target(&snap, "farhild").unwrap_err();
        assert!(err.contains("to the S") && err.contains("no closer fix"), "{err}");
        // Unknown to both channels: the miss names both.
        let err = follow_target(&snap, "walter").unwrap_err();
        assert!(err.contains("in sight or on your locator"), "{err}");

        // hit/hunt stay sight-only: the locator-known unseen farhild is not
        // an addressable entity target.
        assert_eq!(named_entity_in(&snap, "farhild").err(), Some("no 'farhild' in sight".into()));
    }

    /// C10: ONE movement policy across hit / use / transfer / goto / follow —
    /// a target inside the family's reach envelope executes awaited (result
    /// in-turn), beyond it the work queues; and `follow` dedupes through the
    /// same helper `goto` uses, so a walk per destination exists at most once.
    #[test]
    fn movement_semantics_are_one_policy_across_the_surface() {
        use super::{dispatch_for, walk_already_going, Dispatch};
        use crate::activity::{ENTITY_REACH, HIT_ENTITY_BOUND, REACH_DIST};
        use crate::types::{Activity, QueuedBody, Shared};

        let rows: &[(&str, f64, f64, Dispatch)] = &[
            ("hit: the underfoot dig", 1.5, REACH_DIST, Dispatch::Awaited),
            ("hit: a tree across the clearing", 12.0, REACH_DIST, Dispatch::Queued),
            ("use focus: the table beside you", 3.0, REACH_DIST, Dispatch::Awaited),
            ("use focus: a door down the hall", 9.0, REACH_DIST, Dispatch::Queued),
            ("transfer: the chest in front", 2.0, REACH_DIST, Dispatch::Awaited),
            ("transfer: the chest at home", 20.0, REACH_DIST, Dispatch::Queued),
            ("goto: a sidestep", 3.0, REACH_DIST, Dispatch::Awaited),
            ("goto: a trek", 40.0, REACH_DIST, Dispatch::Queued),
            ("follow: the player beside you", 4.0, REACH_DIST, Dispatch::Awaited),
            ("follow: a player far off", 30.0, REACH_DIST, Dispatch::Queued),
            ("hit: a mob inside the bound", 5.5, HIT_ENTITY_BOUND, Dispatch::Awaited),
            ("hit: a mob across the yard", 12.0, HIT_ENTITY_BOUND, Dispatch::Queued),
        ];
        for (what, d, reach, want) in rows {
            assert_eq!(dispatch_for(Some(*d), *reach), *want, "{what}");
        }
        // Unknown distance never blocks the turn on a blind walk.
        assert_eq!(dispatch_for(None, REACH_DIST), Dispatch::Queued);
        // Beyond the bound the hit QUEUES a walk-in (2026-08-10); its give-up
        // line against a fleeing target is pinned in activity's bound test.
        const { assert!(ENTITY_REACH < HIT_ENTITY_BOUND) };

        // follow dedupes exactly like goto: same helper, same 1.5 m identity.
        let shared = Shared::default();
        let dest = azalea::Vec3::new(10.5, 64.0, -3.5);
        assert!(!walk_already_going(&shared, dest));
        shared.body_queue.lock().push_back(QueuedBody {
            kind: Activity::Goto {
                pos: dest,
                radius: 2.5,
                started_nav: false,
                timeout_s: 30,
                allow_break: true,
                saw_partial: false,
                progress: None,
                track_player: None,
            },
            tool: "follow",
            label: "walking to Simon".into(),
            turn_seq: 1,
            args: serde_json::Value::Null,
        });
        assert!(walk_already_going(&shared, dest));
        assert!(
            walk_already_going(&shared, azalea::Vec3::new(11.0, 64.0, -3.5)),
            "within 1.5 m is the same walk"
        );
        assert!(!walk_already_going(&shared, azalea::Vec3::new(20.5, 64.0, -3.5)));
    }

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

    /// C11: the queue acks are facts about the queue — label, position,
    /// seconds in — with no restart claims and no turn-management orders
    /// riding along. They carry no `ok`: the verdict slot is `ack`, so there
    /// is no success token to misread as the outcome.
    #[test]
    fn queue_acks_state_facts_not_restart_claims() {
        use super::ack_outcome;
        use crate::activity::Ack;

        let (json, err) = ack_outcome(Ok(Ack::Queued(0)), "breaking #3".into()).render();
        assert!(!err);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["ack"], "queued");
        assert_eq!(v["task"], "breaking #3");
        assert!(v.get("ok").is_none(), "an ack must not carry a success token: {json}");
        // Slim shape: no `note` and no `position` at 0 — the shape the
        // prompt's own example documents. Exact bytes:
        // train/build_dataset.py::_queue_ack mirrors this shape for scenario
        // synthesis — a byte drift here silently trains a result string the
        // serve never produced.
        assert_eq!(json, r#"{"ack":"queued","task":"breaking #3"}"#);
        // Queued BEHIND something: the position is information and stays.
        let (json, _) = ack_outcome(Ok(Ack::Queued(2)), "breaking #3".into()).render();
        assert_eq!(json, r#"{"ack":"queued","task":"breaking #3","position":2}"#);

        let (json, err) =
            ack_outcome(Ok(Ack::AlreadyRunning(12)), "walking to (3, 64, 9)".into()).render();
        assert!(!err);
        assert_eq!(
            json,
            r#"{"ack":"already_running","task":"walking to (3, 64, 9)","seconds_in":12}"#
        );

        let (json, err) = ack_outcome(Ok(Ack::AlreadyQueued), "breaking #3".into()).render();
        assert!(!err);
        assert_eq!(json, r#"{"ack":"already_queued","task":"breaking #3"}"#);

        for ack in
            [Ok(Ack::Queued(0)), Ok(Ack::Queued(2)), Ok(Ack::AlreadyRunning(5)), Ok(Ack::AlreadyQueued)]
        {
            let (json, _) = ack_outcome(ack, "x".into()).render();
            for tell in ["restart", "re-issu", "end your turn", "ONCE", "no need"] {
                assert!(!json.contains(tell), "{tell:?} in {json}");
            }
        }
    }

    /// C16: bare-coordinate `goto` takes three integers or refuses. The old
    /// path filled a missing y with 64 — the harness inventing a height — and
    /// silently zeroed non-integer axes.
    #[test]
    fn goto_bare_coordinates_require_an_explicit_integer_y() {
        use super::goto_coords;
        use serde_json::json;

        assert_eq!(
            goto_coords(&json!({"x": 10, "y": 71, "z": -4})).unwrap(),
            (10.0, 71.0, -4.0)
        );
        // Missing y: refused as bad_call, naming the axis — never defaulted.
        let res = goto_coords(&json!({"x": 10, "z": -4})).unwrap_err();
        assert!(res.is_error);
        let v: serde_json::Value = serde_json::from_str(&res.content).unwrap();
        assert_eq!(v["cause"], "bad_call");
        assert_eq!(v["missing"], "y");
        assert!(!res.content.contains("64"), "no invented height: {}", res.content);
        // A non-integer axis is the same refusal.
        let res = goto_coords(&json!({"x": "ten", "y": 70, "z": 2})).unwrap_err();
        let v: serde_json::Value = serde_json::from_str(&res.content).unwrap();
        assert_eq!(v["cause"], "bad_call");
        assert_eq!(v["missing"], "x");
    }

    /// C18: each verb owns its recipe family — `smelt` the furnace recipes,
    /// `craft` the grid recipes — so the two tools stopped being cosmetically
    /// distinct routes into one planner. (The fallback table serves here:
    /// WoodenPickaxe is grid-only in it, IronIngot furnace-only.)
    #[test]
    fn smelt_and_craft_each_own_their_recipe_family() {
        use super::recipes_for_verb;

        let grid = recipes_for_verb(ItemKind::WoodenPickaxe, "craft");
        assert!(!grid.is_empty());
        assert!(grid.iter().all(|r| r.station != Station::Furnace));
        assert!(
            recipes_for_verb(ItemKind::WoodenPickaxe, "smelt").is_empty(),
            "smelt{{item:\"WoodenPickaxe\"}} has no recipe to run"
        );

        let furnace = recipes_for_verb(ItemKind::IronIngot, "smelt");
        assert!(!furnace.is_empty());
        assert!(furnace.iter().all(|r| r.station == Station::Furnace));
        assert!(
            recipes_for_verb(ItemKind::IronIngot, "craft").is_empty(),
            "craft{{item:\"IronIngot\"}} must not silently smelt"
        );
    }

    /// C-O1..C-O5: the oracle strings are dead and stay dead. Comment lines
    /// are skipped — history may cite the old wording — but no non-test CODE
    /// line (which is where result strings live) may carry a deleted-tool
    /// redirect, a try-again order, a coaching tail, or the tier hint.
    #[test]
    fn oracle_strings_stay_dead_in_result_paths() {
        const NEEDLES: [&str; 15] = [
            "use_chest",
            "mine_block",
            "with interact_entity",
            "try again",
            "go act on your plan",
            "stand beside an existing",
            "approach from another side",
            "check spelling/case",
            "pickaxe or better",
            "need Coal",
            "Rewrite with",
            "get some first",
            "end your turn and",
            "; check",
            "— check",
        ];
        for (name, src) in [
            ("skills.rs", include_str!("skills.rs")),
            ("activity.rs", include_str!("activity.rs")),
        ] {
            let cut = src.find("#[cfg(test)]").unwrap_or(src.len());
            for (i, line) in src[..cut].lines().enumerate() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for needle in NEEDLES {
                    assert!(
                        !line.contains(needle),
                        "{name}:{}: oracle string {needle:?} resurfaced: {line}",
                        i + 1
                    );
                }
            }
        }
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
    fn unescape_plan_collapses_backslash_runs() {
        use super::unescape_plan;
        // A rewrite that doesn't collapse this doubles the run each time.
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
    fn strip_plan_render_drops_stamps_and_status_markers() {
        use super::strip_plan_render;
        // The model re-sends what it read, stamp and all.
        let echoed = "[done] 1. Mine BirchLogs\n[next] 2. Craft Planks\n3. Craft Sticks\n\
                      (plan set 10m ago, at (36,62,-1))";
        assert_eq!(
            strip_plan_render(echoed),
            "1. Mine BirchLogs\n2. Craft Planks\n3. Craft Sticks"
        );
        // Idempotent, and a clean plan is untouched.
        let clean = "1. Mine BirchLogs\n2. Craft Planks";
        assert_eq!(strip_plan_render(clean), clean);
        assert_eq!(strip_plan_render(&strip_plan_render(echoed)), strip_plan_render(echoed));
        // A parenthesized step line is NOT a stamp — only "(plan …)" is.
        assert_eq!(strip_plan_render("(bring the pickaxe)"), "(bring the pickaxe)");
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
        // -es plural ("Torches").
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

    /// The documented Edit1 hazard, actually pinned (D6): `coal` is an
    /// ItemKind, not a BlockKind; no block name is within one edit (`coral`
    /// alone is not a registry entry), and the nearest block within the cap
    /// is `clay` at distance 2 — a suggestion, never a silent auto-repair. A
    /// registry bump that moves any of that fails here loudly.
    #[test]
    fn resolve_coal_vs_coral_edge_is_pinned() {
        match resolve_name::<BlockKind>("Coal") {
            NameHit::DidYouMean(n) => assert_eq!(n, "Clay", "nearest block candidate moved"),
            NameHit::Kind(k, r) => panic!("must stay a suggestion, got {k:?} via {r:?}"),
            NameHit::Miss => panic!("must stay a suggestion, got Miss"),
        }
        // The item side of the same word: an exact registry hit, no repair.
        assert!(matches!(resolve_name::<ItemKind>("Coal"), NameHit::Kind(ItemKind::Coal, None)));
    }

    /// `hit` writes `format!("{k:?}")` into kind_display and craft into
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
        // An oak-only table walls off the whole tech tree in any non-oak biome.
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

    /// An auto-chained step states what it SPENT, not only what it produced —
    /// otherwise "(first crafted 4x BirchPlanks)" is true and silent about the
    /// log each call consumed.
    #[test]
    fn a_chained_craft_step_is_priced_not_just_named() {
        let planks = recipes_for(ItemKind::BirchPlanks)
            .into_iter()
            .find(|r| r.station != Station::Furnace)
            .expect("birch planks are grid-craftable");
        let line = craft_step_cost(planks, ItemKind::BirchPlanks, 4);
        assert!(line.starts_with("4x BirchPlanks from "), "step names its output: {line}");
        let (_, from) = line.split_once(" from ").expect("every step states its inputs");
        assert!(!from.trim().is_empty(), "the cost is never blank: {line}");
        assert!(
            from.split(" + ").all(|part| part.contains('x')),
            "every input carries a count: {line}"
        );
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

    /// A `SkillCx` for tools whose run path never touches the world: a headless
    /// `Client` over an empty ECS and a throwaway episode log.
    fn headless_cx(tag: &str) -> super::SkillCx {
        use std::sync::Arc;
        let ecs = Arc::new(parking_lot::RwLock::new(azalea::ecs::world::World::new()));
        let entity = ecs.write().spawn_empty().id();
        let dir = std::env::temp_dir().join(format!("emil-{tag}-{}", std::process::id()));
        let log = crate::episode::EpisodeLog::create(
            dir.to_str().unwrap(),
            "Emil",
            "none",
            "",
            true,
            0,
            serde_json::json!({}),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        super::SkillCx {
            bot: azalea::Client::new(entity, ecs),
            shared: crate::types::Shared::default(),
            log: Arc::new(log),
        }
    }


    /// `wait{until:"morning"}` in daylight is `no_effect`, the `sneak`
    /// precedent: a call that changed nothing may not claim it did. The old
    /// `ok:true` no-op cleared the repeated-call breaker on every re-issue.
    /// The result states the clock fact — day breaks at tick 0, so "already
    /// morning" would be a lie at day tick 11900. At night the wait queues
    /// with NO baselines: they date from the first body tick, not the ack.
    #[tokio::test]
    async fn wait_for_morning_in_daylight_is_no_effect_and_queues_stateless_at_night() {
        use crate::types::{Activity, DayClock, WaitUntil};
        use lc_core::Tool as _;

        let day = |base_ticks| {
            Some(DayClock { base_ticks, rate: 0.0, at: std::time::Instant::now() })
        };
        let tool_cx = lc_core::ToolCx { cwd: std::env::temp_dir() };

        let cx = headless_cx("wait-morning-day");
        *cx.shared.day_time.lock() = day(3400);
        let res = super::Wait(cx).run(serde_json::json!({"until":"morning"}), &tool_cx).await;
        assert!(res.is_error, "a no-op wait is an error: {}", res.content);
        assert_eq!(
            res.content,
            r#"{"ok":false,"day_time":3400,"cause":"no_effect","note":"it is daytime"}"#
        );

        let cx = headless_cx("wait-morning-night");
        let shared = cx.shared.clone();
        *shared.day_time.lock() = day(13000);
        let res = super::Wait(cx).run(serde_json::json!({"until":"morning"}), &tool_cx).await;
        assert!(!res.is_error, "night queues the wait: {}", res.content);
        assert!(crate::controls::is_queue_ack(&res.content), "the ack is an ack: {}", res.content);
        let queued = shared.body_queue.lock().pop_front().expect("the wait is on the queue");
        assert!(
            matches!(queued.kind, Activity::Wait { until: WaitUntil::Morning, state: None }),
            "baselines are created on the first body tick, not at enqueue"
        );
    }

    /// Hunt routing: with the combat engine ON, `hunt` at a
    /// hostile in the monster snapshot is an engagement order — the REAL run
    /// path, through `Hunt::run` and the tick thread's verified start. The ack
    /// is the engine's `engaging` shape, recognised as an ACK by the breaker
    /// (`is_queue_ack`), and the installed engagement is attributed to `hunt`.
    #[tokio::test]
    async fn hunt_at_a_hostile_is_an_engagement_order_when_the_engine_is_on() {
        use crate::types::{MonsterSnap, Snapshot};
        use lc_core::Tool as _;

        let cx = headless_cx("hunt-engine-hostile");
        let bot = cx.bot.clone();
        let shared = cx.shared.clone();
        let zombie = bot.ecs.write().spawn_empty().id();
        let mut snap = Snapshot::default();
        snap.monsters.push(MonsterSnap {
            entity: zombie,
            kind: EntityKind::Zombie,
            pos: azalea::Vec3::new(10.0, 64.0, 0.0),
            dist: 10.0,
            vel: azalea::Vec3::default(),
            swelling: false,
        });
        *shared.snapshot.lock() = snap.clone();
        shared.set_combat_engine(true);

        let hunt = super::Hunt(cx);
        let tool_cx = lc_core::ToolCx { cwd: std::env::temp_dir() };
        let task =
            tokio::spawn(async move { hunt.run(serde_json::json!({"target":"Zombie"}), &tool_cx).await });

        // Serve the engage order as the tick thread would. Bounded: on a
        // routing regression the task resolves via the queue instead and the
        // engagement assertions below fail.
        for _ in 0..1000 {
            crate::combat::tick(&bot, &shared, &snap);
            if task.is_finished() {
                break;
            }
            tokio::task::yield_now().await;
        }
        let res = task.await.unwrap();
        assert!(!res.is_error, "the verified start acks: {}", res.content);
        assert!(
            res.content.contains(r#""ack":"engaging","task":"Zombie""#),
            "the ack is the engine's engaging shape: {}",
            res.content
        );
        // Breaker protection: the engaging ack is an ACK, never an outcome —
        // it must not clear a failure streak (the queued-ack hole).
        assert!(
            crate::controls::is_queue_ack(&res.content),
            "the hunt engage ack must read as an ack to the breaker: {}",
            res.content
        );
        let slot = shared.combat.lock();
        let run = slot.as_ref().expect("the engagement is installed");
        assert_eq!(run.target, zombie);
        assert_eq!(run.tool, "hunt", "the completion will be attributed to the call made");
        assert!(shared.body_queue.lock().is_empty(), "nothing was queued — the engine owns it");
    }

    /// And the engine fights ONLY hostiles the brain names: `hunt` at an
    /// animal — hunt's bread and butter — takes the existing chase path with
    /// the engine on, byte-identical to the engine-off result, and installs
    /// no engagement.
    #[tokio::test]
    async fn hunt_at_an_animal_keeps_the_chase_untouched_with_the_engine_on() {
        use crate::types::{AnimalSnap, Snapshot};
        use lc_core::Tool as _;

        let run_hunt = |tag: &str, engine: bool| {
            let cx = headless_cx(tag);
            let shared = cx.shared.clone();
            let cow = cx.bot.ecs.write().spawn_empty().id();
            let mut snap = Snapshot::default();
            snap.animals.push(AnimalSnap {
                entity: cow,
                kind: EntityKind::Cow,
                pos: azalea::Vec3::new(8.0, 64.0, 0.0),
                dist: 8.0, handle: None,
            });
            *shared.snapshot.lock() = snap;
            shared.set_combat_engine(engine);
            (super::Hunt(cx), shared)
        };
        let tool_cx = lc_core::ToolCx { cwd: std::env::temp_dir() };

        let (hunt_off, _) = run_hunt("hunt-animal-off", false);
        let off = hunt_off.run(serde_json::json!({"target":"Cow"}), &tool_cx).await;

        let (hunt_on, shared_on) = run_hunt("hunt-animal-on", true);
        let on = hunt_on.run(serde_json::json!({"target":"Cow"}), &tool_cx).await;

        assert_eq!(on.content, off.content, "the animal chase must be byte-identical");
        assert_eq!(on.is_error, off.is_error);
        assert!(shared_on.combat.lock().is_none(), "no engagement for an animal");
        let q = shared_on.body_queue.lock();
        assert_eq!(q.len(), 1, "the chase queued exactly as before");
        assert_eq!(q.front().unwrap().tool, "hunt");
    }
}
