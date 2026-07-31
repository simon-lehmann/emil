//! The control surface: what Emil's hands can do, and what each call declares.
//!
//! `CONTROLS_OVERHAUL.md`. Two ideas hold this module together:
//!
//! 1. **Tools are controls, not nouns.** A player plays the whole game with
//!    left-click, right-click, a hotbar and WASD. Emil's world-touching verbs
//!    are therefore `hit` and `use` (plus `equip`/`drop`/`transfer`), never one
//!    tool per interactable block. A new block in the game must not imply a new
//!    tool.
//! 2. **A call declares only what the game itself leaves ambiguous.** Exactly
//!    one thing qualifies, and it is vanilla's right-click priority: when the
//!    crosshair is on a block that has an interaction, the BLOCK wins and the
//!    held item's use is cancelled. That is why you cannot eat while facing your
//!    crafting table, and why placing a block against a chest opens the chest.
//!    So `use` carries `intent: "hand" | "focus"` — which of the two you meant —
//!    and nothing else does.
//!
//!    `hit` carries no intent at all: left-click has no ambiguity, the crosshair
//!    decides block-or-entity, and whether a drop mattered is something the
//!    harness REPORTS rather than something Emil has to classify in advance.
//!    (An earlier draft of the doc had `hit {intent: "mine" | "dig"}`. There is
//!    no such distinction in Minecraft — it was a goal, dressed up as a
//!    control.)
//!
//! Everything in here is deliberately pure — no `Client`, no ECS — so the
//! interception and tool-tier rules are unit-testable without a server.


use azalea::block::{BlockState, BlockStates};
use azalea::inventory::components::Tool;
use azalea::inventory::default_components::get_default_component;
use azalea::registry::builtin::{BlockKind, ItemKind};

use crate::block_tags as tags;

// ---------------------------------------------------------------------------
// Intent — the one thing the game leaves ambiguous
// ---------------------------------------------------------------------------

/// Which of the two things a right-click meant.
///
/// In vanilla, a right-click is resolved by priority: if the crosshair is on a
/// block (or entity) that has an interaction, that interaction consumes the
/// click and the held item is never used. Sneaking suppresses the block
/// interaction and lets the item through — that is why you sneak to place a
/// block against a chest.
///
/// So this is not a taxonomy of actions. It is a two-row rule set the harness
/// validates the focus against, and the outcome (eat / place / till / fill /
/// ignite / open / sleep / mount) follows from the item and the target, which
/// the harness reads back afterwards. Emil never has to name it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UseIntent {
    /// Use what is in hand. The focus must not intercept: if it would, the body
    /// sneaks (vanilla's own suppressor) and the item goes through.
    Hand,
    /// Operate the thing being looked at, using its own interaction. The
    /// crosshair must be on it; if it is not, the body aims at it.
    Focus,
}

impl UseIntent {
    pub const ALL: [UseIntent; 2] = [UseIntent::Hand, UseIntent::Focus];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            // Exactly the two schema-enum values (C12). The old synonym rows
            // ("item"/"held"/"block"/"entity"/…) let eight spellings mean two
            // intents, so episodes trained a vocabulary the grammar never
            // emits — and a parser absorbing variants eats the refusal the
            // model would have learned from (harness-not-oracle).
            "hand" => Some(UseIntent::Hand),
            "focus" => Some(UseIntent::Focus),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            UseIntent::Hand => "hand",
            UseIntent::Focus => "focus",
        }
    }

    /// The list a refusal quotes back. An unparseable intent is never guessed
    /// at: the whole rule set rests on the declaration being real.
    pub fn list() -> String {
        Self::ALL.iter().map(|i| i.as_str()).collect::<Vec<_>>().join(" | ")
    }
}

// ---------------------------------------------------------------------------
// Right-click interception — the rule the intent is checked against
// ---------------------------------------------------------------------------

/// Whether right-clicking this block runs the BLOCK's interaction, swallowing
/// whatever is in hand.
///
/// This is the whole of the `intent:"hand"` precondition. Derived from the
/// server's own tag families (`block_tags.rs`) so it moves with the server
/// instead of rotting in a hand-kept list — a chest, a door, a lever, a bed, a
/// cauldron and a crop all intercept, plain stone does not.
pub fn intercepts_hand_use(kind: BlockKind) -> bool {
    opens_a_screen(kind)
        || tags::has("doors", kind)
        || tags::has("trapdoors", kind)
        || tags::has("fence_gates", kind)
        || tags::has("buttons", kind)
        || tags::has("beds", kind)
        || tags::has("cauldrons", kind)
        || tags::has("crops", kind)
        || tags::has("candles", kind)
        || tags::has("campfires", kind)
        || tags::has("flower_pots", kind)
        || tags::has("beehives", kind)
        || matches!(
            kind,
            BlockKind::Lever
                | BlockKind::NoteBlock
                | BlockKind::Bell
                | BlockKind::Jukebox
                | BlockKind::Lectern
                | BlockKind::RespawnAnchor
                | BlockKind::Composter
                | BlockKind::DecoratedPot
        )
}

/// Blocks whose right-click opens a screen.
///
/// HAND-AUTHORED ON PURPOSE, and one of only two places in this module that is.
/// In vanilla "has a menu" is a code-level property (`MenuProvider`) carried by
/// no datapack tag, so there is nothing to derive it from — the two tag families
/// that exist (`shulker_boxes`, `copper_chests`) are folded in below and the rest
/// is this list. Re-check it by hand when the server adds a station.
pub fn opens_a_screen(kind: BlockKind) -> bool {
    if tags::has("shulker_boxes", kind) || tags::has("copper_chests", kind) {
        return true;
    }
    matches!(
        kind,
        BlockKind::Chest
            | BlockKind::TrappedChest
            | BlockKind::EnderChest
            | BlockKind::Barrel
            | BlockKind::Furnace
            | BlockKind::BlastFurnace
            | BlockKind::Smoker
            | BlockKind::CraftingTable
            | BlockKind::BrewingStand
            | BlockKind::Anvil
            | BlockKind::ChippedAnvil
            | BlockKind::DamagedAnvil
            | BlockKind::SmithingTable
            | BlockKind::Grindstone
            | BlockKind::Loom
            | BlockKind::CartographyTable
            | BlockKind::Stonecutter
            | BlockKind::EnchantingTable
            | BlockKind::Hopper
            | BlockKind::Dispenser
            | BlockKind::Dropper
            | BlockKind::Beacon
    )
}

/// One clause for the `focus` line: what a right-click would do to this block.
/// `None` = nothing in particular, which is exactly why a `use {intent:"hand"}`
/// aimed there needs no sneak.
pub fn focus_verb(kind: BlockKind) -> Option<&'static str> {
    if opens_a_screen(kind) {
        return Some("OPEN it");
    }
    if !intercepts_hand_use(kind) {
        return None;
    }
    // Everything else that intercepts is some flavour of "operate it". The
    // families worth naming separately are the ones whose interaction is not
    // obvious from the block's name.
    if tags::has("crops", kind) || tags::has("saplings", kind) {
        return Some("HARVEST or fertilize it");
    }
    if tags::has("cauldrons", kind) {
        return Some("FILL from / EMPTY into it");
    }
    Some("USE it (open/flip/press)")
}

// ---------------------------------------------------------------------------
// Focus — what the crosshair is on
// ---------------------------------------------------------------------------

/// What Emil's crosshair is currently on.
///
/// The body has always resolved this before every interaction (`PlacePhase::Look`
/// waits for the crosshair hit-result to settle on the face it is about to
/// click). It was simply never shown to the model and never compared against
/// what the model meant — so a `use` aimed at the wrong thing could only fail
/// with a mechanical error about a face, never with "you are looking at a chest"
/// (CONTROLS_OVERHAUL.md §6).
///
/// There is exactly one source: the hit-result. `Focus` is derived from it by
/// `focus_from`, which does no ray-casting of its own — that is the property
/// that keeps the observation and the click from disagreeing.
#[derive(Debug, Clone, PartialEq)]
pub struct Focus {
    pub pos: azalea::BlockPos,
    pub kind: BlockKind,
    pub dist: f64,
    /// The numbered observation object this block belongs to, when it is one.
    /// Makes `use {}` (ambient focus) and `use {target:"#3"}` visibly the same
    /// aim instead of two unrelated addressing schemes.
    pub object: Option<u32>,
}

impl Focus {
    /// The observation line. `#3 CraftingTable (30,68,1) 2.1m — right-click
    /// would OPEN it`.
    pub fn render(&self) -> String {
        let mut s = String::new();
        if let Some(id) = self.object {
            s.push_str(&format!("#{id} "));
        }
        s.push_str(&format!(
            "{:?} ({},{},{}) {:.1}m",
            self.kind, self.pos.x, self.pos.y, self.pos.z, self.dist
        ));
        if let Some(verb) = focus_verb(self.kind) {
            s.push_str(&format!(" — right-click would {verb}"));
        }
        s
    }
}

/// Derive the focus from a settled block hit-result.
///
/// Pure, and deliberately so: it takes the hit the body itself would click, the
/// state already read at that position, and the visibility pass the observation
/// was rendered from. Nothing here can look somewhere else.
///
/// `None` for a miss (the caller passes `None`) or for air — a crosshair on
/// nothing is real information, and it is what makes a bare `use` fall through
/// to the held item, as in vanilla.
pub fn focus_from(
    hit: Option<azalea::BlockPos>,
    state: BlockState,
    eye: azalea::Vec3,
    visible: &crate::percept::VisibleSet,
) -> Option<Focus> {
    let pos = hit?;
    if state.is_air() {
        return None;
    }
    Some(Focus {
        pos,
        kind: state.as_block_kind(),
        dist: eye.distance_to(pos.center()),
        // `VisibleBlock::object == 0` means the pass saw it but grouped it into
        // no object, so there is no id to refer to it by.
        object: visible
            .blocks
            .iter()
            .find(|b| b.pos == pos)
            .map(|b| b.object)
            .filter(|id| *id != 0),
    })
}

// ---------------------------------------------------------------------------
// Tool tier — vanilla's own "would this yield drops" rule
// ---------------------------------------------------------------------------

/// Whether breaking `state` while holding `held` yields the block's drops.
///
/// This is vanilla's predicate, not an approximation: a block only requires a
/// tool when its own `requires_correct_tool_for_drops` behavior says so, and
/// the answer then comes from the held item's `Tool` component rules — the same
/// `correct_for_drops` flags the server sends, with the `#incorrect_for_*_tool`
/// and `#mineable/*` tag sets already resolved inside the pinned azalea rev.
/// (azalea keeps its copy of this private in `azalea_entity::mining`, where it
/// only ever feeds a mining-speed divisor.)
///
/// `held: None` = bare hands, which yields drops only for blocks that need no
/// tool at all. That is the whole "stone drops nothing by hand" fact, derived
/// instead of hand-written.
pub fn yields_drops(state: BlockState, held: Option<ItemKind>) -> bool {
    if !state.behavior().requires_correct_tool_for_drops {
        return true;
    }
    let Some(tool) = held.and_then(get_default_component::<Tool>) else {
        return false;
    };
    let kind = state.as_block_kind();
    for rule in &tool.rules {
        if let Some(correct) = rule.correct_for_drops {
            if rule.blocks.contains(kind) {
                return correct;
            }
        }
    }
    false
}

/// How fast `held` breaks `state`, by the same rules (higher is faster; 1.0 is
/// bare hands). Only used to rank candidate tools against each other, so the
/// enchantment/effect/underwater terms of the real formula are irrelevant.
pub fn break_speed(state: BlockState, held: Option<ItemKind>) -> f32 {
    let Some(tool) = held.and_then(get_default_component::<Tool>) else {
        return 1.0;
    };
    let kind = state.as_block_kind();
    for rule in &tool.rules {
        if let Some(speed) = rule.speed {
            if rule.blocks.contains(kind) {
                return speed;
            }
        }
    }
    tool.default_mining_speed
}

/// The best item in `have` for breaking `state`.
///
/// Ranked the way a player picks a tool: anything that makes the block yield its
/// drop beats anything that does not, and among equals the faster one wins.
/// `None` means nothing carried is better than a fist — a real answer, not a
/// failure, since plenty of blocks need no tool at all.
///
/// `hit` carries no intent, so there is nothing to branch on here. The candidate
/// list is the WHOLE inventory, hotbar and backpack alike: a pickaxe two rows
/// down is a pickaxe Emil has, and "equip it first" is mechanism, which belongs
/// to the body (CONTROLS_OVERHAUL.md §2.4).
pub fn best_tool_for(state: BlockState, have: &[ItemKind]) -> Option<ItemKind> {
    have.iter()
        .copied()
        .map(|k| (k, yields_drops(state, Some(k)), break_speed(state, Some(k))))
        // Nothing to gain from a swap that neither unlocks the drop nor digs
        // faster than bare hands.
        .filter(|(_, drops, speed)| {
            (*drops && !yields_drops(state, None)) || *speed > 1.0
        })
        .max_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)))
        .map(|(k, _, _)| k)
}

/// Any valid state of `kind` — behavior and tool rules are per-block, not
/// per-state, so which one is irrelevant. Lets the pure rules above be reached
/// from a bare registry kind (tests, and hint text about a remembered block).
pub fn a_state_of(kind: BlockKind) -> BlockState {
    let states: BlockStates = kind.into();
    states.set.iter().copied().min_by_key(|s| s.id()).unwrap_or(BlockState::AIR)
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// Why a control failed, as a closed set. The bench scores against these
/// instead of substring-matching English, and `build_dataset.py` can group by
/// them — neither of which survives a prose-only result
/// (CONTROLS_OVERHAUL.md §7).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cause {
    /// Seen, but the body could not path into reach.
    Unreachable,
    /// In principle reachable, but not within arm's length right now.
    OutOfReach,
    /// The named item isn't in the inventory.
    MissingItem,
    /// The recipe's station (table/furnace) isn't in reach.
    MissingStation,
    /// The furnace has no fuel and the loader found none to move into it.
    NoFuel,
    /// The declared intent can't apply to what the call is aimed at.
    FocusMismatch,
    /// `transfer` with no container screen open.
    ScreenClosed,
    /// The target isn't there / isn't in view any more.
    NoTarget,
    /// The block broke (or the click landed) but the postcondition never held.
    NoEffect,
    /// Something else took over (reflex, death, a new order).
    Interrupted,
    /// The body ran out of its wall-clock budget for this call.
    Timeout,
    /// The call itself is malformed — unknown intent, missing argument.
    BadCall,
    /// This exact call (or this tool on this subject) has already failed with
    /// the bot's premises unchanged — the circuit breaker refused to run it
    /// again. Distinct from `BadCall`: the call is well-formed, it has just
    /// been proven not to work from this exact state.
    RepeatedCall,
}

impl Cause {
    /// Every variant, for the table tests that pin the taxonomy — a variant
    /// added without a row here fails `one_phrasing_per_cause_is_pinned`.
    pub const ALL: [Cause; 13] = [
        Cause::Unreachable,
        Cause::OutOfReach,
        Cause::MissingItem,
        Cause::MissingStation,
        Cause::NoFuel,
        Cause::FocusMismatch,
        Cause::ScreenClosed,
        Cause::NoTarget,
        Cause::NoEffect,
        Cause::Interrupted,
        Cause::Timeout,
        Cause::BadCall,
        Cause::RepeatedCall,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Cause::Unreachable => "unreachable",
            Cause::OutOfReach => "out_of_reach",
            Cause::MissingItem => "missing_item",
            Cause::MissingStation => "missing_station",
            Cause::NoFuel => "no_fuel",
            Cause::FocusMismatch => "focus_mismatch",
            Cause::ScreenClosed => "screen_closed",
            Cause::NoTarget => "no_target",
            Cause::NoEffect => "no_effect",
            Cause::Interrupted => "interrupted",
            Cause::Timeout => "timeout",
            Cause::BadCall => "bad_call",
            Cause::RepeatedCall => "repeated_call",
        }
    }

    /// The ONE sentence a classified failure may carry as its `note` — per
    /// cause, across every tool (HARNESS_FIXPLAN.md C6). Facts (positions,
    /// counts, names) travel as fields, never interpolated into the sentence,
    /// so the same failure reads the same however it was reached. Each phrase
    /// states what is true and stops: no imperative, no named tool, no next
    /// step (harness-not-oracle) — the table test scans for exactly that.
    pub fn phrase(self) -> &'static str {
        match self {
            Cause::Unreachable => "no route reached it",
            Cause::OutOfReach => "beyond arm's reach",
            Cause::MissingItem => "not in your inventory",
            Cause::MissingStation => "the station is not in reach",
            Cause::NoFuel => "no fuel in the furnace",
            Cause::FocusMismatch => "the intent does not apply to that target",
            Cause::ScreenClosed => "no container screen opened",
            Cause::NoTarget => "not in sight",
            Cause::NoEffect => "nothing changed",
            Cause::Interrupted => "something else took over",
            Cause::Timeout => "ran out of time",
            Cause::BadCall => "the call is malformed",
            Cause::RepeatedCall => "this exact call already failed from this same state",
        }
    }
}

/// A control's result, as the fixed-key JSON object the model reads back.
///
/// Fixed keys mean a field means the same thing in every result: `ok` is the
/// verdict and the world facts are separate from the diagnosis. The
/// pre-overhaul results fused verdict, fact and advice into one English
/// sentence, so nothing — model, bench, or dataset builder — could tell which
/// part was a fact (CONTROLS_OVERHAUL.md §1e). There is deliberately no
/// advice channel any more: the `hint` field died with the tier hint (D-hint,
/// HARNESS_FIXPLAN C-O4) — derived advice is still advice, and every hint the
/// harness ever wrote was either a fact wearing an imperative or a lesson.
pub struct Outcome {
    ok: bool,
    intent: Option<&'static str>,
    cause: Option<Cause>,
    /// A factual sentence with no machine field of its own — the prose the
    /// not-yet-lifted activity families report, and precursor-work records
    /// ("(first crafted 4x BirchPlanks)"). A first-class field rather than a
    /// fact so late additions merge into the SAME key instead of gluing prose
    /// after the closing brace (which nested the whole object inside a fresh
    /// `note` string on re-shaping).
    note: Option<String>,
    /// The name-repair record ("(interpreted 'X' as Y)") — its own key so a
    /// repair is machine-findable and never dilutes `note`'s sentence.
    repair: Option<String>,
    /// Insertion-ordered on purpose: `serde_json::Map` is a `BTreeMap` here (no
    /// `preserve_order` feature), which would alphabetize the keys and put
    /// `at`/`broke` ahead of `ok`. A result the model reads dozens of times a
    /// turn should always start with the verdict.
    facts: Vec<(String, serde_json::Value)>,
}

/// Whether a rendered outcome is an ACK rather than an outcome: the body
/// accepted work and nothing has happened yet (C11 — `queued` /
/// `already_running` / `already_queued`, plus the combat engine's `engaging` /
/// `already_engaging`, which are the same statement for an engagement).
///
/// It matters to the circuit breaker, which used to read every `ok:true` as
/// proof the call worked and clear the failure streak. An ack is `ok:true` and
/// proves nothing, so a call that queues and then fails a second later could be
/// re-issued forever at no cost. The real outcome reaches the breaker from the
/// activity pump (or the combat engine's finish) when the body reports it.
pub fn is_queue_ack(rendered: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(rendered).is_ok_and(|v| {
        ["queued", "already_running", "already_queued", "engaging", "already_engaging"]
            .iter()
            .any(|k| v.get(k).is_some())
    })
}

impl Outcome {
    pub fn ok() -> Self {
        Self {
            ok: true,
            intent: None,
            cause: None,
            note: None,
            repair: None,
            facts: Vec::new(),
        }
    }

    pub fn fail(cause: Cause) -> Self {
        Self { cause: Some(cause), ok: false, ..Self::ok() }
    }

    /// A classified failure carrying its cause's one sentence as `note`. The
    /// sites that used to phrase each failure themselves go through this, so a
    /// cause reads the same from every tool; pure-fact sites keep bare `fail`.
    pub fn fail_phrased(cause: Cause) -> Self {
        Self::fail(cause).note(cause.phrase())
    }

    /// A failure that has NOT classified itself. Used only where the outcome
    /// arrives as prose (the activities whose facts are not lifted yet): the
    /// absence of `cause` is the honest signal that nothing machine-readable was
    /// determined, and the bench's classifier falls back to its regexes for
    /// exactly these rows. Inventing a cause here would hand the bench a machine
    /// field with a guess inside it.
    pub fn unclassified_failure() -> Self {
        Self { ok: false, ..Self::ok() }
    }

    pub fn intent(mut self, i: &'static str) -> Self {
        self.intent = Some(i);
        self
    }

    /// One world fact. Called per key so a caller can only ever add facts it
    /// actually read — there is no "fill in the shape" constructor, because
    /// that is how asserted outcomes got written in the first place.
    pub fn fact(mut self, key: &str, v: impl Into<serde_json::Value>) -> Self {
        self.facts.push((key.to_string(), v.into()));
        self
    }

    pub fn note(mut self, n: impl Into<String>) -> Self {
        self.note = Some(n.into());
        self
    }

    pub fn repair(mut self, r: impl Into<String>) -> Self {
        self.repair = Some(r.into());
        self
    }

    /// Fold into `(json, is_error)` — the pair every tool ultimately returns.
    /// Key order is stable (`ok`, `intent`, facts, `cause`, `note`, `repair`)
    /// so results read the same way every time, which matters for a small
    /// model.
    pub fn render(self) -> (String, bool) {
        let mut fields: Vec<(String, serde_json::Value)> =
            vec![("ok".to_string(), self.ok.into())];
        if let Some(i) = self.intent {
            fields.push(("intent".to_string(), i.into()));
        }
        fields.extend(self.facts);
        if let Some(c) = self.cause {
            fields.push(("cause".to_string(), c.as_str().into()));
        }
        if let Some(n) = self.note {
            fields.push(("note".to_string(), n.into()));
        }
        if let Some(r) = self.repair {
            fields.push(("repair".to_string(), r.into()));
        }
        let body = fields
            .iter()
            .map(|(k, v)| format!("{}:{}", serde_json::Value::from(k.as_str()), v))
            .collect::<Vec<_>>()
            .join(",");
        (format!("{{{body}}}"), !self.ok)
    }
}

/// A `[x,y,z]` JSON position — the one shape coordinates take in a result.
pub fn pos_json(p: azalea::BlockPos) -> serde_json::Value {
    serde_json::json!([p.x, p.y, p.z])
}

/// THE refusal for a block target the eye cannot see from here — one
/// constructor, so `hit` on remembered coordinates and `use` on the same
/// coordinates fail with byte-identical vocabulary (HARNESS_FIXPLAN.md C9:
/// the LOS asymmetry was `hit` x-ray-mining what `use` refused).
pub fn los_refusal(at: azalea::BlockPos) -> Outcome {
    Outcome::fail_phrased(Cause::NoTarget).fact("at", pos_json(at))
}

/// Merge one more factual sentence into an already-rendered result, keeping it
/// ONE flat JSON object. The pre-fix concat sites glued prose after the closing
/// brace, so the next shaping pass no longer recognized the result and wrapped
/// the whole object — quotes escaped — inside a fresh `note` string: JSON
/// nested in JSON on the busiest paths, with `cause` unreadable to anything
/// downstream.
///
/// A shaped result gains (or extends) its `note` field in place; prose is
/// plainly concatenated and gets its single wrap later, at the `as_result`
/// boundary.
pub fn merge_note(content: String, text: &str) -> String {
    merge_field(content, "note", text)
}

/// `merge_note` for the name-repair record — lands in `repair`, so a repair
/// stays machine-findable instead of diluting `note`'s sentence.
pub fn merge_repair(content: String, text: &str) -> String {
    merge_field(content, "repair", text)
}

fn merge_field(content: String, key: &str, text: &str) -> String {
    // The same shape test `as_result` applies: only something that verifiably
    // is our rendered JSON gets spliced; everything else is prose.
    let parsed = (content.starts_with('{') && content.ends_with('}') && content.contains("\"ok\":"))
        .then(|| serde_json::from_str::<serde_json::Value>(&content).ok())
        .flatten();
    let Some(serde_json::Value::Object(obj)) = parsed else {
        return if content.is_empty() {
            text.to_string()
        } else {
            format!("{content} {text}")
        };
    };
    match obj.get(key) {
        // Extend the existing sentence under the SAME key — a duplicate key is
        // not JSON. Splicing by byte replacement (never a full re-serialize)
        // keeps the insertion-ordered keys `render` chose; the needle bytes are
        // exact because every shaped result was serde-rendered.
        Some(serde_json::Value::String(old)) => {
            let needle = format!("\"{key}\":{}", serde_json::Value::from(old.as_str()));
            let repl =
                format!("\"{key}\":{}", serde_json::Value::from(format!("{old} {text}")));
            content.replacen(&needle, &repl, 1)
        }
        Some(_) => {
            debug_assert!(false, "result field {key} is not a sentence: {content}");
            content
        }
        None => format!(
            "{},{}:{}}}",
            &content[..content.len() - 1],
            serde_json::Value::from(key),
            serde_json::Value::from(text)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests below read the real tag dump, so install it once. `init` is a
    /// OnceLock set, hence the ignore-if-already-installed.
    fn with_tags() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/block_tags.json");
        let _ = crate::block_tags::init(path);
        assert!(crate::block_tags::loaded(), "block tag dump must load for these tests");
    }

    /// C12: the schema enum says `hand | focus`, and the parser accepts
    /// EXACTLY that. The alias rows ("item"/"held"/"block"/"entity"/…) are
    /// gone — an alias now fails like any other bad call, so the model's
    /// vocabulary converges on the two strings the grammar can emit.
    #[test]
    fn intent_accepts_exactly_the_two_schema_values() {
        for i in UseIntent::ALL {
            assert_eq!(UseIntent::parse(i.as_str()), Some(i));
        }
        // Case and whitespace drift is the same declaration, not a new plan.
        assert_eq!(UseIntent::parse(" Hand "), Some(UseIntent::Hand));
        assert_eq!(UseIntent::parse("FOCUS"), Some(UseIntent::Focus));
        // Every former alias is refused, along with plain gibberish.
        for alias in ["item", "held", "self", "block", "target", "entity", "apply", "mine"] {
            assert_eq!(UseIntent::parse(alias), None, "{alias:?} must not parse");
        }
        assert!(UseIntent::list() == "hand | focus");
    }

    #[test]
    fn stone_by_hand_yields_nothing_but_a_pickaxe_works() {
        // The exact live failure this design exists for: "mined 3 Stone (got
        // 0)" reported as a success. Now derivable BEFORE the swing.
        let stone = a_state_of(BlockKind::Stone);
        assert!(!yields_drops(stone, None), "bare hands must not yield stone's drop");
        assert!(!yields_drops(stone, Some(ItemKind::WoodenSword)));
        assert!(yields_drops(stone, Some(ItemKind::WoodenPickaxe)));
        assert!(yields_drops(stone, Some(ItemKind::StonePickaxe)));
        // Wood is the counter-case: an axe is faster, but a fist still drops it.
        let log = a_state_of(BlockKind::OakLog);
        assert!(yields_drops(log, None), "a log drops to bare hands");
        assert!(break_speed(log, Some(ItemKind::StoneAxe)) > break_speed(log, None));
    }

    #[test]
    fn tier_ladder_is_derived_not_hand_written() {
        // Each of these is a tier the old hand-kept `zero_drop_note` listed by
        // name. They now come out of the item rules.
        assert!(!yields_drops(a_state_of(BlockKind::IronOre), Some(ItemKind::WoodenPickaxe)));
        assert!(yields_drops(a_state_of(BlockKind::IronOre), Some(ItemKind::StonePickaxe)));
        assert!(!yields_drops(a_state_of(BlockKind::DiamondOre), Some(ItemKind::StonePickaxe)));
        assert!(yields_drops(a_state_of(BlockKind::DiamondOre), Some(ItemKind::IronPickaxe)));
        assert!(!yields_drops(a_state_of(BlockKind::Obsidian), Some(ItemKind::IronPickaxe)));
        assert!(yields_drops(a_state_of(BlockKind::Obsidian), Some(ItemKind::DiamondPickaxe)));
        // The harness does NOT name the tier back to him: the predicate exists
        // to pick a tool, not to teach the tech tree (harness-not-oracle).
    }

    #[test]
    fn the_tool_pick_prefers_the_drop_then_the_speed() {
        let stone = a_state_of(BlockKind::Stone);
        // Carrying nothing that yields stone's drop, and nothing faster than a
        // fist either: there is simply nothing to equip. `hit` still swings —
        // the block breaks, and the result reports the empty `got`.
        assert_eq!(best_tool_for(stone, &[ItemKind::WoodenSword, ItemKind::Bread]), None);
        assert_eq!(best_tool_for(stone, &[]), None);
        // A pickaxe in the BACKPACK half of the list is still a pickaxe Emil
        // has — the body equips it, which is mechanism, not a decision.
        let carrying = [ItemKind::Bread, ItemKind::WoodenSword, ItemKind::StonePickaxe];
        assert_eq!(best_tool_for(stone, &carrying), Some(ItemKind::StonePickaxe));
        // Faster of two valid picks wins.
        let both = [ItemKind::WoodenPickaxe, ItemKind::IronPickaxe];
        assert_eq!(best_tool_for(stone, &both), Some(ItemKind::IronPickaxe));
        // Unlocking the drop beats raw speed: a shovel digs stone no faster
        // than a fist, and the wooden pickaxe is the slowest pickaxe there is,
        // but only the pickaxe brings back cobblestone.
        let mixed = [ItemKind::IronShovel, ItemKind::WoodenPickaxe];
        assert_eq!(best_tool_for(stone, &mixed), Some(ItemKind::WoodenPickaxe));
        // On a block that needs no tool at all, speed is the only criterion.
        let dirt = a_state_of(BlockKind::Dirt);
        assert_eq!(best_tool_for(dirt, &[ItemKind::Bread, ItemKind::IronShovel]),
                   Some(ItemKind::IronShovel));
    }

    #[test]
    fn interception_comes_from_tags() {
        with_tags();
        // The whole `intent:"hand"` precondition: these blocks swallow a
        // right-click, so using the held item at them needs a sneak.
        for k in [
            BlockKind::Chest,
            BlockKind::CraftingTable,
            BlockKind::Furnace,
            BlockKind::OakDoor,
            BlockKind::OakTrapdoor,
            BlockKind::OakFenceGate,
            BlockKind::StoneButton,
            BlockKind::Lever,
            BlockKind::RedBed,
            BlockKind::WaterCauldron,
            BlockKind::Wheat,
        ] {
            assert!(intercepts_hand_use(k), "{k:?} should intercept a hand use");
        }
        // …and these do not, so a hand use at them needs nothing.
        for k in [BlockKind::Stone, BlockKind::Dirt, BlockKind::OakLog, BlockKind::GrassBlock] {
            assert!(!intercepts_hand_use(k), "{k:?} should not intercept");
        }
        assert!(focus_verb(BlockKind::Chest).unwrap().contains("OPEN"));
        assert!(focus_verb(BlockKind::OakDoor).unwrap().contains("USE"));
        assert!(focus_verb(BlockKind::Wheat).unwrap().contains("HARVEST"));
        assert!(focus_verb(BlockKind::Stone).is_none());
    }

    /// P0's "done when": the focus line provably comes from the hit-result the
    /// body clicks with. The mechanism is that `focus_from` is PURE and takes
    /// the hit — there is no second ray-cast that could disagree. These cases
    /// pin the three things that follow from that.
    #[test]
    fn focus_is_the_hit_result_and_nothing_else() {
        use crate::percept::VisibleSet;
        with_tags();
        let eye = azalea::Vec3::new(0.5, 65.6, 0.5);
        let hit = azalea::BlockPos::new(2, 65, 0);
        let vis = VisibleSet::default();

        // 1. A hit on a solid block IS the focus — same position, no search.
        let f = focus_from(Some(hit), a_state_of(BlockKind::CraftingTable), eye, &vis)
            .expect("a solid hit is a focus");
        assert_eq!(f.pos, hit);
        assert_eq!(f.kind, BlockKind::CraftingTable);
        assert!((f.dist - eye.distance_to(hit.center())).abs() < 1e-9);
        assert!(f.render().contains("CraftingTable") && f.render().contains("OPEN"));

        // 2. A miss is None — and so is a hit on air. "Nothing in focus" is a
        // fact the model gets to see, not a gap the harness fills in.
        assert!(focus_from(None, a_state_of(BlockKind::CraftingTable), eye, &vis).is_none());
        assert!(focus_from(Some(hit), BlockState::AIR, eye, &vis).is_none());

        // 3. When the hit block is one of the numbered objects, the focus says
        // so — `use {}` and `use {target:"#N"}` are then the same aim.
        let mut vis = VisibleSet::default();
        vis.blocks.push(crate::percept::VisibleBlock {
            pos: hit,
            kind: BlockKind::CraftingTable,
            object: 7,
            dist: 2.0,
        });
        let f = focus_from(Some(hit), a_state_of(BlockKind::CraftingTable), eye, &vis).unwrap();
        assert_eq!(f.object, Some(7));
        assert!(f.render().starts_with("#7 "));
        // A block the visibility pass never grouped stays un-numbered rather
        // than borrowing a neighbour's id.
        let other = azalea::BlockPos::new(3, 65, 0);
        let f = focus_from(Some(other), a_state_of(BlockKind::Stone), eye, &vis).unwrap();
        assert_eq!(f.object, None);
        // …and stone affords nothing, so the line carries no verb to obey.
        assert!(!f.render().contains("right-click"));
    }

    /// C6's phrasing table: one machine string and ONE sentence per cause,
    /// fixed here so a new failure site cannot invent a sixth phrasing — it
    /// either reuses the cause's row or it adds a variant and a row. The
    /// phrases are facts: the scan below rejects imperative verbs and tool
    /// names, the tells of the harness teaching (harness-not-oracle).
    #[test]
    fn one_phrasing_per_cause_is_pinned() {
        let table: Vec<(&str, &str)> = Cause::ALL
            .iter()
            .map(|c| (c.as_str(), c.phrase()))
            .collect();
        assert_eq!(
            table,
            vec![
                ("unreachable", "no route reached it"),
                ("out_of_reach", "beyond arm's reach"),
                ("missing_item", "not in your inventory"),
                ("missing_station", "the station is not in reach"),
                ("no_fuel", "no fuel in the furnace"),
                ("focus_mismatch", "the intent does not apply to that target"),
                ("screen_closed", "no container screen opened"),
                ("no_target", "not in sight"),
                ("no_effect", "nothing changed"),
                ("interrupted", "something else took over"),
                ("timeout", "ran out of time"),
                ("bad_call", "the call is malformed"),
                ("repeated_call", "this exact call already failed from this same state"),
            ],
        );
        // One string per cause in both columns.
        for col in [0usize, 1] {
            let mut seen: Vec<&str> = table.iter().map(|r| if col == 0 { r.0 } else { r.1 }).collect();
            seen.sort();
            let n = seen.len();
            seen.dedup();
            assert_eq!(seen.len(), n, "two causes share a string in column {col}");
        }
        // No imperatives, no tool names: a phrase states what is true and
        // stops. Word-level so "because" doesn't trip on "use".
        const FORBIDDEN: [&str; 12] = [
            "try", "use", "goto", "craft", "equip", "check", "first", "then",
            "instead", "should", "hit", "mine",
        ];
        for (cause, phrase) in &table {
            for word in phrase.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                assert!(
                    !FORBIDDEN.contains(&word.to_ascii_lowercase().as_str()),
                    "{cause}'s phrase carries an imperative/tool word {word:?}: {phrase:?}"
                );
            }
        }
        // The phrased constructor and the shared LOS refusal render the table
        // rows, not fresh prose.
        let (json, err) = Outcome::fail_phrased(Cause::Unreachable).render();
        assert!(err);
        assert_eq!(json, r#"{"ok":false,"cause":"unreachable","note":"no route reached it"}"#);
        let (json, _) = los_refusal(azalea::BlockPos::new(10, 60, 10)).render();
        assert_eq!(json, r#"{"ok":false,"at":[10,60,10],"cause":"no_target","note":"not in sight"}"#);
    }

    /// C6's wiring gate: every `Cause` variant is constructed somewhere in the
    /// bot OUTSIDE this module and outside test code. A variant only ever named
    /// in `as_str`/tests is an unwired taxonomy row — exactly what the review
    /// found for out_of_reach/screen_closed/interrupted. `wrong_tool_tier` was
    /// deleted outright by this gate on 2026-07-29: it survived only as a dig
    /// TIMEOUT cause, and "nothing you carry unlocks this block's drop" is a
    /// false explanation for a dig that ran out of time — it reads as "you
    /// cannot break this", and it is what kept him in a hole for four hours.
    #[test]
    fn every_cause_is_constructed_outside_this_module_and_tests() {
        let src_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let mut non_test_src = String::new();
        for entry in std::fs::read_dir(src_dir).expect("bot/src readable") {
            let path = entry.expect("dir entry").path();
            if path.extension().is_none_or(|e| e != "rs")
                || path.file_name().is_some_and(|n| n == "controls.rs")
            {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("source readable");
            // Everything before the test module is non-test code; the repo
            // convention keeps `#[cfg(test)] mod tests` last in the file.
            let cut = text.find("#[cfg(test)]").unwrap_or(text.len());
            non_test_src.push_str(&text[..cut]);
        }
        for cause in Cause::ALL {
            let needle = format!("Cause::{cause:?}");
            assert!(
                non_test_src.contains(&needle),
                "{needle} is never constructed outside controls.rs/tests — unwired taxonomy row"
            );
        }
    }

    #[test]
    fn outcome_renders_stable_keys() {
        let (json, err) = Outcome::ok()
            .intent("place")
            .fact("at", pos_json(azalea::BlockPos::new(15, 68, 18)))
            .fact("left", 3)
            .render();
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"intent":"place","at":[15,68,18],"left":3}"#);

        let (json, err) = Outcome::fail(Cause::Unreachable)
            .intent("mine")
            .fact("broke", serde_json::json!([]))
            .note("a factual sentence")
            .render();
        assert!(err, "a failed outcome must set is_error");
        assert!(json.contains(r#""ok":false"#));
        assert!(json.contains(r#""cause":"unreachable""#));
        // `cause` before `note`, facts before both.
        let ci = json.find("cause").unwrap();
        assert!(json.find("broke").unwrap() < ci && ci < json.find("note").unwrap());
    }

    /// C-O4: the tier hint is DEAD, structurally. This test used to render
    /// `hint:"Stone needs a wooden pickaxe or better; you are holding
    /// nothing"` — the harness-not-oracle skill's own ✗ example, and deriving
    /// the tier from the item rules did not change what it was (derived advice
    /// is still advice). A dropless break now carries the facts —
    /// `got: 0`, the tool held — and there is no `hint` key for ANY outcome to
    /// smuggle a lesson back in through: the field itself is gone (D-hint).
    #[test]
    fn wrong_tool_tier_reports_facts_and_no_hint_key_exists() {
        let (json, err) = Outcome::fail(Cause::NoEffect)
            .fact("block", "Stone")
            .fact("broke", serde_json::json!([[3, 62, 8]]))
            .fact("got", 0)
            .render();
        assert!(err);
        assert_eq!(
            json,
            r#"{"ok":false,"block":"Stone","broke":[[3,62,8]],"got":0,"cause":"no_effect"}"#
        );
        assert!(!json.contains("hint"), "no hint key: {json}");
        assert!(!json.contains("pickaxe"), "no tier lesson: {json}");
        // The channel is gone at the type level, not just unused here: no
        // `hint` field or builder survives in this module's non-test code.
        let src = include_str!("controls.rs");
        let non_test = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(!non_test.contains("hint:"), "Outcome regrew a hint field");
        assert!(!non_test.contains("pub fn hint"), "Outcome regrew a hint builder");
    }
}
