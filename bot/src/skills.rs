use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use std::str::FromStr;

use async_trait::async_trait;
use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
use azalea::{BlockPos, Client, Vec3};
use lc_core::{MemoryWriter, NewMemory, Tool, ToolCx, ToolResult, ToolSpec};
use serde_json::{Value, json};

use crate::activity;
use crate::types::{Activity, CraftPhase, EatPhase, EquipPhase, MinePhase, PlacePhase, Shared, Station};

/// Everything a skill needs to act on the world. Instant skills (chat, wait)
/// run inline; anything that touches the world installs a tick-driven Activity
/// and awaits its outcome — the brain task never touches the ECS (cross-task
/// ECS locking deadlocks the client).
#[derive(Clone)]
pub struct SkillCx {
    pub bot: Client,
    pub shared: Shared,
}

/// Shown to the model when a movement tool is called after the turn's walking
/// budget is spent. Actionable: it tells the model to wrap up rather than retry.
pub(crate) const BUDGET_SPENT: &str = "movement budget for this turn is spent — wrap up this turn (answer chat, take stock); movement is available again next wake";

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

/// One crafting/smelting recipe. Data-driven so extending the vocabulary is a
/// table edit, not new code. `pattern` is the exact grid layout so shaped
/// recipes (pickaxe, torch, shield) place ingredients in the right cells:
/// 4 cells row-major for a 2×2 grid, 9 cells for a 3×3, and a single
/// `[Some(input)]` for a smelt (fuel is auto-picked, not part of the pattern).
pub(crate) struct Recipe {
    pub output: ItemKind,
    /// How many `output` items one batch produces.
    pub yield_: u32,
    pub station: Station,
    pub pattern: &'static [Option<ItemKind>],
}

impl Recipe {
    /// Per-batch ingredient totals `(kind, count)`, folded from the pattern.
    pub fn ingredients(&self) -> Vec<(ItemKind, u32)> {
        let mut v: Vec<(ItemKind, u32)> = Vec::new();
        for cell in self.pattern.iter().flatten() {
            if let Some(e) = v.iter_mut().find(|(k, _)| k == cell) {
                e.1 += 1;
            } else {
                v.push((*cell, 1));
            }
        }
        v
    }
}

// Shorthand for readable pattern literals.
use ItemKind as I;

/// Curated early/mid-game recipe table — the load-bearing set for the
/// beat-the-game arc. Full recipe parity is deferred (see TOOLS.md §Decisions).
pub(crate) const RECIPES: &[Recipe] = &[
    // --- 2×2 (player inventory grid, no station) ---
    Recipe { output: I::OakPlanks, yield_: 4, station: Station::Inventory2x2,
        pattern: &[Some(I::OakLog), None, None, None] },
    Recipe { output: I::Stick, yield_: 4, station: Station::Inventory2x2,
        pattern: &[Some(I::OakPlanks), None, Some(I::OakPlanks), None] },
    Recipe { output: I::CraftingTable, yield_: 1, station: Station::Inventory2x2,
        pattern: &[Some(I::OakPlanks), Some(I::OakPlanks), Some(I::OakPlanks), Some(I::OakPlanks)] },
    Recipe { output: I::Torch, yield_: 4, station: Station::Inventory2x2,
        pattern: &[Some(I::Coal), None, Some(I::Stick), None] },
    // --- 3×3 (crafting table) ---
    Recipe { output: I::Furnace, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::Cobblestone), Some(I::Cobblestone), Some(I::Cobblestone),
        Some(I::Cobblestone), None,               Some(I::Cobblestone),
        Some(I::Cobblestone), Some(I::Cobblestone), Some(I::Cobblestone)] },
    Recipe { output: I::Chest, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::OakPlanks), Some(I::OakPlanks), Some(I::OakPlanks),
        Some(I::OakPlanks), None,               Some(I::OakPlanks),
        Some(I::OakPlanks), Some(I::OakPlanks), Some(I::OakPlanks)] },
    Recipe { output: I::Bread, yield_: 1, station: Station::Table3x3, pattern: &[
        None,          None,          None,
        Some(I::Wheat), Some(I::Wheat), Some(I::Wheat),
        None,          None,          None] },
    Recipe { output: I::Shield, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::OakPlanks), Some(I::IronIngot), Some(I::OakPlanks),
        Some(I::OakPlanks), Some(I::OakPlanks),  Some(I::OakPlanks),
        None,               Some(I::OakPlanks),  None] },
    // pickaxes: 3 heads across the top, 2 sticks down the middle
    Recipe { output: I::WoodenPickaxe, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::OakPlanks), Some(I::OakPlanks), Some(I::OakPlanks),
        None,               Some(I::Stick),     None,
        None,               Some(I::Stick),     None] },
    Recipe { output: I::StonePickaxe, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::Cobblestone), Some(I::Cobblestone), Some(I::Cobblestone),
        None,                 Some(I::Stick),       None,
        None,                 Some(I::Stick),       None] },
    Recipe { output: I::IronPickaxe, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::IronIngot), Some(I::IronIngot), Some(I::IronIngot),
        None,               Some(I::Stick),     None,
        None,               Some(I::Stick),     None] },
    // axes: 2×2 head block (top-left) + 2 sticks down the middle
    Recipe { output: I::WoodenAxe, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::OakPlanks), Some(I::OakPlanks), None,
        Some(I::OakPlanks), Some(I::Stick),     None,
        None,               Some(I::Stick),     None] },
    Recipe { output: I::StoneAxe, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::Cobblestone), Some(I::Cobblestone), None,
        Some(I::Cobblestone), Some(I::Stick),       None,
        None,                 Some(I::Stick),       None] },
    Recipe { output: I::IronAxe, yield_: 1, station: Station::Table3x3, pattern: &[
        Some(I::IronIngot), Some(I::IronIngot), None,
        Some(I::IronIngot), Some(I::Stick),     None,
        None,               Some(I::Stick),     None] },
    // swords: 2 heads stacked over a stick, middle column
    Recipe { output: I::WoodenSword, yield_: 1, station: Station::Table3x3, pattern: &[
        None, Some(I::OakPlanks), None,
        None, Some(I::OakPlanks), None,
        None, Some(I::Stick),     None] },
    Recipe { output: I::StoneSword, yield_: 1, station: Station::Table3x3, pattern: &[
        None, Some(I::Cobblestone), None,
        None, Some(I::Cobblestone), None,
        None, Some(I::Stick),       None] },
    Recipe { output: I::IronSword, yield_: 1, station: Station::Table3x3, pattern: &[
        None, Some(I::IronIngot), None,
        None, Some(I::IronIngot), None,
        None, Some(I::Stick),     None] },
    // --- smelting (furnace) ---
    Recipe { output: I::IronIngot, yield_: 1, station: Station::Furnace, pattern: &[Some(I::RawIron)] },
    Recipe { output: I::CookedBeef, yield_: 1, station: Station::Furnace, pattern: &[Some(I::Beef)] },
    Recipe { output: I::CookedPorkchop, yield_: 1, station: Station::Furnace, pattern: &[Some(I::Porkchop)] },
];

/// Look up a recipe by output item. Linear scan — the table is ~20 entries.
pub(crate) fn recipe_for(item: ItemKind) -> Option<&'static Recipe> {
    RECIPES.iter().find(|r| r.output == item)
}

/// Fuel priority for smelting, best-first: Coal > Charcoal > planks/logs >
/// LavaBucket. The furnace path picks the first of these it holds.
pub(crate) const FUEL_PRIORITY: &[ItemKind] = &[
    ItemKind::Coal,
    ItemKind::Charcoal,
    ItemKind::OakPlanks,
    ItemKind::OakLog,
    ItemKind::LavaBucket,
];

impl SkillCx {
    async fn run_activity(&self, kind: Activity) -> ToolResult {
        // Every movement activity flows through here, so the per-turn budget is
        // enforced in one place: fail fast instead of starting another walk.
        if self.shared.move_budget_exhausted() {
            return ToolResult::err(BUDGET_SPENT);
        }
        let rx = activity::install(&self.shared, kind);
        Self::await_outcome(rx).await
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
pub fn all(cx: &SkillCx, writer: Arc<dyn MemoryWriter>) -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(Chat(cx.clone())),
        Box::new(HuntPlayer(cx.clone())),
        Box::new(HuntMob(cx.clone())),
        Box::new(Goto(cx.clone())),
        Box::new(FollowPlayer(cx.clone())),
        Box::new(Wait(cx.clone())),
        Box::new(MineBlock(cx.clone())),
        Box::new(Eat(cx.clone())),
        Box::new(Craft(cx.clone())),
        Box::new(Equip(cx.clone())),
        Box::new(PlaceBlock(cx.clone())),
        Box::new(Remember(writer)),
    ]
}

fn spec(name: &str, description: &str, parameters: Value) -> ToolSpec {
    ToolSpec { name: name.into(), description: description.into(), parameters }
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
        self.0
            .run_activity(Activity::Hunt {
                target,
                last_seen: Instant::now(),
                last_goto: None,
                swings: 0,
            })
            .await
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
            return ToolResult::err(format!(
                "no {kind_label} within {radius} blocks — widen radius or move closer"
            ));
        };
        self.0
            .run_activity(Activity::HuntMob {
                target: entity,
                kind_display,
                last_seen: Instant::now(),
                last_goto: None,
                swings: 0,
                last_dist: f64::MAX,
                inv_before: None,
                kill_at: None,
            })
            .await
    }
}

struct Goto(SkillCx);

#[async_trait]
impl Tool for Goto {
    fn spec(&self) -> ToolSpec {
        spec(
            "goto",
            "Walk to block coordinates (pathfinds around obstacles and cliffs).",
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
        let timeout_s = goto_timeout_s(dist, self.0.shared.goto_cap_s());
        self.0
            .run_activity(Activity::Goto {
                pos,
                radius: 2.0,
                started_nav: false,
                timeout_s,
                allow_break,
                saw_partial: false,
            })
            .await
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
        self.0
            .run_activity(Activity::Goto {
                pos,
                radius: 2.5,
                started_nav: false,
                timeout_s: 30,
                allow_break: true,
                saw_partial: false,
            })
            .await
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
            "Mine a block by exact coordinates, or mine up to N blocks of a kind within radius (e.g. 3 OakLog). Auto-picks the best tool in your hotbar and collects the drops. Reports what you actually got.",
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
        let kind = input["kind"].as_str().filter(|s| !s.is_empty());
        let has_count = input.get("count").is_some();
        let has_kind = kind.is_some();

        // Exactly one mode: exact coords, or kind+count.
        let budget_ms = self.0.shared.move_budget_remaining();
        let kind_activity = if has_xyz && !has_kind && !has_count {
            let (x, y, z) = (
                input["x"].as_i64().unwrap_or(0) as i32,
                input["y"].as_i64().unwrap_or(0) as i32,
                input["z"].as_i64().unwrap_or(0) as i32,
            );
            Activity::Mine {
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
                budget_ms,
            }
        } else if has_kind && has_count && !has_xyz {
            let kind = kind.unwrap();
            if BlockKind::from_str(&fold_name(kind)).is_err() {
                return ToolResult::err(format!(
                    "don't recognize block kind '{kind}' — copy an exact name like OakLog or Stone"
                ));
            }
            let count = (input["count"].as_i64().unwrap_or(1).clamp(1, 16)) as usize;
            let radius = input["radius"].as_i64().unwrap_or(16).clamp(1, 32) as i32;
            Activity::Mine {
                kind_display: kind.to_string(),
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
                budget_ms,
            }
        } else {
            return ToolResult::err("give either x/y/z or kind+count, not both/neither");
        };
        self.0.run_activity(kind_activity).await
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
        let want = input["item"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
        let display = want.clone().unwrap_or_default();
        self.0
            .run_action(Activity::Eat {
                want,
                display,
                phase: EatPhase::Select,
                hunger_before: 0,
                use_at: None,
            })
            .await
    }
}

struct Craft(SkillCx);

#[async_trait]
impl Tool for Craft {
    fn spec(&self) -> ToolSpec {
        spec(
            "craft",
            "Make N of an item. The body knows whether it's crafted on the grid or smelted in a furnace and uses whatever station is in reach. Call again to collect finished smelts.",
            json!({"type":"object","properties":{
                "item":{"type":"string","description":"output item, e.g. Stick, WoodenPickaxe, IronIngot"},
                "count":{"type":"integer","minimum":1,"maximum":64}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let item = input["item"].as_str().unwrap_or_default();
        if item.is_empty() {
            return ToolResult::err("unknown item '' — check spelling/case (e.g. OakPlanks)");
        }
        // Resolve the model-facing PascalCase name to an ItemKind, then to a recipe.
        let Ok(kind) = ItemKind::from_str(&fold_name(item)) else {
            return ToolResult::err(format!(
                "unknown item '{item}' — check spelling/case (e.g. OakPlanks)"
            ));
        };
        let Some(recipe) = recipe_for(kind) else {
            return ToolResult::err(format!("no recipe known for {item}"));
        };
        let wanted = input["count"].as_i64().unwrap_or(1).clamp(1, 64) as u32;
        self.0
            .run_action(Activity::Craft {
                output: kind,
                output_display: item.to_string(),
                wanted,
                station: recipe.station,
                station_pos: None,
                made_before: None,
                collected_msg: None,
                phase: CraftPhase::Plan,
                opened: false,
                phase_start: Instant::now(),
                fill_i: 0,
                fill_b: 0,
            })
            .await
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
        let display = input["item"].as_str().filter(|s| !s.is_empty()).unwrap_or_default().to_string();
        let want = input["item"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(fold_name);
        self.0
            .run_action(Activity::Equip {
                want,
                display,
                result: None,
                phase: EquipPhase::Act,
                phase_start: Instant::now(),
            })
            .await
    }
}

struct PlaceBlock(SkillCx);

#[async_trait]
impl Tool for PlaceBlock {
    fn spec(&self) -> ToolSpec {
        spec(
            "place_block",
            "Place a block from your hotbar at coordinates, or pillar straight up under yourself (fall-escape / height). Hold the block in your hotbar first (see equip).",
            json!({"type":"object","properties":{
                "item":{"type":"string"},
                "x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"},
                "under_self":{"type":"boolean"},
                "count":{"type":"integer","minimum":1,"maximum":4,"description":"pillar mode, default 1"}
            },"required":["item"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let item = input["item"].as_str().filter(|s| !s.is_empty());
        let Some(item) = item else {
            return ToolResult::err("name a block to place — hold it in your hotbar first (see equip)");
        };
        // Resolve the model-facing name to an ItemKind; an unresolvable name is,
        // by definition, not a block in your hotbar.
        let Ok(kind) = ItemKind::from_str(&fold_name(item)) else {
            return ToolResult::err(format!("don't have {item} in your hotbar — equip it first"));
        };
        let has_xyz =
            input.get("x").is_some() && input.get("y").is_some() && input.get("z").is_some();
        let under_self = input["under_self"].as_bool().unwrap_or(false);
        if under_self && has_xyz {
            return ToolResult::err("give either x/y/z or under_self, not both");
        }
        let activity = if under_self {
            let wanted = input["count"].as_i64().unwrap_or(1).clamp(1, 4) as u32;
            Activity::PlaceBlock {
                item: kind,
                display: item.to_string(),
                pillar: true,
                target: BlockPos::default(),
                against: None,
                wanted,
                placed: 0,
                base_foot: None,
                phase: PlacePhase::Pillar,
                phase_start: Instant::now(),
                acted: false,
            }
        } else if has_xyz {
            let (x, y, z) = (
                input["x"].as_i64().unwrap_or(0) as i32,
                input["y"].as_i64().unwrap_or(0) as i32,
                input["z"].as_i64().unwrap_or(0) as i32,
            );
            Activity::PlaceBlock {
                item: kind,
                display: item.to_string(),
                pillar: false,
                target: BlockPos::new(x, y, z),
                against: None,
                wanted: 1,
                placed: 0,
                base_foot: None,
                phase: PlacePhase::Plan,
                phase_start: Instant::now(),
                acted: false,
            }
        } else {
            return ToolResult::err(
                "give x/y/z to place at a spot, or under_self:true to pillar up",
            );
        };
        self.0.run_activity(activity).await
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
    use super::{recipe_for, RECIPES};
    use crate::types::Station;
    use azalea::registry::builtin::ItemKind;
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
    fn fold_name_matches_azalea_fromstr_form() {
        assert_eq!(fold_name("OakLog"), "oak_log");
        assert_eq!(fold_name("IronOre"), "iron_ore");
        assert_eq!(fold_name("CraftingTable"), "crafting_table");
        // Already snake_case is idempotent (case-insensitive matching).
        assert_eq!(fold_name("oak_log"), "oak_log");
        // A leading capital doesn't produce a leading underscore.
        assert_eq!(fold_name("Stone"), "stone");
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
    fn planks_is_a_2x2_shapeless_recipe() {
        let r = recipe_for(ItemKind::OakPlanks).unwrap();
        assert_eq!(r.station, Station::Inventory2x2);
        assert_eq!(r.yield_, 4);
        // one log in, four planks out
        assert_eq!(r.ingredients(), vec![(ItemKind::OakLog, 1)]);
    }

    #[test]
    fn sticks_need_two_planks_for_four() {
        let r = recipe_for(ItemKind::Stick).unwrap();
        assert_eq!(r.station, Station::Inventory2x2);
        assert_eq!(r.yield_, 4);
        assert_eq!(r.ingredients(), vec![(ItemKind::OakPlanks, 2)]);
    }

    #[test]
    fn pickaxe_ingredients_fold_from_pattern() {
        let r = recipe_for(ItemKind::StonePickaxe).unwrap();
        // 3 cobblestone across the top + 2 sticks down the middle
        assert_eq!(r.ingredients(), vec![(ItemKind::Cobblestone, 3), (ItemKind::Stick, 2)]);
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
            assert_eq!(r.ingredients(), vec![(inp, 1)]);
        }
    }

    #[test]
    fn unknown_item_has_no_recipe() {
        assert!(recipe_for(ItemKind::Diamond).is_none());
    }

    /// Grid patterns must be exactly 2×2 or 3×3; smelts are a single input cell.
    #[test]
    fn recipe_patterns_are_well_formed() {
        for r in RECIPES {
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

    /// No two recipes share an output — `recipe_for`'s first match must be unique.
    #[test]
    fn recipe_outputs_are_unique() {
        for (i, a) in RECIPES.iter().enumerate() {
            for b in &RECIPES[i + 1..] {
                assert_ne!(a.output, b.output, "duplicate recipe for {:?}", a.output);
            }
        }
    }
}
