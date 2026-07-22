use std::sync::LazyLock;
use std::time::{Duration, Instant};

use azalea::block::{BlockState, BlockStates};
use azalea::core::direction::Direction;
use azalea::ecs::prelude::*;
use azalea::entity::metadata::{
    AbstractAnimal, AbstractBoat, AbstractMinecart, AbstractMonster, AbstractVillager, AirSupply,
    IronGolem, Item, ItemItem, OnFire, Player,
};
use azalea::entity::{
    ActiveEffects, Dead, EntityKindComponent, LocalEntity, LookDirection, Physics, Position,
};
use azalea::entity::inventory::Inventory;
use azalea::inventory::components::{
    AttributeModifiers, Damage, Enchantments, EquipmentSlot, Equippable, Food, MaxDamage,
};
use azalea::inventory::default_components::get_default_component;
use azalea::inventory::operations::{ClickOperation, PickupClick, QuickMoveClick, SwapClick, ThrowClick};
use azalea::inventory::{ItemStack, ItemStackData, Menu};
use azalea::mining::StopMiningBlockEvent;
use azalea::packet::game::SendGamePacketEvent;
use azalea::pathfinder::goals::{RadiusGoal, ReachBlockPosGoal};
use azalea::pathfinder::{ExecutingPath, PathfinderClientExt, PathfinderOpts};
use azalea::player::GameProfileComponent;
use azalea::interact::BlockStatePredictionHandler;
use azalea::protocol::packets::game::s_interact::InteractionHand;
use azalea::protocol::packets::game::{
    s_player_action, ServerboundPlayerAction, ServerboundSelectTrade, ServerboundUseItem,
};
use azalea::registry::builtin::{Attribute, BlockKind, EntityKind, ItemKind, MobEffect};
use azalea::registry::tags::blocks;
use azalea::registry::DataRegistry;
use azalea::world::WorldName;
use azalea::{BlockPos, Client, ClientMovementState, EntityRef, Vec3};
use std::ops::RangeInclusive;
use std::str::FromStr;

use crate::skills::{fold_name, fuel_matches, recipes_for, Ingredient, Recipe, FUEL_PRIORITY};
use crate::types::{
    Activity, ActivityRun, AnimalSnap, BlockSnap, ChestPhase, CraftPhase, EatPhase, EntityScan,
    EquipPhase, GameEvent, InteractPhase, ItemSnap, MinePhase, MonsterSnap, PlacePhase, PlayerIntent,
    PlayerSnap, Shared, Snapshot, Station, TradeOfferSnap, UseItemPhase, UsePhase,
};

/// How close (blocks) to a target block counts as "in reach" once pathfinding
/// settles — a touch over the 4.5 m interaction range for float slop.
const REACH_DIST: f64 = 5.0;
/// Per-target walk timeout inside a mine sweep.
const MINE_REACH_TIMEOUT: Duration = Duration::from_secs(30);
/// Per-block dig timeout inside a mine sweep.
const MINE_DIG_TIMEOUT: Duration = Duration::from_secs(20);
/// Hard bound on the one bounded step onto a mined block's cell to grab a drop
/// that landed outside vanilla's auto-pickup radius. One attempt, never a loop.
const MINE_COLLECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Displacement below this doesn't count as goto progress (jitter/head-bob).
const GOTO_PROGRESS_EPS: f64 = 1.0;
/// A goto with no net movement for this long has no real route — fail with a
/// classified reason instead of grinding to the multi-minute timeout.
const GOTO_STUCK_WINDOW: Duration = Duration::from_secs(20);
/// Vanilla eat animation is ~1.6s; give it a little slack before re-reading hunger.
const EAT_CHEW: Duration = Duration::from_millis(1800);
/// How long to wait for a station container to open before giving up.
const OPEN_TIMEOUT: Duration = Duration::from_secs(3);
/// How long to wait for the crafting result slot to populate after filling.
const CRAFT_RESULT_TIMEOUT: Duration = Duration::from_secs(3);
/// Settle time after clicking, so the server's authoritative slot updates land
/// before we read the final inventory counts / report.
const CRAFT_SETTLE: Duration = Duration::from_millis(600);
/// Settle time after an equip swap before re-reading and reporting.
const EQUIP_SETTLE: Duration = Duration::from_millis(400);
/// Rough vanilla smelt time per item (~10s) for the "~Ns to finish" estimate.
const SMELT_SECS_PER_ITEM: u32 = 10;
/// Settle time after a `use_block` right-click before reporting (door swing,
/// menu open, redstone latch).
const USE_SETTLE: Duration = Duration::from_millis(500);
/// Settle time after the last drop-click so the tossed entities spawn before
/// the report (and any auto-pickup race resolves).
const DROP_SETTLE: Duration = Duration::from_millis(400);
/// How often the notable-block sweep for `nearby_blocks` may run.
const NEARBY_THROTTLE: Duration = Duration::from_millis(500);
/// Only surface notable blocks within this many blocks of the bot.
const NEARBY_RADIUS: f64 = 24.0;
/// How often the slow-cadence entity sweep (animals, dropped items, player
/// intent) may run — ~3 Hz, within the design's 2–5 Hz slow band. These classes
/// never touch the 20 Hz survival path (two-cadence invariant).
const ENTITY_THROTTLE: Duration = Duration::from_millis(350);
/// Only surface passive animals within this many blocks of the bot.
const ANIMAL_RADIUS: f64 = 24.0;
/// Hard nearest-K cap on captured animals (overflow becomes the "+N far" tail).
const ANIMAL_CAP: usize = 8;
/// Only surface dropped items within this many blocks of the bot.
const ITEM_RADIUS: f64 = 24.0;
/// Hard nearest-K cap on captured dropped items.
const ITEM_CAP: usize = 8;
/// Only surface villagers/wandering traders/iron golems within this many
/// blocks of the bot.
const VILLAGER_RADIUS: f64 = 24.0;
/// Hard nearest-K cap on captured villagers (overflow becomes the "+N far" tail).
const VILLAGER_CAP: usize = 8;
/// Only surface boats/minecarts within this many blocks of the bot.
const VEHICLE_RADIUS: f64 = 24.0;
/// Hard nearest-K cap on captured vehicles (overflow becomes the "+N far" tail).
const VEHICLE_CAP: usize = 8;
/// Hard early-break bounding the pathological item-farm case (mirrors the block
/// sweep's `examined > 96`). ECS iteration is not distance-ordered, so this is a
/// cost bound, not a nearest-first guarantee; set high enough that normal scenes
/// scan fully.
const ENTITY_EXAMINE_CAP: usize = 512;
/// Curated harmful status effects surfaced as self-hazard tags. Beneficial and
/// neutral effects are intentionally omitted (not a hazard).
const HAZARD_EFFECTS: [(MobEffect, &str); 6] = [
    (MobEffect::Poison, "poison"),
    (MobEffect::Wither, "wither"),
    (MobEffect::Hunger, "hunger"),
    (MobEffect::Weakness, "weakness"),
    (MobEffect::Blindness, "blindness"),
    (MobEffect::Nausea, "nausea"),
];
/// Block-placement interaction reach (~4.5 m, vanilla), for the too-far check.
const PLACE_REACH: f64 = 4.5;
/// How long to let the crosshair hit-result settle after turning to a face.
const PLACE_LOOK_SETTLE: Duration = Duration::from_millis(250);
/// Give up looking for a clear face after this (line-of-sight failure).
const PLACE_LOOK_TIMEOUT: Duration = Duration::from_secs(1);
/// Settle time after the place `use` before re-reading the target block.
const PLACE_SETTLE: Duration = Duration::from_millis(300);
/// How long to hold the pillar jump before placing under the feet (~apex).
const PILLAR_APEX: Duration = Duration::from_millis(280);
/// Grid-fill placements issued per tick (each is a 3-click pickup dance). Paces
/// a large craft so filling can't stall a single tick.
const FILL_CLICKS_PER_TICK: u32 = 3;

const ENGAGE_DIST: f64 = 3.2;
const LOSE_AFTER: Duration = Duration::from_secs(15);
const MAX_HUNT: Duration = Duration::from_secs(120);
const RETREAT_HEALTH: f32 = 6.0;
/// A mob that vanishes from the snapshot while this close was killed (its Dead
/// marker / despawn dropped it), not one that ran off — the kill/escape cutoff.
const MOB_KILL_RANGE: f64 = 4.5;
/// After a mob kill, wait this long before the drop diff so freshly dropped
/// items have a tick or two to auto-collect into the inventory.
const MOB_DROP_SETTLE: Duration = Duration::from_millis(800);
/// Per-target cooldown between LostSight events — a mob strafing a pillar edge
/// re-appears and re-vanishes constantly; one orienting cue per spell is enough.
const LOST_SIGHT_CD: Duration = Duration::from_secs(10);

/// `interact_entity` reach — vanilla's entity interaction range is ~3 blocks;
/// a touch of slack for float/ping (mirrors `REACH_DIST`'s block slack).
const ENTITY_REACH: f64 = 4.0;
/// Let a mount/dismount/menu-open right-click land before reading its result.
const INTERACT_SETTLE: Duration = Duration::from_millis(500);
/// How long to hold the crouch key for a dismount — a tap, not a hold.
const CROUCH_TAP: Duration = Duration::from_millis(200);
/// How long to wait for a villager's `MerchantOffers` packet after opening it.
const TRADE_LIST_TIMEOUT: Duration = Duration::from_secs(2);
/// How long to wait for a selected trade's result slot to populate.
const TRADE_RESULT_TIMEOUT: Duration = Duration::from_secs(2);
/// Settle time after closing the trade screen before reading the diff.
const TRADE_CLOSE_SETTLE: Duration = Duration::from_millis(400);
/// Distance under which a just-attempted mount is considered confirmed (our
/// position now tracks the vehicle's). azalea (this rev) exposes no
/// ride/passenger component for the local player, so proximity is the only
/// local signal available — see TOOLS.md caveats.
const MOUNT_CONFIRM_DIST: f64 = 0.6;

/// LostSight events for hostile mobs / players that were in the previous
/// snapshot but not the new one AND whose last position is now behind cover
/// (blocked ray). Visible-but-absent means dead/despawned/walked-off — a human
/// watched that happen, no cue needed. Animals/items are excluded as noise.
fn collect_lost_sight(
    bot: &Client,
    shared: &Shared,
    prev: &Snapshot,
    new: &Snapshot,
) -> Vec<GameEvent> {
    if prev.monsters.is_empty() && prev.players.is_empty() {
        return vec![];
    }
    let Some(pos) = new.pos else { return vec![] };
    let Ok(world) = bot.world() else { return vec![] };
    let world = world.read();
    let eye = crate::visibility::eye(pos);
    let mut out: Vec<GameEvent> = Vec::new();
    let mut cd = shared.lost_sight_cd.lock();
    cd.retain(|_, t| t.elapsed() < LOST_SIGHT_CD);

    let mut consider = |what: String, last: Vec3, dist: f64| {
        if cd.contains_key(&what) {
            return;
        }
        if crate::visibility::sees_entity(&world, eye, last) {
            return; // last spot still visible — it left, it didn't hide
        }
        let d = last - pos;
        let dir = compass(d.x.round() as i32, d.y.round() as i32, d.z.round() as i32);
        cd.insert(what.clone(), Instant::now());
        out.push(GameEvent::LostSight { what, dir, dist: dist.round() as u32 });
    };
    for m in &prev.monsters {
        if !new.monsters.iter().any(|n| n.entity == m.entity) {
            consider(format!("{:?}", m.kind), m.pos, m.dist);
        }
    }
    for p in &prev.players {
        if p.alive && !new.players.iter().any(|n| n.name == p.name) {
            consider(p.name.clone(), p.pos, p.dist);
        }
    }
    out
}

/// Runs on every Event::Tick, on the tick task — the ONLY place that queries
/// the ECS. Rebuilds the world snapshot, then steps the active activity.
pub fn tick(bot: &Client, shared: &Shared) {
    let snap = build_snapshot(bot, shared);
    // Orienting cue, not a reflex: things we were seeing that slipped behind
    // cover become LostSight events (the model decides how to react). Computed
    // against the outgoing snapshot before the swap.
    let lost = {
        let prev = shared.snapshot.lock();
        collect_lost_sight(bot, shared, &prev, &snap)
    };
    *shared.snapshot.lock() = snap.clone();
    for ev in lost {
        shared.send(ev);
    }

    // Step the current activity, if any. Take it out of the slot while
    // stepping so a finishing activity can't be observed half-done.
    // No current activity: pop the next queued body action (Phase 6) so a
    // multi-action plan advances tick-to-tick without the brain in the loop.
    let mut slot = shared.activity.lock();
    if slot.is_none() {
        if let Some(next) = shared.body_queue.lock().pop_front() {
            *slot = Some(ActivityRun {
                kind: next.kind,
                started: std::time::Instant::now(),
                done: None,
                is_movement: true,
                from_queue: Some((next.tool, next.turn_seq)),
                queue_label: Some(next.label),
            });
        }
    }
    let Some(mut run) = slot.take() else { return };

    // Stale-mining guard. azalea's Mining is a persistent, force=true action that
    // keeps digging its original `mining.pos` every tick until progress hits 1.0
    // or the block turns air — it does not follow the bot. It is only ever
    // legitimate while a Mine activity is actively in its Dig phase. If a Mine was
    // replaced by a different activity (install_with runs on the brain task and
    // must not touch the ECS, so it can't cancel there), the abandoned dig would
    // otherwise keep progressing server-side and block the next target's
    // `if !bot.is_mining() { start_mining }` gate. Cancel it here, in tick context.
    if bot.is_mining() && !matches!(&run.kind, Activity::Mine { phase: MinePhase::Dig, .. }) {
        stop_mining(bot);
    }

    let interrupted = shared.interrupt.load(std::sync::atomic::Ordering::Relaxed);
    let outcome = if interrupted {
        bot.stop_pathfinding();
        Some(("interrupted by reflex".to_string(), true))
    } else {
        step(bot, shared, &snap, &mut run)
    };

    match outcome {
        Some((msg, is_error)) => {
            if let Some((tool, _seq)) = run.from_queue {
                // Queued (async) body action: report through the wake channel.
                // A FAILURE flushes the rest of the plan — its remaining steps
                // were premised on this one succeeding; the model re-plans
                // against reality on the wake this event fires.
                let mut msg = msg;
                if is_error {
                    let dropped = {
                        let mut q = shared.body_queue.lock();
                        let n = q.len();
                        q.clear();
                        n
                    };
                    if dropped > 0 {
                        msg.push_str(&format!(
                            " — plan abandoned, {dropped} queued action(s) dropped"));
                    }
                }
                shared.send(GameEvent::BodyDone { tool, msg, is_error });
            } else if let Some(done) = run.done.take() {
                let _ = done.send((msg, is_error));
            }
            // run is dropped; slot stays empty (next queued item pops next tick)
        }
        None => *slot = Some(run),
    }
}

/// One tick of the active activity. Returns Some((message, is_error)) when done.
fn step(bot: &Client, shared: &Shared, snap: &Snapshot, run: &mut ActivityRun) -> Option<(String, bool)> {
    match &mut run.kind {
        Activity::Hunt { target, last_seen, last_goto, swings } => {
            if run.started.elapsed() > MAX_HUNT {
                bot.stop_pathfinding();
                return Some((format!("gave up hunting {target} after 120s ({swings} hits landed)"), true));
            }
            if snap.health < RETREAT_HEALTH {
                bot.stop_pathfinding();
                return Some((format!("broke off the hunt — health too low ({swings} hits in)"), true));
            }
            // Kill confirmed via death message — the reliable signal.
            if shared.died_recently(target) {
                bot.stop_pathfinding();
                return Some((format!("killed {target}. Hunt over ({swings} hits)."), false));
            }
            let Some(p) = snap.players.iter().find(|p| &p.name == target) else {
                if last_seen.elapsed() > LOSE_AFTER {
                    bot.stop_pathfinding();
                    return Some((format!("lost {target} — no sight for 15s"), true));
                }
                return None;
            };
            if !p.alive {
                bot.stop_pathfinding();
                return Some((format!("{target} is dead. Hunt over ({swings} hits)."), false));
            }
            *last_seen = Instant::now();
            if p.dist <= ENGAGE_DIST {
                bot.stop_pathfinding();
                let target_ref = EntityRef::new(bot.clone(), p.entity);
                let _ = target_ref.look_at();
                if !bot.has_attack_cooldown() {
                    target_ref.attack();
                    *swings += 1;
                }
            } else if last_goto.map(|t| t.elapsed() > Duration::from_millis(500)).unwrap_or(true) {
                // re-path toward the moving target at most twice a second
                bot.start_goto_with_opts(
                    RadiusGoal::new(p.pos, 2.0f32),
                    PathfinderOpts::new()
                        .retry_on_no_path(false)
                        .max_timeout(Duration::from_secs(1)),
                );
                *last_goto = Some(Instant::now());
            }
            None
        }
        Activity::HuntMob {
            target,
            kind_display,
            last_seen,
            last_goto,
            swings,
            last_dist,
            last_pos,
            inv_before,
            kill_at,
        } => {
            // Baseline the inventory once for the drop diff.
            if inv_before.is_none() {
                *inv_before = Some(snap.inventory.clone());
            }
            // Kill confirmed — wait a beat for drops to auto-collect, then diff.
            if let Some(t) = *kill_at {
                if t.elapsed() < MOB_DROP_SETTLE {
                    return None;
                }
                let drops = inv_gain(inv_before.as_deref().unwrap_or(&[]), &snap.inventory);
                let msg = if drops.is_empty() {
                    format!("killed {kind_display} (no drops in reach)")
                } else {
                    format!("killed {kind_display} (got {})", drops.join(", "))
                };
                return Some((msg, false));
            }
            if run.started.elapsed() > MAX_HUNT {
                bot.stop_pathfinding();
                return Some((format!("{kind_display} escaped"), true));
            }
            if snap.health < RETREAT_HEALTH {
                bot.stop_pathfinding();
                return Some(("broke off — low health".to_string(), true));
            }
            match snap.monsters.iter().find(|m| m.entity == *target) {
                Some(m) => {
                    *last_seen = Instant::now();
                    *last_dist = m.dist;
                    *last_pos = Some(m.pos);
                    if m.dist <= ENGAGE_DIST {
                        bot.stop_pathfinding();
                        let target_ref = EntityRef::new(bot.clone(), m.entity);
                        let _ = target_ref.look_at();
                        if !bot.has_attack_cooldown() {
                            target_ref.attack();
                            *swings += 1;
                        }
                    } else if last_goto.map(|t| t.elapsed() > Duration::from_millis(500)).unwrap_or(true) {
                        bot.start_goto_with_opts(
                            RadiusGoal::new(m.pos, 2.0f32),
                            PathfinderOpts::new()
                                .retry_on_no_path(false)
                                .max_timeout(Duration::from_secs(1)),
                        );
                        *last_goto = Some(Instant::now());
                    }
                    None
                }
                None => {
                    // Gone from the snapshot. In melee range last we saw it ⇒
                    // killed (Dead marker / despawn dropped it) — UNLESS the ray
                    // to where it stood is blocked, which means it slipped
                    // behind cover mid-fight, not that it died. Visible+absent
                    // = dead; hidden = keep hunting until the lose timeout.
                    if *last_dist <= MOB_KILL_RANGE {
                        let behind_cover = match (snap.pos, *last_pos, bot.world()) {
                            (Some(p), Some(lp), Ok(world)) => !crate::visibility::sees_entity(
                                &world.read(),
                                crate::visibility::eye(p),
                                lp,
                            ),
                            _ => false,
                        };
                        if !behind_cover {
                            bot.stop_pathfinding();
                            *kill_at = Some(Instant::now());
                            return None;
                        }
                    }
                    if last_seen.elapsed() > LOSE_AFTER {
                        bot.stop_pathfinding();
                        return Some((format!("{kind_display} escaped"), true));
                    }
                    None
                }
            }
        }
        Activity::Goto { pos, radius, started_nav, timeout_s, allow_break, saw_partial, progress } => {
            if run.started.elapsed() > Duration::from_secs(*timeout_s) {
                bot.stop_pathfinding();
                return Some(classify_goto_failure(bot, snap, *pos, *allow_break, *saw_partial));
            }
            // Stuck detector: no net movement for STUCK_WINDOW while the
            // pathfinder is nominally at work means it has no real route
            // (azalea logs "No best node found" and churns) — end the walk
            // with a classified reason now instead of after the full timeout.
            if let Some(p) = snap.pos {
                match progress {
                    Some((last, since)) => {
                        if p.distance_to(*last) >= GOTO_PROGRESS_EPS {
                            *progress = Some((p, Instant::now()));
                        } else if since.elapsed() > GOTO_STUCK_WINDOW
                            // Guard against a stale `since` right after a
                            // pause/resume (the run clock restarts on resume).
                            && run.started.elapsed() > GOTO_STUCK_WINDOW
                        {
                            bot.stop_pathfinding();
                            return Some(classify_goto_failure(bot, snap, *pos, *allow_break, *saw_partial));
                        }
                    }
                    None => *progress = Some((p, Instant::now())),
                }
            }
            if !*started_nav {
                // A target inside solid ground is unwalkable by definition — the
                // pathfinder grinds until the timeout (minutes) and the model
                // re-queues the walk forever (live, 2026-07-22: goto (-15,55,19),
                // 7 blocks under the surface, oscillated all night). Fail fast
                // and name the tool that can actually get there. Unloaded chunks
                // read as air, so this can't false-positive on far targets.
                let passable = |p: BlockPos| {
                    let s = block_at(bot, p);
                    s.is_air()
                        || matches!(
                            s.as_block_kind(),
                            BlockKind::Water
                                | BlockKind::ShortGrass
                                | BlockKind::TallGrass
                                | BlockKind::Fern
                                | BlockKind::LargeFern
                                | BlockKind::Seagrass
                                | BlockKind::Snow
                                | BlockKind::DeadBush
                        )
                };
                let feet = BlockPos::new(pos.x.floor() as i32, pos.y.floor() as i32, pos.z.floor() as i32);
                let head = BlockPos::new(feet.x, feet.y + 1, feet.z);
                if !passable(feet) && !passable(head) {
                    return Some((
                        format!(
                            "({},{},{}) is inside solid ground — walking can't reach it. To mine \
                             there, use mine_block (it digs its way to the block); to just get \
                             nearby, goto a spot on the surface above it",
                            feet.x, feet.y, feet.z
                        ),
                        true,
                    ));
                }
                // allow_break maps to azalea's allow_mining (default true, so the
                // tool digs today); false lets the model route around a build.
                bot.start_goto_with_opts(
                    RadiusGoal::new(*pos, *radius as f32),
                    PathfinderOpts::new().allow_mining(*allow_break),
                );
                *started_nav = true;
                return None;
            }
            // Latch a partial-path report while it's in flight — the component is
            // removed once the path ends, so we can't read it at classify time.
            if bot.is_executing_path() && path_is_partial(bot) {
                *saw_partial = true;
            }
            // give the pathfinder a few ticks to spin up before checking
            if run.started.elapsed() > Duration::from_millis(300)
                && !bot.is_calculating_path()
                && !bot.is_executing_path()
            {
                // Precise hops (sub-block radius = repositioning) get a tight
                // arrival band; loose treks keep the generous slack.
                let slack = if *radius < 1.0 { 0.9 } else { 1.5 };
                let arrived = snap
                    .pos
                    .map(|bp| bp.distance_to(*pos) <= *radius + slack)
                    .unwrap_or(false);
                if arrived {
                    return Some(("arrived".to_string(), false));
                }
                // Replace the opaque "path ended" with a reason sampled from the
                // world (cliff / water / wall), falling back to the honest
                // generic string when nothing definitive is found.
                return Some(classify_goto_failure(bot, snap, *pos, *allow_break, *saw_partial));
            }
            None
        }
        Activity::Mine {
            expect,
            kind_display,
            exact,
            targets,
            wanted,
            mined,
            radius,
            got_before,
            dig_base,
            phase,
            started_nav,
            phase_start,
            cap_ms,
        } => {
            // Baseline the inventory once, so the "got N" diff reflects only what
            // this run's drops added (vanilla auto-collects within ~1 block).
            if got_before.is_none() {
                *got_before = Some(inv_total(snap));
            }
            let got = || inv_total(snap) - got_before.unwrap_or(0);

            // Sweep wall-clock cap (the body's own bound; the per-turn movement
            // budget is gone — Phase 6). A capped sweep reports partial progress
            // and the model re-plans on the wake.
            if run.started.elapsed().as_millis() as u64 >= *cap_ms {
                bot.stop_pathfinding();
                if *mined == 0 {
                    return Some((
                        "mine sweep hit its time cap before reaching any target".to_string(),
                        true,
                    ));
                }
                return Some((
                    format!(
                        "mined {mined} of {wanted} {kind_display} — sweep time cap reached (got {})",
                        got()
                    ),
                    false,
                ));
            }

            match *phase {
                MinePhase::Plan => {
                    // Kind-of-interest exists within radius but every candidate
                    // failed the LOS gate (set by the sweep below).
                    let mut saw_occluded = false;
                    // Kind mode: resolve up to `wanted` nearest blocks of the kind.
                    if let Ok(kind) = BlockKind::from_str(&fold_name(kind_display)) {
                        let states: BlockStates = kind.into();
                        if let Ok(world) = bot.world() {
                            let world = world.read();
                            let origin: BlockPos = snap.pos.map(BlockPos::from).unwrap_or_default();
                            let eye = snap.pos.map(crate::visibility::eye);
                            let mut found: Vec<BlockPos> = Vec::new();
                            let mut examined = 0usize;
                            let mut occluded = 0usize;
                            for bp in world.find_blocks(origin, &states) {
                                // Bound the sweep: LOS rays aren't free, and
                                // find_blocks iterates out to 32 chunks.
                                examined += 1;
                                if examined > 256 {
                                    break;
                                }
                                let d = snap
                                    .pos
                                    .map(|p| p.distance_to(bp.center()))
                                    .unwrap_or(f64::MAX);
                                if d as i32 > *radius {
                                    continue;
                                }
                                // HONEST PERCEPTION GATE: only mine what the eye
                                // can see — kind-mode must not be an x-ray scan.
                                if !eye.is_some_and(|e| crate::visibility::sees_block(&world, e, bp))
                                {
                                    // Existence within radius is kept as a
                                    // BOOLEAN nudge only (never a position) —
                                    // it steers "climb out and look around"
                                    // vs "explore farther", the same call a
                                    // player makes from biome knowledge.
                                    occluded += 1;
                                    continue;
                                }
                                found.push(bp);
                                if found.len() >= *wanted {
                                    break;
                                }
                            }
                            *targets = found;
                            saw_occluded = occluded > 0;
                        }
                    }
                    if targets.is_empty() {
                        // Spatial-memory fallback: nothing in sight, but maybe
                        // we've SEEN one (block_sightings). Validated against
                        // the world so a mined-out memory is forgotten instead
                        // of looping the model at a ghost target — validation
                        // only ever forgets; discovery still requires sight.
                        // An unloaded chunk can't disprove a memory: keep it.
                        let remembered = BlockKind::from_str(&fold_name(kind_display))
                            .ok()
                            .and_then(|kind| {
                                let w = bot.world().ok()?;
                                let w = w.read();
                                shared.remembered_block(kind, |bp| {
                                    w.get_block_state(bp)
                                        .is_none_or(|s| s.as_block_kind() == kind)
                                })
                            });
                        if let Some(bp) = remembered {
                            let d = snap
                                .pos
                                .map(|p| p.distance_to(bp.center()))
                                .unwrap_or(0.0);
                            return Some((
                                format!(
                                    "no {kind_display} in sight within {radius} blocks from here — \
                                     but you remember seeing one at ({},{},{}), {d:.0}m away: goto \
                                     near it first, then mine it",
                                    bp.x, bp.y, bp.z
                                ),
                                true,
                            ));
                        }
                        if saw_occluded {
                            return Some((
                                format!(
                                    "no {kind_display} in your line of sight, but there ARE some \
                                     within {radius} blocks — you just can't see them from down \
                                     here. Get to open ground: climb higher — place_block{{item: \
                                     Dirt, under_self: true}} pillars you up — then look again"
                                ),
                                true,
                            ));
                        }
                        return Some((
                            format!(
                                "no {kind_display} within {radius} blocks at all — explore: pick a \
                                 direction, walk 30+ blocks over open ground, and look around"
                            ),
                            true,
                        ));
                    }
                    *phase = MinePhase::Reach;
                    *started_nav = false;
                    *phase_start = Instant::now();
                    None
                }
                MinePhase::Reach => {
                    let Some(&target) = targets.first() else {
                        // Sweep exhausted. A fruitless sweep — nothing broken at
                        // all, whether none were found at plan time or every
                        // candidate turned out to be air/unreachable — is the §2
                        // teaching error, not a zero-yield "ok". Only a sweep that
                        // actually broke ≥1 block reports a partial/full success.
                        if *mined == 0 {
                            return Some((
                                format!(
                                    "no {kind_display} in sight within {radius} blocks — move, look around, or dig to expose some"
                                ),
                                true,
                            ));
                        }
                        // Zero yield despite broken blocks means the wrong (or
                        // no) tool — say so, or the model re-mines all night
                        // wondering where its cobblestone went.
                        let note = if got() == 0 { zero_drop_note(kind_display) } else { "" };
                        return Some(if *mined == *wanted {
                            (format!("mined {mined} {kind_display} (got {}{note})", got()), false)
                        } else {
                            (
                                format!(
                                    "mined {mined} {kind_display} — none left within {radius} blocks (got {}{note})",
                                    got()
                                ),
                                false,
                            )
                        });
                    };
                    // HONEST PERCEPTION GATE (exact mode, first tick): a
                    // coordinate the eye can't see is unknown terrain — no
                    // reading its state ("already air", its kind) would be a
                    // coordinate-probing oracle. Dig-down/tunnel loops are
                    // unaffected: the block underfoot and tunnel faces are
                    // always in sight.
                    if *exact && !*started_nav {
                        let hidden = match (snap.pos, bot.world()) {
                            (Some(p), Ok(world)) => !crate::visibility::sees_block(
                                &world.read(),
                                crate::visibility::eye(p),
                                target,
                            ),
                            _ => true,
                        };
                        if hidden {
                            return Some((
                                format!(
                                    "you can't see ({},{},{}) from here — move or dig to expose it first",
                                    target.x, target.y, target.z
                                ),
                                true,
                            ));
                        }
                    }
                    let state = block_at(bot, target);
                    // Exact mode with a claimed kind: the world confirms or
                    // refutes the claim BEFORE anything is broken. A false
                    // remembered fact must come back as "your memory is wrong",
                    // not as silently mining whatever sits there.
                    if *exact {
                        if let Some(exp) = expect.as_ref() {
                            let actual = format!("{:?}", state.as_block_kind());
                            if state.is_air() || actual != *exp {
                                let there = if state.is_air() {
                                    "only air".to_string()
                                } else {
                                    actual.clone()
                                };
                                targets.clear();
                                return Some((
                                    format!(
                                        "no {exp} at ({},{},{}) — there is {there}. If a memory or \
                                         your plan said {exp} is there, it's wrong: note the \
                                         correction with remember and update the plan. (To mine \
                                         the block anyway, call mine_block with the coords alone.)",
                                        target.x, target.y, target.z
                                    ),
                                    true,
                                ));
                            }
                        }
                    }
                    // Exact mode learns the kind name from the block it was pointed at.
                    if *exact && kind_display.is_empty() {
                        *kind_display = format!("{:?}", state.as_block_kind());
                    }
                    // Already gone (mismatch/air): drop it and move on.
                    if state.is_air() {
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if *exact {
                            return Some((
                                format!(
                                    "nothing to mine at ({},{},{}) — it's already air",
                                    target.x, target.y, target.z
                                ),
                                true,
                            ));
                        }
                        return None;
                    }
                    // No hotbar tool can break it (percentage_per_tick == 0).
                    let best = bot.best_tool_in_hotbar_for_block(state);
                    let can_break = best.as_ref().map(|b| b.percentage_per_tick > 0.0).unwrap_or(false);
                    if !can_break {
                        if *mined == 0 {
                            return Some((
                                format!(
                                    "no tool in your hotbar can break {kind_display} at ({},{},{}) — equip a pickaxe/axe first",
                                    target.x, target.y, target.z
                                ),
                                true,
                            ));
                        }
                        // Some work already done — stop honestly with what we got.
                        return Some((format!("mined {mined} {kind_display} (got {})", got()), false));
                    }
                    if let Ok(best) = best {
                        bot.set_selected_hotbar_slot(best.index as u8);
                    }
                    if !*started_nav {
                        if let Ok(world) = bot.world() {
                            let chunks = world.read().chunks.clone();
                            bot.start_goto(ReachBlockPosGoal::new(target, chunks));
                        }
                        *started_nav = true;
                        *phase_start = Instant::now();
                        return None;
                    }
                    // Wait for the pathfinder to settle, then check if we're in reach.
                    if phase_start.elapsed() > Duration::from_millis(300)
                        && !bot.is_calculating_path()
                        && !bot.is_executing_path()
                    {
                        let close = snap
                            .pos
                            .map(|p| p.distance_to(target.center()) <= REACH_DIST)
                            .unwrap_or(false);
                        if close {
                            *phase = MinePhase::Dig;
                            *phase_start = Instant::now();
                            // Baseline this target's inventory so a broken block
                            // whose drop doesn't auto-collect can be detected.
                            *dig_base = Some(inv_total(snap));
                            return None;
                        }
                        // Unreachable — skip it (or fail hard in exact mode).
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if *exact && *mined == 0 {
                            return Some((
                                format!(
                                    "can't reach {kind_display} at ({},{},{}) — pathfinding failed; try a closer/clearer approach",
                                    target.x, target.y, target.z
                                ),
                                true,
                            ));
                        }
                        return None;
                    }
                    if phase_start.elapsed() > MINE_REACH_TIMEOUT {
                        bot.stop_pathfinding();
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if *exact && *mined == 0 {
                            return Some((
                                format!(
                                    "can't reach {kind_display} at ({},{},{}) — pathfinding failed; try a closer/clearer approach",
                                    target.x, target.y, target.z
                                ),
                                true,
                            ));
                        }
                    }
                    None
                }
                MinePhase::Dig => {
                    let Some(&target) = targets.first() else {
                        *phase = MinePhase::Reach;
                        return None;
                    };
                    // Broke through: count it. Vanilla auto-collects within ~1
                    // block; `ReachBlockPosGoal` stops adjacent, which is
                    // sometimes just too far, so if this target's drop didn't
                    // land in the inventory, chase it with one bounded step in
                    // the `Collect` phase before advancing.
                    if block_at(bot, target).is_air() {
                        *mined += 1;
                        if inv_total(snap) <= dig_base.unwrap_or(i32::MAX) {
                            *phase = MinePhase::Collect;
                            *started_nav = false;
                            *phase_start = Instant::now();
                            return None;
                        }
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if *exact {
                            return Some((
                                format!(
                                    "mined {kind_display} at ({},{},{}), got {}",
                                    target.x, target.y, target.z, got()
                                ),
                                false,
                            ));
                        }
                        *phase = MinePhase::Reach;
                        return None;
                    }
                    if !bot.is_mining() {
                        bot.look_at(target.center());
                        bot.start_mining(target);
                    }
                    if phase_start.elapsed() > MINE_DIG_TIMEOUT {
                        // Couldn't break it in time — skip to keep the sweep moving.
                        // Cancel the in-flight dig first: Mining is a persistent
                        // force=true action that would otherwise keep progressing
                        // on this abandoned block and stall every remaining target.
                        stop_mining(bot);
                        targets.remove(0);
                        *started_nav = false;
                        *phase = MinePhase::Reach;
                        *phase_start = Instant::now();
                    }
                    None
                }
                MinePhase::Collect => {
                    let Some(&target) = targets.first() else {
                        *phase = MinePhase::Reach;
                        return None;
                    };
                    // One bounded step onto the mined block's now-air cell to pull
                    // a drop that landed just outside vanilla's ~1-block pickup
                    // radius. Hard-bounded: a single goto attempt, capped at
                    // MINE_COLLECT_TIMEOUT, then advance regardless — never a loop.
                    if !*started_nav {
                        bot.start_goto(RadiusGoal::new(target.center(), 0.5f32));
                        *started_nav = true;
                        *phase_start = Instant::now();
                        return None;
                    }
                    let collected = inv_total(snap) > dig_base.unwrap_or(i32::MAX);
                    // Block drops spawn with a ~10-tick (500ms) pickup delay:
                    // when the bot already stands on the cell the goto no-ops
                    // instantly, and a shorter settle reported "got 0" for
                    // drops that landed in the inventory a beat later (live
                    // 2026-07-22: "mined 1 Dirt (got 0)" taught the model that
                    // dirt is unobtainable). Wait out the delay plus margin.
                    let settled = phase_start.elapsed() > Duration::from_millis(800)
                        && !bot.is_calculating_path()
                        && !bot.is_executing_path();
                    if collected || settled || phase_start.elapsed() > MINE_COLLECT_TIMEOUT {
                        bot.stop_pathfinding();
                        // `mined` was already counted when the block broke; this
                        // phase only re-diffs the drop. Advance to the next target.
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if *exact {
                            return Some((
                                format!(
                                    "mined {kind_display} at ({},{},{}), got {}",
                                    target.x, target.y, target.z, got()
                                ),
                                false,
                            ));
                        }
                        *phase = MinePhase::Reach;
                        return None;
                    }
                    None
                }
            }
        }
        Activity::Eat { want, display, phase, hunger_before, use_at } => match *phase {
            EatPhase::Select => {
                let Some((slot, name)) = pick_food(bot, want.as_deref()) else {
                    return Some((
                        match want {
                            Some(_) => format!(
                                "{display} isn't in your hotbar — equip it first"
                            ),
                            None => "no food in your hotbar or hand — equip a food item first"
                                .to_string(),
                        },
                        true,
                    ));
                };
                *display = name;
                *hunger_before = snap.hunger;
                bot.set_selected_hotbar_slot(slot);
                *phase = EatPhase::Use;
                None
            }
            EatPhase::Use => {
                // The slot selection from last tick has now taken effect; start
                // holding the use action (it runs the full animation itself).
                bot.start_use_item();
                *use_at = Some(Instant::now());
                *phase = EatPhase::Chew;
                None
            }
            EatPhase::Chew => {
                if use_at.map(|t| t.elapsed() < EAT_CHEW).unwrap_or(false) {
                    return None;
                }
                let now = snap.hunger;
                Some((
                    if now > *hunger_before {
                        format!("ate {display}, hunger now {now}/20")
                    } else {
                        format!("ate {display}, hunger unchanged at {now}/20")
                    },
                    false,
                ))
            }
        },
        Activity::Craft {
            output,
            recipe_i,
            output_display,
            wanted,
            station,
            station_pos,
            made_before,
            collected_msg,
            phase,
            opened,
            phase_start,
            fill_i,
            fill_b,
        } => {
            let recipes = recipes_for(*output);
            if recipes.is_empty() {
                return Some((format!("no recipe known for {output_display}"), true));
            }
            craft_step(
                bot, shared, &recipes, recipe_i, output_display, *wanted, station, station_pos,
                made_before, collected_msg, phase, opened, phase_start, fill_i, fill_b,
            )
        }
        Activity::Equip { want, display, result, phase, phase_start } => match *phase {
            EquipPhase::Act => {
                let r = do_equip(bot, want.as_deref(), display);
                let terminal_now = r.1; // report errors without the settle wait
                *result = Some(r);
                if terminal_now {
                    return Some(result.take().unwrap());
                }
                *phase = EquipPhase::Settle;
                *phase_start = Instant::now();
                None
            }
            EquipPhase::Settle => {
                if phase_start.elapsed() < EQUIP_SETTLE {
                    return None;
                }
                Some(result.take().unwrap_or_else(|| ("equipped".to_string(), false)))
            }
        },
        Activity::PlaceBlock {
            item,
            display,
            pillar,
            target,
            against,
            wanted,
            placed,
            base_foot,
            phase,
            phase_start,
            acted,
        } => {
            if *pillar {
                pillar_step(bot, snap, *item, display, *wanted, placed, base_foot, phase_start, acted)
            } else {
                place_targeted_step(
                    bot, snap, *item, display, *target, against, phase, phase_start, acted,
                )
            }
        }
        Activity::UseBlock { pos, display, phase, started_nav, phase_start } => {
            use_block_step(bot, snap, *pos, display, phase, started_nav, phase_start)
        }
        Activity::Chest {
            pos,
            put,
            take,
            phase,
            started_nav,
            opened,
            phase_start,
            inv_before,
        } => chest_step(bot, snap, *pos, put, take, phase, started_nav, opened, phase_start, inv_before),
        Activity::DropItem { want, display, wanted, dropped, done_at } => {
            drop_step(bot, snap, want, display, *wanted, dropped, done_at)
        }
        Activity::UseItem { item, display, target, aim, hold_ms, phase, phase_start, acted } => {
            use_item_step(bot, snap, *item, display, *target, *aim, *hold_ms, phase, phase_start, acted)
        }
        Activity::InteractEntity {
            query,
            radius,
            trade_index,
            dismount,
            target,
            display,
            phase,
            phase_start,
            acted,
            offers,
            result_before,
        } => interact_entity_step(
            bot, shared, snap, query, *radius, *trade_index, *dismount, target, display, phase,
            phase_start, acted, offers, result_before,
        ),
    }
}

/// Shared reach helper for block-interaction activities (`use_block`, chest):
/// LOS-gate the target on the first tick, then pathfind into `REACH_DIST`.
/// `Some(Ok(()))` = in reach; `Some(Err(msg))` = terminal error; `None` = still
/// walking.
fn reach_block_step(
    bot: &Client,
    snap: &Snapshot,
    target: BlockPos,
    started_nav: &mut bool,
    phase_start: &mut Instant,
) -> Option<Result<(), String>> {
    if !*started_nav {
        // HONEST PERCEPTION GATE: interact only with blocks the eye can see.
        let visible = match (snap.pos, bot.world()) {
            (Some(p), Ok(world)) => {
                crate::visibility::sees_block(&world.read(), crate::visibility::eye(p), target)
            }
            _ => false,
        };
        if !visible {
            return Some(Err(format!(
                "you can't see ({},{},{}) from here — move until you can",
                target.x, target.y, target.z
            )));
        }
    }
    let close = snap
        .pos
        .map(|p| p.distance_to(target.center()) <= REACH_DIST)
        .unwrap_or(false);
    if close {
        bot.stop_pathfinding();
        return Some(Ok(()));
    }
    if !*started_nav {
        if let Ok(world) = bot.world() {
            let chunks = world.read().chunks.clone();
            bot.start_goto(ReachBlockPosGoal::new(target, chunks));
        }
        *started_nav = true;
        *phase_start = Instant::now();
        return None;
    }
    if phase_start.elapsed() > MINE_REACH_TIMEOUT
        || (phase_start.elapsed() > Duration::from_millis(300)
            && !bot.is_calculating_path()
            && !bot.is_executing_path())
    {
        return Some(Err(format!(
            "couldn't get within reach of ({},{},{})",
            target.x, target.y, target.z
        )));
    }
    None
}

/// One tick of a `use_block` activity: reach → right-click → settle → report.
fn use_block_step(
    bot: &Client,
    snap: &Snapshot,
    pos: BlockPos,
    display: &mut String,
    phase: &mut UsePhase,
    started_nav: &mut bool,
    phase_start: &mut Instant,
) -> Option<(String, bool)> {
    match *phase {
        UsePhase::Reach => match reach_block_step(bot, snap, pos, started_nav, phase_start) {
            Some(Err(msg)) => Some((msg, true)),
            Some(Ok(())) => {
                *phase = UsePhase::Act;
                *phase_start = Instant::now();
                None
            }
            None => None,
        },
        UsePhase::Act => {
            let state = block_at(bot, pos);
            if state.is_air() {
                return Some((
                    format!("nothing to use at ({},{},{}) — it's air", pos.x, pos.y, pos.z),
                    true,
                ));
            }
            *display = format!("{:?}", state.as_block_kind());
            bot.look_at(pos.center());
            bot.block_interact(pos);
            *phase = UsePhase::Settle;
            *phase_start = Instant::now();
            None
        }
        UsePhase::Settle => {
            if phase_start.elapsed() < USE_SETTLE {
                return None;
            }
            // If the click opened a container screen (chest, barrel, ...), close
            // it — a menu left open wedges later crafts — and teach the redirect.
            let opened_menu = bot
                .component::<Inventory>()
                .map(|inv| inv.id != 0)
                .unwrap_or(false);
            if opened_menu {
                close_container(bot);
                // Station screens get an accurate, station-specific teach line
                // (see `station_screen_message`) instead of the blanket
                // use_chest redirect that sent the model in circles on screens
                // shift-clicks can't drive.
                let kind = block_at(bot, pos).as_block_kind();
                if let Some(msg) = station_screen_message(kind, display) {
                    return Some((msg, false));
                }
                return Some((
                    format!("{display} opened a container screen — use use_chest to move items"),
                    false,
                ));
            }
            Some((
                format!("used {display} at ({},{},{})", pos.x, pos.y, pos.z),
                false,
            ))
        }
    }
}

/// Station-screen teach line for a block whose right-click opened a menu, or
/// `None` for plain item-move containers (chest/barrel/shulker/hopper/…),
/// which keep the generic use_chest redirect.
///
/// Two honest classes (H-8 follow-up, 2026-07-21):
///  * CLICK-DRIVEN screens need a menu-button/recipe/pattern click no tool
///    sends (enchant option, stonecutter recipe, loom pattern, beacon power)
///    — redirecting those to use_chest taught a dead-end loop, so say so.
///  * SLOT-DRIVEN stations do their work purely from slot contents (a brewing
///    stand brews the moment bottles/ingredient/blaze powder are in place; an
///    anvil/smithing table/grindstone/cartography table produce their result
///    from the input slots); the server's own `quickMoveStack` routes
///    shift-clicked stacks to the right slots, so use_chest genuinely CAN
///    drive them — teach that path instead of the old false
///    "no tool drives that screen" (a wrong game fact).
fn station_screen_message(kind: BlockKind, display: &str) -> Option<String> {
    match kind {
        BlockKind::EnchantingTable
        | BlockKind::Stonecutter
        | BlockKind::Loom
        | BlockKind::Beacon => Some(format!(
            "{display} opened, but operating a {display} isn't supported yet — its screen \
             needs a menu click (choosing an option/recipe/pattern) that no tool sends"
        )),
        BlockKind::BrewingStand
        | BlockKind::Anvil
        | BlockKind::ChippedAnvil
        | BlockKind::DamagedAnvil
        | BlockKind::SmithingTable
        | BlockKind::Grindstone
        | BlockKind::CartographyTable => Some(format!(
            "{display} opened — it works purely from its slots: use use_chest on this block \
             to put the inputs in (shift-clicks route them to the right slots) and, once the \
             result appears, take it out"
        )),
        _ => None,
    }
}

/// One tick of a `use_item` activity: hold the named item, aim (a block target
/// or a bare-use aim entity), fire the use — optionally holding for `hold_ms`
/// before releasing (a bow draw) — then report. Block-target mode mirrors
/// `use_block_step`'s reach/act/settle shape, but requires the NAMED item to
/// already be in the hotbar (place_block's hold-first model) rather than using
/// whatever happens to be held.
#[allow(clippy::too_many_arguments)]
fn use_item_step(
    bot: &Client,
    snap: &Snapshot,
    item: ItemKind,
    display: &str,
    target: Option<BlockPos>,
    aim: Option<Entity>,
    hold_ms: u64,
    phase: &mut UseItemPhase,
    phase_start: &mut Instant,
    acted: &mut bool,
) -> Option<(String, bool)> {
    match *phase {
        UseItemPhase::Plan => {
            // Mining-intent redirect: `use_item{item: BirchLog, x,y,z}` aimed at a
            // solid block means "break/collect that block" — a 2-hour, 500+ call
            // loop on exactly this misuse (live, 2026-07-22). Name the right tool
            // in the error instead of only naming the missing prerequisite.
            let mine_hint = |t: BlockPos| {
                let b = block_at(bot, t);
                if b.is_air() {
                    String::new()
                } else {
                    // Rule citation, not intent-guessing: state what each tool
                    // does and the observed fact (block kind at the target).
                    format!(
                        " Rule: use_item USES a held item (bucket, flint & steel, bone meal …); \
                         breaking or collecting a block is mine_block. The block at ({},{},{}) \
                         is {:?}",
                        t.x, t.y, t.z, b.as_block_kind()
                    )
                }
            };
            let Some(slot) = hotbar_slot_of(bot, item) else {
                let in_backpack = snap
                    .inventory
                    .iter()
                    .any(|(n, c)| *c > 0 && n.starts_with(display));
                let msg = if in_backpack {
                    format!("{display} is in your backpack, not your hotbar — equip it first")
                } else {
                    format!(
                        "you don't have any {display}.{}",
                        target.map(mine_hint).unwrap_or_default()
                    )
                };
                return Some((msg, true));
            };
            bot.set_selected_hotbar_slot(slot);
            if let Some(t) = target {
                if let Some(p) = snap.pos {
                    let d = p.distance_to(t.center());
                    if d > PLACE_REACH + 0.5 {
                        return Some((
                            format!(
                                "too far to use {display} there ({d:.0}m, reach ~4.5m) — goto \
                                 closer first.{}",
                                mine_hint(t)
                            ),
                            true,
                        ));
                    }
                }
            }
            *phase = UseItemPhase::Look;
            *phase_start = Instant::now();
            *acted = false;
            None
        }
        UseItemPhase::Look => {
            if !*acted {
                if let Some(t) = target {
                    bot.look_at(t.center());
                } else if let Some(e) = aim {
                    let at = {
                        let ecs = bot.ecs.write();
                        ecs.get::<Position>(e).map(|p| **p)
                    };
                    match at {
                        Some(p) => bot.look_at(p),
                        None => return Some(("the entity to aim at is gone".to_string(), true)),
                    }
                }
                *acted = true;
                *phase_start = Instant::now();
                return None;
            }
            if phase_start.elapsed() < PLACE_LOOK_SETTLE {
                return None;
            }
            *phase = UseItemPhase::Use;
            *phase_start = Instant::now();
            *acted = false;
            None
        }
        UseItemPhase::Use => {
            if !*acted {
                match target {
                    // useOn-type items (flint & steel, bone meal, shears, hoes,
                    // block placement, …) act on the clicked block face — the
                    // real `UseItemOn` path.
                    Some(t) if !uses_bare_use(item) => bot.block_interact(t),
                    // Everything else — bare use, or a use()-type item (bucket,
                    // boat, bow, pearl, rod, …) aimed at a block/entity — needs
                    // the real `ServerboundUseItem` packet: the server runs
                    // `Item::use` with its own (fluid-aware, for buckets/boats)
                    // raytrace along our look direction. See `send_use_item`
                    // for why azalea's `start_use_item` can't be used here.
                    _ => send_use_item(bot),
                }
                *acted = true;
                *phase_start = Instant::now();
                return None;
            }
            // Chargeable items (bow/crossbow/trident) fire only on the release
            // packet, and vanilla discards a sub-0.1 charge — so an unset
            // hold_ms is floored to a full draw instead of silently releasing
            // nothing (the old code sent no release at all: the bow stayed
            // drawn forever and "used Bow" was a false success).
            let hold =
                if is_chargeable(item) && hold_ms == 0 { DEFAULT_DRAW_MS } else { hold_ms };
            if hold > 0 && phase_start.elapsed() < Duration::from_millis(hold) {
                return None;
            }
            if hold > 0 {
                release_use_item(bot);
            }
            *phase = UseItemPhase::Settle;
            *phase_start = Instant::now();
            None
        }
        UseItemPhase::Settle => {
            if phase_start.elapsed() < USE_SETTLE {
                return None;
            }
            // Same auto-close/redirect as use_block: a bucket-on-a-shulker-box
            // or similar edge case that opens a screen must not wedge later
            // activities. Station screens get the same honest per-station
            // teach line as use_block (using an item on an enchanting table
            // opens its screen exactly like a plain right-click would).
            let opened_menu = bot.component::<Inventory>().map(|inv| inv.id != 0).unwrap_or(false);
            if opened_menu {
                close_container(bot);
                if let Some(kind) = target.map(|t| block_at(bot, t).as_block_kind()) {
                    if let Some(msg) = station_screen_message(kind, &format!("{kind:?}")) {
                        return Some((msg, false));
                    }
                }
                return Some((
                    format!("using {display} opened a container screen — use use_chest to move items"),
                    false,
                ));
            }
            let where_ = match target {
                Some(t) => format!(" at ({},{},{})", t.x, t.y, t.z),
                None => String::new(),
            };
            Some((format!("used {display}{where_}"), false))
        }
    }
}

/// Whether `kind` is a vanilla `Item::use` item — one the server only
/// processes from a bare `ServerboundUseItem` (right-click into the air):
/// buckets (fill/empty resolve by a server-side fluid-aware raytrace), boats/
/// rafts (placed by the same raytrace), and the projectile/chargeable family.
/// A `UseItemOn` at a block position reaches only `Item::useOn`, which these
/// items don't implement — the server silently PASSes and nothing happens.
fn uses_bare_use(kind: ItemKind) -> bool {
    let name = crate::skills::fold_name(&format!("{kind:?}"));
    name == "bucket"
        || name.ends_with("_bucket")
        || name.ends_with("_boat")
        || name.ends_with("_raft")
        || matches!(
            kind,
            ItemKind::Bow
                | ItemKind::Crossbow
                | ItemKind::Trident
                | ItemKind::FishingRod
                | ItemKind::EnderPearl
                | ItemKind::Snowball
                | ItemKind::Egg
                | ItemKind::ExperienceBottle
                | ItemKind::SplashPotion
                | ItemKind::LingeringPotion
        )
}

/// Items that charge while held and only act on `ReleaseUseItem`.
fn is_chargeable(kind: ItemKind) -> bool {
    matches!(kind, ItemKind::Bow | ItemKind::Crossbow | ItemKind::Trident)
}

/// Minimum draw for a chargeable item when the model didn't ask for one:
/// a bow reaches full charge at ~1s; vanilla discards releases under 0.1
/// charge entirely, so hold_ms:0 must not mean "release instantly".
const DEFAULT_DRAW_MS: u64 = 1100;

/// Send the bare "use held item" packet (`ServerboundUseItem`) directly.
///
/// azalea's `start_use_item` dispatches on the current crosshair pick: an
/// entity in pick range (~3 blocks) becomes a right-click INTERACT (no item
/// use at all), a block in range (~4.5) becomes `UseItemOn` (which
/// use()-type items ignore), and only a miss sends the actual
/// `ServerboundUseItem` — so a bow drawn at a nearby mob right-clicked it
/// instead, and a bucket aimed at water did nothing. Vanilla's client sends
/// this exact packet (current look rotation + next prediction sequence
/// number) whenever the pick misses OR the picked interaction PASSes; we
/// send it deliberately for use()-type items, same primitive as
/// `release_use_item`.
fn send_use_item(bot: &Client) {
    let mut ecs = bot.ecs.write();
    let look = ecs
        .get::<LookDirection>(bot.entity)
        .map(|l| (l.y_rot(), l.x_rot()))
        .unwrap_or((0.0, 0.0));
    let seq = ecs
        .get_mut::<BlockStatePredictionHandler>(bot.entity)
        .map(|mut h| h.start_predicting())
        .unwrap_or(0);
    ecs.trigger(SendGamePacketEvent::new(
        bot.entity,
        ServerboundUseItem {
            hand: InteractionHand::MainHand,
            seq,
            y_rot: look.0,
            x_rot: look.1,
        },
    ));
}

/// Send the "release right-click" packet (`ReleaseUseItem`) — vanilla's signal
/// to stop charging a held item, firing a drawn bow/crossbow at its current
/// power. `pos`/`direction` are unused by this action (mirrors vanilla's own
/// dummy values).
fn release_use_item(bot: &Client) {
    bot.ecs.write().trigger(SendGamePacketEvent::new(
        bot.entity,
        ServerboundPlayerAction {
            action: s_player_action::Action::ReleaseUseItem,
            pos: BlockPos::default(),
            direction: Direction::Down,
            seq: 0,
        },
    ));
}

/// Nearest entity of `kind` within `radius` of `origin`, via a direct ECS scan.
/// Vehicles and villagers aren't carried in the Snapshot (only monsters/
/// animals/players are), so this mirrors `Mine`'s kind-mode block scan: a
/// one-off, tick-thread-only query instead of a pre-built snapshot list.
fn find_nearest_entity_by_kind(
    bot: &Client,
    origin: Vec3,
    kind: EntityKind,
    radius: f64,
) -> Option<Entity> {
    let mut ecs = bot.ecs.write();
    let mut q =
        ecs.query_filtered::<(Entity, &Position, &EntityKindComponent), Without<LocalEntity>>();
    let mut best: Option<(Entity, f64)> = None;
    for (e, pos, k) in q.iter(&ecs) {
        if k.0 != kind {
            continue;
        }
        let d = origin.distance_to(**pos);
        if d > radius {
            continue;
        }
        if best.map(|(_, bd)| d < bd).unwrap_or(true) {
            best = Some((e, d));
        }
    }
    best.map(|(e, _)| e)
}

/// Nearest boat/raft of any species within `radius` — the registry has no
/// generic `Boat` EntityKind, so the family resolves via the `AbstractBoat`
/// marker component (the same filter the snapshot's vehicle scan uses).
/// Returns the entity plus its concrete kind (e.g. `OakBoat`) for display.
fn find_nearest_boat(bot: &Client, origin: Vec3, radius: f64) -> Option<(Entity, EntityKind)> {
    let mut ecs = bot.ecs.write();
    let mut q = ecs.query_filtered::<(Entity, &Position, &EntityKindComponent), (
        With<AbstractBoat>,
        Without<LocalEntity>,
    )>();
    let mut best: Option<(Entity, EntityKind, f64)> = None;
    for (e, pos, k) in q.iter(&ecs) {
        let d = origin.distance_to(**pos);
        if d > radius {
            continue;
        }
        if best.map(|(_, _, bd)| d < bd).unwrap_or(true) {
            best = Some((e, k.0, d));
        }
    }
    best.map(|(e, k, _)| (e, k))
}

/// The trade offer at `index`, if `offers` is populated and the index is in
/// range. Cloned (offers stays owned by the activity for the whole trade).
fn offer_at(offers: &Option<Vec<TradeOfferSnap>>, index: Option<u32>) -> Option<TradeOfferSnap> {
    let list = offers.as_ref()?;
    let i = index? as usize;
    list.get(i).cloned()
}

/// Format a villager's trade offers into a model-facing list, one per line.
fn format_offers(offers: &[TradeOfferSnap], display: &str) -> String {
    if offers.is_empty() {
        return format!("the {display} has no trades right now");
    }
    let lines: Vec<String> = offers
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let cost = match o.cost_b {
                Some((k, c)) => format!("{}x {:?} + {c}x {k:?}", o.cost_a.1, o.cost_a.0),
                None => format!("{}x {:?}", o.cost_a.1, o.cost_a.0),
            };
            let stock = if o.out_of_stock {
                " (out of stock)".to_string()
            } else {
                format!(" ({}/{} uses left)", (o.max_uses - o.uses).max(0), o.max_uses)
            };
            format!("[{i}] {cost} -> {}x {:?}{stock}", o.result.1, o.result.0)
        })
        .collect();
    format!(
        "{display} trades — call again with trade_index to buy one:\n{}",
        lines.join("\n")
    )
}

/// One tick of an `interact_entity` activity: resolve the target (or handle
/// `dismount`), right-click it, then classify what happened — a merchant
/// screen (list offers, or fill+buy `trade_index`), a generic container (close
/// + redirect, like `use_block`), a probable mount (proximity heuristic — see
/// `MOUNT_CONFIRM_DIST`), or a plain feed/tame/interact.
#[allow(clippy::too_many_arguments)]
fn interact_entity_step(
    bot: &Client,
    shared: &Shared,
    snap: &Snapshot,
    query: &str,
    radius: f64,
    trade_index: Option<u32>,
    dismount: bool,
    target: &mut Option<Entity>,
    display: &mut String,
    phase: &mut InteractPhase,
    phase_start: &mut Instant,
    acted: &mut bool,
    offers: &mut Option<Vec<TradeOfferSnap>>,
    result_before: &mut i32,
) -> Option<(String, bool)> {
    match *phase {
        InteractPhase::Plan => {
            if dismount {
                *display = "your vehicle".to_string();
                *phase = InteractPhase::Act;
                *phase_start = Instant::now();
                *acted = false;
                return None;
            }
            if query.is_empty() {
                return Some((
                    "name a player or entity kind to interact with, or set dismount:true".to_string(),
                    true,
                ));
            }
            let Some(origin) = snap.pos else {
                return Some(("no position yet — try again".to_string(), true));
            };
            let (entity, disp) = if let Some(p) = snap.players.iter().find(|p| p.name == query) {
                (p.entity, p.name.clone())
            } else {
                let folded = fold_name(query);
                let found = match EntityKind::from_str(&folded) {
                    Ok(kind) => find_nearest_entity_by_kind(bot, origin, kind, radius)
                        .map(|e| (e, format!("{kind:?}")))
                        .ok_or_else(|| {
                            format!(
                                "no {kind:?} in sight within {radius:.0} blocks — move or look around"
                            )
                        }),
                    // The registry has no generic `Boat` kind (only per-species
                    // OakBoat/BambooRaft/…), but the tool docs and the goto
                    // water-blocked advice both say `interact_entity{name:"Boat"}`
                    // — resolve the family via the same AbstractBoat component
                    // scan the snapshot's vehicle list uses, and report the
                    // concrete species that was found.
                    Err(_) if matches!(folded.as_str(), "boat" | "raft" | "chest_boat" | "chest_raft") => {
                        find_nearest_boat(bot, origin, radius)
                            .map(|(e, k)| (e, format!("{k:?}")))
                            .ok_or_else(|| {
                                format!(
                                    "no boat in sight within {radius:.0} blocks — move or look around"
                                )
                            })
                    }
                    Err(_) => Err(format!("don't recognize '{query}' as a player or entity kind")),
                };
                match found {
                    Ok(v) => v,
                    Err(msg) => return Some((msg, true)),
                }
            };
            let tpos = {
                let ecs = bot.ecs.write();
                ecs.get::<Position>(entity).map(|p| **p)
            };
            let Some(tpos) = tpos else {
                return Some((format!("the {disp} is gone"), true));
            };
            if origin.distance_to(tpos) > ENTITY_REACH {
                return Some((format!("too far from the {disp} — goto closer first"), true));
            }
            *target = Some(entity);
            *display = disp;
            *phase = InteractPhase::Act;
            *phase_start = Instant::now();
            *acted = false;
            None
        }
        InteractPhase::Act => {
            if !*acted {
                if dismount {
                    let mut ecs = bot.ecs.write();
                    if let Some(mut state) = ecs.get_mut::<ClientMovementState>(bot.entity) {
                        state.trying_to_crouch = true;
                    }
                } else if let Some(t) = *target {
                    // Clear any stale offers from a previous interaction before
                    // this one might open a fresh merchant screen.
                    *shared.trade_offers.lock() = None;
                    bot.entity_interact(t);
                }
                *acted = true;
                *phase_start = Instant::now();
                return None;
            }
            if dismount {
                if phase_start.elapsed() < CROUCH_TAP {
                    return None;
                }
                let mut ecs = bot.ecs.write();
                if let Some(mut state) = ecs.get_mut::<ClientMovementState>(bot.entity) {
                    state.trying_to_crouch = false;
                }
            }
            *phase = InteractPhase::Settle;
            *phase_start = Instant::now();
            None
        }
        InteractPhase::Settle => {
            if phase_start.elapsed() < INTERACT_SETTLE {
                return None;
            }
            if dismount {
                return Some((
                    "crouched to dismount — check whether you're still riding".to_string(),
                    false,
                ));
            }
            let Some(t) = *target else {
                return Some(("lost track of the target".to_string(), true));
            };
            let is_merchant = read_menu(bot).map(|m| matches!(m, Menu::Merchant { .. })).unwrap_or(false);
            if is_merchant {
                *phase = InteractPhase::TradeList;
                *phase_start = Instant::now();
                return None;
            }
            let opened_generic = bot.component::<Inventory>().map(|inv| inv.id != 0).unwrap_or(false);
            if opened_generic {
                close_container(bot);
                return Some((
                    format!(
                        "interacting with the {display} opened a container screen — use use_chest to move items"
                    ),
                    false,
                ));
            }
            // No menu: mount / feed-tame / plain interact. azalea (this rev)
            // exposes no ride/passenger component for the local player (see
            // TOOLS.md), so proximity to the target is the only local signal —
            // an honest "probably" rather than a confirmed outcome either way.
            let tpos = {
                let ecs = bot.ecs.write();
                ecs.get::<Position>(t).map(|p| **p)
            };
            let mounted = matches!(
                (snap.pos, tpos),
                (Some(me), Some(tp)) if me.distance_to(tp) < MOUNT_CONFIRM_DIST
            );
            if mounted {
                Some((format!("mounted the {display}"), false))
            } else {
                Some((
                    format!(
                        "right-clicked the {display} — if it's a vehicle you may now be riding it \
                         (unconfirmed); if it's an animal holding the right food, it may be fed/tamed/bred"
                    ),
                    false,
                ))
            }
        }
        InteractPhase::TradeList => {
            if let Some(list) = shared.trade_offers.lock().clone() {
                *offers = Some(list);
            }
            if let Some(list) = offers.clone() {
                match trade_index {
                    None => {
                        close_container(bot);
                        return Some((format_offers(&list, display), false));
                    }
                    Some(i) => {
                        let Some(o) = list.get(i as usize) else {
                            close_container(bot);
                            return Some((
                                format!(
                                    "trade_index {i} out of range — the {display} has {} offer(s)",
                                    list.len()
                                ),
                                true,
                            ));
                        };
                        if o.out_of_stock {
                            close_container(bot);
                            return Some((format!("trade [{i}] is out of stock"), true));
                        }
                        let held_before = read_menu(bot)
                            .map(|m| count_kind(&m, o.result.0, m.player_slots_range()))
                            .unwrap_or(0);
                        *result_before = held_before as i32;
                        bot.ecs.write().trigger(SendGamePacketEvent::new(
                            bot.entity,
                            ServerboundSelectTrade { item: i },
                        ));
                        *phase = InteractPhase::TradeFill;
                        *phase_start = Instant::now();
                        return None;
                    }
                }
            }
            if phase_start.elapsed() > TRADE_LIST_TIMEOUT {
                close_container(bot);
                return Some((
                    format!("opened the {display} but no trade offers arrived — try again"),
                    true,
                ));
            }
            None
        }
        InteractPhase::TradeFill => {
            let Some(o) = offer_at(offers, trade_index) else {
                close_container(bot);
                return Some(("lost the trade offer — try again".to_string(), true));
            };
            let Some(menu) = read_menu(bot) else { return None };
            let range = menu.player_slots_range();
            move_stack_into(bot, o.cost_a.0, 0, range.clone());
            if let Some(cost_b) = o.cost_b {
                move_stack_into(bot, cost_b.0, 1, range);
            }
            *phase = InteractPhase::TradeAwait;
            *phase_start = Instant::now();
            None
        }
        InteractPhase::TradeAwait => {
            let Some(menu) = read_menu(bot) else { return None };
            const RESULT_SLOT: usize = 2; // Merchant: payments 0,1; result 2.
            if present_at(&menu, RESULT_SLOT).is_some() {
                click(bot, QuickMoveClick::Left { slot: RESULT_SLOT as u16 });
                *phase = InteractPhase::Close;
                *phase_start = Instant::now();
                return None;
            }
            if phase_start.elapsed() > TRADE_RESULT_TIMEOUT {
                *phase = InteractPhase::Close;
                *phase_start = Instant::now();
            }
            None
        }
        InteractPhase::Close => {
            close_container(bot);
            if phase_start.elapsed() < TRADE_CLOSE_SETTLE {
                return None;
            }
            let Some(o) = offer_at(offers, trade_index) else {
                return Some(("closed the trade but lost track of the offer".to_string(), true));
            };
            let Some(menu) = read_menu(bot) else {
                return Some((
                    "closed the trade but couldn't confirm the result — check your inventory".to_string(),
                    true,
                ));
            };
            let after = count_kind(&menu, o.result.0, menu.player_slots_range());
            let got = (after as i32 - *result_before).max(0);
            if got > 0 {
                let cost = match o.cost_b {
                    Some((k, c)) => format!("{}x {:?} + {c}x {k:?}", o.cost_a.1, o.cost_a.0),
                    None => format!("{}x {:?}", o.cost_a.1, o.cost_a.0),
                };
                Some((format!("traded {cost} for {got}x {:?}", o.result.0), false))
            } else {
                let need = match o.cost_b {
                    Some((k, c)) => format!("{}x {:?} and {c}x {k:?}", o.cost_a.1, o.cost_a.0),
                    None => format!("{}x {:?}", o.cost_a.1, o.cost_a.0),
                };
                Some((
                    format!("trade didn't complete — check you had {need}"),
                    true,
                ))
            }
        }
    }
}

/// The container region of an open container menu: slots `0..=len-1` before
/// the player slots begin. Empty (1..=0) when no container region exists.
fn container_range(menu: &Menu) -> RangeInclusive<usize> {
    let start = *menu.player_slots_range().start();
    if start == 0 { 1..=0 } else { 0..=start - 1 }
}

/// Per-kind item counts over a slot range of a menu, keyed by PascalCase name.
fn counts_in_range(menu: &Menu, range: RangeInclusive<usize>) -> Vec<(String, i32)> {
    let mut counts = std::collections::BTreeMap::<String, i32>::new();
    for i in range {
        if let Some((kind, c)) = present_at(menu, i) {
            *counts.entry(format!("{kind:?}")).or_insert(0) += c;
        }
    }
    counts.into_iter().collect()
}

/// One tick of a chest activity: reach → open → paced stack transfer → report.
#[allow(clippy::too_many_arguments)]
fn chest_step(
    bot: &Client,
    snap: &Snapshot,
    pos: BlockPos,
    put: &mut Vec<(String, u32)>,
    take: &mut Vec<(String, u32)>,
    phase: &mut ChestPhase,
    started_nav: &mut bool,
    opened: &mut bool,
    phase_start: &mut Instant,
    inv_before: &mut Option<Vec<(String, i32)>>,
) -> Option<(String, bool)> {
    match *phase {
        ChestPhase::Reach => match reach_block_step(bot, snap, pos, started_nav, phase_start) {
            Some(Err(msg)) => Some((msg, true)),
            Some(Ok(())) => {
                *phase = ChestPhase::Open;
                *phase_start = Instant::now();
                None
            }
            None => None,
        },
        ChestPhase::Open => {
            if !*opened {
                bot.look_at(pos.center());
                bot.block_interact(pos);
                *opened = true;
                *phase_start = Instant::now();
                return None;
            }
            let container_open = bot.component::<Inventory>().map(|i| i.id != 0).unwrap_or(false);
            if container_open {
                if let Some(menu) = read_menu(bot) {
                    *inv_before = Some(counts_in_range(&menu, menu.player_slots_range()));
                }
                *phase = ChestPhase::Transfer;
                *phase_start = Instant::now();
                return None;
            }
            if phase_start.elapsed() > OPEN_TIMEOUT {
                return Some((
                    format!(
                        "nothing opened at ({},{},{}) — is that actually a chest?",
                        pos.x, pos.y, pos.z
                    ),
                    true,
                ));
            }
            None
        }
        ChestPhase::Transfer => {
            // Shift-click whole stacks, a few clicks per tick. Requested counts
            // are debited by the stack that was clicked whether or not the
            // receiving side had room — guarantees termination; the Report
            // phase diffs reality, so the message never overstates.
            let mut done = 0u32;
            while done < FILL_CLICKS_PER_TICK {
                let Some(menu) = read_menu(bot) else { break };
                // Head of `take`, then head of `put`.
                if let Some((want, remaining)) = take.first_mut() {
                    let kind = ItemKind::from_str(want).ok();
                    let slot = kind.and_then(|k| slot_of_kind(&menu, k, container_range(&menu)));
                    match slot {
                        Some(s) => {
                            let c = present_at(&menu, s).map(|(_, c)| c.max(1) as u32).unwrap_or(1);
                            click(bot, QuickMoveClick::Left { slot: s as u16 });
                            *remaining = remaining.saturating_sub(c);
                            if *remaining == 0 {
                                take.remove(0);
                            }
                        }
                        None => {
                            take.remove(0);
                        }
                    }
                    done += 1;
                    continue;
                }
                if let Some((want, remaining)) = put.first_mut() {
                    let kind = ItemKind::from_str(want).ok();
                    let range = menu.player_slots_range();
                    let slot = kind.and_then(|k| slot_of_kind(&menu, k, range));
                    match slot {
                        Some(s) => {
                            let c = present_at(&menu, s).map(|(_, c)| c.max(1) as u32).unwrap_or(1);
                            click(bot, QuickMoveClick::Left { slot: s as u16 });
                            *remaining = remaining.saturating_sub(c);
                            if *remaining == 0 {
                                put.remove(0);
                            }
                        }
                        None => {
                            put.remove(0);
                        }
                    }
                    done += 1;
                    continue;
                }
                break;
            }
            if take.is_empty() && put.is_empty() {
                *phase = ChestPhase::Report;
                *phase_start = Instant::now();
            }
            None
        }
        ChestPhase::Report => {
            // Let the server's authoritative slot updates land before reading.
            if phase_start.elapsed() < CRAFT_SETTLE {
                return None;
            }
            let Some(menu) = read_menu(bot) else { return None };
            let inv_now = counts_in_range(&menu, menu.player_slots_range());
            let contents = counts_in_range(&menu, container_range(&menu));
            close_container(bot);
            // What moved, from the player-inventory diff.
            let before = inv_before.take().unwrap_or_default();
            let mut moved: Vec<String> = Vec::new();
            let mut keys: Vec<&String> =
                before.iter().map(|(k, _)| k).chain(inv_now.iter().map(|(k, _)| k)).collect();
            keys.sort();
            keys.dedup();
            for k in keys {
                let b = before.iter().find(|(n, _)| n == k).map(|(_, c)| *c).unwrap_or(0);
                let n = inv_now.iter().find(|(n, _)| n == k).map(|(_, c)| *c).unwrap_or(0);
                match n - b {
                    d if d > 0 => moved.push(format!("took {d} {k}")),
                    d if d < 0 => moved.push(format!("stored {} {k}", -d)),
                    _ => {}
                }
            }
            let moved = if moved.is_empty() { "nothing moved".to_string() } else { moved.join(", ") };
            let held = if contents.is_empty() {
                "empty".to_string()
            } else {
                let mut parts: Vec<String> =
                    contents.iter().take(10).map(|(k, c)| format!("{c} {k}")).collect();
                if contents.len() > 10 {
                    parts.push(format!("+{} more kinds", contents.len() - 10));
                }
                parts.join(", ")
            };
            Some((format!("{moved}. Chest now holds: {held}"), false))
        }
    }
}

/// One tick of a `drop_item` activity: paced drop-clicks, then a settle wait.
fn drop_step(
    bot: &Client,
    snap: &Snapshot,
    want: &str,
    display: &str,
    wanted: u32,
    dropped: &mut u32,
    done_at: &mut Option<Instant>,
) -> Option<(String, bool)> {
    if let Some(t) = *done_at {
        if t.elapsed() < DROP_SETTLE {
            return None;
        }
        return Some(if *dropped == 0 {
            (format!("no {display} in your inventory"), true)
        } else {
            (
                format!("dropped {dropped} {display} on the ground{}", left_note(snap, display)),
                false,
            )
        });
    }
    let Ok(kind) = ItemKind::from_str(want) else {
        return Some((format!("unknown item '{display}'"), true));
    };
    let mut clicks = 0u32;
    while clicks < FILL_CLICKS_PER_TICK && *dropped < wanted {
        let Some(menu) = read_menu(bot) else { break };
        let Some(slot) = slot_of_kind(&menu, kind, menu.player_slots_range()) else {
            *done_at = Some(Instant::now());
            return None;
        };
        let c = present_at(&menu, slot).map(|(_, c)| c.max(1) as u32).unwrap_or(1);
        let remaining = wanted - *dropped;
        if c <= remaining {
            click(bot, ThrowClick::All { slot: slot as u16 });
            *dropped += c;
        } else {
            click(bot, ThrowClick::Single { slot: slot as u16 });
            *dropped += 1;
        }
        clicks += 1;
    }
    if *dropped >= wanted {
        *done_at = Some(Instant::now());
    }
    None
}

/// One tick of a `craft` activity. Split out of `step` to keep the giant match
/// readable. Drives grid (2×2 / 3×3) and furnace crafting entirely on the tick
/// thread via synchronous container clicks (never awaited from the brain task).
#[allow(clippy::too_many_arguments)]
fn craft_step(
    bot: &Client,
    shared: &Shared,
    recipes: &[&'static Recipe],
    recipe_i: &mut Option<usize>,
    output_display: &str,
    wanted: u32,
    station: &mut Station,
    station_pos: &mut Option<BlockPos>,
    made_before: &mut Option<u32>,
    collected_msg: &mut Option<String>,
    phase: &mut CraftPhase,
    opened: &mut bool,
    phase_start: &mut Instant,
    fill_i: &mut usize,
    fill_b: &mut u32,
) -> Option<(String, bool)> {
    let recipe = recipes[recipe_i.unwrap_or(0).min(recipes.len() - 1)];
    let output = recipe.output;
    match *phase {
        CraftPhase::Plan => {
            let Some(menu) = read_menu(bot) else { return None };
            if made_before.is_none() {
                *made_before = Some(count_kind(&menu, output, menu.player_slots_range()));
            }
            // Choose among the output's recipes (full parity gives most outputs
            // several): first grid recipe whose ingredients are all in the
            // inventory; else a furnace recipe whose input is present (the
            // smelt path handles fuel/collection itself); else stay on the
            // primary recipe so the shortage message names its ingredients.
            let recipe = if let Some(i) = *recipe_i {
                recipes[i.min(recipes.len() - 1)]
            } else {
                let choice = recipes
                    .iter()
                    .position(|r| {
                        r.station != Station::Furnace
                            && missing_ingredient(&menu, r, wanted).is_none()
                    })
                    .or_else(|| {
                        recipes.iter().position(|r| {
                            r.station == Station::Furnace
                                && r.pattern.first().and_then(|c| c.as_ref()).is_some_and(|ing| {
                                    slot_of_ingredient(&menu, ing, menu.player_slots_range())
                                        .is_some()
                                })
                        })
                    })
                    .unwrap_or(0);
                *recipe_i = Some(choice);
                recipes[choice]
            };
            *station = recipe.station;
            // Grid recipes: fail early if the ingredients aren't there. The
            // shortage names its own prerequisite where one exists — a bare
            // "have 0, need 3" left the no-think act loop retrying the same
            // craft while the logs to fix it sat in inventory (2026-07-21).
            if recipe.station != Station::Furnace {
                if let Some((ing, have, need)) = missing_ingredient(&menu, recipe, wanted) {
                    let hint = craft_prereq_hint(&menu, &ing);
                    return Some((
                        format!("not enough {} — have {have}, need {need}{hint}", ing.label),
                        true,
                    ));
                }
            }
            match recipe.station {
                Station::Inventory2x2 => {
                    *phase = CraftPhase::Fill;
                    *phase_start = Instant::now();
                }
                Station::Table3x3 | Station::Furnace => {
                    let want_block = if recipe.station == Station::Furnace {
                        BlockKind::Furnace
                    } else {
                        BlockKind::CraftingTable
                    };
                    let Some(pos) = find_station(bot, want_block) else {
                        return Some((station_missing_msg(recipe.station, output_display), true));
                    };
                    *station_pos = Some(pos);
                    *phase = CraftPhase::Open;
                    *phase_start = Instant::now();
                }
            }
            None
        }
        CraftPhase::Open => {
            let Some(pos) = *station_pos else {
                return Some((station_missing_msg(*station, output_display), true));
            };
            if !*opened {
                bot.look_at(pos.center());
                bot.block_interact(pos);
                *opened = true;
                *phase_start = Instant::now();
                return None;
            }
            if container_ready(bot, *station) {
                *phase = if *station == Station::Furnace {
                    CraftPhase::Smelt
                } else {
                    CraftPhase::Fill
                };
                *phase_start = Instant::now();
                return None;
            }
            if phase_start.elapsed() > OPEN_TIMEOUT {
                return Some((station_missing_msg(*station, output_display), true));
            }
            None
        }
        CraftPhase::Fill => {
            // Pace the grid clicks: a count=64 craft is many batches × cells ×
            // three clicks each, which would stall a whole tick if issued at
            // once. Advance the persistent (cell, batch) cursor a few placements
            // per tick and stay in Fill until the pattern is laid.
            let batches = wanted.div_ceil(recipe.yield_);
            let mut done = 0u32;
            while done < FILL_CLICKS_PER_TICK {
                // Skip empty cells and cells already filled to `batches`.
                while *fill_i < recipe.pattern.len()
                    && (recipe.pattern[*fill_i].is_none() || *fill_b >= batches)
                {
                    *fill_i += 1;
                    *fill_b = 0;
                }
                if *fill_i >= recipe.pattern.len() {
                    *phase = CraftPhase::Await;
                    *phase_start = Instant::now();
                    return None;
                }
                let cell = recipe.pattern[*fill_i].as_ref().expect("cell skipped above is Some");
                if !place_one(bot, cell, 1 + *fill_i) {
                    // Ran out of this ingredient mid-fill — craft what's placed.
                    *phase = CraftPhase::Await;
                    *phase_start = Instant::now();
                    return None;
                }
                *fill_b += 1;
                done += 1;
            }
            None
        }
        CraftPhase::Await => {
            let Some(menu) = read_menu(bot) else { return None };
            let result_slot = 0usize; // result is slot 0 in both Player and Crafting menus
            let present = menu.slot(result_slot).map(|s| s.is_present()).unwrap_or(false);
            if present {
                // One shift-click of the result auto-crafts every batch the placed
                // ingredients allow, moving them all to the inventory.
                click(bot, QuickMoveClick::Left { slot: result_slot as u16 });
                *phase = CraftPhase::Close;
                *phase_start = Instant::now();
            } else if phase_start.elapsed() > CRAFT_RESULT_TIMEOUT {
                *phase = CraftPhase::Close;
                *phase_start = Instant::now();
            }
            None
        }
        CraftPhase::Smelt => {
            let msg = smelt_step(bot, shared, recipe, output_display, wanted);
            match msg {
                Ok(m) => {
                    *collected_msg = Some(m);
                    *phase = CraftPhase::Close;
                    *phase_start = Instant::now();
                    None
                }
                Err(e) => {
                    close_container(bot);
                    Some((e, true))
                }
            }
        }
        CraftPhase::Close => {
            if *station != Station::Inventory2x2 && *opened {
                close_container(bot);
                *opened = false;
            }
            if phase_start.elapsed() < CRAFT_SETTLE {
                return None;
            }
            // Furnace path already assembled its full message.
            if let Some(m) = collected_msg.take() {
                return Some((m, false));
            }
            let Some(menu) = read_menu(bot) else { return None };
            let now = count_kind(&menu, output, menu.player_slots_range());
            let made = now.saturating_sub(made_before.unwrap_or(now));
            if made == 0 {
                return Some((
                    format!(
                        "the station closed before making any {output_display} — goto the station and try again"
                    ),
                    true,
                ));
            }
            Some((craft_report(recipe, output_display, wanted, made), false))
        }
    }
}

/// Total item count across the aggregated inventory (main + hotbar + armor +
/// offhand) — the basis for a mine run's "got N" drop diff.
fn inv_total(snap: &Snapshot) -> i32 {
    snap.inventory.iter().map(|(_, n)| *n).sum()
}

/// ` — <Display> left: N` suffix for results that consume an item. Results are
/// the only channel guaranteed fresher than the turn-start observation: without
/// this, the model acts on an inventory view that no longer holds (live
/// 2026-07-22: obs still showed `Dirt x1` after a pillar consumed it, and
/// place_block "failed" four times on rational calls).
fn left_note(snap: &Snapshot, display: &str) -> String {
    let n = snap
        .inventory
        .iter()
        .find(|(i, _)| i == display)
        .map(|(_, c)| *c)
        .unwrap_or(0);
    format!(" — {display} left: {n}")
}

/// Items whose count rose between two inventory snapshots, as `"N Kind"` strings
/// (nearest to the model's vocabulary) — the drop report for a `hunt_mob` kill.
fn inv_gain(before: &[(String, i32)], after: &[(String, i32)]) -> Vec<String> {
    let mut out = Vec::new();
    for (item, n) in after {
        let prev = before.iter().find(|(i, _)| i == item).map(|(_, c)| *c).unwrap_or(0);
        if *n > prev {
            out.push(format!("{} {item}", *n - prev));
        }
    }
    out
}

/// Read a block's state on the tick thread (air if the world/chunk isn't loaded).
fn block_at(bot: &Client, pos: BlockPos) -> BlockState {
    bot.world()
        .ok()
        .and_then(|w| w.read().get_block_state(pos))
        .unwrap_or(BlockState::AIR)
}

/// Find a food item in the hotbar: the named one if given, else the highest
/// nutrition. Returns (hotbar-relative slot 0..=8, PascalCase item name).
fn pick_food(bot: &Client, want: Option<&str>) -> Option<(u8, String)> {
    let inv = bot.component::<azalea::entity::inventory::Inventory>().ok()?;
    let menu = &inv.inventory_menu;
    let slots = menu.slots();
    let range = menu.hotbar_slots_range();
    let start = *range.start();
    let mut best: Option<(u8, String, i32)> = None;
    for abs in range {
        let azalea::inventory::ItemStack::Present(d) = &slots[abs] else { continue };
        let Some(food) = get_default_component::<Food>(d.kind) else { continue };
        let name = format!("{:?}", d.kind);
        if let Some(w) = want {
            if fold_name(&name) == fold_name(w) {
                return Some(((abs - start) as u8, name));
            }
            continue;
        }
        if best.as_ref().map(|b| food.nutrition > b.2).unwrap_or(true) {
            best = Some(((abs - start) as u8, name, food.nutrition));
        }
    }
    best.map(|(slot, name, _)| (slot, name))
}

// ---------------------------------------------------------------------------
// Craft / equip helpers. All of these run on the tick thread (called only from
// `step`), which is the ONLY place allowed to touch the ECS. Container clicks
// go through `ContainerHandleRef::click`, which fires a synchronous ECS trigger
// that both sends the packet and optimistically updates the local menu — so we
// re-read the live menu between clicks rather than tracking it ourselves. We
// never await azalea's async `open_container_at`/`ContainerHandle` (that would
// await across ticks from outside the tick handler → the cross-task deadlock).
// ---------------------------------------------------------------------------

/// Clone the currently active menu (open container, else the player inventory).
fn read_menu(bot: &Client) -> Option<Menu> {
    bot.component::<Inventory>().ok().map(|inv| inv.menu().clone())
}

/// Click the currently open container (or the player inventory, window 0).
fn click(bot: &Client, op: impl Into<ClickOperation>) {
    if let Ok(h) = bot.get_inventory() {
        h.click(op);
    }
}

/// Close the open station container (sends the close packet).
fn close_container(bot: &Client) {
    if let Ok(h) = bot.get_inventory() {
        h.close();
    }
}

/// The item kind in a menu slot, if the slot holds something.
fn kind_at(menu: &Menu, slot: usize) -> Option<ItemKind> {
    match menu.slot(slot)? {
        ItemStack::Present(d) => Some(d.kind),
        _ => None,
    }
}

/// The (kind, count) in a menu slot, if present.
fn present_at(menu: &Menu, slot: usize) -> Option<(ItemKind, i32)> {
    match menu.slot(slot)? {
        ItemStack::Present(d) => Some((d.kind, d.count)),
        _ => None,
    }
}

/// Whether the item in a menu slot carries any enchantments.
fn is_enchanted_at(menu: &Menu, slot: usize) -> bool {
    match menu.slot(slot) {
        Some(ItemStack::Present(d)) => {
            d.get_component::<Enchantments>().is_some_and(|e| !e.levels.is_empty())
        }
        _ => false,
    }
}

/// Vanilla-style roman numeral for an enchantment level (I..X); a datapack
/// enchant above X falls back to the plain number rather than guessing.
fn roman_numeral(n: i32) -> String {
    const NUMS: [&str; 10] = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];
    if (1..=10).contains(&n) {
        NUMS[(n - 1) as usize].to_string()
    } else {
        n.to_string()
    }
}

/// Durability/enchantment suffix for an item, e.g. `" [dur 40% LOW]"` or
/// `" [Sharpness II]"`. Empty for a plain item at full durability with no
/// enchantments. Enchantment names come from the server's data-driven registry
/// (`Enchantment` ids aren't fixed like `ItemKind`/`BlockKind` — they're
/// assigned per-server and synced at login); an id the registry sync hasn't
/// resolved yet falls back to `Ench#<id>` rather than guessing a name.
fn item_nbt_suffix(bot: &Client, d: &ItemStackData) -> String {
    let mut tags: Vec<String> = Vec::new();
    if let (Some(dmg), Some(max)) = (d.get_component::<Damage>(), d.get_component::<MaxDamage>()) {
        if max.amount > 0 && dmg.amount > 0 {
            let used = ((dmg.amount * 100) / max.amount).clamp(0, 100);
            let pct = 100 - used;
            if pct < 15 {
                tags.push(format!("dur {pct}% LOW"));
            } else if pct < 100 {
                tags.push(format!("dur {pct}%"));
            }
        }
    }
    if let Some(ench) = d.get_component::<Enchantments>() {
        for (e, lvl) in &ench.levels {
            let name = bot
                .resolve_registry_key(e)
                .ok()
                .flatten()
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|| format!("Ench#{}", e.protocol_id()));
            tags.push(format!("{name} {}", roman_numeral(*lvl)));
        }
    }
    if tags.is_empty() {
        String::new()
    } else {
        format!(" [{}]", tags.join(", "))
    }
}

/// First slot in `range` holding `kind`.
fn slot_of_kind(menu: &Menu, kind: ItemKind, range: RangeInclusive<usize>) -> Option<usize> {
    range.into_iter().find(|&i| kind_at(menu, i) == Some(kind))
}

/// First slot in `range` satisfying pattern cell `want` (any kind the cell's
/// ingredient set accepts — tag cells take any member species).
fn slot_of_ingredient(menu: &Menu, want: &Ingredient, range: RangeInclusive<usize>) -> Option<usize> {
    range
        .into_iter()
        .find(|&i| kind_at(menu, i).is_some_and(|k| want.matches(k)))
}

/// Total count of `kind` across `range`.
fn count_kind(menu: &Menu, kind: ItemKind, range: RangeInclusive<usize>) -> u32 {
    let slots = menu.slots();
    range
        .filter_map(|i| slots.get(i))
        .filter_map(|s| match s {
            ItemStack::Present(d) if d.kind == kind => Some(d.count.max(0) as u32),
            _ => None,
        })
        .sum()
}

/// The nearest station block of `kind` within interaction reach, if any.
fn find_station(bot: &Client, kind: BlockKind) -> Option<BlockPos> {
    let pos = bot.position().ok()?;
    let world = bot.world().ok()?;
    let states = azalea::block::BlockStates::from(&[kind][..]);
    let world = world.read();
    let bp = world.find_block(pos, &states)?;
    // In reach AND in sight — a station through a wall/floor is not usable.
    (pos.distance_to(bp.center()) <= REACH_DIST
        && crate::visibility::sees_block(&world, crate::visibility::eye(pos), bp))
    .then_some(bp)
}

/// The teaching error for a missing station.
fn station_missing_msg(station: Station, item: &str) -> String {
    match station {
        Station::Furnace => {
            format!("{item} must be smelted — no furnace within reach; goto near one first")
        }
        _ => format!("{item} needs a crafting table — none within reach; goto near one first"),
    }
}

/// Whether the expected station container is open (id != 0 and the right menu).
fn container_ready(bot: &Client, station: Station) -> bool {
    let Ok(inv) = bot.component::<Inventory>() else { return false };
    if inv.id == 0 {
        return false;
    }
    matches!(
        (&inv.container_menu, station),
        (Some(Menu::Crafting { .. }), Station::Table3x3)
            | (Some(Menu::Furnace { .. }), Station::Furnace)
    )
}

/// The first ingredient the inventory is short of for `wanted` outputs, as
/// `(kind, have, need)`. `None` if everything is covered.
/// Actionable next step for a missing craft ingredient, appended to the
/// shortage error. Covers the tech-tree chokepoints that stall a terse act
/// loop: planks (craftable from carried logs), sticks (planks → sticks), and
/// stone-tier materials (mined, never crafted). Empty when there's nothing
/// smarter to say than the count.
fn craft_prereq_hint(menu: &Menu, ing: &Ingredient) -> String {
    let range = menu.player_slots_range();
    let slots = menu.slots();
    let carrying = |pred: fn(ItemKind) -> bool| -> bool {
        range.clone().filter_map(|i| slots.get(i)).any(|s| match s {
            ItemStack::Present(d) => d.count > 0 && pred(d.kind),
            _ => false,
        })
    };
    if ing.any.iter().any(|&k| crate::skills::is_planks(k)) {
        return if carrying(crate::skills::is_log) {
            " — first craft your logs into planks (craft BirchPlanks or similar)".into()
        } else {
            " — no wood at all: mine a tree for logs, then craft planks".into()
        };
    }
    if ing.any.contains(&ItemKind::Stick) {
        if carrying(crate::skills::is_planks) {
            return " — first craft Stick from your planks".into();
        }
        if carrying(crate::skills::is_log) {
            return " — first craft your logs into planks, then Stick".into();
        }
    }
    if ing.any.contains(&ItemKind::Cobblestone) {
        // Naming the tool call matters: with this hint ending at "mine Stone",
        // the act loop retried the craft all night without once issuing
        // mine_block — stone isn't visible from the surface, and nothing said
        // the missing move was digging (2026-07-21).
        return " — cobblestone is mined, not crafted: with a pickaxe equipped, \
                mine_block {\"kind\":\"Stone\",\"radius\":16} — stone sits a few blocks \
                underground, so if none is found, first mine the Dirt/Grass under you to dig down"
            .into();
    }
    String::new()
}

/// Why a broken block yielded nothing — the tech-tree chokepoints only.
/// Hand-authored for the tool-tier cases that stall progression; the proper
/// data-driven fix reads the match_tool conditions in data/mc/loot_tables.json
/// (dumped 2026-07-21, not yet parsed for this).
fn zero_drop_note(kind_display: &str) -> &'static str {
    let k = kind_display;
    if k.contains("DiamondOre") || k.contains("EmeraldOre") || k.contains("GoldOre")
        || k.contains("RedstoneOre")
    {
        return " — drops nothing without an IRON pickaxe or better"
    }
    if k.contains("IronOre") || k.contains("CopperOre") || k.contains("LapisOre") {
        return " — drops nothing without a STONE pickaxe or better"
    }
    if k == "Obsidian" {
        return " — drops nothing without a DIAMOND pickaxe"
    }
    if k.contains("Ore")
        || k == "Stone" || k.contains("Cobblestone") || k.contains("Deepslate")
        || k == "Andesite" || k == "Diorite" || k == "Granite" || k == "Tuff"
        || k == "Furnace" || k.contains("Bricks")
    {
        return " — stone-type blocks drop nothing without a pickaxe equipped; craft a WoodenPickaxe first"
    }
    if k.contains("Leaves") {
        return " — leaves only rarely drop saplings; use shears to collect the leaf block itself"
    }
    ""
}

fn missing_ingredient(menu: &Menu, recipe: &Recipe, wanted: u32) -> Option<(Ingredient, u32, u32)> {
    let batches = wanted.div_ceil(recipe.yield_);
    let range = menu.player_slots_range();
    let slots = menu.slots();
    for (ing, per) in recipe.ingredients() {
        let need = per * batches;
        // Any kind the cell accepts counts (tag cells: any plank species, …).
        let have: u32 = range
            .clone()
            .filter_map(|i| slots.get(i))
            .filter_map(|s| match s {
                ItemStack::Present(d) if ing.matches(d.kind) => Some(d.count.max(0) as u32),
                _ => None,
            })
            .sum();
        if have < need {
            return Some((ing, have, need));
        }
    }
    None
}

/// Place one of `kind` into grid slot `target` (pick up a source stack, drop one
/// in, return the remainder). Returns false if no source stack was found.
fn place_one(bot: &Client, cell: &Ingredient, target: usize) -> bool {
    let Some(menu) = read_menu(bot) else { return false };
    let Some(src) = slot_of_ingredient(&menu, cell, menu.player_slots_range()) else { return false };
    click(bot, PickupClick::Left { slot: Some(src as u16) });
    click(bot, PickupClick::Right { slot: Some(target as u16) });
    click(bot, PickupClick::Left { slot: Some(src as u16) });
    true
}

/// Move a whole stack of `kind` from the inventory into container slot `target`.
/// Returns the count moved.
fn move_stack_into(bot: &Client, kind: ItemKind, target: usize, range: RangeInclusive<usize>) -> i32 {
    let Some(menu) = read_menu(bot) else { return 0 };
    let Some(src) = slot_of_kind(&menu, kind, range) else { return 0 };
    let count = present_at(&menu, src).map(|(_, c)| c).unwrap_or(0);
    click(bot, PickupClick::Left { slot: Some(src as u16) });
    click(bot, PickupClick::Left { slot: Some(target as u16) });
    count
}

/// Find fuel in the inventory by priority (Coal > Charcoal > planks/logs > lava).
fn find_fuel(menu: &Menu, range: RangeInclusive<usize>) -> Option<ItemKind> {
    // Family-aware: the planks/log priority entries stand for their whole
    // species family (every wood burns). Return the concrete kind held so the
    // furnace loader moves a real stack.
    for &want in FUEL_PRIORITY {
        let held = range.clone().find_map(|i| {
            kind_at(menu, i).filter(|&k| fuel_matches(want, k))
        });
        if held.is_some() {
            return held;
        }
    }
    None
}

/// Assemble the grid-craft success line, e.g. `crafted 4x Stick from 2x OakPlanks`.
fn craft_report(recipe: &Recipe, display: &str, wanted: u32, made: u32) -> String {
    let batches_made = (made / recipe.yield_).max(1);
    let from = recipe
        .ingredients()
        .iter()
        .map(|(ing, per)| format!("{}x {}", per * batches_made, ing.label))
        .collect::<Vec<_>>()
        .join(" + ");
    if made >= wanted {
        format!("crafted {made}x {display} from {from}")
    } else {
        format!("crafted {made}x {display} from {from} (wanted {wanted})")
    }
}

/// One tick of the furnace path: collect finished output and/or load a fresh
/// batch. Returns the assembled report, or a teaching error.
fn smelt_step(
    bot: &Client,
    shared: &Shared,
    recipe: &Recipe,
    _output_display: &str,
    _wanted: u32,
) -> Result<String, String> {
    let Some(menu) = read_menu(bot) else {
        return Err("the furnace closed before I could use it — try again".to_string());
    };
    let Some(input) = recipe.pattern.first().and_then(|c| c.as_ref()) else {
        return Err("no recipe known for that smelt".to_string());
    };
    // Furnace slot layout: 0 ingredient, 1 fuel, 2 result.
    let (ing_slot, fuel_slot, res_slot) = (0usize, 1usize, 2usize);
    let range = menu.player_slots_range();

    // 1) collect any finished output.
    let mut collected: Option<String> = None;
    if let Some((rk, rc)) = present_at(&menu, res_slot) {
        click(bot, QuickMoveClick::Left { slot: res_slot as u16 });
        collected = Some(format!("collected {rc}x {rk:?} from furnace"));
        *shared.furnace_ready.lock() = None;
    }

    // 2) load a fresh batch if we hold any accepted input kind (tag inputs:
    // charcoal smelts from any burnable log, …). Load the concrete kind held.
    let mut loaded: Option<String> = None;
    let mut load_kind = slot_of_ingredient(&menu, input, range.clone())
        .and_then(|i| kind_at(&menu, i));
    if let Some((k, _)) = present_at(&menu, ing_slot) {
        if !input.matches(k) {
            return Err(format!(
                "furnace's ingredient slot has {k:?} in it — collect/clear it first"
            ));
        }
        // The slot already holds a matching kind; only same-kind stacks
        // combine, so top up with that exact species or don't load at all.
        load_kind = (count_kind(&menu, k, range.clone()) > 0).then_some(k);
    }
    if let Some(input_kind) = load_kind {
        let fuel_present = present_at(&menu, fuel_slot).is_some();
        let fuel_kind = find_fuel(&menu, range.clone());
        if !fuel_present && fuel_kind.is_none() {
            return Err("no fuel — need Coal, Charcoal, planks/logs, or a LavaBucket".to_string());
        }
        let loaded_count = move_stack_into(bot, input_kind, ing_slot, range.clone());
        let fuel_str = if !fuel_present {
            if let Some(fk) = fuel_kind {
                move_stack_into(bot, fk, fuel_slot, range.clone());
                format!(" + {fk:?}")
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let secs = loaded_count.max(1) as u32 * SMELT_SECS_PER_ITEM;
        loaded = Some(format!(
            "loaded {loaded_count}x {input_kind:?}{fuel_str} into furnace, ~{secs}s to finish"
        ));
    }

    Ok(match (collected, loaded) {
        (Some(c), Some(l)) => format!("{c}; {l}"),
        (Some(c), None) => c,
        (None, Some(l)) => l,
        (None, None) => "nothing ready to collect yet, still cooking".to_string(),
    })
}

/// Base (unenchanted) armor score of an item: `(armor, toughness)`, summed from
/// its default `AttributeModifiers`. Empty tuple for non-armor.
fn armor_score(kind: ItemKind) -> (f64, f64) {
    let Some(mods) = get_default_component::<AttributeModifiers>(kind) else {
        return (0.0, 0.0);
    };
    let mut armor = 0.0;
    let mut tough = 0.0;
    for m in &mods.modifiers {
        match m.kind {
            Attribute::Armor => armor += m.modifier.amount,
            Attribute::ArmorToughness => tough += m.modifier.amount,
            _ => {}
        }
    }
    (armor, tough)
}

/// Which armor slot index (0 head … 3 feet) an item is worn in, if any.
fn equippable_armor_index(kind: ItemKind) -> Option<usize> {
    match get_default_component::<Equippable>(kind)?.slot {
        EquipmentSlot::Head => Some(0),
        EquipmentSlot::Chest => Some(1),
        EquipmentSlot::Legs => Some(2),
        EquipmentSlot::Feet => Some(3),
        _ => None,
    }
}

/// Armor ranking: more armor wins, toughness breaks ties.
fn better(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 > b.1)
}

/// Absolute armor slot in the Player menu for a head/chest/legs/feet index.
const ARMOR_ABS: [usize; 4] = [5, 6, 7, 8];

/// Swap an inventory stack into an armor slot with the vanilla pickup dance:
/// pick up the candidate, drop it in the armor slot (picking up whatever was
/// there), then return the displaced piece to the candidate's old slot.
fn swap_into_armor(bot: &Client, src: usize, armor_abs: usize) {
    click(bot, PickupClick::Left { slot: Some(src as u16) });
    click(bot, PickupClick::Left { slot: Some(armor_abs as u16) });
    click(bot, PickupClick::Left { slot: Some(src as u16) });
}

/// Move an inventory stack into the hotbar and select it (the backpack→hotbar
/// mover). No-op swap when it's already a hotbar slot — just select it.
fn hold_mainhand(bot: &Client, menu: &Menu, src: usize) {
    let hot = menu.hotbar_slots_range();
    let start = *hot.start();
    if hot.contains(&src) {
        bot.set_selected_hotbar_slot((src - start) as u8);
        return;
    }
    let target_idx = (0u8..9)
        .find(|&i| matches!(menu.slot(start + i as usize), Some(ItemStack::Empty)))
        .unwrap_or_else(|| {
            bot.component::<Inventory>()
                .map(|inv| inv.selected_hotbar_slot)
                .unwrap_or(0)
        });
    click(bot, SwapClick { source_slot: src as u16, target_slot: target_idx });
    bot.set_selected_hotbar_slot(target_idx);
}

/// Resolve and perform an `equip`. Returns (message, is_error). Runs on the tick
/// thread; the caller waits a couple of ticks before reporting so the swap lands.
fn do_equip(bot: &Client, want: Option<&str>, display: &str) -> (String, bool) {
    if let Ok(inv) = bot.component::<Inventory>() {
        if inv.id != 0 {
            return (
                "can't equip — another container is open; finish that first".to_string(),
                true,
            );
        }
    }
    let Some(menu) = read_menu(bot) else {
        return ("can't read your inventory right now — try again".to_string(), true);
    };
    match want {
        Some(folded) => equip_item(bot, &menu, folded, display),
        None => auto_equip_armor(bot),
    }
}

/// Equip a named item to its natural slot (hold / offhand / armor).
fn equip_item(bot: &Client, menu: &Menu, folded: &str, display: &str) -> (String, bool) {
    let Ok(kind) = ItemKind::from_str(folded) else {
        return (format!("no {display} in your inventory"), true);
    };
    let Some(src) = slot_of_kind(menu, kind, menu.player_slots_range()) else {
        return (format!("no {display} in your inventory"), true);
    };
    let slot = get_default_component::<Equippable>(kind).map(|e| e.slot);
    match slot {
        Some(EquipmentSlot::Head) => {
            swap_into_armor(bot, src, ARMOR_ABS[0]);
            (format!("equipped {display} (head)"), false)
        }
        Some(EquipmentSlot::Chest) => {
            swap_into_armor(bot, src, ARMOR_ABS[1]);
            (format!("equipped {display} (chest)"), false)
        }
        Some(EquipmentSlot::Legs) => {
            swap_into_armor(bot, src, ARMOR_ABS[2]);
            (format!("equipped {display} (legs)"), false)
        }
        Some(EquipmentSlot::Feet) => {
            swap_into_armor(bot, src, ARMOR_ABS[3]);
            (format!("equipped {display} (feet)"), false)
        }
        Some(EquipmentSlot::Offhand) => {
            // SwapClick target 40 is the offhand (per the click protocol).
            click(bot, SwapClick { source_slot: src as u16, target_slot: 40 });
            (format!("equipped {display} (offhand)"), false)
        }
        Some(EquipmentSlot::Body) | Some(EquipmentSlot::Saddle) => (
            format!("{display} can't be equipped — it has no armor/hand/offhand slot"),
            true,
        ),
        Some(EquipmentSlot::Mainhand) | None => {
            hold_mainhand(bot, menu, src);
            (format!("equipped {display} (mainhand)"), false)
        }
    }
}

/// No-item mode: for each armor slot, swap in the best-scoring candidate that
/// beats what's currently worn. Re-reads the menu per slot so a swap's displaced
/// piece is seen by later slots.
fn auto_equip_armor(bot: &Client) -> (String, bool) {
    let names = ["head", "chest", "legs", "feet"];
    let mut worn: Vec<String> = Vec::new();
    let mut upgraded: Vec<&str> = Vec::new();
    for (i, &abs) in ARMOR_ABS.iter().enumerate() {
        let Some(menu) = read_menu(bot) else {
            return ("can't read your inventory right now — try again".to_string(), true);
        };
        let cur = kind_at(&menu, abs);
        let cur_score = cur.map(armor_score).unwrap_or((0.0, 0.0));
        // An enchanted worn piece must never be auto-downgraded to a plain
        // "better base stats" item — base `armor_score` can't weigh enchants
        // (Protection, Thorns, …), so a swap here would silently throw value
        // away. Sticky: only another enchanted candidate may compete with it.
        let cur_enchanted = is_enchanted_at(&menu, abs);
        let mut best: Option<(usize, ItemKind, (f64, f64))> = None;
        for s in menu.player_slots_range() {
            let Some(k) = kind_at(&menu, s) else { continue };
            if equippable_armor_index(k) != Some(i) {
                continue;
            }
            if cur_enchanted && !is_enchanted_at(&menu, s) {
                continue;
            }
            let sc = armor_score(k);
            if better(sc, cur_score) && best.as_ref().map(|b| better(sc, b.2)).unwrap_or(true) {
                best = Some((s, k, sc));
            }
        }
        if let Some((s, k, _)) = best {
            swap_into_armor(bot, s, abs);
            worn.push(format!("{k:?}"));
            upgraded.push(names[i]);
        } else {
            worn.push(cur.map(|k| format!("{k:?}")).unwrap_or_else(|| "-".to_string()));
        }
    }
    if upgraded.is_empty() {
        ("already wearing the best armor you have".to_string(), false)
    } else {
        (
            format!("equipped: {} (upgraded {})", worn.join(", "), upgraded.join(", ")),
            false,
        )
    }
}

// ---------------------------------------------------------------------------
// goto failure classification + place_block. Tick-thread only (touch the ECS
// via block reads / look / use, exactly like the mine + craft paths above).
// ---------------------------------------------------------------------------

/// Whether the pathfinder's live path is a partial one (it couldn't reach the
/// goal). Read from the `ExecutingPath` component while a path is in flight.
fn path_is_partial(bot: &Client) -> bool {
    bot.component::<ExecutingPath>()
        .map(|p| p.is_path_partial)
        .unwrap_or(false)
}

/// Whether a block state is a particular kind.
fn is_kind(state: BlockState, kind: BlockKind) -> bool {
    state.as_block_kind() == kind
}

/// Manhattan-adjacent (share a face).
fn is_adjacent(a: BlockPos, b: BlockPos) -> bool {
    (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs() == 1
}

/// Classify why `goto` stopped short, from a few cheap world samples along the
/// bot→target line. Only names a concrete cause when the pathfinder actually
/// reported a partial path; otherwise returns the honest generic fallback so we
/// never fabricate a wrong reason.
fn classify_goto_failure(
    bot: &Client,
    snap: &Snapshot,
    target: Vec3,
    allow_break: bool,
    saw_partial: bool,
) -> (String, bool) {
    let fallback = ("path ended before reaching the target".to_string(), true);
    if !saw_partial {
        return fallback;
    }
    let Some(bp) = snap.pos else { return fallback };
    let feet = BlockPos::from(bp);
    let (dx, dz) = (target.x - bp.x, target.z - bp.z);
    let horiz = (dx * dx + dz * dz).sqrt();
    let (sx, sz) = if horiz > 0.01 { (dx / horiz, dz / horiz) } else { (0.0, 0.0) };
    // One block toward the target, at foot level, plus the head cell above it.
    let ahead = BlockPos::new((bp.x + sx).floor() as i32, feet.y, (bp.z + sz).floor() as i32);
    let ahead_foot = block_at(bot, ahead);
    let ahead_head = block_at(bot, BlockPos::new(ahead.x, ahead.y + 1, ahead.z));

    // Water in the way — breaking won't clear it.
    if is_kind(ahead_foot, BlockKind::Water)
        || is_kind(ahead_head, BlockKind::Water)
        || is_kind(block_at(bot, feet), BlockKind::Water)
    {
        return (
            "blocked by water — breaking won't help; go around, or place a boat on the water \
             with use_item and board it with interact_entity"
                .to_string(),
            true,
        );
    }

    // A solid block ahead at foot or head height is a wall.
    if !ahead_foot.is_air() || !ahead_head.is_air() {
        let short = horiz.round().max(1.0) as i32;
        let onoff = if allow_break { "on" } else { "off" };
        return (
            format!(
                "blocked by a wall {short}m short — allow_break is {onoff}; enable it or route around"
            ),
            true,
        );
    }

    // Open space ahead with a long drop and no floor is a cliff.
    let mut n = 0i32;
    let mut y = ahead.y - 1;
    while n < 32 && block_at(bot, BlockPos::new(ahead.x, y, ahead.z)).is_air() {
        n += 1;
        y -= 1;
    }
    if n > 3 {
        return (
            format!(
                "blocked by a cliff — {n}m drop, no safe way down; try a lower approach or different x/z"
            ),
            true,
        );
    }

    fallback
}

/// Accurate hotbar-miss message: owning zero of the item and having it in the
/// backpack are different problems with different fixes — "equip it first"
/// when you own none sends the model into an equip/craft error loop (the
/// use_item 500-call night, and place_block's first pillar attempt).
fn hotbar_miss_msg(snap: &Snapshot, display: &str) -> String {
    let owned = snap.inventory.iter().any(|(n, c)| *c > 0 && n.starts_with(display));
    if owned {
        format!("{display} is in your backpack, not your hotbar — equip it first")
    } else {
        format!("you don't have any {display} — get some first")
    }
}

/// Relative hotbar slot (0..=8) holding `kind`, if any. place_block is
/// hotbar-only (equip is the backpack→hotbar mover), so backpack stacks don't count.
fn hotbar_slot_of(bot: &Client, kind: ItemKind) -> Option<u8> {
    let inv = bot.component::<Inventory>().ok()?;
    let menu = &inv.inventory_menu;
    let slots = menu.slots();
    let range = menu.hotbar_slots_range();
    let start = *range.start();
    for abs in range {
        if let ItemStack::Present(d) = &slots[abs] {
            if d.kind == kind {
                return Some((abs - start) as u8);
            }
        }
    }
    None
}

/// First non-air neighbor of `target` — a face to place the new block against.
fn solid_neighbor(bot: &Client, target: BlockPos) -> Option<BlockPos> {
    const OFFSETS: [(i32, i32, i32); 6] =
        [(0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1), (-1, 0, 0), (1, 0, 0)];
    for (dx, dy, dz) in OFFSETS {
        let nb = BlockPos::new(target.x + dx, target.y + dy, target.z + dz);
        if !block_at(bot, nb).is_air() {
            return Some(nb);
        }
    }
    None
}

/// One tick of targeted block placement: hold the item, confirm the target cell
/// is empty and has a face to place against and is in reach, look at it, place
/// with a plain `use` (crosshair confirmed → no fabricated direction), verify.
#[allow(clippy::too_many_arguments)]
fn place_targeted_step(
    bot: &Client,
    snap: &Snapshot,
    item: ItemKind,
    display: &str,
    target: BlockPos,
    against: &mut Option<BlockPos>,
    phase: &mut PlacePhase,
    phase_start: &mut Instant,
    acted: &mut bool,
) -> Option<(String, bool)> {
    match *phase {
        PlacePhase::Plan => {
            let Some(slot) = hotbar_slot_of(bot, item) else {
                return Some((hotbar_miss_msg(snap, display), true));
            };
            bot.set_selected_hotbar_slot(slot);
            let ts = block_at(bot, target);
            if !ts.is_air() {
                return Some((
                    format!(
                        "target already occupied by {:?} — pick empty space or mine it first",
                        ts.as_block_kind()
                    ),
                    true,
                ));
            }
            let Some(nb) = solid_neighbor(bot, target) else {
                return Some((
                    "nothing solid next to the target to place against — stand beside an existing block face".to_string(),
                    true,
                ));
            };
            *against = Some(nb);
            if let Some(p) = snap.pos {
                let d = p.distance_to(target.center());
                if d > PLACE_REACH + 0.5 {
                    return Some((
                        format!("too far to place ({d:.0}m, reach ~4.5m) — goto closer first"),
                        true,
                    ));
                }
            }
            *phase = PlacePhase::Look;
            *phase_start = Instant::now();
            *acted = false;
            None
        }
        PlacePhase::Look => {
            if !*acted {
                bot.look_at(target.center());
                *acted = true;
                *phase_start = Instant::now();
                return None;
            }
            if phase_start.elapsed() < PLACE_LOOK_SETTLE {
                return None;
            }
            // Accept any face bordering the target cell: the ray enters the empty
            // target and hits an adjacent block whose facing side sends the new
            // block into `target`.
            let hit = bot
                .hit_result()
                .ok()
                .and_then(|h| h.as_block_hit_result_if_not_miss().map(|b| b.block_pos));
            let on_face = hit
                .map(|p| Some(p) == *against || is_adjacent(p, target))
                .unwrap_or(false);
            if on_face {
                *phase = PlacePhase::Place;
                *phase_start = Instant::now();
                *acted = false;
                return None;
            }
            if phase_start.elapsed() > PLACE_LOOK_TIMEOUT {
                return Some((
                    "no clear line of sight to that face — approach from another side".to_string(),
                    true,
                ));
            }
            None
        }
        PlacePhase::Place => {
            if !*acted {
                // Plain use (NOT block_interact) — the crosshair is confirmed on
                // the face, so we don't fabricate a direction / trip anticheats.
                bot.start_use_item();
                *acted = true;
                *phase_start = Instant::now();
                return None;
            }
            if phase_start.elapsed() < PLACE_SETTLE {
                return None;
            }
            *phase = PlacePhase::Verify;
            None
        }
        PlacePhase::Verify => {
            if !block_at(bot, target).is_air() {
                Some((
                    format!(
                        "placed {display} at ({},{},{}){}",
                        target.x,
                        target.y,
                        target.z,
                        left_note(snap, display)
                    ),
                    false,
                ))
            } else {
                Some((
                    format!(
                        "placement didn't register — check {display} is a placeable block and the face is clear"
                    ),
                    true,
                ))
            }
        }
        PlacePhase::Pillar => None,
    }
}

/// One tick of pillar-up: hold the block, jump, and place under the feet at the
/// apex, one layer at a time. The standard pillar-jump — never looking down, so
/// `block_interact` fabricates `Direction::Up` and the block lands at foot level
/// (the accepted anti-cheat exception, flagged in TOOLS.md).
#[allow(clippy::too_many_arguments)]
fn pillar_step(
    bot: &Client,
    snap: &Snapshot,
    item: ItemKind,
    display: &str,
    wanted: u32,
    placed: &mut u32,
    base_foot: &mut Option<BlockPos>,
    phase_start: &mut Instant,
    acted: &mut bool,
) -> Option<(String, bool)> {
    if *placed >= wanted {
        let now = snap.pos.map(BlockPos::from).unwrap_or_default();
        return Some((
            format!(
                "pillared up {placed} with {display}, now at ({},{},{}){}",
                now.x,
                now.y,
                now.z,
                left_note(snap, display)
            ),
            false,
        ));
    }
    // Out of the block? Zero placed ⇒ hard error; some placed ⇒ partial success.
    let Some(slot) = hotbar_slot_of(bot, item) else {
        if *placed == 0 {
            return Some((hotbar_miss_msg(snap, display), true));
        }
        return Some((
            format!("pillared up {placed} of {wanted} — out of {display} (0 left)"),
            false,
        ));
    };
    if !*acted {
        bot.set_selected_hotbar_slot(slot);
        if base_foot.is_none() {
            if let Some(p) = snap.pos {
                let f = BlockPos::from(p);
                // The floor block we stand on: force_block-Up lands the new block
                // one above it, at foot level.
                *base_foot = Some(BlockPos::new(f.x, f.y - 1, f.z));
            }
        }
        let _ = bot.set_jumping(true);
        *acted = true;
        *phase_start = Instant::now();
        return None;
    }
    if phase_start.elapsed() < PILLAR_APEX {
        return None;
    }
    let _ = bot.set_jumping(false);
    if let Some(foot) = *base_foot {
        bot.look_at(foot.center());
        bot.block_interact(foot);
        *placed += 1;
        *base_foot = Some(BlockPos::new(foot.x, foot.y + 1, foot.z));
    }
    *acted = false;
    *phase_start = Instant::now();
    None
}

fn build_snapshot(bot: &Client, shared: &Shared) -> Snapshot {
    let pos = bot.position().ok();
    if let Some(p) = pos {
        shared.note_visit(p);
    }
    let health = bot.health().unwrap_or(20.0);
    let mut hunger = 20u32;
    // Raw item data captured under the ecs lock below; formatted into the
    // final `held`/`armor`/`inventory` strings afterward (durability/enchant
    // rendering needs `bot.resolve_registry_key`, which takes its own ecs
    // read lock — calling it while still holding the write guard deadlocks).
    let mut held_raw: Option<ItemStackData> = None;
    let mut inv_raw: Vec<ItemStackData> = Vec::new();
    let mut players = vec![];
    let mut monsters = vec![];
    // [head, chest, legs, feet]; `None` for empty. Rebuilt from the armor slots below.
    let mut armor_raw: Vec<Option<ItemStackData>> = vec![None, None, None, None];
    // health ≤ 0 is how azalea's own `add_dead` system marks an entity dead.
    let mut dead = health <= 0.0;
    // Dimension the bot is currently in ("overworld" / "the_nether" / "the_end").
    let mut dimension: Option<String> = None;
    // Self-hazard / homeostatic tags, filled from the bot's own entity below
    // (self-state, permitted on the fast path — no entity scan).
    let mut hazards: Vec<String> = vec![];
    // Slow-cadence entity sweep result (animals, dropped items, player intent);
    // populated inside the ecs block by the throttled gate, then folded into the
    // Snapshot on this tick thread. Empty on ticks with no bot position.
    let mut escan = EntityScan::default();
    // True only on ticks where the slow-cadence sweep actually ran: those are
    // the ticks that must pay the entity LOS gate and refresh the cache.
    let mut escan_fresh = false;

    if let Some(bot_pos) = pos {
        let mut ecs = bot.ecs.write();
        dead = dead || ecs.get::<Dead>(bot.entity).is_some();
        dimension = ecs.get::<WorldName>(bot.entity).map(|w| w.0.path().to_string());
        // Self-hazards: all reads are on the bot's OWN entity (self-state,
        // explicitly permitted on the 20 Hz path; no entity scan).
        if let Some(eff) = ecs.get::<ActiveEffects>(bot.entity) {
            for (m, tag) in HAZARD_EFFECTS {
                if eff.0.contains_key(&m) {
                    hazards.push(tag.into());
                }
            }
        }
        if ecs.get::<OnFire>(bot.entity).map_or(false, |f| f.0) {
            hazards.push("on_fire".into());
        }
        // AirSupply maxes at 300; absent metadata is treated as full (safe).
        let air = ecs.get::<AirSupply>(bot.entity).map_or(300, |a| a.0);
        if air < 150 {
            hazards.push("low_air".into());
        }
        if let Some(h) = ecs.get::<azalea::local_player::Hunger>(bot.entity) {
            hunger = h.food;
        }
        if let Some(inv) = ecs.get::<azalea::entity::inventory::Inventory>(bot.entity) {
            if let azalea::inventory::ItemStack::Present(d) = inv.held_item() {
                held_raw = Some(d.clone());
            }
            let menu = inv.inventory_menu.as_player();
            // Worn armor, in [head, chest, legs, feet] order (the menu's slot order).
            for (i, slot) in menu.armor.iter().enumerate().take(4) {
                if let azalea::inventory::ItemStack::Present(d) = slot {
                    armor_raw[i] = Some(d.clone());
                }
            }
            let slots = menu
                .inventory
                .iter()
                .chain(menu.armor.iter())
                .chain(std::iter::once(&menu.offhand));
            for slot in slots {
                if let azalea::inventory::ItemStack::Present(d) = slot {
                    inv_raw.push(d.clone());
                }
            }
            // Main-storage fullness: no free main slot ⇒ pickups spill.
            let free = menu
                .inventory
                .iter()
                .filter(|s| !matches!(s, ItemStack::Present(_)))
                .count();
            if free == 0 {
                hazards.push("inventory_full".into());
            }
        }
        {
            let mut q = ecs.query_filtered::<(
                Entity,
                &Position,
                &GameProfileComponent,
                Option<&Dead>,
            ), (With<Player>, Without<LocalEntity>)>();
            for (entity, position, profile, dead_marker) in q.iter(&ecs) {
                let dist = bot_pos.distance_to(**position);
                if dist <= 64.0 {
                    players.push(PlayerSnap {
                        name: profile.name.clone(),
                        entity,
                        pos: **position,
                        dist,
                        alive: dead_marker.is_none(),
                        // Slow-cadence intent attached after the sort below.
                        vel: None,
                        yaw: None,
                    });
                }
            }
        }
        {
            // Wider projection (one extra Copy component, `&Physics`) on the
            // SAME distance-capped monster iteration — not a new scan. Monsters
            // are already 20 Hz + survival-critical; vel feeds looming/closing.
            let mut q = ecs.query_filtered::<(Entity, &Position, &EntityKindComponent, &Physics), (
                With<AbstractMonster>,
                Without<LocalEntity>,
                Without<Dead>,
            )>();
            for (entity, position, kind, physics) in q.iter(&ecs) {
                let dist = bot_pos.distance_to(**position);
                if dist <= 24.0 {
                    monsters.push(MonsterSnap {
                        entity,
                        kind: kind.0,
                        pos: **position,
                        dist,
                        vel: physics.velocity,
                    });
                }
            }
        }
        // TWO-CADENCE INVARIANT: dropped items are the most numerous, uncapped
        // entity class, so animals/items/player-intent NEVER ride the per-tick
        // monster path above. They run only here, behind the `entity_scan_at`
        // throttle (~3 Hz), hard-capped nearest-K, with an `examined` early-break.
        {
            let due = {
                let mut at = shared.entity_scan_at.lock();
                match *at {
                    Some(t) if t.elapsed() < ENTITY_THROTTLE => false,
                    _ => {
                        *at = Some(Instant::now());
                        true
                    }
                }
            };
            escan = if !due {
                shared.entity_cache.lock().clone()
            } else {
                let mut scan = EntityScan::default();
                // (a) passive animals
                {
                    let mut animals: Vec<AnimalSnap> = Vec::new();
                    let mut examined = 0usize;
                    let mut q = ecs.query_filtered::<(Entity, &Position, &EntityKindComponent), (
                        With<AbstractAnimal>,
                        Without<LocalEntity>,
                        Without<Dead>,
                    )>();
                    for (entity, position, kind) in q.iter(&ecs) {
                        examined += 1;
                        if examined > ENTITY_EXAMINE_CAP {
                            break;
                        }
                        let dist = bot_pos.distance_to(**position);
                        if dist <= ANIMAL_RADIUS {
                            animals.push(AnimalSnap { entity, kind: kind.0, pos: **position, dist });
                        }
                    }
                    // Sort/cap/`_more` happen AFTER the LOS gate below — a
                    // "+N more" hint must not count animals behind walls.
                    scan.animals = animals;
                }
                // (b) dropped items (the most numerous class — hard-capped)
                {
                    let mut items: Vec<ItemSnap> = Vec::new();
                    let mut examined = 0usize;
                    let mut q = ecs.query_filtered::<(Entity, &Position, &ItemItem), (
                        With<Item>,
                        Without<LocalEntity>,
                    )>();
                    for (entity, position, item) in q.iter(&ecs) {
                        examined += 1;
                        if examined > ENTITY_EXAMINE_CAP {
                            break;
                        }
                        let dist = bot_pos.distance_to(**position);
                        if dist <= ITEM_RADIUS {
                            if let ItemStack::Present(d) = &item.0 {
                                items.push(ItemSnap {
                                    entity,
                                    kind: d.kind,
                                    count: d.count,
                                    pos: **position,
                                    dist,
                                });
                            }
                        }
                    }
                    // Sort/cap/`_more` after the LOS gate below, as for animals.
                    scan.items = items;
                }
                // (c) villagers, wandering traders, iron golems — visible
                // targets for a trading tool. Same radius/cap pattern as animals.
                {
                    let mut villagers: Vec<AnimalSnap> = Vec::new();
                    let mut examined = 0usize;
                    let mut q = ecs.query_filtered::<(Entity, &Position, &EntityKindComponent), (
                        Or<(With<AbstractVillager>, With<IronGolem>)>,
                        Without<LocalEntity>,
                        Without<Dead>,
                    )>();
                    for (entity, position, kind) in q.iter(&ecs) {
                        examined += 1;
                        if examined > ENTITY_EXAMINE_CAP {
                            break;
                        }
                        let dist = bot_pos.distance_to(**position);
                        if dist <= VILLAGER_RADIUS {
                            villagers.push(AnimalSnap { entity, kind: kind.0, pos: **position, dist });
                        }
                    }
                    scan.villagers = villagers;
                }
                // (d) boats and minecarts — visible targets for a riding tool.
                // Same radius/cap pattern as animals.
                {
                    let mut vehicles: Vec<AnimalSnap> = Vec::new();
                    let mut examined = 0usize;
                    let mut q = ecs.query_filtered::<(Entity, &Position, &EntityKindComponent), (
                        Or<(With<AbstractBoat>, With<AbstractMinecart>)>,
                        Without<LocalEntity>,
                    )>();
                    for (entity, position, kind) in q.iter(&ecs) {
                        examined += 1;
                        if examined > ENTITY_EXAMINE_CAP {
                            break;
                        }
                        let dist = bot_pos.distance_to(**position);
                        if dist <= VEHICLE_RADIUS {
                            vehicles.push(AnimalSnap { entity, kind: kind.0, pos: **position, dist });
                        }
                    }
                    scan.vehicles = vehicles;
                }
                // (e) player intent (few players ⇒ direct component gets)
                for p in &players {
                    if let (Some(ph), Some(dir)) = (
                        ecs.get::<Physics>(p.entity),
                        ecs.get::<LookDirection>(p.entity),
                    ) {
                        scan.player_intent
                            .push((p.entity, PlayerIntent { vel: ph.velocity, yaw: dir.y_rot() }));
                    }
                }
                escan_fresh = true;
                scan
            };
        }
    }
    // HONEST PERCEPTION GATE: nothing enters the Snapshot without line of
    // sight from the eye (visibility.rs) — what walls hide does not exist to
    // the model. Players/monsters are the small per-tick lists and are gated
    // every tick; animals/items are gated only on fresh slow-cadence scans,
    // and the cache stores the *filtered* result so throttled ticks pay
    // nothing. Sort/cap/`_more` run post-gate so overflow hints can't leak
    // hidden entities.
    if let (Some(bot_pos), Ok(world)) = (pos, bot.world()) {
        let world = world.read();
        let eye = crate::visibility::eye(bot_pos);
        players.retain(|p| crate::visibility::sees_entity(&world, eye, p.pos));
        monsters.retain(|m| crate::visibility::sees_entity(&world, eye, m.pos));
        if escan_fresh {
            escan.animals.retain(|a| crate::visibility::sees_entity(&world, eye, a.pos));
            escan.items.retain(|i| crate::visibility::sees_entity(&world, eye, i.pos));
            escan.villagers.retain(|v| crate::visibility::sees_entity(&world, eye, v.pos));
            escan.vehicles.retain(|v| crate::visibility::sees_entity(&world, eye, v.pos));
        }
    } else {
        // No position or world: nothing to raycast from — surface nothing
        // rather than an unverified through-wall list.
        players.clear();
        monsters.clear();
    }
    if escan_fresh {
        escan.animals.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        escan.animals_more = (escan.animals.len() as u32).saturating_sub(ANIMAL_CAP as u32);
        escan.animals.truncate(ANIMAL_CAP);
        escan.items.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        escan.items_more = (escan.items.len() as u32).saturating_sub(ITEM_CAP as u32);
        escan.items.truncate(ITEM_CAP);
        escan.villagers.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        escan.villagers_more = (escan.villagers.len() as u32).saturating_sub(VILLAGER_CAP as u32);
        escan.villagers.truncate(VILLAGER_CAP);
        escan.vehicles.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        escan.vehicles_more = (escan.vehicles.len() as u32).saturating_sub(VEHICLE_CAP as u32);
        escan.vehicles.truncate(VEHICLE_CAP);
        *shared.entity_cache.lock() = escan.clone();
    }
    players.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    monsters.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    // Fold the slow-cadence intent onto the fast-path players (few players ⇒ the
    // linear lookup is trivial). Intent is ≤ ENTITY_THROTTLE stale and absent for
    // players first seen since the last slow tick — both ride the one swap.
    for p in players.iter_mut() {
        if let Some((_, it)) = escan.player_intent.iter().find(|(e, _)| *e == p.entity) {
            p.vel = Some(it.vel);
            p.yaw = Some(it.yaw);
        }
    }

    // Durability/enchantment rendering happens off the ecs lock (needs
    // `bot.resolve_registry_key`, which takes its own ecs read — recursing on
    // the write guard held above would deadlock).
    let held = held_raw.as_ref().map(|d| format!("{:?} x{}{}", d.kind, d.count, item_nbt_suffix(bot, d)));
    let armor: Vec<String> = armor_raw
        .iter()
        .map(|slot| match slot {
            Some(d) => format!("{:?}{}", d.kind, item_nbt_suffix(bot, d)),
            None => "-".to_string(),
        })
        .collect();
    let mut inv_counts = std::collections::BTreeMap::<String, i32>::new();
    for d in &inv_raw {
        let key = format!("{:?}{}", d.kind, item_nbt_suffix(bot, d));
        *inv_counts.entry(key).or_insert(0) += d.count;
    }
    let inventory: Vec<(String, i32)> = inv_counts.into_iter().collect();

    // Biome at the bot's feet. A second `bot.world()` (cheap; the read guard
    // above is already dropped) — data-driven like enchantments, so the name
    // needs the same registry resolution.
    let biome_raw = pos.and_then(|p| {
        let origin: BlockPos = p.into();
        bot.world().ok()?.read().get_biome(origin)
    });
    let biome = biome_raw.and_then(|b| bot.resolve_registry_key(&b).ok().flatten()).map(|k| format!("{k:?}"));

    // Notable-block sweep is far heavier than the reads above, so throttle it and
    // reuse the cached result between scans (this runs on every 20 Hz tick).
    let nearby_blocks = nearby_blocks(bot, shared, pos);
    let horizon = horizon(bot, shared, pos);
    let craftable = craftable_now(bot, shared);
    // Interaction-updated hint (set by the craft furnace path); no passive scan
    // is possible because azalea doesn't sync furnace contents until opened.
    let furnace_ready = shared.furnace_ready.lock().clone();

    Snapshot {
        pos,
        health,
        hunger,
        held,
        inventory,
        players,
        monsters,
        nearby_blocks,
        horizon,
        craftable,
        armor,
        furnace_ready,
        dead,
        animals: escan.animals,
        animals_more: escan.animals_more,
        items: escan.items,
        items_more: escan.items_more,
        villagers: escan.villagers,
        villagers_more: escan.villagers_more,
        vehicles: escan.vehicles,
        vehicles_more: escan.vehicles_more,
        dimension,
        biome,
        day_time: shared.day_time_now(),
        hazards,
    }
}

/// Progression-relevant outputs probed by the craftable-now sweep. Rendered
/// only when actually craftable, so a long probe list costs nothing in the
/// prompt. Grid recipes only (smelting is stateful — fuel, time — and stays
/// interaction-discovered).
const CRAFT_PROBE: [ItemKind; 24] = [
    ItemKind::OakPlanks,
    ItemKind::BirchPlanks,
    ItemKind::SprucePlanks,
    ItemKind::Stick,
    ItemKind::CraftingTable,
    ItemKind::WoodenPickaxe,
    ItemKind::WoodenAxe,
    ItemKind::WoodenSword,
    ItemKind::WoodenShovel,
    ItemKind::WoodenHoe,
    ItemKind::StonePickaxe,
    ItemKind::StoneAxe,
    ItemKind::StoneSword,
    ItemKind::StoneShovel,
    ItemKind::StoneHoe,
    ItemKind::Furnace,
    ItemKind::Torch,
    ItemKind::Chest,
    ItemKind::Bread,
    ItemKind::WhiteBed,
    ItemKind::Shield,
    ItemKind::IronPickaxe,
    ItemKind::IronSword,
    ItemKind::Bucket,
];

/// What could be crafted right now: for each probe output, first grid recipe
/// whose ingredients are all present; station-gated outputs get a
/// "(needs a crafting table nearby)" suffix when materials are complete but no
/// table is in reach. Restrictions as visible state — the model reads this
/// instead of probing `craft` and learning from errors. Throttled (2 s).
fn craftable_now(bot: &Client, shared: &Shared) -> Vec<String> {
    {
        let mut at = shared.craftable_at.lock();
        match *at {
            Some(t) if t.elapsed() < Duration::from_secs(2) => {
                return shared.craftable_cache.lock().clone();
            }
            _ => *at = Some(Instant::now()),
        }
    }
    let Some(menu) = read_menu(bot) else { return shared.craftable_cache.lock().clone() };
    let table_near = find_station(bot, BlockKind::CraftingTable).is_some();
    let mut out: Vec<String> = Vec::new();
    for output in CRAFT_PROBE {
        let recipes = crate::skills::recipes_for(output);
        let ok = recipes.iter().find(|r| {
            r.station != Station::Furnace && missing_ingredient(&menu, r, 1).is_none()
        });
        if let Some(r) = ok {
            let name = format!("{output:?}");
            if r.station == Station::Table3x3 && !table_near {
                out.push(format!("{name} (needs a crafting table nearby)"));
            } else {
                out.push(name);
            }
        }
    }
    *shared.craftable_cache.lock() = out.clone();
    out
}

/// How often the horizon scan may re-cast its rays.
const HORIZON_THROTTLE: Duration = Duration::from_secs(2);
/// How far each horizon ray reaches (blocks) — roughly what a player sees on
/// default render distance across open ground.
const HORIZON_RANGE: f64 = 96.0;

/// Long-range sightline summary, 8 compass directions at eye height, only when
/// the bot has sky access (a level ray means nothing inside a cave). For each
/// direction: the first occluding block and its distance ("BirchLog ~42m",
/// "Grass ~12m" = rising ground), or "open 96m+". Same occlusion rule as every
/// other sight test — leaves are see-through, so a forest reads as its trunks.
/// This is what makes "walk toward trees" aimable: NEARBY_RADIUS (24) bounds
/// the notable list, but a player standing on the surface sees much farther.
fn horizon(bot: &Client, shared: &Shared, pos: Option<Vec3>) -> Vec<String> {
    {
        let mut at = shared.horizon_scan_at.lock();
        match *at {
            Some(t) if t.elapsed() < HORIZON_THROTTLE => {
                return shared.horizon_cache.lock().clone();
            }
            _ => *at = Some(Instant::now()),
        }
    }
    let out = horizon_sweep(bot, pos);
    *shared.horizon_cache.lock() = out.clone();
    out
}

fn horizon_sweep(bot: &Client, pos: Option<Vec3>) -> Vec<String> {
    let Some(p) = pos else { return Vec::new() };
    let Ok(world) = bot.world() else { return Vec::new() };
    let world = world.read();
    let eye = crate::visibility::eye(p);
    // Sky access: a mostly-clear column overhead. Cast slightly off-vertical
    // so the ray leaves the eye's own voxel column cleanly.
    if crate::visibility::first_occluder(&world, eye, eye + Vec3::new(0.01, 48.0, 0.01)).is_some()
    {
        return Vec::new();
    }
    // MC compass: +X = E, +Z = S (same sector order as `render_explored`).
    const DIRS: [(&str, f64, f64); 8] = [
        ("E", 1.0, 0.0),
        ("SE", 0.7071, 0.7071),
        ("S", 0.0, 1.0),
        ("SW", -0.7071, 0.7071),
        ("W", -1.0, 0.0),
        ("NW", -0.7071, -0.7071),
        ("N", 0.0, -1.0),
        ("NE", 0.7071, -0.7071),
    ];
    let mut out = Vec::with_capacity(8);
    for (name, dx, dz) in DIRS {
        let to = eye + Vec3::new(dx * HORIZON_RANGE, 0.0, dz * HORIZON_RANGE);
        match crate::visibility::first_occluder(&world, eye, to) {
            Some(hit) => {
                let kind = world
                    .get_block_state(hit)
                    .map(|s| format!("{:?}", s.as_block_kind()))
                    .unwrap_or_else(|| "unloaded terrain".to_string());
                let dist = p.distance_to(hit.center()).round() as i64;
                out.push(format!("{name}: {kind} ~{dist}m"));
            }
            None => out.push(format!("{name}: open {}m+", HORIZON_RANGE as i64)),
        }
    }
    out
}

/// Notable blocks (ores, logs, water/lava, functional stations) near the bot,
/// priority-ordered (ores/stations before common terrain) then nearest-first
/// within a tier, cap `NEARBY_CAP` — "PascalCase dir+dist" like `"OakLog N4"`.
/// Throttled: only re-sweeps every `NEARBY_THROTTLE`, otherwise returns the
/// cached result.
fn nearby_blocks(bot: &Client, shared: &Shared, pos: Option<Vec3>) -> Vec<BlockSnap> {
    {
        let mut at = shared.nearby_scan_at.lock();
        match *at {
            Some(t) if t.elapsed() < NEARBY_THROTTLE => {
                return shared.nearby_cache.lock().clone();
            }
            _ => *at = Some(Instant::now()),
        }
    }

    let Some(bot_pos) = pos else { return shared.nearby_cache.lock().clone() };
    let Ok(world) = bot.world() else { return shared.nearby_cache.lock().clone() };
    let world = world.read();
    let origin: BlockPos = bot_pos.into();

    // Carry pos+kind (identity), not a rendered string — `observe` renders the
    // compass `DIR dist` and the salience ledger keys the block by `pos`.
    let mut found: Vec<(f64, BlockSnap)> = Vec::new();
    let mut examined = 0usize;
    for bp in world.find_blocks(origin, &NOTABLE_STATES) {
        examined += 1;
        // find_blocks searches out to 32 chunks; cap the work per sweep.
        if examined > 96 {
            break;
        }
        let d = bot_pos.distance_to(bp.center());
        if d > NEARBY_RADIUS {
            continue;
        }
        let Some(state) = world.get_block_state(bp) else { continue };
        // HONEST PERCEPTION GATE: only blocks the eye can actually see. This
        // is what keeps buried ore invisible until a cave or Emil's own tunnel
        // exposes it — find_blocks alone is x-ray.
        if !crate::visibility::sees_block(&world, crate::visibility::eye(bot_pos), bp) {
            continue;
        }
        found.push((d, BlockSnap { pos: bp, kind: state.as_block_kind() }));
    }
    // Priority tier first (ores/stations before common terrain), distance
    // breaks ties within a tier — a torch-lit CraftingTable at N10 must not be
    // bumped off the raised cap by a wall of OakLog at N4.
    found.sort_by(|a, b| notable_tier(a.1.kind).cmp(&notable_tier(b.1.kind)).then(a.0.total_cmp(&b.0)));
    found.truncate(NEARBY_CAP);
    let out: Vec<BlockSnap> = found.into_iter().map(|(_, b)| b).collect();
    // Spatial memory: everything that passed the LOS gate is worth
    // remembering — a player doesn't forget the forest when he climbs into
    // a hole (feeds mine-by-kind's "you remember one at ..." fallback).
    shared.note_block_sightings(out.iter().map(|b| (b.kind, b.pos)));
    *shared.nearby_cache.lock() = out.clone();
    out
}

/// A compact compass tag for a block offset: `up`/`down` when clearly vertical,
/// else an 8-way `N`/`S`/`E`/`W` combination. `pub(crate)`: also used by
/// `observe::observation` to direction-tag `hostile_mobs`.
pub(crate) fn compass(dx: i32, dy: i32, dz: i32) -> String {
    if dy.abs() > dx.abs().max(dz.abs()) * 2 && dy.abs() > 1 {
        return if dy > 0 { "up".into() } else { "down".into() };
    }
    let mut s = String::new();
    if dz <= -1 {
        s.push('N');
    } else if dz >= 1 {
        s.push('S');
    }
    if dx >= 1 {
        s.push('E');
    } else if dx <= -1 {
        s.push('W');
    }
    if s.is_empty() {
        s.push_str(if dy >= 0 { "up" } else { "down" });
    }
    s
}

/// Raised nearby-block cap (was 6) — priority ordering (see `notable_tier`)
/// means the extra slots go to ores/stations first, so this doesn't just dilute
/// the list with more of whatever terrain happens to be closest.
const NEARBY_CAP: usize = 10;

/// Functional stations with no ready-made azalea tag to derive them from.
/// Cross-checked against `BlockKind` in azalea-registry/src/builtin.rs at the
/// rev pinned in Cargo.toml. `Anvil`/`Campfire` variants come from their tags
/// instead (see `NOTABLE_STATES` / `is_station`).
const STATION_SINGLES: [BlockKind; 15] = [
    BlockKind::CraftingTable,
    BlockKind::Furnace,
    BlockKind::BlastFurnace,
    BlockKind::Smoker,
    BlockKind::Chest,
    BlockKind::EnderChest,
    BlockKind::Barrel,
    BlockKind::EnchantingTable,
    BlockKind::BrewingStand,
    BlockKind::SmithingTable,
    BlockKind::Grindstone,
    BlockKind::Stonecutter,
    BlockKind::Bell,
    BlockKind::Lectern,
    BlockKind::Spawner,
];

/// Ores with no combined tag (nether quartz isn't grouped with the metal ores;
/// ancient debris has no tag at all).
const ORE_SINGLES: [BlockKind; 2] = [BlockKind::NetherQuartzOre, BlockKind::AncientDebris];

/// Non-ore resources worth surfacing, without a ready-made tag (beehives come
/// from the `BEEHIVES` tag instead).
const RESOURCE_SINGLES: [BlockKind; 13] = [
    BlockKind::Sand,
    BlockKind::Gravel,
    BlockKind::Clay,
    BlockKind::Cactus,
    BlockKind::SugarCane,
    BlockKind::Pumpkin,
    BlockKind::Melon,
    BlockKind::AmethystCluster,
    BlockKind::Glowstone,
    BlockKind::Obsidian,
    BlockKind::CryingObsidian,
    BlockKind::NetherWart,
    BlockKind::SoulSand,
];

/// Blocks worth surfacing to the model in `nearby_blocks`: every ore (tag-
/// derived per metal so new variants — e.g. a future ore — never need a
/// manual add), water/lava, every log/stem/wood species and bamboo (the
/// `LOGS`/`BAMBOO_BLOCKS` tags — cross-checked against `skills::LOG_TO_PLANKS`,
/// every entry there is covered), every bed color (`BEDS` tag), and the
/// early/mid/late-game functional stations. Built once (the sweep itself is
/// throttled in `nearby_blocks`, but the union/hashing here is redone per call
/// otherwise).
static NOTABLE_STATES: LazyLock<BlockStates> = LazyLock::new(|| {
    BlockStates::from(&blocks::COAL_ORES)
        + BlockStates::from(&blocks::IRON_ORES)
        + BlockStates::from(&blocks::COPPER_ORES)
        + BlockStates::from(&blocks::GOLD_ORES) // includes NetherGoldOre
        + BlockStates::from(&blocks::REDSTONE_ORES)
        + BlockStates::from(&blocks::LAPIS_ORES)
        + BlockStates::from(&blocks::DIAMOND_ORES)
        + BlockStates::from(&blocks::EMERALD_ORES)
        + BlockStates::from(&ORE_SINGLES[..])
        + BlockStates::from(&STATION_SINGLES[..])
        + BlockStates::from(&blocks::ANVIL)
        + BlockStates::from(&blocks::CAMPFIRES)
        + BlockStates::from(&RESOURCE_SINGLES[..])
        + BlockStates::from(&blocks::BEEHIVES)
        + BlockStates::from(&blocks::LOGS)
        + BlockStates::from(&blocks::BAMBOO_BLOCKS)
        + BlockStates::from(&blocks::BEDS)
        + BlockStates::from(&[BlockKind::Water, BlockKind::Lava][..])
});

/// Whether `kind` is an ore (any metal/gem tag, or the untagged nether quartz
/// / ancient debris).
fn is_ore(kind: BlockKind) -> bool {
    blocks::COAL_ORES.contains(&kind)
        || blocks::IRON_ORES.contains(&kind)
        || blocks::COPPER_ORES.contains(&kind)
        || blocks::GOLD_ORES.contains(&kind)
        || blocks::REDSTONE_ORES.contains(&kind)
        || blocks::LAPIS_ORES.contains(&kind)
        || blocks::DIAMOND_ORES.contains(&kind)
        || blocks::EMERALD_ORES.contains(&kind)
        || ORE_SINGLES.contains(&kind)
}

/// Whether `kind` is a functional station (crafting/smelting/storage/etc).
fn is_station(kind: BlockKind) -> bool {
    STATION_SINGLES.contains(&kind) || blocks::ANVIL.contains(&kind) || blocks::CAMPFIRES.contains(&kind)
}

/// Whether `kind` is a resource worth calling out but not an ore or station.
fn is_resource(kind: BlockKind) -> bool {
    RESOURCE_SINGLES.contains(&kind) || blocks::BEEHIVES.contains(&kind)
}

/// Priority tier for `nearby_blocks` ordering: 0 = ores/stations, 1 = other
/// notable resources, 2 = common terrain (logs, beds, water/lava). Lower
/// sorts first, so with the raised cap a distant ore still beats a nearby log.
fn notable_tier(kind: BlockKind) -> u8 {
    if is_ore(kind) || is_station(kind) {
        0
    } else if is_resource(kind) {
        1
    } else {
        2
    }
}

/// Install a movement activity (replacing any current one — its waiter gets an
/// error). Charged against and gated by the per-turn movement budget.
pub fn install(shared: &Shared, kind: Activity) -> tokio::sync::oneshot::Receiver<(String, bool)> {
    install_with(shared, kind, true)
}

/// Install a non-movement body action (eat/craft/equip). The tool-round cap is
/// its governor. If a QUEUED movement run is in flight, it is put back at the
/// queue FRONT instead of being killed — the walk resumes after the quick body
/// action (its timeout clock restarts on resume; acceptable for a paused walk).
pub fn install_action(
    shared: &Shared,
    kind: Activity,
) -> tokio::sync::oneshot::Receiver<(String, bool)> {
    install_with(shared, kind, false)
}

fn install_with(
    shared: &Shared,
    kind: Activity,
    is_movement: bool,
) -> tokio::sync::oneshot::Receiver<(String, bool)> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut slot = shared.activity.lock();
    if let Some(mut old) = slot.take() {
        if let Some((tool, seq)) = old.from_queue {
            // Pause, don't kill: an awaited action interleaving with the plan
            // (model queued a walk, then called eat) resumes the walk after.
            let label = old.queue_label.take().unwrap_or_else(|| format!("resume {tool}"));
            shared.body_queue.lock().push_front(crate::types::QueuedBody {
                kind: old.kind,
                tool,
                label,
                turn_seq: seq,
            });
        } else if let Some(done) = old.done.take() {
            let _ = done.send(("replaced by a new action".to_string(), true));
        }
    }
    *slot = Some(ActivityRun {
        kind,
        started: Instant::now(),
        done: Some(tx),
        is_movement,
        from_queue: None,
        queue_label: None,
    });
    rx
}

/// Cap on queued body actions per plan — enqueue past this returns an error
/// result to the model instead of silently growing an unbounded plan.
pub const QUEUE_CAP: usize = 8;

/// Enqueue an async body action (Phase 6). Returns the queue position (0 =
/// starts next tick) or an error string when the plan is full.
///
/// RE-PLAN RULE: the first enqueue of a NEWER brain turn supersedes the old
/// plan — remaining queue items are dropped and an in-flight queued run is
/// replaced (one summary `BodyDone` so the model's episode shows the handoff;
/// no ECS calls here — the tick pump's stale-mining guard and the next
/// activity's nav override clean up the body, same as install_with always has).
/// What `enqueue` did with the request (drives the model-facing ack text).
pub enum Ack {
    /// Queued at position `0` = starting now; `n` = step n+1 of the plan.
    Queued(usize),
    /// The body is ALREADY running exactly this work (same tool + label) —
    /// nothing was restarted; carries seconds it has been running.
    AlreadyRunning(u64),
    /// An identical step is already queued this turn — no duplicate added.
    AlreadyQueued,
}

pub fn enqueue(
    shared: &Shared,
    kind: Activity,
    tool: &'static str,
    label: String,
) -> Result<Ack, &'static str> {
    let seq = shared.current_turn_seq();
    let mut slot = shared.activity.lock();
    let mut q = shared.body_queue.lock();

    // Re-issuing work the body is already doing must NOT restart it. The model
    // re-queues its whole plan every turn while waiting for results (live,
    // 2026-07-22: 143 mine_block calls, zero blocks completed — each turn's
    // supersede flush killed the dig mid-swing forever). Same tool + label as
    // the running activity: adopt it into this turn's seq (so later enqueues
    // this turn don't count it stale and kill it) and acknowledge.
    if let Some(r) = slot.as_mut() {
        if let Some((t, _)) = r.from_queue {
            if t == tool && r.queue_label.as_deref() == Some(label.as_str()) {
                r.from_queue = Some((t, seq));
                return Ok(Ack::AlreadyRunning(r.started.elapsed().as_secs()));
            }
        }
    }

    let stale_head = q.front().is_some_and(|b| b.turn_seq < seq);
    let stale_run = matches!(&*slot, Some(r) if r.from_queue.is_some_and(|(_, s)| s < seq));
    if stale_head || stale_run {
        let mut dropped = q.len();
        q.clear();
        if stale_run {
            slot.take();
            dropped += 1;
        }
        shared.send(GameEvent::BodyDone {
            tool: "plan",
            msg: format!("previous plan replaced ({dropped} action(s) superseded)"),
            is_error: false,
        });
    }

    // Same step already queued this turn (the model repeats plan lines within
    // a turn too): acknowledge without a duplicate row.
    if q.iter().any(|b| b.turn_seq == seq && b.tool == tool && b.label == label) {
        return Ok(Ack::AlreadyQueued);
    }

    if q.len() >= QUEUE_CAP {
        return Err("plan is full — at most 8 queued actions; wait for some to finish");
    }
    q.push_back(crate::types::QueuedBody { kind, tool, label, turn_seq: seq });
    Ok(Ack::Queued(q.len() - 1))
}

/// Cancel any in-flight block-mining action. Mirrors how `Client::start_mining`
/// fires `StartMiningBlockEvent`, but sends `StopMiningBlockEvent` so azalea
/// aborts the dig, removes the `Mining` component and resets progress. Guarded on
/// `is_mining()`: the event handler expects `MineBlockPos` to be set, which only
/// holds while the `Mining` component exists. Tick context only (touches the ECS).
fn stop_mining(bot: &Client) {
    if bot.is_mining() {
        bot.ecs.write().write_message(StopMiningBlockEvent { entity: bot.entity });
    }
}

/// Used by reflexes: abort the current activity AND the queued plan.
pub fn abort(shared: &Shared, bot: &Client, reason: &str) {
    let dropped = {
        let mut q = shared.body_queue.lock();
        let n = q.len();
        q.clear();
        n
    };
    let mut slot = shared.activity.lock();
    if let Some(mut old) = slot.take() {
        bot.stop_pathfinding();
        // If we're preempting a Mine mid-dig, cancel the in-flight mining too —
        // otherwise the abandoned block keeps breaking server-side after this
        // activity's result has already gone back to the model. No-op unless a
        // dig is actually in flight (guarded inside `stop_mining`).
        stop_mining(bot);
        if let Some(done) = old.done.take() {
            let _ = done.send((reason.to_string(), true));
        }
    }
    // Wake UNCONDITIONALLY — the old inside-the-if-let placement made an
    // idle-bot abort a silent no-op (PERCEPTION_ATTENTION.md:81 hazard).
    let detail = if dropped > 0 {
        format!("{reason} ({dropped} queued action(s) dropped)")
    } else {
        reason.to_string()
    };
    shared.send(GameEvent::Reflex { name: "activity_aborted", detail });
}

#[cfg(test)]
mod tests {
    use super::{inv_gain, is_adjacent, notable_tier, roman_numeral};
    use azalea::registry::builtin::BlockKind;
    use azalea::BlockPos;

    fn s(pairs: &[(&str, i32)]) -> Vec<(String, i32)> {
        pairs.iter().map(|(k, n)| (k.to_string(), *n)).collect()
    }

    #[test]
    fn inv_gain_reports_only_increases_as_count_kind() {
        // A BlazeRod appeared and Cobblestone rose; RottenFlesh (unchanged) and a
        // dropped/decreased stack are not reported.
        let before = s(&[("Cobblestone", 3), ("RottenFlesh", 2), ("Bread", 5)]);
        let after = s(&[("Cobblestone", 4), ("RottenFlesh", 2), ("Bread", 4), ("BlazeRod", 1)]);
        let gains = inv_gain(&before, &after);
        assert_eq!(gains, vec!["1 Cobblestone".to_string(), "1 BlazeRod".to_string()]);
    }

    #[test]
    fn inv_gain_empty_when_nothing_collected() {
        let before = s(&[("Bone", 1)]);
        let after = s(&[("Bone", 1)]);
        assert!(inv_gain(&before, &after).is_empty());
    }

    #[test]
    fn adjacency_is_single_face_sharing() {
        let t = BlockPos::new(10, 64, -3);
        // The six face neighbors are adjacent…
        for (dx, dy, dz) in [(0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1), (-1, 0, 0), (1, 0, 0)] {
            assert!(is_adjacent(BlockPos::new(t.x + dx, t.y + dy, t.z + dz), t));
        }
        // …the block itself and diagonals are not.
        assert!(!is_adjacent(t, t));
        assert!(!is_adjacent(BlockPos::new(t.x + 1, t.y + 1, t.z), t));
        assert!(!is_adjacent(BlockPos::new(t.x + 2, t.y, t.z), t));
    }

    #[test]
    fn roman_numeral_covers_vanilla_range_and_falls_back_above_it() {
        assert_eq!(roman_numeral(1), "I");
        assert_eq!(roman_numeral(4), "IV");
        assert_eq!(roman_numeral(10), "X");
        // Datapack enchants can exceed vanilla's cap — don't guess, show the number.
        assert_eq!(roman_numeral(11), "11");
        // Defensive: a 0/negative level should never panic (underflow), even
        // though the protocol says levels are 1-indexed.
        assert_eq!(roman_numeral(0), "0");
        assert_eq!(roman_numeral(-1), "-1");
    }

    #[test]
    fn notable_tier_ranks_ores_and_stations_before_common_terrain() {
        assert_eq!(notable_tier(BlockKind::DiamondOre), 0);
        assert_eq!(notable_tier(BlockKind::DeepslateGoldOre), 0);
        assert_eq!(notable_tier(BlockKind::NetherGoldOre), 0);
        assert_eq!(notable_tier(BlockKind::CraftingTable), 0);
        assert_eq!(notable_tier(BlockKind::ChippedAnvil), 0);
        assert_eq!(notable_tier(BlockKind::Sand), 1);
        assert_eq!(notable_tier(BlockKind::Beehive), 1);
        assert_eq!(notable_tier(BlockKind::OakLog), 2);
        assert_eq!(notable_tier(BlockKind::WhiteBed), 2);
        assert_eq!(notable_tier(BlockKind::Water), 2);
    }
}
