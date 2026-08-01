use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use azalea::block::{BlockState, BlockStates};
use azalea::core::direction::Direction;
use azalea::ecs::prelude::*;
use azalea::entity::metadata::{
    AbstractAnimal, AbstractBoat, AbstractMinecart, AbstractMonster, AbstractVillager, AirSupply,
    IronGolem, IsIgnited, Item, ItemItem, OnFire, Player, SwellDir,
};
use azalea::block::fluid_state::FluidKind;
use azalea::entity::{
    ActiveEffects, Dead, EntityKindComponent, FluidOnEyes, LocalEntity, LookDirection, Physics,
    Position,
};
use azalea::entity::inventory::Inventory;
use azalea::entity::metadata::SleepingPos;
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

use crate::controls;
use crate::skills::{fold_name, fuel_matches, recipes_for, Ingredient, Recipe, FUEL_PRIORITY};
use crate::types::{
    Activity, ActivityRun, AnimalSnap, BlockSnap, ChestPhase, CraftPhase, EatPhase, EntityScan,
    EquipPhase, GameEvent, InteractPhase, ItemSnap, MinePhase, MonsterSnap, PlacePhase, PlayerIntent,
    PlayerSnap, Shared, Snapshot, Station, TradeOfferSnap, UseItemPhase, UsePhase, WaitUntil,
};

/// How close (blocks) to a target block counts as "in reach" once pathfinding
/// settles — a touch over the 4.5 m interaction range for float slop.
pub(crate) const REACH_DIST: f64 = 5.0;
/// Per-target walk timeout inside a mine sweep.
const MINE_REACH_TIMEOUT: Duration = Duration::from_secs(30);
/// Per-block dig timeout inside a mine sweep — the floor, for blocks whose own
/// destroy time says they should be quick. See `dig_budget`.
const MINE_DIG_TIMEOUT: Duration = Duration::from_secs(20);
/// How long a `start_mining` counts as still in flight before the dig may be
/// re-issued. azalea takes a game tick or more to raise the `Mining` component
/// that `is_mining()` reads, and re-issuing inside that window restarts the
/// block's destroy progress from zero — a tap instead of a held click. Eight
/// ticks: comfortably past the insert, far short of any block's dig budget.
const DIG_START_GRACE: Duration = Duration::from_millis(400);
/// Hard ceiling on a single block's dig in ORDINARY conditions — standing on
/// the ground, head in air. Obsidian bare-handed is ~250s and nothing in a
/// sweep may hold the body that long.
///
/// This is a dry-land number on purpose: the environment scales it (see
/// `dig_slowdown`), because "I am swimming" is not "my tool is wrong".
const MINE_DIG_CEILING: Duration = Duration::from_secs(75);
/// Absolute bound on one block's dig whatever the conditions. Even a legal
/// underwater escape dig has to end eventually; past this the body is handed
/// back and the result says nothing broke.
const MINE_DIG_HARD_CAP: Duration = Duration::from_secs(240);

/// How long this block should actually take to break with what is held, from
/// the block's own `destroy_time` and vanilla's harvest divisor (30 with a
/// harvesting tool, 100 without) at 20 ticks/s. Bare-handed deepslate is
/// 3.0 × 100 / 20 = 15 seconds: slow, dropless — and completely legal.
///
/// The flat 20s timeout treated that as failure. Sealed in a deepslate pocket
/// with no pickaxe, every escape swing timed out a few seconds short and came
/// back `wrong_tool_tier`, which reads as "you cannot break this" and stopped
/// the sweep outright. He could not dig out of a hole the game would have let
/// him dig out of, and spent two days in it (live 2026-07-27/28). The tier
/// rule governs DROPS, not whether the block breaks; only the ceiling above
/// decides what is impractical.
fn dig_budget(state: BlockState, held: Option<ItemKind>, slowdown: u32) -> Duration {
    let destroy_time = state.behavior().destroy_time;
    // Negative destroy_time is vanilla's "indestructible" (bedrock, barriers).
    if destroy_time < 0.0 {
        return Duration::ZERO;
    }
    let divisor = if controls::yields_drops(state, held) { 30.0 } else { 100.0 };
    let secs = f64::from(destroy_time) * divisor / 20.0 * f64::from(slowdown);
    // Generous slack over the theoretical time: server latency, the look-at
    // settle, and a tick or two of restart are all real and none of them mean
    // the block is unbreakable.
    let budget = Duration::from_secs_f64(secs * 1.5 + 3.0);
    // The ceiling scales with the same factor the block itself did, so a dig
    // that is merely slow because of where he is standing is not clipped by a
    // bound that was written for dry land.
    let ceiling = MINE_DIG_CEILING.saturating_mul(slowdown).min(MINE_DIG_HARD_CAP);
    budget.clamp(MINE_DIG_TIMEOUT, ceiling.max(MINE_DIG_TIMEOUT))
}

/// Vanilla's environmental divisors on mining speed, as a single factor.
///
/// `Player.getDestroySpeed` divides by 5 when the eyes are in water without
/// Aqua Affinity, and by 5 again when the player is not on the ground. azalea
/// applies both inside `get_mine_progress`, so the BODY really does dig 5-25×
/// slower in those states — the budget has to agree with it or it cuts a legal
/// dig short and then has to invent a reason why.
///
/// This is the same class of bug as the flat 20s timeout (see `dig_budget`),
/// one layer down. Live 2026-07-29: submerged in a flooded stone hole with an
/// empty inventory, bare-handed Andesite is 7.5s × 5 = 37.5s of real vanilla
/// mining. Every escape swing expired against a 20s budget and came back
/// `wrong_tool_tier` — 202 times — while he asked in chat for someone to dig
/// him out. He could not break out of a hole the game would have let him break
/// out of, for four hours.
fn dig_slowdown(eye_in_water: bool, on_ground: bool) -> u32 {
    let mut factor = 1;
    if eye_in_water {
        factor *= 5;
    }
    if !on_ground {
        factor *= 5;
    }
    factor
}

/// Read the two environmental terms off the live body. `FluidOnEyes` is
/// azalea's own eye-fluid tracker — the same component `get_mine_progress`
/// consults — so this cannot drift from what the body actually does.
fn dig_conditions(bot: &Client) -> u32 {
    let ecs = bot.ecs.read();
    let eye_in_water =
        ecs.get::<FluidOnEyes>(bot.entity).is_some_and(|f| **f == FluidKind::Water);
    // An unknown physics state is treated as on-ground: the penalty is the
    // exception, and guessing it on would inflate every budget in the game.
    let on_ground = ecs.get::<Physics>(bot.entity).is_none_or(|p| p.on_ground());
    dig_slowdown(eye_in_water, on_ground)
}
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
/// Wall-clock for a bounded `hit` on an entity (C8): a couple of swings at
/// something within the hit bound is seconds — it runs awaited, so it must
/// never hold the turn for a hunt-sized budget.
const MAX_HIT_SWINGS: Duration = Duration::from_secs(10);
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
pub(crate) const ENTITY_REACH: f64 = 4.0;
/// How far away an entity may be for `hit` to take a swing at it: reach plus
/// ~2 m of closing steps (D-hitent). Beyond this the call refuses with
/// `out_of_reach` — a swing is not a pursuit, and the boundary is what keeps
/// `hit` from quietly becoming an unbounded `hunt`.
pub(crate) const HIT_ENTITY_BOUND: f64 = ENTITY_REACH + 2.0;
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

/// A pending look request, answered on the next tick. Its own cell rather
/// than the activity slot (C21): installing a ping as an activity paused a
/// queued walk (push-front + a fresh run clock on resume), so "costs nothing
/// but the call" was a lie in the walk's timeout ledger. A look never touches
/// the body, so it never touches the slot.
static PING_PROBE: parking_lot::Mutex<
    Option<(f64, tokio::sync::oneshot::Sender<(String, bool)>)>,
> = parking_lot::Mutex::new(None);

/// Ask for one sonar sweep; the receiver resolves on the next tick. Called
/// from the brain task — world access stays tick-thread-only. A second request
/// before the first was served replaces it (its waiter reads the drop).
pub fn request_ping(radius: f64) -> tokio::sync::oneshot::Receiver<(String, bool)> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    *PING_PROBE.lock() = Some((radius, tx));
    rx
}

/// Take the pending look request, if any. The tick serves it (below); the
/// ping regression test in skills.rs stands in for the tick with this same
/// entry point, so what it exercises is the real probe hand-off.
pub(crate) fn take_ping_probe() -> Option<(f64, tokio::sync::oneshot::Sender<(String, bool)>)> {
    PING_PROBE.lock().take()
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

    // Serve a pending look before the body work: it reads the world and
    // touches nothing, so a walk in the slot keeps walking through it (C21).
    if let Some((radius, tx)) = take_ping_probe() {
        let _ = tx.send(ping_report(bot, &snap, radius));
    }

    // The drowning reflex has the body (reflexes.rs): no activity steps, no
    // queue pops until he can breathe. It already aborted whatever was in
    // flight; anything the model enqueues meanwhile waits its turn rather than
    // fighting the escape for the walk/jump keys. The snapshot above is
    // deliberately still built and published — perception never stops.
    if shared.swimming.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }

    // Apply the deliberately held `sneak` key (brain-thread flag, ECS write
    // here on the tick thread). Runs before the activity steps, so a mechanism
    // sneak set below wins the tick; skipped while a reflex holds the body —
    // its keys outrank the model's, and its release restores this floor.
    if !shared.interrupt.load(std::sync::atomic::Ordering::Relaxed) {
        set_sneak(bot, shared, false);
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
                queue_args: Some(next.args),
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
        // Name the holder. The hold carries the same reason its abort did
        // ("preempted: retreating at low health"), so a call issued INTO the
        // hold fails identically to the one the reflex cut down — the old
        // hardcoded "reflex" made 103 of one day's 151 interruptions
        // anonymous (live 2026-07-30).
        let by = shared.reflex_hold_by().unwrap_or_else(|| "reflex".to_string());
        Some(
            controls::Outcome::fail_phrased(controls::Cause::Interrupted)
                .fact("by", by)
                .render(),
        )
    } else {
        // The body is stepping model work again, so no reflex holds it. This
        // is what ends a retreat hold when a NEW order takes over mid-flee —
        // the pathfinder-idle check in reflexes::tick can't see that case,
        // because the new walk keeps `ExecutingPath` alive. The drowning
        // escape never reaches here (the `swimming` early return above).
        shared.clear_reflex_hold();
        step(bot, shared, &snap, &mut run)
    };

    match outcome {
        Some((msg, is_error)) => {
            // Release any sneak this activity held (see `set_sneak`). A crouch
            // that outlives its activity silently halves walking speed for the
            // rest of the session, so the release is unconditional and lives
            // here, at the one place every activity ends. A deliberately held
            // `sneak` key survives it: the release only drops to that floor.
            set_sneak(bot, shared, false);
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
                        // Merged INTO the result (shaped outcomes gain it as
                        // `note`), never glued after the closing brace — a
                        // suffixed brace un-shapes the JSON and the next
                        // shaping pass nests the whole object in a string.
                        msg = controls::merge_note(
                            msg,
                            &format!("— plan abandoned, {dropped} queued action(s) dropped"),
                        );
                    }
                }
                // ATTRIBUTE THE FAILURE TO THE CALL THAT ASKED FOR IT. The ack
                // this action returned was `ok:true` — a statement that the
                // plan was accepted, not that anything worked — and the
                // breaker, which only ever saw tool results, read it as a
                // success and CLEARED the streak. So re-issuing a queued action
                // that keeps failing was free forever: 39 identical
                // `hit{"target":"#16"}` calls at a tree overhead, each acked
                // `queued`, each failing `unreachable` a second later, and the
                // breaker at zero the whole time (live 2026-07-29).
                // Both outcomes, not just the failure: the body's report IS
                // this call's outcome, so a success clears the streak exactly
                // as a successful tool result does.
                if let Some(args) = &run.queue_args {
                    shared.note_call_outcome(tool, args, &msg, is_error);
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

/// Consecutive zero-delta body ticks after which the day clock is ruled
/// frozen. Body ticks run at the client's ~20 Hz game tick (`tick` is called
/// from `azalea::Event::Tick`), and a live clock (rate ≥ 1) is extrapolated
/// at ≥ 20 ticks per wall second off its anchor (`Shared::day_time_now`), so
/// it advances ~1 tick per body tick — consecutive zero deltas only ever come
/// from sub-tick rounding jitter. 100 body ticks (~5 s) of an unmoving
/// reading is far past any jitter and past the ~20-game-tick SetTime anchor
/// cadence: the clock is frozen (`doDaylightCycle false` anchors rate 0).
const WAIT_FROZEN_CLOCK_TICKS: u32 = 100;

/// Game ticks one body tick of a wait is worth. A moving clock pays the
/// wrap-aware delta; no clock anchor yet pays the 20 tps wall fallback; a
/// clock ruled frozen (`WAIT_FROZEN_CLOCK_TICKS`, counted in `still_ticks`)
/// pays wall-equivalent time — 1 per ~20 Hz body tick, with the detection
/// window credited in full at the crossing so `seconds:N` under a frozen
/// clock still completes in ~N wall seconds — until a nonzero delta arrives
/// (a rate change or `/time set` re-anchors the clock). Without this a
/// frozen clock zeroed every delta and `wait{seconds:N}` hung for the whole
/// 720 s wall cap.
fn wait_ticks_credit(prev: Option<u64>, now: Option<u64>, still_ticks: &mut u32) -> u64 {
    match (prev, now) {
        (Some(prev), Some(now)) if now != prev => {
            *still_ticks = 0;
            if now >= prev { now - prev } else { now + 24000 - prev }
        }
        (Some(_), Some(_)) => {
            *still_ticks = still_ticks.saturating_add(1);
            match (*still_ticks).cmp(&WAIT_FROZEN_CLOCK_TICKS) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => WAIT_FROZEN_CLOCK_TICKS as u64,
                std::cmp::Ordering::Greater => 1,
            }
        }
        _ => 1,
    }
}

/// One tick of the active activity. Returns Some((message, is_error)) when done.
fn step(bot: &Client, shared: &Shared, snap: &Snapshot, run: &mut ActivityRun) -> Option<(String, bool)> {
    match &mut run.kind {
        Activity::Wait { until, state } => {
            let now_dt = shared.day_time_now();
            // Baselines date from HERE — the wait's first body tick — never
            // from the ack: enqueue-time baselines let a wait queued behind
            // a two-minute goto complete instantly with `waited_s:120`, and
            // made a chat line that arrived while it was queued (already in
            // his obs that turn) count as the wake.
            let st = state.get_or_insert_with(|| crate::types::WaitState {
                chat_epoch_start: shared.chat_epoch.load(std::sync::atomic::Ordering::SeqCst),
                last_day_time: now_dt,
                ticks_elapsed: 0,
                still_ticks: 0,
                // Absolute from the actual start: a pause/resume mid-wait
                // must not extend it.
                cap_at: Instant::now() + Duration::from_secs(shared.wait_cap_s()),
            });
            // Game-time accounting off the day clock, wrap-aware, so a
            // fast-ticking server compresses the wait instead of desyncing
            // it; a clock ruled frozen credits wall-equivalent ticks
            // (`wait_ticks_credit`).
            st.ticks_elapsed += wait_ticks_credit(st.last_day_time, now_dt, &mut st.still_ticks);
            st.last_day_time = now_dt;
            let waited_s = (st.ticks_elapsed / 20) as i64;
            let woke = |reason: &str| {
                Some(
                    controls::Outcome::ok()
                        .fact("woke", reason)
                        .fact("waited_s", waited_s)
                        .render(),
                )
            };
            match until {
                WaitUntil::Morning if matches!(now_dt, Some(t) if t < 12000) => {
                    return woke("morning");
                }
                WaitUntil::Chat
                    if shared.chat_epoch.load(std::sync::atomic::Ordering::SeqCst)
                        != st.chat_epoch_start =>
                {
                    return woke("chat");
                }
                WaitUntil::GameSeconds(n) if st.ticks_elapsed >= *n * 20 => {
                    return woke("done");
                }
                _ => {}
            }
            // The hang net. Absolute (set at the first tick), so an
            // interleaved awaited action pausing/resuming this wait never
            // stretches it. Honest and ok:true — the condition did NOT
            // hold; "woke" says so.
            if Instant::now() >= st.cap_at {
                let unmet = match until {
                    WaitUntil::Morning => "still night",
                    WaitUntil::Chat => "no one spoke",
                    WaitUntil::GameSeconds(_) => "the asked seconds had not passed",
                };
                return Some(
                    controls::Outcome::ok()
                        .fact("woke", "gave_up")
                        .fact("waited_s", waited_s)
                        .note(unmet)
                        .render(),
                );
            }
            None
        }
        Activity::Hunt { target, last_seen, last_goto, swings } => {
            if run.started.elapsed() > MAX_HUNT {
                bot.stop_pathfinding();
                return Some(hunt_gave_up(target, *swings, MAX_HUNT));
            }
            if snap.health < RETREAT_HEALTH {
                bot.stop_pathfinding();
                return Some(hunt_broke_off(*swings));
            }
            // Kill confirmed via death message — the reliable signal.
            if shared.died_recently(target) {
                bot.stop_pathfinding();
                return Some((format!("killed {target}. Hunt over ({swings} hits)."), false));
            }
            let Some(p) = snap.players.iter().find(|p| &p.name == target) else {
                if last_seen.elapsed() > LOSE_AFTER {
                    bot.stop_pathfinding();
                    return Some(hunt_lost_report(target, true, *swings));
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
            max_swings,
        } => {
            // Kill confirmed — wait a beat for drops to auto-collect, then diff.
            if let Some(t) = *kill_at {
                if t.elapsed() < MOB_DROP_SETTLE {
                    return None;
                }
                let drops = hunt_drops(inv_before.as_deref(), &snap.inventory);
                return Some(hunt_kill_report(kind_display, &drops));
            }
            let clock = if max_swings.is_some() { MAX_HIT_SWINGS } else { MAX_HUNT };
            if run.started.elapsed() > clock {
                bot.stop_pathfinding();
                // Not "escaped": the target may be standing right there,
                // unreachable. The facts are the give-up and the swings.
                return Some(hunt_gave_up(kind_display, *swings, clock));
            }
            if snap.health < RETREAT_HEALTH {
                bot.stop_pathfinding();
                return Some(hunt_broke_off(*swings));
            }
            match snap_entity_pos(snap, *target) {
                Some((pos, dist)) => {
                    *last_seen = Instant::now();
                    *last_dist = dist;
                    *last_pos = Some(pos);
                    if dist <= ENGAGE_DIST {
                        // The drop-diff baseline is taken HERE, at first
                        // engagement — not at install — so pickups from the
                        // walk over never inflate the kill's `got` (C7).
                        if inv_before.is_none() {
                            *inv_before = Some(snap.inventory.clone());
                        }
                        bot.stop_pathfinding();
                        let target_ref = EntityRef::new(bot.clone(), *target);
                        let _ = target_ref.look_at();
                        if !bot.has_attack_cooldown() {
                            target_ref.attack();
                            *swings += 1;
                            // A bounded `hit` stops at its swing count and
                            // reports what landed (C8) — it never becomes an
                            // open-ended fight.
                            if swings_done(*swings, *max_swings) {
                                return Some(
                                    controls::Outcome::ok()
                                        .fact("hit", kind_display.as_str())
                                        .fact("swings", *swings)
                                        .render(),
                                );
                            }
                        }
                    } else if max_swings.is_some() && dist > HIT_ENTITY_BOUND {
                        // Bounded hit: the target moved beyond the short
                        // approach bound — refuse to chase it (that is `hunt`).
                        bot.stop_pathfinding();
                        return Some(
                            out_of_reach(dist, ENTITY_REACH)
                                .fact("target", kind_display.as_str())
                                .fact("swings", *swings)
                                .render(),
                        );
                    } else if last_goto.map(|t| t.elapsed() > Duration::from_millis(500)).unwrap_or(true) {
                        bot.start_goto_with_opts(
                            RadiusGoal::new(pos, 2.0f32),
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
                        return Some(hunt_lost_report(kind_display, last_pos.is_some(), *swings));
                    }
                    None
                }
            }
        }
        Activity::Goto {
            pos,
            radius,
            started_nav,
            timeout_s,
            allow_break,
            saw_partial,
            progress,
            track_player,
        } => {
            // Tracking walk (`follow`): re-aim at the player's current position
            // whenever they move. The stale goal was the whole failure mode —
            // walking to where the player STOOD, then reporting timeout or
            // arrival next to nobody. Out-of-snapshot (LOS lost) keeps the last
            // seen position as the goal; the walk still ends there.
            if let Some(name) = track_player.as_deref() {
                if let Some(p) = snap.players.iter().find(|p| p.name == name) {
                    if p.pos.distance_to(*pos) > 1.5 {
                        *pos = p.pos;
                        if *started_nav {
                            bot.start_goto_with_opts(
                                RadiusGoal::new(*pos, *radius as f32),
                                PathfinderOpts::new().allow_mining(*allow_break),
                            );
                        }
                        // The original timeout was scaled to the ORIGINAL
                        // distance; a player walking away outlives it by
                        // construction. Stretch to cover the fresh leg.
                        if let Some(me) = snap.pos {
                            let leg = ((me.distance_to(*pos) * 1.5 + 15.0).ceil()) as u64;
                            *timeout_s = (*timeout_s).max(run.started.elapsed().as_secs() + leg);
                        }
                    }
                }
            }
            if run.started.elapsed() > Duration::from_secs(*timeout_s) {
                bot.stop_pathfinding();
                // A walk that ran out its wall-clock budget is a TIMEOUT (C6),
                // not a generic path failure; whatever the world samples say
                // about the blockage rides along as facts.
                let mut out = controls::Outcome::fail_phrased(controls::Cause::Timeout)
                    .fact("after_s", *timeout_s);
                for (k, v) in goto_blockers(bot, snap, *pos, *saw_partial) {
                    out = out.fact(k, v);
                }
                return Some(out.render());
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
                // with the blockage as facts. Unloaded chunks read as air, so
                // this can't false-positive on far targets.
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
                    return Some(
                        controls::Outcome::fail_phrased(controls::Cause::Unreachable)
                            .fact("at", controls::pos_json(feet))
                            .fact("blocked_by", "solid_ground")
                            .render(),
                    );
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
            kind_display,
            targets,
            broke,
            wanted,
            mined,
            tool,
            got_before,
            dig_base,
            phase,
            started_nav,
            phase_start,
            dig_started,
            dig_starts,
            cap_ms,
            require_los,
        } => {
            // Baseline the tally once — and only once THE KIND IS KNOWN. A
            // coordinate/underfoot dig learns its kind from the first block it
            // reaches; baselining before that recorded the whole-inventory
            // total and then diffed a per-kind count against it, which is how a
            // full-inventory dig-down reported a large negative "got". Both
            // sides of the diff go through `drop_tally` with the same
            // `kind_display`, so the per-kind and whole-inventory counters can
            // never mix.
            let got = {
                if got_before.is_none() && !kind_display.is_empty() {
                    *got_before = Some(drop_tally(&snap.inventory, kind_display));
                }
                got_delta(drop_tally(&snap.inventory, kind_display), *got_before)
            };

            // Sweep wall-clock cap (the body's own bound; the per-turn movement
            // budget is gone — Phase 6). A capped sweep reports partial progress
            // and the model re-plans on the wake.
            if run.started.elapsed().as_millis() as u64 >= *cap_ms {
                bot.stop_pathfinding();
                return Some(hit_report(
                    bot, kind_display, broke, targets, *wanted, *mined, *tool, got,
                    Some(controls::Cause::Timeout),
                ));
            }

            match *phase {
                MinePhase::Reach => {
                    // The quota is filled, or the list is done: report.
                    if *mined >= *wanted || targets.is_empty() {
                        return Some(hit_report(
                            bot, kind_display, broke, targets, *wanted, *mined, *tool, got,
                            None,
                        ));
                    }
                    let target = targets[0];
                    let state = block_at(bot, target);
                    // Already gone: nothing to swing at. Not an error in itself —
                    // the world may simply have moved on — but it must not be
                    // counted as a break this call made.
                    if state.is_air() {
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        return None;
                    }
                    // Bare-coordinate targets must be SEEN before anything
                    // walks or swings — the same gate, with the same refusal,
                    // that `use` runs (C9). Without it, remembered coordinates
                    // x-ray-mined through solid ground while `use` refused
                    // them. Checked once from here (before the walk) and again
                    // at Dig time from wherever the walk ended.
                    if *require_los && !*started_nav && !sees_from_here(bot, snap, target) {
                        return Some(controls::los_refusal(target).render());
                    }
                    // Learn the kind from the block we were actually pointed at,
                    // for a call that named bare coordinates.
                    if kind_display.is_empty() {
                        *kind_display = format!("{:?}", state.as_block_kind());
                    }
                    // EQUIP THE BEST TOOL EMIL IS CARRYING — hotbar or backpack.
                    // Picking a tool is mechanism, not a decision: a player with
                    // a pickaxe in their inventory does not stand there failing
                    // to mine stone. Done once per run, on the first target,
                    // since a target list is one kind of thing in practice.
                    if tool.is_none() {
                        *tool = equip_best_tool(bot, state);
                    }
                    // Nothing at all can break it (bedrock, or a full-hardness
                    // block with a -1 destroy time).
                    if !can_break_at_all(bot, state) {
                        return Some(hit_report(
                            bot, kind_display, broke, targets, *wanted, *mined, *tool, got,
                            Some(controls::Cause::NoEffect),
                        ));
                    }
                    // ALREADY IN ARM'S REACH: dig it, don't walk first.
                    //
                    // This phase used to route every target through the
                    // pathfinder before it would break anything — including the
                    // block directly under the bot's feet, which is the entire
                    // mechanism for descending. Inside cluttered geometry the
                    // pathfinder churns, each target burns MINE_REACH_TIMEOUT,
                    // and the sweep hits its wall-clock cap having broken
                    // nothing: eight consecutive leaf sweeps, zero blocks
                    // broken, never left y=80 (bench-20260726-121722). The
                    // target came out of the visibility pass and is within
                    // reach — there is nothing to search for and nowhere to go.
                    if !*started_nav
                        && snap.pos.is_some_and(|p| p.distance_to(target.center()) <= REACH_DIST)
                    {
                        *phase = MinePhase::Dig;
                        *phase_start = Instant::now();
                        // A new target is a new click: nothing is in flight for
                        // it yet, whatever the last one did.
                        *dig_started = None;
                        *dig_starts = 0;
                        *dig_base = Some(inv_total(snap));
                        return None;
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
                            *dig_started = None;
                            *dig_starts = 0;
                            // Baseline this target's inventory so a broken block
                            // whose drop doesn't auto-collect can be detected.
                            *dig_base = Some(inv_total(snap));
                            return None;
                        }
                        // Couldn't get there. Drop it and try the next one; if it
                        // was the only one, the report says `unreachable` — which
                        // is a DIFFERENT fact from "none in sight", and conflating
                        // the two is what sent the model looking elsewhere while
                        // standing next to the thing it wanted.
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if targets.is_empty() && *mined == 0 {
                            return Some(hit_report(
                                bot, kind_display, broke, targets, *wanted, *mined, *tool, got,
                                Some(controls::Cause::Unreachable),
                            ));
                        }
                        return None;
                    }
                    if phase_start.elapsed() > MINE_REACH_TIMEOUT {
                        bot.stop_pathfinding();
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        if targets.is_empty() && *mined == 0 {
                            return Some(hit_report(
                                bot, kind_display, broke, targets, *wanted, *mined, *tool, got,
                                Some(controls::Cause::Unreachable),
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
                    // The Dig-time half of the C9 gate: the walk may have ended
                    // somewhere the coordinates are no longer in sight.
                    if *require_los && !bot.is_mining() && !sees_from_here(bot, snap, target) {
                        return Some(controls::los_refusal(target).render());
                    }
                    // VERIFY, don't assert: the block counts as broken only when
                    // re-reading its position returns air. Vanilla auto-collects
                    // within ~1 block; `ReachBlockPosGoal` stops adjacent, which
                    // is sometimes just too far, so if this target's drop didn't
                    // land in the inventory, chase it with one bounded step in
                    // the `Collect` phase before advancing.
                    if block_at(bot, target).is_air() {
                        *mined += 1;
                        broke.push(target);
                        if inv_total(snap) <= dig_base.unwrap_or(i32::MAX) {
                            *phase = MinePhase::Collect;
                            *started_nav = false;
                            *phase_start = Instant::now();
                            return None;
                        }
                        targets.remove(0);
                        *started_nav = false;
                        *phase_start = Instant::now();
                        *phase = MinePhase::Reach;
                        return None;
                    }
                    // HOLD the left click; do not tap it. `is_mining()` reads a
                    // component azalea inserts at least a tick after the start
                    // is written (the message is handled in `Update`, the
                    // component inserted by `handle_mining_queued` on the next
                    // `GameTick`), and this tick body runs off-schedule in the
                    // Tick handler. A bare `!is_mining()` gate therefore fires
                    // again inside that gap, and a second StartDestroyBlock for
                    // the same block resets the destroy progress the first one
                    // had built — the visible "tapping the block very fast"
                    // instead of holding through the swing (2026-07-29).
                    //
                    // So: a start counts as in flight for DIG_START_GRACE.
                    // After that, with still no `Mining` component, the start
                    // really was dropped (the queued insert was preempted, the
                    // dig was aborted from elsewhere) and re-issuing is the
                    // recovery, not a tap.
                    if should_start_dig(bot.is_mining(), *dig_started) {
                        bot.look_at(target.center());
                        bot.start_mining(target);
                        *dig_started = Some(Instant::now());
                        *dig_starts += 1;
                        if *dig_starts > 1 {
                            // Not an error — the recovery above is legitimate.
                            // But a dig that needs repeated starts is the shape
                            // of the tapping bug, so it is on the record.
                            tracing::info!(
                                "dig restart #{} on {:?} ({kind_display})",
                                *dig_starts,
                                target
                            );
                        }
                    }
                    // The budget is the BLOCK's, not a flat number (see
                    // `dig_budget`), and it is scaled by where he is standing
                    // (see `dig_slowdown`): a slow block is slow, not
                    // impossible, and a swimming player is slower still.
                    if phase_start.elapsed()
                        > dig_budget(block_at(bot, target), *tool, dig_conditions(bot))
                    {
                        // Cancel the in-flight dig first: Mining is a persistent
                        // force=true action that would otherwise keep progressing
                        // on this abandoned block and stall every remaining target.
                        stop_mining(bot);
                        // Out of budget on this block, and every remaining
                        // target of this sweep (one kind of thing in practice)
                        // would grind the same way — stop rather than hold the
                        // body for minutes a block at a time.
                        //
                        // The cause is `no_effect`, NOT `wrong_tool_tier`. The
                        // tier rule governs DROPS, not whether a block breaks
                        // (the same distinction `dig_budget` above is written
                        // around), so "nothing you carry unlocks this block's
                        // drop" is a false explanation for a dig that simply
                        // ran out of time — and it reads as "you cannot break
                        // this", which is what stranded him. What did happen is
                        // in the facts: `broke` is empty, `got` is 0, and
                        // `still_there` names the block that is still there.
                        return Some(hit_report(
                            bot, kind_display, broke, targets, *wanted, *mined, *tool, got,
                            Some(controls::Cause::NoEffect),
                        ));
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
                                "{display} is not in your hotbar"
                            ),
                            None => "no food in your hotbar or hand"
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
                // Hunger is the effect that defines the action: unchanged means
                // nothing was consumed (vanilla refuses to eat on a full bar),
                // so it is a failure however smoothly the animation played.
                if now > *hunger_before {
                    return Some((format!("ate {display}, hunger now {now}/20"), false));
                }
                Some((
                    if now >= 20 {
                        format!("didn't eat {display} — you are already full at {now}/20")
                    } else {
                        format!(
                            "didn't eat {display} — hunger is unchanged at {now}/20, so nothing \
                             was consumed"
                        )
                    },
                    true,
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
            // The verb owns its recipe family (C18): the station the call was
            // installed with says which — Furnace = `smelt`, grids = `craft` —
            // and the Plan phase may only re-choose within that family. The
            // unfiltered list let "craft Charcoal" run a furnace and "smelt
            // WoodenPickaxe" run the grid, making the verbs cosmetic.
            let want_furnace = *station == Station::Furnace;
            let recipes: Vec<&Recipe> = recipes_for(*output)
                .into_iter()
                .filter(|r| (r.station == Station::Furnace) == want_furnace)
                .collect();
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
            start_foot,
            start_left,
            sneak,
            phase,
            phase_start,
            acted,
            started_nav,
        } => {
            // Suppress the focused block's own interaction for the duration of
            // the place, so a face belonging to a chest takes the block instead
            // of opening the screen. Held for the whole activity and released in
            // `finish` — a crouch that outlives its activity would silently
            // halve walking speed.
            set_sneak(bot, shared, *sneak);
            if *pillar {
                pillar_step(
                    bot, snap, *item, display, *wanted, placed, base_foot, start_foot, start_left,
                    phase_start, acted,
                )
            } else {
                place_targeted_step(
                    bot, snap, *item, display, *target, against, phase, phase_start, acted,
                    started_nav,
                )
            }
        }
        Activity::UseBlock { pos, display, phase, started_nav, phase_start, state_before } => {
            use_block_step(bot, snap, *pos, display, phase, started_nav, phase_start, state_before)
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
        Activity::DropItem { want, display, wanted, dropped, count_before, done_at } => {
            drop_step(bot, snap, want, display, *wanted, dropped, count_before, done_at)
        }
        Activity::UseItem {
            item, display, target, aim, hold_ms, sneak, phase, phase_start, acted, state_before,
            held_before
        } => {
            // Same suppressor as PlaceBlock: without it, using the held item
            // while the crosshair sits on a chest opens the chest. This is the
            // entire mechanical content of `use {intent:"hand"}`.
            set_sneak(bot, shared, *sneak);
            use_item_step(
                bot, snap, *item, display, *target, *aim, *hold_ms, phase, phase_start, acted,
                state_before, held_before,
            )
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
        // The one LOS vocabulary (`controls::los_refusal`): `hit` on the same
        // unseen coordinates fails with these exact bytes (C9).
        if !sees_from_here(bot, snap, target) {
            return Some(Err(controls::los_refusal(target).render().0));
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
        return Some(Err(
            controls::Outcome::fail_phrased(controls::Cause::Unreachable)
                .fact("at", controls::pos_json(target))
                .render()
                .0,
        ));
    }
    None
}

/// One tick of a `use_block` activity: reach → right-click → settle → report.
#[allow(clippy::too_many_arguments)]
fn use_block_step(
    bot: &Client,
    snap: &Snapshot,
    pos: BlockPos,
    display: &mut String,
    phase: &mut UsePhase,
    started_nav: &mut bool,
    phase_start: &mut Instant,
    state_before: &mut Option<BlockState>,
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
            // The state right before the click: the settle report compares
            // against it, so "used the door" is a read (state changed), not an
            // assertion (C7).
            *state_before = Some(state);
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
                // Screens the surface genuinely cannot drive carry that
                // capability fact (see `station_screen_message`); everything
                // else is the plain container fact and nothing more.
                let kind = block_at(bot, pos).as_block_kind();
                if let Some(msg) = station_screen_message(kind, display) {
                    return Some((msg, false));
                }
                return Some((
                    format!("{display} opened a container screen"),
                    false,
                ));
            }
            // A BED HAS A POSTCONDITION THE CLIENT CAN READ, so it does not get
            // to report an unverified click. Vanilla refuses the sleep outright
            // for reasons the harness has no business enumerating (daytime,
            // monsters nearby, out of range, bed obstructed) — but whether he
            // ENDED UP IN IT is a fact, and it is on his own entity.
            //
            // Live 2026-07-29: 14 `use{intent:"focus"}` calls on two beds in
            // daylight, 11 of them rendering `{"ok":true,"used":"WhiteBed",
            // "verified":false}` while ExamplePlayer typed "nonono stop" and "we
            // already slept its day". The `verified:false` is honest about the
            // uncertainty; the `ok:true` in front of it is what the repeated-
            // call breaker reads, so the loop was invisible to it — the same
            // success-shaped lie as the pillar climb (TOOLS.md §Amendment
            // 2026-07-29), in a different verb.
            if crate::block_tags::has("beds", block_at(bot, pos).as_block_kind()) {
                return Some(bed_report(display, pos, asleep(bot)));
            }
            // No screen: the re-read decides. A door/lever/gate changes state
            // — a verified effect; a bell or note block does not, and the
            // client cannot read what (if anything) the click did.
            let changed = state_before.is_some_and(|b| block_at(bot, pos) != b);
            Some(use_click_report(display, Some(pos), changed))
        }
    }
}

/// The one screen family the surface genuinely cannot drive: stations whose
/// work needs a menu-option click (enchant choice, stonecutter recipe, loom
/// pattern, beacon power) that no control sends. That is a capability fact
/// about the harness, so it may be stated. `None` for every other screen —
/// slot-driven stations and plain containers alike report only that a screen
/// opened; what to do with slots is Emil's to know, and the old teach line
/// walked him through it by naming a deleted tool (`use_chest`) step by step
/// (C-O1).
fn station_screen_message(kind: BlockKind, display: &str) -> Option<String> {
    match kind {
        BlockKind::EnchantingTable
        | BlockKind::Stonecutter
        | BlockKind::Loom
        | BlockKind::Beacon => Some(format!(
            "{display} opened, but its screen needs a menu click no control sends; \
             the screen was closed"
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
    state_before: &mut Option<BlockState>,
    held_before: &mut Option<(ItemKind, i32, Option<i32>)>,
) -> Option<(String, bool)> {
    match *phase {
        UseItemPhase::Plan => {
            // A `use` of an item not held, aimed at a solid block, is usually a
            // mining intent in the wrong verb (a 2-hour, 500+ call loop on
            // exactly this misuse, live 2026-07-22). The old error taught the
            // redirect by naming tools that no longer exist; what survives is
            // the FACT the redirect rested on — what actually stands at the
            // target — and the reading of it is his (C-O1).
            let block_fact = |t: BlockPos| {
                let b = block_at(bot, t);
                if b.is_air() {
                    String::new()
                } else {
                    format!(
                        " — the block at ({},{},{}) is {:?}",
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
                    format!("{display} is in your backpack, not your hotbar")
                } else {
                    format!(
                        "you don't have any {display}{}",
                        target.map(block_fact).unwrap_or_default()
                    )
                };
                return Some((msg, true));
            };
            bot.set_selected_hotbar_slot(slot);
            if let Some(t) = target {
                if let Some(p) = snap.pos {
                    let d = p.distance_to(t.center());
                    if d > PLACE_REACH + 0.5 {
                        return Some(out_of_reach(d, PLACE_REACH).fact("item", display).render());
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
                // Block-target mode: the settle report compares against this
                // read, so "used the bucket at the pond" is verified by the
                // block changing, never asserted (C7).
                if let Some(t) = target {
                    *state_before = Some(block_at(bot, t));
                }
                *held_before = held_snapshot(bot);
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
                    format!("using {display} opened a container screen"),
                    false,
                ));
            }
            // Two witnesses decide what the use verifiably did: the target
            // block's state, and the held stack (kind, count, damage) — an
            // arrow fired or a bone-meal consumed registers as a stack
            // delta, and a durability tick registers where BOTH of those
            // stay silent (flint & steel acts on the cell adjacent to the
            // clicked block) even when the block re-read sees nothing. All
            // witnesses silent is a fact, with or without a cell target:
            // nothing readable happened. The re-read happens here, after
            // USE_SETTLE, so the server's stack/durability update has
            // landed before the comparison.
            let changed = match (target, *state_before) {
                (Some(t), Some(b)) => block_at(bot, t) != b,
                _ => false,
            };
            let stack_changed = *held_before != held_snapshot(bot);
            Some(use_item_report(display, target, changed, stack_changed))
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
/// The snapshot's entity lists are capped and slow-cadence, so this re-resolve
/// mirrors `Mine`'s kind-mode block scan: a one-off, tick-thread-only query
/// that finds the nearest live instance at act time.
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
/// Facts only: no pointer at how to buy — `trade_index` has no live caller
/// (see `interact_entity_step`), and naming an argument no tool takes taught
/// the model calls that could never parse.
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
    format!("{display} trades:\n{}", lines.join("\n"))
}

/// One tick of an `interact_entity` activity: resolve the target (or handle
/// `dismount`), right-click it, then classify what happened — a merchant
/// screen (list offers, or fill+buy `trade_index`), a generic container (close
/// + redirect, like `use_block`), a probable mount (proximity heuristic — see
/// `MOUNT_CONFIRM_DIST`), or a plain feed/tame/interact.
///
/// `trade_index` and `dismount` have NO live caller since the controls cut to
/// 16 tools (2026-07-26): `use {intent:"focus"}` always passes
/// `trade_index: None, dismount: false`, so the trade-fill/buy phases and the
/// crouch-dismount branch are unreachable from the tool surface. D-trade
/// (HARNESS_FIXPLAN.md) wired the ADDRESSING only; the machinery stays for the
/// trade follow-up. Until a tool passes them, no spec or result string may
/// mention either parameter. The `dismount` branch is additionally SUPERSEDED
/// (2026-07-31): the `sneak` control holds the same shift key the crouch-tap
/// here taps, and the server dismounts on it — the live way out of a vehicle
/// is `sneak`, and this branch stays only as dead machinery with its parent.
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
                // No pointer at `dismount:true` — no tool takes that argument.
                return Some(("no target given".to_string(), true));
            }
            let Some(origin) = snap.pos else {
                return Some(("your position is not known yet".to_string(), true));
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
                                "no {kind:?} in sight within {radius:.0} blocks"
                            )
                        }),
                    // The registry has no generic `Boat` kind (only per-species
                    // OakBoat/BambooRaft/…), but "Boat" is the name a player
                    // reaches for — resolve the family via the same
                    // AbstractBoat component scan the snapshot's vehicle list
                    // uses, and report the concrete species that was found.
                    Err(_) if matches!(folded.as_str(), "boat" | "raft" | "chest_boat" | "chest_raft") => {
                        find_nearest_boat(bot, origin, radius)
                            .map(|(e, k)| (e, format!("{k:?}")))
                            .ok_or_else(|| {
                                format!(
                                    "no boat in sight within {radius:.0} blocks"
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
                return Some(
                    out_of_reach(origin.distance_to(tpos), ENTITY_REACH)
                        .fact("target", disp)
                        .render(),
                );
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
                // The crouch is all the client can attest to — azalea (this
                // rev) exposes no ride/passenger state for the local player.
                return Some(
                    controls::Outcome::ok().fact("crouched", true).fact("verified", false).render(),
                );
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
                        "interacting with the {display} opened a container screen"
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
            Some(interact_click_report(display, mounted))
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
                    format!("opened the {display} but no trade offers arrived"),
                    true,
                ));
            }
            None
        }
        InteractPhase::TradeFill => {
            let Some(o) = offer_at(offers, trade_index) else {
                close_container(bot);
                return Some(("lost the trade offer".to_string(), true));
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
                    "closed the trade without confirming the result".to_string(),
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
                // The offer's cost is the fact; whether he had it is his
                // inventory to read (C-O2).
                Some((
                    format!("trade didn't complete (cost: {need})"),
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
                // The click landed and produced no screen — that is the whole
                // fact. What the block actually is, he can look at.
                return Some(
                    controls::Outcome::fail_phrased(controls::Cause::ScreenClosed)
                        .fact("at", controls::pos_json(pos))
                        .render(),
                );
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
#[allow(clippy::too_many_arguments)]
fn drop_step(
    bot: &Client,
    snap: &Snapshot,
    want: &str,
    display: &str,
    wanted: u32,
    dropped: &mut u32,
    count_before: &mut Option<i32>,
    done_at: &mut Option<Instant>,
) -> Option<(String, bool)> {
    let _ = snap;
    let Ok(kind) = ItemKind::from_str(want) else {
        return Some((format!("unknown item '{display}'"), true));
    };
    if let Some(t) = *done_at {
        if t.elapsed() < DROP_SETTLE {
            return None;
        }
        let now = read_menu(bot)
            .map(|m| count_kind(&m, kind, m.player_slots_range()) as i32)
            .unwrap_or(0);
        return Some(drop_report(display, *dropped, *count_before, now));
    }
    // Baseline before the first click: the report diffs the inventory against
    // this, because a drop-click is a packet, not an outcome (C7).
    if count_before.is_none() {
        if let Some(menu) = read_menu(bot) {
            *count_before = Some(count_kind(&menu, kind, menu.player_slots_range()) as i32);
        }
    }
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

/// The verified `drop` report: what actually left the inventory (a read of our
/// own slots), with the click count alongside only when it disagrees. Clicks
/// are packets, not outcomes — the old report counted them as "dropped" (C7).
fn drop_report(display: &str, clicks: u32, before: Option<i32>, now: i32) -> (String, bool) {
    let Some(before) = before.filter(|b| *b > 0) else {
        return controls::Outcome::fail_phrased(controls::Cause::MissingItem)
            .fact("item", display)
            .render();
    };
    let verified = (before - now).max(0) as u32;
    if verified == 0 {
        return controls::Outcome::fail_phrased(controls::Cause::NoEffect)
            .fact("item", display)
            .fact("drop_clicks", clicks)
            .render();
    }
    let mut out = controls::Outcome::ok()
        .fact("dropped", verified)
        .fact("item", display)
        .fact("left", now);
    if verified != clicks {
        out = out.fact("drop_clicks", clicks);
    }
    out.render()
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
            // Grid recipes: fail early if the ingredients aren't there.
            //
            // The message states the SHORTFALL and nothing else. It used to
            // append a prerequisite ("no wood at all: mine a tree for logs,
            // then craft planks") and that was the harness playing RAG — and
            // playing it WRONG, because `planks` is a tag family, not a
            // craftable item. Emil would dutifully call craft{item:"planks"}
            // and fail on a name the harness invented. When a cell is a family,
            // say so by listing what actually satisfies it: that is a fact
            // about the recipe he just invoked, not a lesson about the game.
            if recipe.station != Station::Furnace {
                if let Some((ing, have, need)) = missing_ingredient(&menu, recipe, wanted) {
                    let mut out = controls::Outcome::fail(controls::Cause::MissingItem)
                        .fact("need", need as i64)
                        .fact("have", have as i64);
                    if ing.any.len() == 1 {
                        out = out.fact("item", format!("{:?}", ing.any[0]));
                    } else {
                        // A tag cell: name the real items, capped — the label
                        // alone ("planks") is not something he can ask for.
                        let any: Vec<String> =
                            ing.any.iter().take(8).map(|k| format!("{k:?}")).collect();
                        out = out
                            .fact("item", ing.label.clone())
                            .fact("any_of", serde_json::Value::Array(
                                any.into_iter().map(serde_json::Value::String).collect(),
                            ));
                    }
                    return Some(out.render());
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
                        return Some(station_missing(recipe.station));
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
                return Some(station_missing(*station));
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
                return Some(station_missing(*station));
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
                        "the station closed before making any {output_display}"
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

/// How much of `kind_display`'s drops the inventory holds — the counter behind
/// a mine sweep's "got N" diff, taken from the server's own loot tables
/// (`drops.rs`). It has to be the DROP, not the block and not the inventory
/// total: the total counts every unrelated stack the sweep walks over (one
/// spruce log plus two stick drops reported "got 3", calibration 2026-07-25),
/// and the block's own name is wrong just as often (Stone drops Cobblestone,
/// IronOre drops RawIron). `None` from the table (no dump, unknown block,
/// unresolvable drops) falls back to the lossy whole-inventory total — safe
/// only because baseline and diff both come through this same function with
/// the same `kind_display`.
fn drop_tally(inventory: &[(String, i32)], kind_display: &str) -> i32 {
    match crate::drops::drops_for(&fold_name(kind_display)) {
        Some(items) => inventory
            .iter()
            .filter(|(item, _)| items.contains(&fold_name(item)))
            .map(|(_, n)| *n)
            .sum(),
        None => inventory.iter().map(|(_, n)| *n).sum(),
    }
}

/// The sweep's "got N" against its baseline. No baseline (the kind never
/// became known — every target was air or unreachable) means nothing was
/// verifiably picked up: 0, not a diff against a counter that was never taken.
fn got_delta(now: i32, base: Option<i32>) -> i32 {
    let Some(base) = base else { return 0 };
    let diff = now - base;
    // A negative diff means the tallied item LEFT the inventory mid-dig by a
    // route this counter can't see — this was a debug_assert calling it "a
    // bookkeeping bug, not a world event", until a world event did it live: a
    // craft-chain consumed the BirchLog a birch dig had baselined
    // (`panicked at 'got tally went backwards: now 0 < base 1'`, 2026-07-30,
    // on the tick thread of the running bot). Crafts interleave with queued
    // digs by design (install_action pauses them), so the honest answer is
    // the clamp — what was verifiably picked up is no longer answerable —
    // logged so the interleave stays visible in bot.log.
    if diff < 0 {
        tracing::warn!("got tally went backwards (now {now} < base {base}) — tallied item left the inventory mid-dig");
    }
    diff.max(0)
}

/// ` — <Display> left: N` suffix for results that consume an item. Results are
/// the only channel guaranteed fresher than the turn-start observation: without
/// this, the model acts on an inventory view that no longer holds (live
/// 2026-07-22: obs still showed `Dirt x1` after a pillar consumed it, and
/// place_block "failed" four times on rational calls).
fn left_note(snap: &Snapshot, display: &str) -> String {
    format!(" — {display} left: {}", left_count(snap, display))
}

/// The count behind `left_note`, for results that carry it as a fact.
///
/// Inventory keys carry render annotations (`"WoodenPickaxe [dur 40% LOW]"`,
/// enchant tags), so the match is on the BASE name and sums across stacks — an
/// exact-key `find` counted a damaged tool as 0 left (C15).
fn left_count(snap: &Snapshot, display: &str) -> i64 {
    snap.inventory
        .iter()
        .filter(|(i, _)| base_item_name(i) == display)
        .map(|(_, c)| i64::from(*c))
        .sum()
}

/// An inventory key without its ` [...]` annotation suffix.
fn base_item_name(key: &str) -> &str {
    key.split(" [").next().unwrap_or(key)
}

/// Position + distance of `entity`, whichever snapshot list carries it —
/// monsters, animals, players, villagers, vehicles. ONE lookup, so a hunted
/// target is tracked the same way whatever list the observation put it in. The
/// old monsters-only search never found a Cow in `animals`: the pursuit never
/// started, no swing ever landed, and 15 s later the result said "escaped"
/// about a chase that had not happened.
pub(crate) fn snap_entity_pos(snap: &Snapshot, entity: Entity) -> Option<(Vec3, f64)> {
    if let Some(m) = snap.monsters.iter().find(|m| m.entity == entity) {
        return Some((m.pos, m.dist));
    }
    if let Some(p) = snap.players.iter().find(|p| p.entity == entity) {
        return Some((p.pos, p.dist));
    }
    for group in [&snap.animals, &snap.villagers, &snap.vehicles] {
        if let Some(a) = group.iter().find(|a| a.entity == entity) {
            return Some((a.pos, a.dist));
        }
    }
    None
}

/// THE beyond-arm's-length refusal — one constructor for every family that
/// checks a reach (use_item, place, interact, `hit` on an entity), so the
/// distances are facts and the phrasing never forks (C6).
pub(crate) fn out_of_reach(dist: f64, reach: f64) -> controls::Outcome {
    controls::Outcome::fail_phrased(controls::Cause::OutOfReach)
        .fact("dist_m", dist.round() as i64)
        .fact("reach_m", reach)
}

/// The out-of-sight-past-timeout result. "escaped" is a claim about a pursuit,
/// so it requires one to have happened (the target was seen at least once); a
/// target that never appeared during the activity was not chased and did not
/// escape — it is simply not in sight. Both are `no_target` (C6): the facts
/// tell them apart, the cause reads the same.
fn hunt_lost_report(kind_display: &str, pursued: bool, swings: u32) -> (String, bool) {
    let out = controls::Outcome::fail_phrased(controls::Cause::NoTarget)
        .fact("target", kind_display)
        .fact("escaped", pursued);
    if pursued { out.fact("swings", swings) } else { out }.render()
}

/// The wall-clock give-up: the pursuit ran out its budget with the target
/// still alive — which is NOT an escape (it may be standing right there).
fn hunt_gave_up(target_display: &str, swings: u32, clock: Duration) -> (String, bool) {
    controls::Outcome::fail_phrased(controls::Cause::Timeout)
        .fact("target", target_display)
        .fact("after_s", clock.as_secs())
        .fact("swings", swings)
        .render()
}

/// The low-health break-off: the retreat reflex owns the body now.
fn hunt_broke_off(swings: u32) -> (String, bool) {
    controls::Outcome::fail_phrased(controls::Cause::Interrupted)
        .fact("by", "low health")
        .fact("swings", swings)
        .render()
}

/// What an entity right-click verifiably did: `mounted` when our position now
/// tracks the vehicle's (a proximity read), otherwise the click as a click —
/// `verified:false`, and nothing about what it may have fed/tamed/mounted.
/// The client cannot read those outcomes, so the result does not guess (C7).
fn interact_click_report(display: &str, mounted: bool) -> (String, bool) {
    if mounted {
        controls::Outcome::ok().fact("mounted", display).render()
    } else {
        controls::Outcome::ok().fact("clicked", display).fact("verified", false).render()
    }
}

/// Is he in a bed right now? `SleepingPos` is vanilla's own metadata field for
/// it (`AbstractLivingMetadataBundle`), set to the bed's cell while asleep and
/// cleared on waking — the ground truth the bed report verifies against, read
/// off his own entity rather than inferred from the click.
fn asleep(bot: &Client) -> bool {
    let ecs = bot.ecs.read();
    ecs.get::<SleepingPos>(bot.entity).is_some_and(|p| p.is_some())
}

/// What a click on a bed verifiably did. Pure, so the two outcomes are pinned
/// without a server.
///
/// The failure states the fact and stops. WHY the sleep was refused — daytime,
/// a monster within 8 blocks, the bed out of range or obstructed — is a vanilla
/// rule, and the harness naming it would be teaching him the game
/// (.claude/skills/harness-not-oracle). The time of day is already in every
/// observation he reads.
fn bed_report(display: &str, pos: BlockPos, asleep: bool) -> (String, bool) {
    if asleep {
        controls::Outcome::ok()
            .fact("slept_in", display)
            .fact("at", controls::pos_json(pos))
            .render()
    } else {
        controls::Outcome::fail_phrased(controls::Cause::NoEffect)
            .fact("bed", display)
            .fact("at", controls::pos_json(pos))
            .fact("asleep", false)
            .render()
    }
}

/// The `use` click report where no screen opened: EITHER a verified world read
/// (the clicked block's state changed) or the click as a click —
/// `verified:false`, no speculation about what the click might have done (C7).
/// The focus path (`use_block`): a bell or note block does something the
/// client cannot read, so its silent re-read stays ok+unverified.
fn use_click_report(display: &str, at: Option<BlockPos>, changed: bool) -> (String, bool) {
    let mut out = controls::Outcome::ok().fact("used", display);
    if let Some(p) = at {
        out = out.fact("at", controls::pos_json(p));
    }
    out = if changed { out.fact("changed", true) } else { out.fact("verified", false) };
    out.render()
}

/// The HAND path's report — same C7 rule, plus the held-stack witness (kind,
/// count, damage). With EVERY witness silent (block unchanged, stack and
/// durability unchanged), "nothing happened" is a verified fact and the
/// result says so, cell target or bare: the old ok:true/verified:false
/// answer was the pillar-loop lie — a WoodenPickaxe "used" 40+ times in one
/// drill night (and bare `use{intent:"hand"}` 20× live 2026-07-28), every
/// ack invisible to the repeated-call breaker because ok:true results are
/// (TOOLS.md §Amendment 2026-07-29; drill stages-20260731-210327 r1). A
/// stack delta alone (arrow fired, food bitten, a durability tick from a
/// use whose world effect the client cannot read) is something happening:
/// reported as the click, unverified.
fn use_item_report(
    display: &str,
    at: Option<BlockPos>,
    changed: bool,
    stack_changed: bool,
) -> (String, bool) {
    match (at, changed, stack_changed) {
        (_, true, _) => {
            let mut out = controls::Outcome::ok().fact("used", display).fact("changed", true);
            if let Some(p) = at {
                out = out.fact("at", controls::pos_json(p));
            }
            out.render()
        }
        (Some(p), false, false) => controls::Outcome::fail_phrased(controls::Cause::NoEffect)
            .fact("used", display)
            .fact("at", controls::pos_json(p))
            .render(),
        // Bare use, all witnesses silent: `held` (not `used`) — nothing
        // verifiably left the hand, so the result may not claim a use.
        (None, false, false) => controls::Outcome::fail_phrased(controls::Cause::NoEffect)
            .fact("held", display)
            .render(),
        _ => {
            let mut out = controls::Outcome::ok().fact("used", display).fact("verified", false);
            if let Some(p) = at {
                out = out.fact("at", controls::pos_json(p));
            }
            out.render()
        }
    }
}

/// The held stack as (kind, count, damage) — the hand path's second outcome
/// witness. Damage rides along because some uses spend ONLY durability:
/// flint & steel lights the cell ADJACENT to the clicked block, so the block
/// re-read at the target sees nothing and (kind, count) is unchanged — the
/// durability tick is the one readable proof the click did something.
fn held_snapshot(bot: &Client) -> Option<(ItemKind, i32, Option<i32>)> {
    let ecs = bot.ecs.read();
    let inv = ecs.get::<azalea::entity::inventory::Inventory>(bot.entity)?;
    held_witness(inv.held_item())
}

/// `held_snapshot` on an already-read stack (split out for the tests, which
/// have no ECS to hang an inventory on).
fn held_witness(stack: &ItemStack) -> Option<(ItemKind, i32, Option<i32>)> {
    match stack {
        ItemStack::Present(d) => {
            Some((d.kind, d.count, d.get_component::<Damage>().map(|c| c.amount)))
        }
        _ => None,
    }
}

/// The kill's `got` claim, scoped to the FIGHT: the baseline is taken on first
/// entering engage range, so a stray item walked over mid-pursuit is never
/// attributed to the kill — and a kill detected without ever engaging (someone
/// else's) claims no drops at all rather than diffing against nothing (C7).
fn hunt_drops(inv_before: Option<&[(String, i32)]>, now: &[(String, i32)]) -> Vec<String> {
    inv_before.map(|b| inv_gain(b, now)).unwrap_or_default()
}

/// Whether a bounded `hit` has landed all the swings it was asked for.
/// `None` = `hunt`: no count ever stops the pursuit (D-hitent).
fn swings_done(swings: u32, max: Option<u32>) -> bool {
    max.is_some_and(|m| swings >= m)
}

/// The kill result: the fact of the kill, plus what verifiably arrived.
fn hunt_kill_report(kind_display: &str, drops: &[String]) -> (String, bool) {
    if drops.is_empty() {
        (format!("killed {kind_display} (no drops in reach)"), false)
    } else {
        (format!("killed {kind_display} (got {})", drops.join(", ")), false)
    }
}

/// Items whose count rose between two inventory snapshots, as `"N Kind"` strings
/// (nearest to the model's vocabulary) — the drop report for a `hunt_mob` kill
/// and for the combat engine's target-down report (same C7 baseline rule).
pub(crate) fn inv_gain(before: &[(String, i32)], after: &[(String, i32)]) -> Vec<String> {
    let mut out = Vec::new();
    for (item, n) in after {
        let prev = before.iter().find(|(i, _)| i == item).map(|(_, c)| *c).unwrap_or(0);
        if *n > prev {
            out.push(format!("{} {item}", *n - prev));
        }
    }
    out
}

/// Whether the eye can see `target` from the bot's current position — the one
/// sight rule (`visibility::sees_block`), read live on the tick thread. False
/// when the position or world is not available yet: no sight, no swing.
fn sees_from_here(bot: &Client, snap: &Snapshot, target: BlockPos) -> bool {
    match (snap.pos, bot.world()) {
        (Some(p), Ok(world)) => {
            // Arm's length beats the raycast (see `visibility::touching`): a
            // block he is already touching needs no line of sight, and testing
            // one from an eye buried inside solid rock is how a sealed pocket
            // became inescapable.
            crate::visibility::touching(p, target)
                || crate::visibility::sees_block(&world.read(), crate::visibility::eye(p), target)
        }
        _ => false,
    }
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

/// The missing-station failure, as a fact and a machine cause.
///
/// It used to name the item and tell him to walk to a station first; both were
/// the harness playing oracle. `cause: missing_station` plus which station is
/// the whole of what the harness knows.
fn station_missing(station: Station) -> (String, bool) {
    controls::Outcome::fail(controls::Cause::MissingStation)
        .fact("station", match station {
            Station::Furnace => "Furnace",
            _ => "CraftingTable",
        })
        .render()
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
/// Run one sonar sweep and render it.
///
/// Grouped BY KIND rather than listed per block: a sweep can touch a couple of
/// hundred voxels and the model reads this inside a 20k-token window, so what
/// goes back is "what is out there, how much of it, and where the nearest one
/// is" — the shape a player takes away from looking around, not a voxel dump.
fn ping_report(bot: &Client, snap: &Snapshot, radius: f64) -> (String, bool) {
    let Some(feet) = snap.pos else {
        return ping_not_ready("position").render();
    };
    let Ok(world) = bot.world() else {
        return ping_not_ready("world").render();
    };
    let hits = {
        let world = world.read();
        let view = crate::percept::LiveWorld(&world);
        crate::ping::ping(&view, crate::visibility::eye(feet), radius)
    };
    // Fold to one row per kind: how many came back, and the nearest one.
    let mut rows: Vec<(BlockKind, usize, BlockPos, f64)> = Vec::new();
    for h in &hits {
        match rows.iter_mut().find(|(k, ..)| *k == h.kind) {
            Some(row) => {
                row.1 += 1;
                if h.dist < row.3 {
                    row.2 = h.pos;
                    row.3 = h.dist;
                }
            }
            None => rows.push((h.kind, 1, h.pos, h.dist)),
        }
    }
    rows.sort_by(|a, b| a.3.total_cmp(&b.3));
    // Cap the rendered list: a sweep over open terrain returns mostly grass and
    // stone, and the tail of that is noise the model pays for every time.
    const CAP: usize = 20;
    let more = rows.len().saturating_sub(CAP);
    let found: Vec<serde_json::Value> = rows
        .iter()
        .take(CAP)
        .map(|(kind, n, pos, dist)| {
            serde_json::json!({
                "kind": format!("{kind:?}"),
                "n": n,
                "nearest": [pos.x, pos.y, pos.z],
                "dir": compass(pos.x - feet.x.floor() as i32,
                               pos.y - feet.y.floor() as i32,
                               pos.z - feet.z.floor() as i32),
                "dist": dist.round() as i64,
            })
        })
        .collect();
    let mut out = controls::Outcome::ok()
        .fact("radius", radius.round() as i64)
        .fact("found", serde_json::Value::Array(found));
    if more > 0 {
        out = out.fact("kinds_more", more as i64);
    }
    // An empty sweep reports `found: []` and stops. The old hint speculated
    // about WHY (enclosure, chunk loading) — the empty list is the fact; the
    // reading of it is his (harness-not-oracle).
    out.render()
}

/// A ping before the client is in the world: the sweep never ran, which is
/// `interrupted`, not `no_target` — the old cause claimed a search that found
/// nothing, and its hint told him to try again (C21/C-O2). Bare `fail`: the
/// `awaiting` fact carries the whole of what is known.
fn ping_not_ready(awaiting: &str) -> controls::Outcome {
    controls::Outcome::fail(controls::Cause::Interrupted).fact("awaiting", awaiting)
}

/// Hold or release the crouch.
///
/// Sneaking is how vanilla suppresses a focused block's own interaction, which
/// makes it the harness's repair for `use {intent:"hand"}` aimed at something
/// interactable — the "aim off it" that a player performs by holding shift
/// instead of turning away. azalea sends `using_secondary_action` from this same
/// state with every block interaction, so setting it here is what the click
/// actually carries.
///
/// `on` is the MECHANISM's want; `Shared::sneak_held` (the `sneak` tool) is a
/// floor underneath it. Every writer routes through here, so releasing a
/// mechanism sneak (`on: false`) restores the held key instead of dropping it.
///
/// Called from the tick thread only: it queries the client's own components, and
/// the brain task must never touch the ECS (cross-task ECS locking deadlocks the
/// client).
fn set_sneak(bot: &Client, shared: &Shared, on: bool) {
    let _ = bot.set_crouching(on || shared.sneak_held.load(std::sync::atomic::Ordering::Relaxed));
}

/// Every item Emil is carrying, hotbar and backpack alike — the candidate set
/// for `controls::best_tool_for`. Reading the menu (not the snapshot) keeps the
/// tool pick on the same data the click will use.
fn carried_items(bot: &Client) -> Vec<ItemKind> {
    let Some(menu) = read_menu(bot) else { return vec![] };
    let mut out: Vec<ItemKind> = menu
        .player_slots_range()
        .filter_map(|s| kind_at(&menu, s))
        .collect();
    out.sort_by_key(|k| format!("{k:?}"));
    out.dedup();
    out
}

/// Equip the best tool Emil carries for breaking `state`, and report which one.
///
/// This is the whole of `hit`'s "sanitize before acting": a player with a
/// pickaxe in their inventory does not stand there failing to mine stone, and
/// choosing a hotbar slot is mechanism, which belongs to the body
/// (CONTROLS_OVERHAUL.md §2.4). `None` = nothing carried beats bare hands, which
/// for most blocks is the correct answer rather than a problem.
///
/// Note the reach into the BACKPACK: azalea's own
/// `best_tool_in_hotbar_for_block` only ever sees the nine hotbar slots, so a
/// pickaxe one row up used to be a pickaxe Emil could not use.
fn equip_best_tool(bot: &Client, state: BlockState) -> Option<ItemKind> {
    let carried = carried_items(bot);
    let pick = controls::best_tool_for(state, &carried)?;
    let menu = read_menu(bot)?;
    let src = slot_of_kind(&menu, pick, menu.player_slots_range())?;
    hold_mainhand(bot, &menu, src);
    Some(pick)
}

/// Whether ANY swing can break this block at all (bedrock, barriers, and other
/// -1 destroy-time blocks answer no). Distinct from "yields drops": a fist
/// breaks stone, it just brings nothing back.
fn can_break_at_all(bot: &Client, state: BlockState) -> bool {
    // azalea's hotbar probe is the cheapest source of the destroy-time answer,
    // and by this point the best carried tool is already held, so what it
    // measures is what the swing will do.
    bot.best_tool_in_hotbar_for_block(state)
        .map(|b| b.percentage_per_tick > 0.0)
        .unwrap_or(false)
}

/// The `hit` result: what verifiably broke, what did not, and what arrived.
///
/// `ok` is "did anything break", because breaking is what a left-click does. The
/// acquisition half is reported as fact rather than folded into the verdict —
/// digging down through stone with no pickaxe is a perfectly good swing, and the
/// old harness had to guess between the two from whether the call used exact
/// coordinates. `got` sitting empty in the JSON is the whole signal — what it
/// implies about tools is Emil's to work out (C-O4: the tier hint is dead).
fn hit_report(
    bot: &Client,
    kind_display: &str,
    broke: &[BlockPos],
    left: &[BlockPos],
    wanted: usize,
    mined: usize,
    tool: Option<ItemKind>,
    got: i32,
    cause: Option<controls::Cause>,
) -> (String, bool) {
    // The whole report is a function of what was observed; `bot` is kept in the
    // signature only so call sites read the same as the rest of the sweep.
    let _ = bot;
    hit_report_parts(kind_display, broke, left, wanted, mined, tool, got, cause)
}

/// Pure core of [`hit_report`], so the verdict is testable without a world.
#[allow(clippy::too_many_arguments)]
fn hit_report_parts(
    kind_display: &str,
    broke: &[BlockPos],
    left: &[BlockPos],
    wanted: usize,
    mined: usize,
    tool: Option<ItemKind>,
    got: i32,
    cause: Option<controls::Cause>,
) -> (String, bool) {
    let mut out = match cause {
        // Nothing broke and there is a named reason: that is the failure.
        Some(c) if mined == 0 => controls::Outcome::fail(c),
        // Nothing broke and NO reason was named. This is still a failure — the
        // world read says the swing changed nothing — and reporting it as
        // `ok:true` with an empty `broke` list is the harness claiming an
        // effect it just failed to observe. It also hides the call from the
        // repeated-call breaker, which only counts failures: live 2026-07-29,
        // the same `hit` on the same block returned `{"ok":true,"broke":[],
        // "got":0}` 55 times in a row while he was trying to dig out of a hole,
        // and nothing ever stopped him.
        None if mined == 0 => controls::Outcome::fail(controls::Cause::NoEffect),
        // Partial work with a reason (timed out mid-list) still succeeded at
        // what it did; the reason rides along as a fact.
        _ => controls::Outcome::ok(),
    };
    if !kind_display.is_empty() {
        out = out.fact("block", kind_display);
    }
    out = out
        .fact(
            "broke",
            serde_json::Value::Array(broke.iter().map(|p| controls::pos_json(*p)).collect()),
        )
        .fact("got", got);
    if !left.is_empty() {
        out = out.fact(
            "still_there",
            serde_json::Value::Array(left.iter().map(|p| controls::pos_json(*p)).collect()),
        );
    }
    if wanted > mined {
        out = out.fact("wanted", wanted as i64);
    }
    if let Some(t) = tool {
        out = out.fact("tool", format!("{t:?}"));
    }
    if let (Some(c), true) = (cause, mined > 0) {
        out = out.fact("stopped", c.as_str());
    }
    // NOTE: no tier hint here. "Stone needs a wooden pickaxe or better" is a
    // game mechanic, and Emil knows it — it is in every wiki page ever written
    // about Minecraft. The FACT is `got: 0`; what that implies is his to work
    // out. See .claude/skills/harness-not-oracle.
    out.render()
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
/// batch. Returns the assembled report, or a classified failure.
fn smelt_step(
    bot: &Client,
    shared: &Shared,
    recipe: &Recipe,
    _output_display: &str,
    _wanted: u32,
) -> Result<String, String> {
    let Some(menu) = read_menu(bot) else {
        return Err(
            controls::Outcome::fail_phrased(controls::Cause::ScreenClosed)
                .fact("station", "Furnace")
                .render()
                .0,
        );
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
                "the furnace ingredient slot holds {k:?}"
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
            // The cause and what he holds — the old message listed what burns
            // (and named "planks", a tag family, as if it were an item). Fuel
            // knowledge is his (C-O3).
            let mut have = serde_json::Map::new();
            for i in range.clone() {
                if let Some((k, n)) = present_at(&menu, i) {
                    let key = format!("{k:?}");
                    let prev = have.get(&key).and_then(|v| v.as_i64()).unwrap_or(0);
                    have.insert(key, (prev + i64::from(n.max(0))).into());
                }
            }
            return Err(
                controls::Outcome::fail_phrased(controls::Cause::NoFuel)
                    .fact("have", serde_json::Value::Object(have))
                    .render()
                    .0,
            );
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
        // Nothing to collect and nothing loadable. This arm used to claim
        // "still cooking" unconditionally — a falsehood whenever the furnace
        // was simply idle, and Emil believed it and waited at a cold furnace
        // for half an hour (live, 2026-07-28). Report what the screen shows.
        (None, None) => furnace_state_report(bot, shared, &menu),
    })
}

/// What the open furnace screen shows, as facts: the flame gauge, the progress
/// arrow, and the three slots. The gauge values come from the `main.rs`
/// `ContainerSetData` hook and are only trusted when they belong to the
/// currently open container. Time figures are the gauges a player watches —
/// how long the current item and the loaded batch take, and how much burn is
/// left on the lit fuel. Whether the fuel-slot stock covers the batch is fuel
/// knowledge, and fuel knowledge is his (C-O3): the slots are stated, never
/// the arithmetic across them.
fn furnace_state_report(bot: &Client, shared: &Shared, menu: &Menu) -> String {
    let fmt_slot = |slot: usize| match present_at(menu, slot) {
        Some((k, n)) => format!("{n}x {k:?}"),
        None => "empty".to_string(),
    };
    let inv_id = bot.component::<Inventory>().map(|i| i.id).unwrap_or(0);
    let gauge =
        (*shared.furnace_gauge.lock()).filter(|g| inv_id != 0 && g.container_id == inv_id);
    let mut parts: Vec<String> = Vec::new();
    match gauge {
        Some(g) if g.lit_remaining > 0 => {
            if let Some((kind, n)) = present_at(menu, 0) {
                let per_item_ticks =
                    if g.total > 0 { u32::from(g.total) } else { SMELT_SECS_PER_ITEM * 20 };
                let current_secs =
                    per_item_ticks.saturating_sub(u32::from(g.progress)).div_ceil(20);
                let batch_secs =
                    current_secs + (n.max(1) as u32 - 1) * per_item_ticks / 20;
                parts.push(format!(
                    "cooking {n}x {kind:?}: current item ~{current_secs}s, all ~{batch_secs}s"
                ));
            } else {
                parts.push("ingredient slot empty".to_string());
            }
            parts.push(format!(
                "flame: ~{}s of fuel left",
                u32::from(g.lit_remaining).div_ceil(20)
            ));
        }
        Some(_) => parts.push(format!("not lit; ingredient slot {}", fmt_slot(0))),
        None => parts.push(format!("ingredient slot {}", fmt_slot(0))),
    }
    parts.push(format!("fuel slot {}", fmt_slot(1)));
    parts.push(format!("output {}", fmt_slot(2)));
    parts.join("; ")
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
                "another container is open".to_string(),
                true,
            );
        }
    }
    let Some(menu) = read_menu(bot) else {
        return ("can't read your inventory right now".to_string(), true);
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
            return ("can't read your inventory right now".to_string(), true);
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

/// What is between here and the target, from a few cheap world samples along
/// the bot→target line, as result facts. Only names a concrete blocker when
/// the pathfinder actually reported a partial path; otherwise empty so we
/// never fabricate a wrong reason. Facts only — what to do about water, a wall
/// or a cliff is Emil's to work out (harness-not-oracle).
fn goto_blockers(
    bot: &Client,
    snap: &Snapshot,
    target: Vec3,
    saw_partial: bool,
) -> Vec<(&'static str, serde_json::Value)> {
    if !saw_partial {
        return vec![];
    }
    let Some(bp) = snap.pos else { return vec![] };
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
        return vec![("blocked_by", "water".into())];
    }

    // A solid block ahead at foot or head height is a wall.
    if !ahead_foot.is_air() || !ahead_head.is_air() {
        let short = horiz.round().max(1.0) as i64;
        return vec![("blocked_by", "wall".into()), ("short_m", short.into())];
    }

    // Open space ahead with a long drop and no floor is a cliff.
    let mut n = 0i32;
    let mut y = ahead.y - 1;
    while n < 32 && block_at(bot, BlockPos::new(ahead.x, y, ahead.z)).is_air() {
        n += 1;
        y -= 1;
    }
    if n > 3 {
        return vec![("blocked_by", "cliff".into()), ("drop_m", i64::from(n).into())];
    }

    vec![]
}

/// The classified end of a walk that stopped short of the target: one cause
/// (`unreachable`), the sampled blockage as facts, and the allow_break state
/// the walk ran under — the pre-C6 version had a phrasing per blocker, each
/// ending in advice.
fn classify_goto_failure(
    bot: &Client,
    snap: &Snapshot,
    target: Vec3,
    allow_break: bool,
    saw_partial: bool,
) -> (String, bool) {
    let mut out = controls::Outcome::fail_phrased(controls::Cause::Unreachable);
    let blockers = goto_blockers(bot, snap, target, saw_partial);
    let hit_wall = blockers.iter().any(|(k, v)| *k == "blocked_by" && v == "wall");
    for (k, v) in blockers {
        out = out.fact(k, v);
    }
    // Whether the walk was allowed to dig is a fact about the call the model
    // made — it matters exactly when a wall is what stopped it.
    if hit_wall {
        out = out.fact("allow_break", allow_break);
    }
    out.render()
}

/// Accurate hotbar-miss message: owning zero of the item and having it in the
/// backpack are different problems with different fixes — "equip it first"
/// when you own none sends the model into an equip/craft error loop (the
/// use_item 500-call night, and place_block's first pillar attempt).
fn hotbar_miss_msg(snap: &Snapshot, display: &str) -> String {
    let owned = snap.inventory.iter().any(|(n, c)| *c > 0 && n.starts_with(display));
    if owned {
        format!("{display} is in your backpack, not your hotbar")
    } else {
        format!("you don't have any {display}")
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

/// HIS OWN BODY is in the way. Two cells are never placeable while he is
/// standing here — the one his feet are in and the one his head is in — and the
/// reason is not that he cannot see them.
///
/// The eye cannot settle on a face of a cell it is inside, so this used to run
/// the full Look phase and time out as `no_target: "not in sight"` (live
/// 2026-07-29: seven calls, all aimed one cell above his feet while trying to
/// climb out of a flooded shaft). That refusal is false — he can see it fine —
/// and it is the wrong fact to reason from. The feet cell is the pillar move and
/// never reaches here; the head cell is what he reaches for when he aims at
/// where he wants to END UP rather than where he is.
///
/// Checked at Plan and again on arrival: walking toward a cell is one of the
/// ways to end up standing in it.
fn body_blocks_target(snap: &Snapshot, target: BlockPos) -> Option<(String, bool)> {
    let p = snap.pos?;
    let feet = BlockPos::from(p);
    (target == feet || target == BlockPos::new(feet.x, feet.y + 1, feet.z)).then(|| {
        controls::Outcome::fail_phrased(controls::Cause::NoEffect)
            .fact("at", controls::pos_json(target))
            .fact("occupied_by", "you")
            .fact("you", controls::pos_json(feet))
            .render()
    })
}

/// Where a validated placement starts: aim from here, or walk first.
///
/// Kept apart from the tick so the "already in arm's reach ⇒ do NOT walk" rule
/// is pinned by a test rather than by reading the state machine. Routing every
/// target through the pathfinder is what made the mine sweep break nothing for
/// eight consecutive rounds (see `MinePhase::Reach`); placement gets the rule
/// for free by never entering `Reach` when the arm already covers the distance.
fn place_entry_phase(pos: Option<Vec3>, target: BlockPos) -> PlacePhase {
    match pos {
        Some(p) if p.distance_to(target.center()) > PLACE_REACH => PlacePhase::Reach,
        _ => PlacePhase::Look,
    }
}

/// Has the walk arrived? In reach AND the eye can find the cell.
///
/// Distance alone is not the test. `Look` hands control back here when the
/// crosshair will not settle, and from a spot that is already close enough a
/// distance-only test would hand him straight back to the phase that just
/// failed — walk, aim, fail, walk, with no step ever taken. `sees` is a
/// parameter (and lazy) so the rule is testable without a world, and so the
/// raycast is skipped on every tick spent too far away to matter.
fn place_arrived(pos: Option<Vec3>, target: BlockPos, sees: impl FnOnce() -> bool) -> bool {
    pos.is_some_and(|p| p.distance_to(target.center()) <= PLACE_REACH) && sees()
}

/// Aim the walk at the FACE, not the cell.
///
/// `ReachBlockPosGoal` succeeds when a raycast from the candidate standing spot
/// *hits* the goal block, and a placement target is air by definition — the ray
/// passes straight through it, so the goal is satisfied only by its
/// head-adjacency shortcut, i.e. by walking his head into the cell he meant to
/// fill. The solid neighbour whose face we are going to click is a real block,
/// so the same goal aims the walk correctly. `Look` accepts ANY face bordering
/// the target, so arriving at this one does not commit the click to it.
///
/// Shared by the two callers that can start this walk — `Plan`'s out-of-reach
/// route and `Look`'s one reposition — because BOTH must set `started_nav`. A
/// caller that starts the walk without setting it live-locks the activity (see
/// `PlacePhase::Reach`).
fn start_reach_walk(bot: &Client, anchor: BlockPos) {
    if let Ok(world) = bot.world() {
        let chunks = world.read().chunks.clone();
        bot.start_goto(ReachBlockPosGoal::new(anchor, chunks));
    }
}

/// One tick of targeted block placement: hold the item, confirm the target cell
/// is empty and has a face to place against, walk until that face is in reach,
/// look at it, place with a plain `use` (crosshair confirmed → no fabricated
/// direction), verify.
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
    started_nav: &mut bool,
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
                        "target already occupied by {:?}",
                        ts.as_block_kind()
                    ),
                    true,
                ));
            }
            if let Some(msg) = body_blocks_target(snap, target) {
                return Some(msg);
            }
            let Some(nb) = solid_neighbor(bot, target) else {
                return Some((
                    "nothing solid next to the target to place against".to_string(),
                    true,
                ));
            };
            *against = Some(nb);
            // OUT OF REACH IS A DISTANCE, NOT A VERDICT. This used to return
            // `out_of_reach` and stop, leaving the body standing where it was —
            // the only block-addressing activity in the harness that refused
            // instead of walking (`hit` has MinePhase::Reach; `use`-on-a-block
            // and the chest share `reach_block_step`). A player who wants a
            // block one step further away takes the step.
            *phase = place_entry_phase(snap.pos, target);
            *phase_start = Instant::now();
            *acted = false;
            None
        }
        PlacePhase::Reach => {
            // Plan always sets it; a missing face means there is nothing to walk
            // to, so let Look report what the eye finds.
            let Some(anchor) = *against else {
                *phase = PlacePhase::Look;
                *phase_start = Instant::now();
                *acted = false;
                return None;
            };
            // A WALK IN FLIGHT MEANS WE HAVE NOT ARRIVED, whatever the current
            // distance and sight say. This gate is what keeps the phase pair
            // from live-locking: `Look` bounces back here when the crosshair
            // will not settle, and it bounces back from a spot that is usually
            // already in reach and usually passes `sees_from_here` (which is
            // true for anything merely TOUCHING his body). Re-declaring arrival
            // on that tick hands control straight back to the phase that just
            // failed, and `started_nav` — set only on the walk-start path below
            // — never becomes true, so the refusal that ends the activity is
            // never reached. That is an infinite loop inside a `run_activity`
            // await: the turn never completes and the bot freezes with its PID
            // still alive, which is the one failure the supervisor cannot see.
            //
            // The 300 ms allowance is the same one the give-up check uses:
            // azalea takes a moment to raise `is_calculating_path` after
            // `start_goto`, and without it the gate would open again inside
            // that window.
            let settled = !bot.is_calculating_path()
                && !bot.is_executing_path()
                && (!*started_nav || phase_start.elapsed() > Duration::from_millis(300));
            if settled && place_arrived(snap.pos, target, || sees_from_here(bot, snap, target)) {
                bot.stop_pathfinding();
                // Arriving can invalidate both of Plan's world reads: walking
                // toward a cell is one way to end up standing in it, and the
                // world may have filled it while he walked.
                if let Some(msg) = body_blocks_target(snap, target) {
                    return Some(msg);
                }
                let ts = block_at(bot, target);
                if !ts.is_air() {
                    return Some((
                        format!("target already occupied by {:?}", ts.as_block_kind()),
                        true,
                    ));
                }
                *phase = PlacePhase::Look;
                *phase_start = Instant::now();
                *acted = false;
                return None;
            }
            if !*started_nav {
                start_reach_walk(bot, anchor);
                *started_nav = true;
                *phase_start = Instant::now();
                return None;
            }
            // The pathfinder settled (or ran out the clock) without getting him
            // to a spot that is both close enough and able to see it. Which of
            // the two it failed on is the whole content of the report: standing
            // right next to a cell whose faces the eye cannot find is a sight
            // fact (`no_target`), being nowhere near it is a route fact
            // (`unreachable`, "no route reached it") — and neither is
            // `out_of_reach`, which claimed only that his arm was too short.
            if settled || phase_start.elapsed() > MINE_REACH_TIMEOUT {
                bot.stop_pathfinding();
                let dist = snap.pos.map(|p| p.distance_to(target.center()));
                if dist.is_some_and(|d| d <= PLACE_REACH) {
                    return Some(controls::los_refusal(target).render());
                }
                let out = controls::Outcome::fail_phrased(controls::Cause::Unreachable)
                    .fact("at", controls::pos_json(target));
                return Some(
                    match dist {
                        Some(d) => out.fact("dist_m", d.round() as i64),
                        None => out,
                    }
                    .render(),
                );
            }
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
                // The crosshair never settled on a face bordering the target.
                // "From HERE" is the operative word: an angle that buries every
                // face of the cell in its neighbours is a fact about where he is
                // standing, not about the target, and 78 of these refusals went
                // out to a body that never took a step (episodes to 2026-07-29).
                // Go stand somewhere else and aim once more.
                //
                // Strictly one attempt — `started_nav` is never cleared, so a
                // target that survives the walk gets the refusal rather than a
                // walk/aim cycle.
                //
                // The walk STARTS HERE rather than in `Reach`. From this spot
                // the arrival test very often already passes — he is usually in
                // reach, and `sees_from_here` is true for anything touching his
                // body — so handing `Reach` an un-started walk would have it
                // declare arrival and bounce straight back, forever, with
                // `started_nav` never set. Setting it here is what makes the
                // attempt exactly one.
                if let (false, Some(anchor)) = (*started_nav, *against) {
                    start_reach_walk(bot, anchor);
                    *started_nav = true;
                    *phase = PlacePhase::Reach;
                    *phase_start = Instant::now();
                    *acted = false;
                    return None;
                }
                // The one LOS refusal (C6/C9) — the old prose appended "approach
                // from another side", the exact imperative C-O2 retired
                // everywhere else (residue, re-review 2026-07-27).
                return Some(controls::los_refusal(target).render());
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
                // The click landed and the re-read still shows air: that is
                // `no_effect`, with the item as the fact — the old tail told
                // him what to check (C-O2).
                Some((
                    controls::Outcome::fail_phrased(controls::Cause::NoEffect)
                        .fact("item", display)
                        .render()
                        .0,
                    true,
                ))
            }
        }
        PlacePhase::Pillar => None,
    }
}

/// How far he actually climbed: the feet cell he is in now, against the one the
/// climb started from.
///
/// This replaces a count of non-air cells above the start. That count could not
/// tell a block he had just placed from the rock that was always there, so a
/// pillar attempt inside a capped shaft "verified" the ceiling as six placed
/// layers and reported `{"ok":true,"pillared":6}` — unchanged, byte for byte,
/// for three hours, while `now` never moved and `left` never dropped (live
/// 2026-07-29, 1166 calls). A climb is only a climb if he is higher.
fn pillar_rise(start_foot: Option<BlockPos>, now: Option<BlockPos>) -> u32 {
    match (start_foot, now) {
        (Some(start), Some(now)) => (now.y - start.y).max(0) as u32,
        _ => 0,
    }
}

/// The pillar report, from the two ground truths the body already had in hand:
/// how far he rose, and how many blocks left the inventory. `pillared` is the
/// rise. Clicks that moved him nowhere are `no_effect` — the failure the old
/// report could not express, and therefore the failure the repeated-call
/// breaker never saw.
fn pillar_report(
    display: &str,
    wanted: u32,
    clicked: u32,
    rise: u32,
    now: BlockPos,
    left: i64,
    used: Option<i64>,
) -> (String, bool) {
    if rise == 0 && clicked > 0 {
        let mut out = controls::Outcome::fail_phrased(controls::Cause::NoEffect)
            .fact("item", display)
            .fact("place_clicks", clicked)
            .fact("now", controls::pos_json(now))
            .fact("left", left);
        // Blocks left the inventory but he is no higher: they went somewhere
        // other than under his feet. That is a different thing to know than
        // "nothing happened at all", and both are facts about his own call.
        if let Some(n) = used.filter(|n| *n > 0) {
            out = out.fact("placed_elsewhere", n);
        }
        return out.render();
    }
    let mut out = controls::Outcome::ok()
        .fact("pillared", rise)
        .fact("item", display)
        .fact("now", controls::pos_json(now))
        .fact("left", left);
    if rise < wanted {
        out = out.fact("wanted", wanted);
    }
    if rise != clicked {
        out = out.fact("place_clicks", clicked);
    }
    out.render()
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
    start_foot: &mut Option<BlockPos>,
    start_left: &mut Option<i64>,
    phase_start: &mut Instant,
    acted: &mut bool,
) -> Option<(String, bool)> {
    // The two ground truths, read fresh: where he is, and what he still holds.
    let feet = snap.pos.map(BlockPos::from);
    let report = |placed: u32, left: i64| {
        let now = feet.unwrap_or_default();
        let used = start_left.map(|s| s - left);
        pillar_report(display, wanted, placed, pillar_rise(*start_foot, feet), now, left, used)
    };
    if *placed >= wanted {
        // Let the final placement land before the re-read, then report the
        // rise the body actually made (C7).
        if phase_start.elapsed() < PLACE_SETTLE {
            return None;
        }
        return Some(report(*placed, left_count(snap, display)));
    }
    // Out of the block? Zero placed ⇒ hard error; some placed ⇒ partial success.
    let Some(slot) = hotbar_slot_of(bot, item) else {
        if *placed == 0 {
            return Some((hotbar_miss_msg(snap, display), true));
        }
        if phase_start.elapsed() < PLACE_SETTLE {
            return None;
        }
        return Some(report(*placed, 0));
    };
    if !*acted {
        bot.set_selected_hotbar_slot(slot);
        if start_foot.is_none() {
            *start_foot = feet;
            *start_left = Some(left_count(snap, display));
        }
        // Capture the floor he is standing on NOW, before the jump — this is
        // the cell the click has to land against, and once he is airborne the
        // position no longer names it.
        //
        // Re-read every layer, and never marched forward on the click count:
        // the old code advanced this by one per click whether or not the body
        // had risen, so after a jump that failed to clear (a low ceiling, a
        // capped shaft) every later click aimed at a cell above his own head
        // and the climb tool bricked him in with his own blocks. Re-deriving it
        // from the grounded body cannot do that — if he did not rise, the click
        // lands against the same solid floor and the server refuses it, which
        // is a no-op instead of a lid.
        *base_foot = feet.map(|f| BlockPos::new(f.x, f.y - 1, f.z));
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
    // Breath left (`Snapshot::air`) — the drowning reflex's trigger.
    let mut air: Option<i32> = None;
    // Slow-cadence entity sweep result (animals, dropped items, player intent);
    // populated inside the ecs block by the throttled gate, then folded into the
    // Snapshot on this tick thread. Empty on ticks with no bot position.
    let mut escan = EntityScan::default();
    // True only on ticks where the slow-cadence sweep actually ran: those are
    // the ticks that must pay the entity LOS gate and refresh the cache.
    let mut escan_fresh = false;

    // Self look yaw (self-state, fast path) — anchors the entity sight cone
    // (P15/D-cone) in `observe`.
    let mut self_yaw: Option<f32> = None;
    if let Some(bot_pos) = pos {
        let mut ecs = bot.ecs.write();
        dead = dead || ecs.get::<Dead>(bot.entity).is_some();
        dimension = ecs.get::<WorldName>(bot.entity).map(|w| w.0.path().to_string());
        self_yaw = ecs.get::<LookDirection>(bot.entity).map(|l| l.y_rot());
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
        // AirSupply maxes at 300 and drops one per tick with his head under
        // water. Absent metadata stays `None` (see `Snapshot::air`) and reads
        // as "unknown", never as "empty".
        air = ecs.get::<AirSupply>(bot.entity).map(|a| a.0);
        if air.is_some_and(|a| a < 150) {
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
            // The two optional creeper metadata reads (`SwellDir`/`IsIgnited`)
            // ride the same iteration and are `None` for every other kind —
            // they feed the combat engine's flinch (`combat::flinch_trigger`).
            let mut q = ecs.query_filtered::<(
                Entity,
                &Position,
                &EntityKindComponent,
                &Physics,
                Option<&SwellDir>,
                Option<&IsIgnited>,
            ), (
                With<AbstractMonster>,
                Without<LocalEntity>,
                Without<Dead>,
            )>();
            for (entity, position, kind, physics, swell, ignited) in q.iter(&ecs) {
                let dist = bot_pos.distance_to(**position);
                if dist <= 24.0 {
                    monsters.push(MonsterSnap {
                        entity,
                        kind: kind.0,
                        pos: **position,
                        dist,
                        vel: physics.velocity,
                        swelling: swell.is_some_and(|s| s.0 > 0)
                            || ignited.is_some_and(|i| i.0),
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
    let visible = visible_set(bot, shared, pos);
    let nearby_blocks = nearby_blocks(&visible);
    let horizon = horizon(bot, shared, pos);
    let craftable = craftable_now(bot, shared);
    // Interaction-updated hint (set by the craft furnace path); no passive scan
    // is possible because azalea doesn't sync furnace contents until opened.
    let furnace_ready = shared.furnace_ready.lock().clone();
    // What the crosshair is on. The hit-result is azalea's own, the one
    // `PlacePhase::Look` waits on and every interaction ultimately clicks with —
    // read here so the model can SEE its aim rather than discover it through a
    // failed interaction (CONTROLS_OVERHAUL.md P0). No second ray-cast exists:
    // `focus_from` is pure and takes this hit.
    let focus = pos.and_then(|p| {
        let hit = bot
            .hit_result()
            .ok()
            .and_then(|h| h.as_block_hit_result_if_not_miss().map(|b| b.block_pos));
        crate::controls::focus_from(
            hit,
            hit.map(|h| block_at(bot, h)).unwrap_or(BlockState::AIR),
            crate::visibility::eye(p),
            &visible,
        )
    });

    Snapshot {
        pos,
        health,
        hunger,
        held,
        inventory,
        players,
        monsters,
        nearby_blocks,
        visible,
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
        air,
        hazards,
        focus,
        yaw: self_yaw,
    }
}

/// Progression-relevant outputs probed by the craftable-now sweep, beyond the
/// plank family. Rendered only when actually craftable, so a long probe list
/// costs nothing in the prompt. Grid recipes only (smelting is stateful —
/// fuel, time — and stays interaction-discovered).
const CRAFT_PROBE_FIXED: [ItemKind; 21] = [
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

/// The full probe set: every plank species the recipe table's tag family
/// carries, then the fixed list. The planks used to be three hand-written
/// species (oak/birch/spruce), so a bot in a jungle never saw JunglePlanks in
/// `craftable_now` while holding a stack of jungle logs (C13).
fn craft_probe() -> Vec<ItemKind> {
    let mut v: Vec<ItemKind> = crate::skills::plank_kinds().to_vec();
    v.extend(CRAFT_PROBE_FIXED);
    v
}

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
    for output in craft_probe() {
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
                    // Player terms (P-O5): terrain the eye can't resolve is
                    // haze, never an engine state.
                    .unwrap_or_else(|| "haze".to_string());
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
fn nearby_blocks(visible: &crate::percept::VisibleSet) -> Vec<BlockSnap> {
    let mut found: Vec<(f64, BlockSnap)> = visible
        .blocks
        .iter()
        .filter(|b| b.dist <= NEARBY_RADIUS)
        .map(|b| (b.dist, BlockSnap { pos: b.pos, kind: b.kind }))
        .collect();
    // Priority tier first (ores/stations before common terrain), distance
    // breaks ties within a tier — a torch-lit CraftingTable at N10 must not be
    // bumped off the raised cap by a wall of OakLog at N4.
    found.sort_by(|a, b| notable_tier(a.1.kind).cmp(&notable_tier(b.1.kind)).then(a.0.total_cmp(&b.0)));
    found.truncate(NEARBY_CAP);
    found.into_iter().map(|(_, b)| b).collect()
}

/// Should the cached visibility pass be reused, or is it stale?
///
/// Time alone is not enough. The pre-overhaul sweep answered from a cache keyed
/// only on elapsed time, so after a few blocks of walking the observation
/// described the view from where Emil *had been* while every tool raycast from
/// where he *was* — finding (a) of OBSERVATION_OVERHAUL.md P0. Any real
/// movement invalidates.
fn rescan_due(last_at: Option<Instant>, last_pos: Option<Vec3>, now: Option<Vec3>) -> bool {
    let Some(t) = last_at else { return true };
    if t.elapsed() >= NEARBY_THROTTLE {
        return true;
    }
    match (last_pos, now) {
        (Some(a), Some(b)) => a.distance_to(b) > MOVED_ENOUGH,
        // Gaining or losing a position is itself a change.
        (a, b) => a.is_some() != b.is_some(),
    }
}

/// How far the bot may move before the cached pass is thrown away. Under a
/// block: line of sight past a corner changes within one step.
const MOVED_ENOUGH: f64 = 0.75;

/// THE visibility pass. One per turn (throttled, and invalidated by movement),
/// feeding the renderer, the object grouper and every tool that resolves a
/// target. There is no second sight computation anywhere in the bot.
fn visible_set(bot: &Client, shared: &Shared, pos: Option<Vec3>) -> Arc<crate::percept::VisibleSet> {
    {
        let at = *shared.nearby_scan_at.lock();
        let last = *shared.nearby_scan_pos.lock();
        if !rescan_due(at, last, pos) {
            return shared.visible_cache.lock().clone();
        }
    }
    let Some(bot_pos) = pos else { return shared.visible_cache.lock().clone() };
    let Ok(world) = bot.world() else { return shared.visible_cache.lock().clone() };
    *shared.nearby_scan_at.lock() = Some(Instant::now());
    *shared.nearby_scan_pos.lock() = Some(bot_pos);

    let world = world.read();
    let view = crate::percept::LiveWorld(&world);
    let mut ids = shared.object_ids.lock();
    let set = crate::percept::build(&view, bot_pos, &mut *ids);
    ids.prune(256);
    drop(ids);
    let set = Arc::new(set);
    // Spatial memory: everything that passed the LOS gate is worth
    // remembering — a player doesn't forget the forest when he climbs into
    // a hole (feeds `known_places`).
    shared.note_block_sightings(set.blocks.iter().map(|b| (b.kind, b.pos)));
    *shared.visible_cache.lock() = set.clone();
    *shared.nearby_cache.lock() = nearby_blocks(&set);
    set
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
        // Directly above, directly below — or NEITHER. dy == 0 with no
        // horizontal offset is the cell he is standing in, and calling that
        // "up" is a claim about where a thing is that contradicts the
        // coordinate printed beside it. Live 2026-07-29, sealed in a flooded
        // shaft: `#1 Water (17,8,-1) 1m up` while `pos` was `[17,8,-1]`. He
        // spent a whole reasoning turn trying to reconcile the two, wrote
        // "let me not overthink this", and gave up on the turn.
        s.push_str(match dy.cmp(&0) {
            std::cmp::Ordering::Greater => "up",
            std::cmp::Ordering::Less => "down",
            std::cmp::Ordering::Equal => "here",
        });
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
pub(crate) static NOTABLE_STATES: LazyLock<BlockStates> = LazyLock::new(|| {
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
pub(crate) fn is_station_kind(kind: BlockKind) -> bool {
    STATION_SINGLES.contains(&kind) || blocks::ANVIL.contains(&kind) || blocks::CAMPFIRES.contains(&kind)
}

/// Whether `kind` is a resource worth calling out but not an ore or station.
fn is_resource(kind: BlockKind) -> bool {
    RESOURCE_SINGLES.contains(&kind) || blocks::BEEHIVES.contains(&kind)
}

/// Priority tier for `nearby_blocks` ordering: 0 = ores/stations, 1 = other
/// notable resources, 2 = common terrain (logs, beds, water/lava). Lower
/// sorts first, so with the raised cap a distant ore still beats a nearby log.
pub(crate) fn notable_tier(kind: BlockKind) -> u8 {
    if is_ore(kind) || is_station_kind(kind) {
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
                // A paused run keeps its originating call, so a failure after
                // it resumes still lands on the call that asked for it.
                args: old.queue_args.take().unwrap_or(serde_json::Value::Null),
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
        // Awaited: the outcome IS this call's tool result, so the breaker sees
        // it through the normal path.
        queue_args: None,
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
    args: serde_json::Value,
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
        return Err("the plan is full — 8 actions are already queued");
    }
    q.push_back(crate::types::QueuedBody { kind, tool, label, turn_seq: seq, args });
    Ok(Ack::Queued(q.len() - 1))
}

/// Whether the dig on the current target should be issued this tick: only when
/// nothing is mining AND no start is still in flight. The second half is what
/// makes it a held click — see `DIG_START_GRACE` and the Dig phase.
fn should_start_dig(is_mining: bool, started: Option<Instant>) -> bool {
    !is_mining && !started.is_some_and(|t| t.elapsed() < DIG_START_GRACE)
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

/// Whether the current activity is mid-aim: it has pointed the crosshair at
/// its target (or is holding that aim for the click/draw about to fire off
/// it), so a look from anywhere else before the click lands wrenches it onto
/// the wrong block. Read by the defensive-swing reflex (C19), which used to
/// `look_at` a mob straight through a Place/Use Look phase.
pub fn aiming(shared: &Shared) -> bool {
    let slot = shared.activity.lock();
    match slot.as_ref().map(|r| &r.kind) {
        Some(Activity::PlaceBlock { phase, .. }) => {
            matches!(phase, PlacePhase::Look | PlacePhase::Place | PlacePhase::Pillar)
        }
        Some(Activity::UseItem { phase, .. }) => {
            matches!(phase, UseItemPhase::Look | UseItemPhase::Use)
        }
        Some(Activity::UseBlock { phase, .. }) => matches!(phase, UsePhase::Act),
        Some(Activity::InteractEntity { phase, .. }) => matches!(phase, InteractPhase::Act),
        _ => false,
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
            let _ = done.send(
                controls::Outcome::fail_phrased(controls::Cause::Interrupted)
                    .fact("by", reason)
                    .render(),
            );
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
    use super::{inv_gain, is_adjacent, notable_tier, rescan_due, roman_numeral};
    use super::{drop_tally, got_delta, hunt_kill_report, hunt_lost_report, snap_entity_pos};
    use super::{Duration, Instant, Snapshot, Vec3, ENGAGE_DIST, NEARBY_THROTTLE, REACH_DIST};
    use super::{dig_budget, dig_slowdown, MINE_DIG_CEILING, MINE_DIG_HARD_CAP, MINE_DIG_TIMEOUT};
    use super::{bed_report, hit_report_parts, pillar_report, pillar_rise};
    use super::{aiming, place_arrived, place_entry_phase, Activity, PLACE_REACH};
    use crate::types::{AnimalSnap, MonsterSnap, PlacePhase};
    use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
    use azalea::BlockPos;

    fn s(pairs: &[(&str, i32)]) -> Vec<(String, i32)> {
        pairs.iter().map(|(k, n)| (k.to_string(), *n)).collect()
    }

    /// A dig is a HELD left-click. `is_mining()` only goes true a tick or more
    /// after `start_mining` (azalea raises the component in the next
    /// `GameTick`), so the old bare `!is_mining()` gate re-issued the dig into
    /// that gap and every re-issue restarted the block's destroy progress —
    /// visible as fast tapping instead of one held swing (2026-07-29).
    #[test]
    fn a_dig_is_held_not_tapped() {
        use super::{should_start_dig, DIG_START_GRACE};
        // Nothing in flight and nothing mining: this is the click.
        assert!(should_start_dig(false, None));
        // The click is already down — a start still in flight must NOT be
        // re-issued just because the component has not appeared yet.
        assert!(!should_start_dig(false, Some(Instant::now())));
        // Mining confirmed: nothing to send, the click is being held.
        assert!(!should_start_dig(true, Some(Instant::now())));
        assert!(!should_start_dig(true, None));
        // Past the grace with still no dig: that start was genuinely dropped,
        // and re-issuing is the recovery, not a tap.
        assert!(should_start_dig(false, Instant::now().checked_sub(DIG_START_GRACE * 2)));
        // The window has to outlast the component insert (1+ game ticks at
        // 50ms) by a real margin, and stay far under a block's dig budget.
        assert!(DIG_START_GRACE >= Duration::from_millis(200));
        assert!(DIG_START_GRACE < MINE_DIG_TIMEOUT);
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

    /// The block under your own feet is always within reach, so a mine sweep
    /// must never need the pathfinder to get to it — that is what "dig down"
    /// IS. Reach used to walk first unconditionally, and inside a spruce canopy
    /// that cost the whole sweep cap per target with nothing broken
    /// (bench-20260726-121722: eight leaf sweeps, zero blocks, never left y=80).
    #[test]
    fn the_block_underfoot_is_in_reach_without_pathfinding() {
        let feet = Vec3::new(-54.5, 80.0, -30.5);
        let underfoot = BlockPos::new(-55, 79, -31);
        assert!(
            feet.distance_to(underfoot.center()) <= REACH_DIST,
            "dist {} must be inside reach {REACH_DIST}",
            feet.distance_to(underfoot.center())
        );
        // …as is a block at arm's length beside you, and the one you stand in.
        for bp in [BlockPos::new(-53, 80, -30), BlockPos::new(-55, 80, -31)] {
            assert!(feet.distance_to(bp.center()) <= REACH_DIST, "{bp:?}");
        }
        // A block across the clearing is NOT, and still has to be walked to.
        assert!(feet.distance_to(BlockPos::new(-45, 80, -30).center()) > REACH_DIST);
    }

    /// P0 regression (OBSERVATION_OVERHAUL.md finding (a)): the notable sweep
    /// used to be cached on elapsed time ALONE. Walking a few blocks inside the
    /// throttle window left the observation describing the view from where Emil
    /// had been while the mine planner raycast from where he was — the two
    /// contradicted each other in the same turn.
    #[test]
    fn a_cached_visibility_pass_does_not_survive_movement() {
        let now = Instant::now();
        let here = Vec3::new(10.0, 64.0, 10.0);
        // Standing still inside the throttle: reuse is correct and cheap.
        assert!(!rescan_due(Some(now), Some(here), Some(here)));
        assert!(!rescan_due(Some(now), Some(here), Some(Vec3::new(10.2, 64.0, 10.1))));
        // One step is enough to change what a corner hides.
        assert!(rescan_due(Some(now), Some(here), Some(Vec3::new(11.0, 64.0, 10.0))));
        assert!(rescan_due(Some(now), Some(here), Some(Vec3::new(10.0, 66.0, 10.0))));
        // Gaining or losing a position is a change; so is never having scanned.
        assert!(rescan_due(Some(now), None, Some(here)));
        assert!(rescan_due(Some(now), Some(here), None));
        assert!(rescan_due(None, Some(here), Some(here)));
        // And the plain time bound still applies when standing still.
        let old = now - NEARBY_THROTTLE - Duration::from_millis(1);
        assert!(rescan_due(Some(old), Some(here), Some(here)));
    }

    #[test]
    fn inv_gain_empty_when_nothing_collected() {
        let before = s(&[("Bone", 1)]);
        let after = s(&[("Bone", 1)]);
        assert!(inv_gain(&before, &after).is_empty());
    }

    /// C2: the hunt tracks its target through EVERY snapshot list, so a Cow
    /// (in `animals`) is found and pursued — the monsters-only search never
    /// saw it, no swing ever landed, and 15 s of standing still ended in
    /// "Cow escaped". And "escaped" is a claim about a pursuit: a target the
    /// activity never once saw did not escape.
    #[test]
    fn hunt_tracks_animals_and_villagers_and_escape_requires_a_pursuit() {
        let mut world = azalea::ecs::world::World::new();
        let cow = world.spawn_empty().id();
        let villager = world.spawn_empty().id();
        let zombie = world.spawn_empty().id();
        let gone = world.spawn_empty().id();

        let mut snap = Snapshot::default();
        let cow_pos = Vec3::new(3.0, 64.0, 0.0);
        snap.animals.push(AnimalSnap { entity: cow, kind: EntityKind::Cow, pos: cow_pos, dist: 3.0 });
        snap.villagers.push(AnimalSnap {
            entity: villager,
            kind: EntityKind::Villager,
            pos: Vec3::new(8.0, 64.0, 0.0),
            dist: 8.0,
        });
        snap.monsters.push(MonsterSnap {
            entity: zombie,
            kind: EntityKind::Zombie,
            pos: Vec3::new(10.0, 64.0, 0.0),
            dist: 10.0,
            vel: Vec3::default(),
            swelling: false,
        });

        // The unified lookup finds all three; the absent entity is None.
        assert_eq!(snap_entity_pos(&snap, cow), Some((cow_pos, 3.0)));
        assert_eq!(snap_entity_pos(&snap, villager), Some((Vec3::new(8.0, 64.0, 0.0), 8.0)));
        assert_eq!(snap_entity_pos(&snap, zombie), Some((Vec3::new(10.0, 64.0, 0.0), 10.0)));
        assert_eq!(snap_entity_pos(&snap, gone), None);
        // At 3.0 blocks the cow is inside engage range: the tracked branch
        // swings instead of idling into the lose timeout.
        assert!(3.0 <= ENGAGE_DIST);

        // Lost reports: pursued-and-lost is an escape; never-seen is not. Both
        // are the one `no_target` failure (C6) — the `escaped` fact tells them
        // apart, and only a real pursuit reports swings.
        let (msg, err) = hunt_lost_report("Cow", true, 2);
        assert!(err, "{msg}");
        let v: serde_json::Value = serde_json::from_str(&msg).unwrap();
        assert_eq!(v["cause"], "no_target");
        assert_eq!(v["target"], "Cow");
        assert_eq!(v["escaped"], true);
        assert_eq!(v["swings"], 2);
        let (msg, err) = hunt_lost_report("Cow", false, 0);
        assert!(err, "{msg}");
        let v: serde_json::Value = serde_json::from_str(&msg).unwrap();
        assert_eq!(v["escaped"], false, "never-pursued must not claim escape: {msg}");
        assert!(v.get("swings").is_none(), "no swings claim without a pursuit");

        // The kill completes the story: vanish-in-melee-range reports the
        // kill, with the drop diff when one arrived.
        assert_eq!(hunt_kill_report("Cow", &["2 Beef".to_string()]).0, "killed Cow (got 2 Beef)");
        assert_eq!(hunt_kill_report("Cow", &[]).0, "killed Cow (no drops in reach)");
        assert!(!hunt_kill_report("Cow", &[]).1);
    }

    /// C3: a coordinate/underfoot dig learns its kind from the first block it
    /// reaches, so the "got N" baseline must WAIT for the kind — baselining
    /// the whole inventory and then diffing a per-kind count against it is how
    /// a full-inventory dig-down reported "got -158".
    /// A slow block is slow, not impossible. Bare-handed deepslate is 15s of
    /// real vanilla mining; the flat 20s timeout kept expiring a few seconds
    /// short and returning `wrong_tool_tier`, which stopped the sweep and left
    /// him unable to dig out of a deepslate pocket the game would have let him
    /// dig out of (live 2026-07-27/28, two days in the same hole).
    #[test]
    fn the_dig_budget_comes_from_the_block_not_a_flat_timeout() {
        let deepslate = crate::controls::a_state_of(BlockKind::Deepslate);
        // Bare-handed: 3.0 destroy_time × 100 / 20 = 15s of actual mining, so
        // the budget must comfortably exceed it.
        let barehand = dig_budget(deepslate, None, 1);
        assert!(
            barehand > Duration::from_secs(15),
            "bare-handed deepslate needs more than its own 15s break time, got {barehand:?}"
        );
        assert!(barehand <= MINE_DIG_CEILING, "and still bounded, got {barehand:?}");

        // A harvesting tool is ~3.3× faster, and the floor still applies so
        // quick blocks keep the old generous timeout rather than a tight one.
        let with_pick = dig_budget(deepslate, Some(ItemKind::IronPickaxe), 1);
        assert!(with_pick < barehand, "the right tool must not cost more time");
        assert!(with_pick >= MINE_DIG_TIMEOUT, "the floor holds for fast blocks");

        // Obsidian bare-handed is ~250s — that one really is out of reach, and
        // the ceiling is what says so rather than an accident of timing.
        let obsidian = dig_budget(crate::controls::a_state_of(BlockKind::Obsidian), None, 1);
        assert_eq!(obsidian, MINE_DIG_CEILING, "impractical blocks clamp to the ceiling");

        // Indestructible blocks get no budget at all.
        assert_eq!(
            dig_budget(crate::controls::a_state_of(BlockKind::Bedrock), None, 1),
            Duration::ZERO
        );
    }

    /// The 2026-07-29 strand: submerged, bare-handed, in a flooded stone hole.
    /// Vanilla halves nothing and divides by 5 — the block really does take 5×
    /// longer — so a budget that ignores where he is standing expires early and
    /// the sweep then has to invent a reason. It must not.
    #[test]
    fn the_dig_budget_follows_the_body_underwater() {
        assert_eq!(dig_slowdown(false, true), 1, "dry and grounded is the base case");
        assert_eq!(dig_slowdown(true, true), 5, "eyes in water is vanilla's ÷5");
        assert_eq!(dig_slowdown(false, false), 5, "off the ground is another ÷5");
        assert_eq!(dig_slowdown(true, false), 25, "swimming is both");

        // Andesite is 1.5 destroy_time: 7.5s bare-handed dry, 37.5s submerged.
        // The old flat-ish budget capped out around 20s and cut it short.
        let andesite = crate::controls::a_state_of(BlockKind::Andesite);
        let dry = dig_budget(andesite, None, 1);
        let submerged = dig_budget(andesite, None, dig_slowdown(true, true));
        assert!(
            submerged > Duration::from_secs_f64(37.5),
            "a submerged bare-handed dig needs its real 37.5s, got {submerged:?}"
        );
        assert!(submerged > dry, "the same block underwater cannot get less time");
        assert!(submerged <= MINE_DIG_HARD_CAP, "and is still bounded, got {submerged:?}");

        // Whatever the conditions, one block never holds the body forever.
        let worst = dig_budget(crate::controls::a_state_of(BlockKind::Obsidian), None, 25);
        assert_eq!(worst, MINE_DIG_HARD_CAP, "the hard cap is absolute");
    }

    /// C7, restated after the live strand: `pillared` is the RISE, not a count
    /// of non-air cells. A capped shaft reported `{"ok":true,"pillared":6}`
    /// 1166 times while `now` and `left` never moved.
    #[test]
    fn the_pillar_reports_the_rise_not_the_clicks() {
        let start = BlockPos::new(3, 64, 3);
        assert_eq!(pillar_rise(Some(start), Some(BlockPos::new(3, 67, 3))), 3);
        assert_eq!(pillar_rise(Some(start), Some(start)), 0, "standing still is not climbing");
        // Digging down mid-climb must never read as a climb.
        assert_eq!(pillar_rise(Some(start), Some(BlockPos::new(3, 60, 3))), 0);
        assert_eq!(pillar_rise(None, Some(start)), 0, "no start, no claim");

        // Eight clicks, three blocks of rise: the report says three.
        let (json, err) =
            pillar_report("Cobblestone", 8, 8, 3, BlockPos::new(3, 67, 3), 49, Some(3));
        assert!(!err, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["pillared"], 3);
        assert_eq!(v["place_clicks"], 8);

        // THE STRAND: clicks, no rise. `ok:false` — so the repeated-call
        // breaker can finally see it — and the position/inventory that prove it.
        let (json, err) =
            pillar_report("CobbledDeepslate", 8, 8, 0, BlockPos::new(-24, -60, 2), 91, Some(0));
        assert!(err, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["cause"], "no_effect");
        assert_eq!(v["now"], serde_json::json!([-24, -60, 2]));
        assert_eq!(v["left"], 91);
        assert!(v.get("pillared").is_none(), "a failed climb claims no layers: {json}");

        // Blocks left the inventory and he is no higher: they went somewhere
        // else, which is a different fact than nothing having happened.
        let (json, _) = pillar_report("Cobblestone", 4, 4, 0, BlockPos::new(3, 64, 3), 45, Some(4));
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["placed_elsewhere"], 4);
    }

    /// A placement out of arm's reach WALKS. Targeted placement was the only
    /// block-addressing activity that refused from where it stood — `hit` has
    /// `MinePhase::Reach`, `use`-on-a-block and the chest share
    /// `reach_block_step` — so a cell one step too far came back `out_of_reach`
    /// with the body motionless (2026-07-29).
    #[test]
    fn a_placement_out_of_reach_walks_instead_of_refusing() {
        let target = BlockPos::new(10, 64, 0);
        let far = Vec3::new(0.5, 64.0, 0.5);
        assert!(matches!(place_entry_phase(Some(far), target), PlacePhase::Reach));

        // …and the inverse rule, which is the one that costs blocks when it
        // breaks: a target already inside arm's reach must NOT route through
        // the pathfinder. Walking to what he can already touch is what made the
        // mine sweep break nothing eight rounds running.
        let touching = Vec3::new(9.5, 64.0, 0.5);
        assert!(touching.distance_to(target.center()) <= PLACE_REACH);
        assert!(matches!(place_entry_phase(Some(touching), target), PlacePhase::Look));

        // No position, no walk: an unknown body cannot be said to be too far.
        assert!(matches!(place_entry_phase(None, target), PlacePhase::Look));
    }

    /// The arrival test is reach AND sight, and the second half is what stops a
    /// live-lock: `Look` bounces back into `Reach` when the crosshair will not
    /// settle, so a distance-only arrival test would return him instantly to
    /// the phase that just failed — walk, aim, fail, walk, forever, without a
    /// step being taken.
    #[test]
    fn arrival_needs_sight_not_just_distance() {
        let target = BlockPos::new(10, 64, 0);
        let near = Vec3::new(9.5, 64.0, 0.5);
        let far = Vec3::new(0.5, 64.0, 0.5);

        assert!(place_arrived(Some(near), target, || true), "in reach and visible");
        assert!(
            !place_arrived(Some(near), target, || false),
            "close enough but the eye cannot find it — keep walking, do not bounce to Look"
        );
        assert!(!place_arrived(Some(far), target, || true), "visible from across the room is not arrival");
        assert!(!place_arrived(None, target, || true), "no position, no arrival");

        // The raycast is never paid for while out of range.
        let mut probed = false;
        let _ = place_arrived(Some(far), target, || {
            probed = true;
            true
        });
        assert!(!probed, "distance short-circuits before the raycast");
    }

    /// THE LIVE-LOCK, pinned as a state machine rather than as two predicates.
    ///
    /// `Look` bounces to `Reach` when the crosshair will not settle, and it
    /// bounces from a spot that usually IS in reach and usually DOES pass
    /// `sees_from_here` (true for anything merely touching his body). The first
    /// cut of this feature let `Reach` re-declare arrival on that tick and hand
    /// control back, while `started_nav` — set only on the walk-start path —
    /// stayed false. Look→Reach→Look→Reach forever, inside a `run_activity`
    /// await: the turn never completes and the bot freezes with its PID still
    /// alive, the one failure the supervisor cannot see.
    ///
    /// The model here is deliberately hostile: arrival ALWAYS passes and the
    /// crosshair NEVER settles. A correct machine still has to terminate.
    #[test]
    fn look_and_reach_cannot_ping_pong_forever() {
        // The two flags the real phases share, and the transitions they gate.
        let mut phase = PlacePhase::Look;
        let mut started_nav = false;
        let mut walking = false;
        let mut steps = 0;

        let outcome = loop {
            steps += 1;
            assert!(steps < 50, "no terminal state reached — this is the live-lock");
            match phase {
                // Look: the crosshair never settles, so it always times out.
                PlacePhase::Look => {
                    if !started_nav {
                        // Starts the walk ITSELF, which is the fix.
                        started_nav = true;
                        walking = true;
                        phase = PlacePhase::Reach;
                    } else {
                        break "no_target";
                    }
                }
                PlacePhase::Reach => {
                    let settled = !walking;
                    // Arrival always passes — the hostile half of the model.
                    if settled {
                        phase = PlacePhase::Look;
                    } else {
                        // The walk finishes on the next tick.
                        walking = false;
                    }
                }
                _ => unreachable!(),
            }
        };
        assert_eq!(outcome, "no_target", "one reposition, then the refusal");
        assert!(started_nav, "the reposition must record itself or it repeats");
    }

    /// Walking is not aiming. The defensive-swing reflex holds its crosshair
    /// off an activity that is mid-aim (C19); a body walking into reach has
    /// pointed at nothing yet, and must stay interruptible — otherwise the walk
    /// to a placement is a window in which he cannot defend himself.
    #[test]
    fn the_walk_into_reach_is_not_an_aim() {
        let shared = crate::types::Shared::default();
        for (phase, aims) in [
            (PlacePhase::Plan, false),
            (PlacePhase::Reach, false),
            (PlacePhase::Look, true),
            (PlacePhase::Place, true),
        ] {
            *shared.activity.lock() = Some(crate::types::ActivityRun {
                kind: Activity::PlaceBlock {
                    item: ItemKind::Dirt,
                    display: "Dirt".into(),
                    pillar: false,
                    target: BlockPos::new(0, 64, 0),
                    against: None,
                    wanted: 1,
                    placed: 0,
                    base_foot: None,
                    start_foot: None,
                    start_left: None,
                    sneak: false,
                    phase,
                    phase_start: Instant::now(),
                    acted: false,
                    started_nav: false,
                },
                started: Instant::now(),
                is_movement: false,
                done: None,
                from_queue: None,
                queue_label: None,
                queue_args: None,
            });
            assert_eq!(aiming(&shared), aims);
        }
    }

    /// A swing that broke nothing is a failure, whether or not the sweep had a
    /// name for why. `{"ok":true,"broke":[],"got":0}` is the harness claiming an
    /// effect it did not observe — and it is invisible to the repeat breaker.
    #[test]
    fn a_hit_that_broke_nothing_is_not_ok() {
        let (json, err) = hit_report_parts("Andesite", &[], &[BlockPos::new(-16, 51, 24)], 1, 0, None, 0, None);
        assert!(err, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["cause"], "no_effect");
        assert_eq!(v["got"], 0);
        assert_eq!(v["still_there"], serde_json::json!([[-16, 51, 24]]));

        // One block down out of three still succeeded at what it did.
        let (json, err) =
            hit_report_parts("Stone", &[BlockPos::new(0, 62, 0)], &[BlockPos::new(0, 61, 0)], 3, 1, None, 1, None);
        assert!(!err, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["broke"], serde_json::json!([[0, 62, 0]]));
    }

    /// A CLICK ON A BED IS NOT SLEEPING IN IT. Same shape as the hit above and
    /// the pillar before it: the postcondition is readable (`SleepingPos` on
    /// his own entity), so the report is a read rather than a restatement of
    /// the click.
    ///
    /// Live 2026-07-29: 14 `use{intent:"focus"}` calls on two beds in daylight,
    /// 11 rendering `{"ok":true,"used":"WhiteBed","verified":false}`. The
    /// breaker counts failures, so an `ok:true` loop is invisible to it and he
    /// clicked until a player told him to stop. The refusal names no reason —
    /// daytime, nearby monsters, range and obstruction are vanilla's rules and
    /// his to know, and the clock is already in every observation.
    #[test]
    fn a_bed_click_that_did_not_put_him_to_sleep_is_not_ok() {
        let at = BlockPos::new(-1, 71, -34);

        let (json, err) = bed_report("WhiteBed", at, false);
        assert!(err, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["cause"], "no_effect");
        assert_eq!(v["asleep"], false);
        assert_eq!(v["at"], serde_json::json!([-1, 71, -34]));
        // The harness does not explain vanilla to him.
        for taught in ["night", "day", "monster", "too far", "can only"] {
            assert!(!json.to_lowercase().contains(taught), "explains the rule: {json}");
        }

        // Actually in the bed: a success, and it says what it verified.
        let (json, err) = bed_report("WhiteBed", at, true);
        assert!(!err, "{json}");
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["slept_in"], "WhiteBed");
        assert!(v.get("verified").is_none(), "nothing is unverified here: {json}");
    }

    /// The tag the bed branch keys on is real, dumped from the server jar, and
    /// covers every dyed bed — not a hand-written list that rots (the dump is
    /// the same source `recipes`/`drops` load from).
    #[test]
    fn the_beds_tag_covers_every_bed_in_the_dump() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/block_tags.json");
        let _ = crate::block_tags::init(path); // OnceLock: ok if another test won
        let beds = crate::block_tags::members("beds").expect("the server dump ships a beds tag");
        assert_eq!(beds.len(), 16, "one per dye colour: {beds:?}");
        for k in [BlockKind::WhiteBed, BlockKind::RedBed, BlockKind::LightGrayBed] {
            assert!(crate::block_tags::has("beds", k), "{k:?} is a bed");
        }
        assert!(!crate::block_tags::has("beds", BlockKind::Chest));
    }

    #[test]
    fn dig_got_baseline_waits_for_the_kind_and_never_mixes_counters() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/mc/loot_tables.json");
        let _ = crate::drops::init(path); // OnceLock: ok if another test won
        let full_inv = s(&[("Bread", 64), ("Cobblestone", 64), ("OakLog", 37)]);

        // Tick 1, kind unknown ("" — bare coordinates): NO baseline is taken
        // (the arm's guard requires a non-empty kind), and with no baseline
        // the diff is 0, not inventory-total garbage.
        let kind = "";
        let mut base: Option<i32> = None;
        if base.is_none() && !kind.is_empty() {
            base = Some(drop_tally(&full_inv, kind));
        }
        assert_eq!(base, None);
        assert_eq!(got_delta(drop_tally(&full_inv, kind), base), 0);

        // The kind becomes known from the block face: Stone. The baseline is
        // the PER-KIND tally (stone drops cobblestone), not the 165-item total.
        let kind = "Stone";
        let base = Some(drop_tally(&full_inv, kind));
        assert_eq!(base, Some(64));

        // One block broken, one cobblestone picked up: got = 1. Under the old
        // mixed counters this was 65 − 165 = −100.
        let after = s(&[("Bread", 64), ("Cobblestone", 65), ("OakLog", 37)]);
        assert_eq!(got_delta(drop_tally(&after, kind), base), 1);
        // Unrelated stacks do not leak into the per-kind count.
        let noisy = s(&[("Bread", 64), ("Cobblestone", 65), ("OakLog", 40), ("Stick", 2)]);
        assert_eq!(got_delta(drop_tally(&noisy, kind), base), 1);
    }

    /// A backwards tally clamps to 0 and NEVER panics: it is reachable from a
    /// world event, not only from bookkeeping bugs — a craft-chain consumed
    /// the very item a paused dig had baselined and the old debug_assert took
    /// down the tick thread of the live bot (2026-07-30). Whatever the cause,
    /// "got -7" must not reach the model and the process must not die over it.
    #[test]
    fn a_backwards_got_tally_clamps_to_zero_without_panicking() {
        assert_eq!(got_delta(3, Some(10)), 0);
    }

    /// C8 (D-hitent): `hit` on an entity is a bounded swing, not a pursuit —
    /// beyond reach + ~2 m it refuses with the classified cause, and inside
    /// the bound it stops at exactly the swing count it was asked for.
    #[test]
    fn hit_on_entity_is_bounded_and_stops_at_its_swing_count() {
        use super::{out_of_reach, swings_done, ENTITY_REACH, HIT_ENTITY_BOUND};
        // The bound is the entity reach plus ~2 m of closing steps.
        assert_eq!(HIT_ENTITY_BOUND, ENTITY_REACH + 2.0);
        // 15 m refuses; 3 m is a swing.
        assert!(15.0 > HIT_ENTITY_BOUND && 3.0 <= HIT_ENTITY_BOUND);
        let (json, err) = out_of_reach(15.0, ENTITY_REACH).fact("target", "Cow").render();
        assert!(err);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["cause"], "out_of_reach");
        assert_eq!(v["dist_m"], 15);
        assert_eq!(v["reach_m"], 4.0);
        assert_eq!(v["target"], "Cow");
        // `count` is honored: the counter ends a bounded hit at its count and
        // never ends a hunt (`None`).
        assert!(!swings_done(1, Some(2)));
        assert!(swings_done(2, Some(2)));
        assert!(swings_done(3, Some(2)));
        assert!(!swings_done(500, None));
    }

    /// C9: buried remembered coordinates are invisible to the one sight rule,
    /// and the refusal `hit` gives is byte-identical to `use`'s — both verbs
    /// go through `controls::los_refusal`, so x-ray mining a spot the eye
    /// cannot see is structurally impossible.
    #[test]
    fn x_ray_dig_at_buried_coords_is_refused_with_use_vocabulary() {
        use crate::visibility::{eye, sees_block_with};
        // Solid ground below y=65; the eye stands on it. The remembered ore
        // at y=60 is buried — no ray reaches it.
        let occ = |bp: BlockPos| bp.y < 65;
        let e = eye(Vec3::new(0.5, 65.0, 0.5));
        let buried = BlockPos::new(10, 60, 10);
        assert!(!sees_block_with(occ, e, buried), "buried ore must be invisible");
        // A surface block at the same range IS seen — the gate is sight, not
        // distance.
        assert!(sees_block_with(occ, e, BlockPos::new(10, 64, 10)));
        // The refusal is the one LOS vocabulary, byte-for-byte.
        let (json, err) = crate::controls::los_refusal(buried).render();
        assert!(err);
        assert_eq!(
            json,
            r#"{"ok":false,"at":[10,60,10],"cause":"no_target","note":"not in sight"}"#
        );
        // Both verbs share that constructor: reach_block_step (use/transfer)
        // plus the Mine gates at Reach and Dig (hit).
        let src = include_str!("activity.rs");
        let non_test = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(
            non_test.matches("los_refusal").count() >= 3,
            "hit and use must share the one LOS refusal"
        );
    }

    /// C7: where the client can read the outcome, the result IS the read
    /// (`changed`/`mounted`); where it can't, the click is reported as a click
    /// with `verified:false` — and the speculation prose is gone.
    /// The hand path's witness verdict: block, held (kind, count) AND
    /// durability all unchanged is `no_effect` — the ok:true/verified:false
    /// answer was the pillar-loop lie (a pickaxe "used at" a cell 40+ times
    /// in one drill night, and bare `use{intent:"hand"}` with a pickaxe 20×
    /// live 2026-07-28, invisible to the repeated-call breaker because
    /// ok:true results are). A stack delta alone stays an unverified click:
    /// something left his hand even if the block read missed it.
    #[test]
    fn hand_use_with_all_witnesses_silent_is_no_effect() {
        use super::use_item_report;
        let at = BlockPos::new(3, 78, 13);
        // Nothing changed anywhere, cell named: the fact is "nothing happened".
        let (json, err) = use_item_report("WoodenPickaxe", Some(at), false, false);
        assert!(err);
        assert_eq!(
            json,
            r#"{"ok":false,"used":"WoodenPickaxe","at":[3,78,13],"cause":"no_effect","note":"nothing changed"}"#
        );
        // Stack delta: an arrow fired / a bite taken — a click, unverified.
        let (json, err) = use_item_report("Bow", None, false, true);
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"used":"Bow","verified":false}"#);
        // Block changed: the verified read wins regardless of the stack.
        let (json, err) = use_item_report("BoneMeal", Some(at), true, true);
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"used":"BoneMeal","changed":true,"at":[3,78,13]}"#);
        // Bare use, all witnesses silent: the same verdict — `held`, not
        // `used`, because nothing verifiably left the hand. The old ok:true/
        // verified:false here was the no-target half of the pillar loop.
        let (json, err) = use_item_report("WoodenPickaxe", None, false, false);
        assert!(err);
        assert_eq!(
            json,
            r#"{"ok":false,"held":"WoodenPickaxe","cause":"no_effect","note":"nothing changed"}"#
        );
    }

    /// Durability is the third witness. Flint & steel used on a ground block
    /// creates fire in the cell ADJACENT to the clicked one, so the block
    /// re-read at the target and the held (kind, count) are both unchanged —
    /// under the two-witness verdict that legal use false-failed `no_effect`.
    /// The damage component is the one readable proof the click did something.
    #[test]
    fn a_durability_tick_is_an_effect_witness() {
        use super::held_witness;
        use azalea::inventory::components::Damage;
        use azalea::inventory::{ItemStack, ItemStackData};
        let worn = |amount| {
            held_witness(&ItemStack::from(ItemKind::FlintAndSteel).with_component(Damage { amount }))
        };
        let (before, after) = (worn(3), worn(4));
        // (kind, count) alone calls these equal — that was the hole.
        assert_eq!(before.map(|(k, n, _)| (k, n)), after.map(|(k, n, _)| (k, n)));
        assert_ne!(before, after, "a damage tick must register on the held witness");
        // Count deltas (a pearl thrown, a bite finished) still register.
        assert_ne!(
            held_witness(&ItemStack::Present(ItemStackData::new(ItemKind::EnderPearl, 5))),
            held_witness(&ItemStack::Present(ItemStackData::new(ItemKind::EnderPearl, 4))),
        );
        // An untouched stack is silent — the verdict only flips when every
        // witness is.
        assert_eq!(worn(3), worn(3));
        assert_eq!(held_witness(&ItemStack::Empty), None);
    }

    /// The wait's game-time meter under the three clock regimes. A frozen day
    /// clock (`doDaylightCycle false` anchors rate 0, so `day_time_now`
    /// returns a constant) used to zero every delta forever: `ticks_elapsed`
    /// never grew and `wait{seconds:N}` hung for the whole 720 s wall cap.
    #[test]
    fn a_frozen_day_clock_falls_back_to_wall_equivalent_ticks() {
        use super::{wait_ticks_credit, WAIT_FROZEN_CLOCK_TICKS};
        // A moving clock pays the wrap-aware delta and re-arms the detector.
        let mut still = 5;
        assert_eq!(wait_ticks_credit(Some(100), Some(103), &mut still), 3);
        assert_eq!(still, 0);
        assert_eq!(wait_ticks_credit(Some(23990), Some(10), &mut still), 20); // midnight wrap
        // No clock anchor yet: the 20 tps wall fallback.
        assert_eq!(wait_ticks_credit(None, None, &mut still), 1);
        // A still reading pays nothing while under the frozen threshold
        // (sub-tick rounding jitter must not be billed as wall time)...
        let mut still = 0;
        let mut total = 0;
        for _ in 0..WAIT_FROZEN_CLOCK_TICKS - 1 {
            total += wait_ticks_credit(Some(6000), Some(6000), &mut still);
        }
        assert_eq!(total, 0);
        // ...the crossing rules the clock frozen and credits the detection
        // window in full (seconds:N still completes in ~N wall seconds)...
        assert_eq!(
            wait_ticks_credit(Some(6000), Some(6000), &mut still),
            WAIT_FROZEN_CLOCK_TICKS as u64
        );
        // ...and each body tick after that is one wall-equivalent game tick.
        assert_eq!(wait_ticks_credit(Some(6000), Some(6000), &mut still), 1);
        // A nonzero delta (rate change, /time set) resumes clock accounting
        // and re-arms the detector.
        assert_eq!(wait_ticks_credit(Some(6000), Some(6001), &mut still), 1);
        assert_eq!(still, 0);
        assert_eq!(wait_ticks_credit(Some(6001), Some(6001), &mut still), 0);
    }

    /// Wait baselines date from the wait's FIRST body tick, never the ack.
    /// Captured at enqueue, a wait queued behind a two-minute goto completed
    /// instantly with `ok:true, waited_s:120`, and a chat line that arrived
    /// while it sat queued — already visible in his obs that turn — counted
    /// as the wake for `until:"chat"`; the wait waits for the NEXT line.
    #[test]
    fn wait_baselines_date_from_the_first_body_tick_not_the_ack() {
        use crate::types::{ActivityRun, Shared, WaitUntil};
        use std::sync::atomic::Ordering;
        use std::sync::Arc;

        let ecs = Arc::new(parking_lot::RwLock::new(azalea::ecs::world::World::new()));
        let entity = ecs.write().spawn_empty().id();
        let bot = azalea::Client::new(entity, ecs);
        let shared = Shared::default();
        let snap = Snapshot::default();
        // The wait is enqueued, then a line lands while it is still queued.
        let mut run = ActivityRun {
            kind: Activity::Wait { until: WaitUntil::Chat, state: None },
            started: Instant::now(),
            done: None,
            is_movement: true,
            from_queue: Some(("wait", 1)),
            queue_label: Some("waiting for a reply".into()),
            queue_args: None,
        };
        shared.chat_epoch.fetch_add(1, Ordering::SeqCst);
        // First body tick: the wait STARTS here — the queued-era line is not
        // the wake, and the baselines (epoch, cap, clock) are created now.
        assert!(super::step(&bot, &shared, &snap, &mut run).is_none());
        match &run.kind {
            Activity::Wait { state: Some(st), .. } => {
                assert_eq!(st.chat_epoch_start, shared.chat_epoch.load(Ordering::SeqCst));
                assert!(st.cap_at > Instant::now(), "the wall cap runs from the actual start");
            }
            _ => panic!("the first tick must create the wait state"),
        }
        // A line arriving AFTER the start is the wake, with waited time
        // counted from the start (two body ticks, not the queued minutes).
        shared.chat_epoch.fetch_add(1, Ordering::SeqCst);
        let (msg, is_error) = super::step(&bot, &shared, &snap, &mut run).expect("woke");
        assert!(!is_error);
        assert!(msg.contains(r#""woke":"chat""#), "{msg}");
        assert!(msg.contains(r#""waited_s":0"#), "{msg}");
    }

    #[test]
    fn click_reports_are_verified_or_flagged_never_speculated() {
        use super::{interact_click_report, use_click_report};
        let at = BlockPos::new(1, 64, 2);
        // A stateful block re-read: the report carries the read.
        let (json, err) = use_click_report("OakDoor", Some(at), true);
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"used":"OakDoor","at":[1,64,2],"changed":true}"#);
        // Nothing readable changed: the click is a click.
        let (json, err) = use_click_report("Bell", Some(at), false);
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"used":"Bell","at":[1,64,2],"verified":false}"#);
        // Entity clicks: `mounted` is a proximity read; anything else is a
        // flagged click, with nothing about what it may have fed or tamed.
        assert_eq!(interact_click_report("OakBoat", true).0, r#"{"ok":true,"mounted":"OakBoat"}"#);
        let (json, err) = interact_click_report("Cow", false);
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"clicked":"Cow","verified":false}"#);
        for s in [
            use_click_report("Bell", Some(at), false).0,
            interact_click_report("Cow", false).0,
        ] {
            for tell in ["may", "unconfirmed", "check", "probably"] {
                assert!(!s.contains(tell), "speculation prose in {s:?}");
            }
        }
    }

    /// C7: `drop` reports what verifiably LEFT the inventory (a read of our
    /// own slots); the click count only appears when it disagrees, and clicks
    /// that moved nothing are `no_effect` rather than a hopeful count.
    #[test]
    fn drop_reports_the_inventory_diff_not_the_clicks() {
        use super::drop_report;
        // Diff and clicks agree: no click fact.
        let (json, err) = drop_report("OakPlanks", 5, Some(10), 5);
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"dropped":5,"item":"OakPlanks","left":5}"#);
        // They disagree: the diff is `dropped`, the packets are `drop_clicks`.
        let (json, err) = drop_report("OakPlanks", 5, Some(10), 7);
        assert!(!err);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["dropped"], 3);
        assert_eq!(v["drop_clicks"], 5);
        // Clicks with zero inventory movement: no_effect.
        let (json, err) = drop_report("OakPlanks", 3, Some(4), 4);
        assert!(err);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["cause"], "no_effect");
        assert_eq!(v["drop_clicks"], 3);
        // Owning none in the first place is missing_item, baseline read or not.
        for before in [Some(0), None] {
            let (json, err) = drop_report("Diamond", 0, before, 0);
            assert!(err);
            let v: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(v["cause"], "missing_item");
        }
    }

    /// C7: the pillar reports the MEASURED rise, never the click count. (It
    /// used to report a re-read of the column instead, which could not tell a
    /// block he placed from rock that was already there — see
    /// `the_pillar_reports_the_rise_not_the_clicks`.)
    #[test]
    fn pillar_reports_the_verified_column_not_the_clicks() {
        let now = BlockPos::new(3, 68, 3);
        // Rise and clicks agree.
        let (json, err) = pillar_report("Dirt", 3, 3, 3, now, 1, Some(3));
        assert!(!err);
        assert_eq!(json, r#"{"ok":true,"pillared":3,"item":"Dirt","now":[3,68,3],"left":1}"#);
        // Two clicked, one block of rise: `pillared` is what the body did.
        let (json, err) = pillar_report("Dirt", 3, 2, 1, now, 0, Some(1));
        assert!(!err);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["pillared"], 1);
        assert_eq!(v["place_clicks"], 2);
        assert_eq!(v["wanted"], 3);
        // Clicks that moved him nowhere: no_effect, not "pillared up 2".
        let (json, err) = pillar_report("Dirt", 2, 2, 0, now, 5, Some(0));
        assert!(err);
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["cause"], "no_effect");
        assert_eq!(v["place_clicks"], 2);
    }

    /// C7: a kill's `got` claim needs the engagement baseline. Without one
    /// (the target died without us ever engaging), there is NO claim — the
    /// old start-of-activity baseline attributed mid-pursuit pickups, and a
    /// missing baseline would have claimed the entire inventory.
    #[test]
    fn hunt_drop_claims_require_an_engagement_baseline() {
        use super::hunt_drops;
        let now = s(&[("Beef", 2), ("Bread", 64)]);
        assert!(hunt_drops(None, &now).is_empty());
        let base = s(&[("Bread", 64)]);
        assert_eq!(hunt_drops(Some(&base), &now), vec!["2 Beef".to_string()]);
    }

    /// C15: inventory keys carry render annotations ("[dur 40% LOW]",
    /// enchants), so the `left` count matches on the base name and sums
    /// across stacks — the exact-key lookup counted a damaged pickaxe as 0.
    #[test]
    fn left_count_matches_annotated_inventory_keys() {
        use super::left_count;
        let snap = {
            let mut s = Snapshot::default();
            s.inventory = vec![
                ("WoodenPickaxe [dur 40% LOW]".to_string(), 1),
                ("WoodenPickaxe".to_string(), 1),
                ("Dirt".to_string(), 12),
                ("OakPlanks [Ench#3 II]".to_string(), 4),
            ];
            s
        };
        assert_eq!(left_count(&snap, "WoodenPickaxe"), 2, "damaged + pristine");
        assert_eq!(left_count(&snap, "OakPlanks"), 4);
        assert_eq!(left_count(&snap, "Dirt"), 12);
        assert_eq!(left_count(&snap, "Diamond"), 0);
    }

    /// C13: the craftable-now probe covers EVERY plank species the recipe
    /// table's tag family carries — the hand-written list stopped at
    /// oak/birch/spruce, so a bot holding jungle logs never saw JunglePlanks
    /// listed as craftable.
    #[test]
    fn craft_probe_lists_every_plank_species_from_the_family() {
        use super::craft_probe;
        let probe = craft_probe();
        for p in crate::skills::plank_kinds() {
            assert!(probe.contains(p), "{p:?} missing from the probe");
        }
        // The jungle regression by name, and the fixed tail intact.
        assert!(probe.contains(&ItemKind::JunglePlanks));
        assert!(probe.contains(&ItemKind::CherryPlanks));
        for k in [ItemKind::Stick, ItemKind::CraftingTable, ItemKind::WoodenPickaxe] {
            assert!(probe.contains(&k));
        }
    }

    // C21's "a ping is a look, not a body action" pin lives in skills.rs
    // (ping_run_answers_via_the_probe_and_leaves_the_walk_untouched): it
    // drives the real Ping tool against a slot holding a walk. The old pin
    // here called request_ping directly — a function that never receives
    // Shared — and asserted the slot unchanged: assertions that could not
    // fail, green even if Ping::run reverted to install_action.

    /// C21: a ping before the client knows where it stands never ran — that
    /// is `interrupted` with the missing piece as a fact, not `no_target`
    /// (which claims a search that found nothing) and not a try-again order.
    #[test]
    fn ping_before_position_is_interrupted_not_no_target() {
        let (json, err) = super::ping_not_ready("position").render();
        assert!(err);
        assert_eq!(json, r#"{"ok":false,"awaiting":"position","cause":"interrupted"}"#);
        for tell in ["try again", "no_target", "moment"] {
            assert!(!json.contains(tell), "{tell:?} in {json}");
        }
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
