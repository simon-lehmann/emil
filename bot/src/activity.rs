use std::time::{Duration, Instant};

use azalea::ecs::prelude::*;
use azalea::entity::metadata::{AbstractMonster, Player};
use azalea::entity::{Dead, LocalEntity, Position};
use azalea::pathfinder::goals::RadiusGoal;
use azalea::pathfinder::{PathfinderClientExt, PathfinderOpts};
use azalea::player::GameProfileComponent;
use azalea::{Client, EntityRef};

use crate::types::{Activity, ActivityRun, GameEvent, MonsterSnap, PlayerSnap, Shared, Snapshot};

const ENGAGE_DIST: f64 = 3.2;
const LOSE_AFTER: Duration = Duration::from_secs(15);
const MAX_HUNT: Duration = Duration::from_secs(120);
const RETREAT_HEALTH: f32 = 6.0;

/// Runs on every Event::Tick, on the tick task — the ONLY place that queries
/// the ECS. Rebuilds the world snapshot, then steps the active activity.
pub fn tick(bot: &Client, shared: &Shared) {
    let snap = build_snapshot(bot);
    *shared.snapshot.lock() = snap.clone();

    // Step the current activity, if any. Take it out of the slot while
    // stepping so a finishing activity can't be observed half-done.
    let mut slot = shared.activity.lock();
    let Some(mut run) = slot.take() else { return };

    let interrupted = shared.interrupt.load(std::sync::atomic::Ordering::Relaxed);
    let outcome = if interrupted {
        bot.stop_pathfinding();
        Some(("interrupted by reflex".to_string(), true))
    } else {
        step(bot, shared, &snap, &mut run)
    };

    match outcome {
        Some((msg, is_error)) => {
            // Charge the turn's movement budget with the time this activity ran.
            shared.charge_move_budget(run.started.elapsed());
            if let Some(done) = run.done.take() {
                let _ = done.send((msg, is_error));
            }
            // run is dropped; slot stays empty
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
        Activity::Goto { pos, radius, started_nav, timeout_s } => {
            if run.started.elapsed() > Duration::from_secs(*timeout_s) {
                bot.stop_pathfinding();
                return Some(("goto timed out".to_string(), true));
            }
            if !*started_nav {
                bot.start_goto(RadiusGoal::new(*pos, *radius as f32));
                *started_nav = true;
                return None;
            }
            // give the pathfinder a few ticks to spin up before checking
            if run.started.elapsed() > Duration::from_millis(300)
                && !bot.is_calculating_path()
                && !bot.is_executing_path()
            {
                let arrived = snap
                    .pos
                    .map(|bp| bp.distance_to(*pos) <= *radius + 1.5)
                    .unwrap_or(false);
                return Some(if arrived {
                    ("arrived".to_string(), false)
                } else {
                    ("path ended before reaching the target".to_string(), true)
                });
            }
            None
        }
    }
}

fn build_snapshot(bot: &Client) -> Snapshot {
    let pos = bot.position().ok();
    let health = bot.health().unwrap_or(20.0);
    let mut hunger = 20u32;
    let mut held = None;
    let mut inventory = vec![];
    let mut players = vec![];
    let mut monsters = vec![];
    // health ≤ 0 is how azalea's own `add_dead` system marks an entity dead.
    let mut dead = health <= 0.0;

    if let Some(bot_pos) = pos {
        let mut ecs = bot.ecs.write();
        dead = dead || ecs.get::<Dead>(bot.entity).is_some();
        if let Some(h) = ecs.get::<azalea::local_player::Hunger>(bot.entity) {
            hunger = h.food;
        }
        if let Some(inv) = ecs.get::<azalea::entity::inventory::Inventory>(bot.entity) {
            if let azalea::inventory::ItemStack::Present(d) = inv.held_item() {
                held = Some(format!("{:?} x{}", d.kind, d.count));
            }
            let menu = inv.inventory_menu.as_player();
            let mut counts = std::collections::BTreeMap::<String, i32>::new();
            let slots = menu
                .inventory
                .iter()
                .chain(menu.armor.iter())
                .chain(std::iter::once(&menu.offhand));
            for slot in slots {
                if let azalea::inventory::ItemStack::Present(d) = slot {
                    *counts.entry(format!("{:?}", d.kind)).or_insert(0) += d.count;
                }
            }
            inventory = counts.into_iter().collect();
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
                    });
                }
            }
        }
        {
            let mut q = ecs.query_filtered::<(Entity, &Position), (
                With<AbstractMonster>,
                Without<LocalEntity>,
                Without<Dead>,
            )>();
            for (entity, position) in q.iter(&ecs) {
                let dist = bot_pos.distance_to(**position);
                if dist <= 24.0 {
                    monsters.push(MonsterSnap { entity, pos: **position, dist });
                }
            }
        }
    }
    players.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    monsters.sort_by(|a, b| a.dist.total_cmp(&b.dist));

    Snapshot { pos, health, hunger, held, inventory, players, monsters, dead }
}

/// Install an activity (replacing any current one — its waiter gets an error).
pub fn install(shared: &Shared, kind: Activity) -> tokio::sync::oneshot::Receiver<(String, bool)> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut slot = shared.activity.lock();
    if let Some(mut old) = slot.take() {
        shared.charge_move_budget(old.started.elapsed());
        if let Some(done) = old.done.take() {
            let _ = done.send(("replaced by a new action".to_string(), true));
        }
    }
    *slot = Some(ActivityRun { kind, started: Instant::now(), done: Some(tx) });
    rx
}

/// Used by reflexes: abort the current activity with a reason.
pub fn abort(shared: &Shared, bot: &Client, reason: &str) {
    let mut slot = shared.activity.lock();
    if let Some(mut old) = slot.take() {
        shared.charge_move_budget(old.started.elapsed());
        bot.stop_pathfinding();
        if let Some(done) = old.done.take() {
            let _ = done.send((reason.to_string(), true));
        }
        shared.send(GameEvent::Reflex { name: "activity_aborted", detail: reason.to_string() });
    }
}
