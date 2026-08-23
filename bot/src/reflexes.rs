use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use azalea::ecs::entity::Entity;
use azalea::registry::builtin::EntityKind;
use azalea::pathfinder::goals::{RadiusGoal, XZGoal};
use azalea::pathfinder::{ExecutingPath, PathfinderClientExt};
use azalea::{BlockPos, Client, EntityRef, Vec3, WalkDirection};

use crate::activity;
use crate::swim::{self, SwimRun};
use crate::types::{GameEvent, MonsterSnap, Shared, Snapshot};

/// A full breath — vanilla's max `AirSupply`, one point per tick with his head
/// under water, so 300 is 15 seconds.
pub const AIR_MAX: i32 = 300;
/// Take the body with two thirds of the breath gone: ~10 s left, which is the
/// whole budget for finding air and swimming to it. Waiting for the model here
/// does not work — a turn is seconds, and it cannot hold a heading against a
/// current between turns.
const ENGAGE_AIR: i32 = 200;
/// Give it back once the lungs are refilling (out of water it is +4 per tick,
/// so this is about half a second after his head clears).
const RELEASE_AIR: i32 = 290;
/// How often the route is re-searched. Flowing water pushes him off any
/// heading chosen once, and the world keeps loading — a plan is a half-second
/// hypothesis, not a commitment.
const REPLAN: Duration = Duration::from_millis(400);
/// Runaway cap. If he is still under water this long the escape is not working
/// and holding the body hostage helps nobody.
const MAX_ESCAPE: Duration = Duration::from_secs(60);
/// How long the reflex stays out of the way after giving up. The cap would
/// otherwise release the body for one tick and take it straight back.
const GIVEUP_COOLDOWN: Duration = Duration::from_secs(30);
/// How long a mob may be absent from the monster snapshot before its threat
/// latches re-arm. The per-tick monster list is line-of-sight gated, so a mob
/// pathing behind a tree flickers out for a moment — instant re-arm would
/// re-fire the wake on every flicker; a mob genuinely gone this long and back
/// is a new encounter.
const LATCH_LINGER: Duration = Duration::from_secs(10);

/// Per-mob once-per-encounter latches for the two threat wakes: the aggro
/// wake (a hostile started closing) and the
/// first-defensive-swing wake. Keyed by entity id, tick-thread-only
/// (`Shared::threat_watch`). An entry survives snapshot absence for
/// `LATCH_LINGER`, then the encounter is over and its latch re-arms — a mob
/// that leaves and returns, or a fresh mob, wakes the brain again.
#[derive(Default)]
pub struct ThreatWatch {
    /// Mobs already woken for at distance, with when each was last in the snapshot.
    aggro: HashMap<Entity, Instant>,
    /// Mobs whose first defensive swing already woke the brain.
    swung: HashMap<Entity, Instant>,
}

impl ThreatWatch {
    /// Refresh last-seen stamps for mobs still in the snapshot and drop
    /// latches for mobs gone past `LATCH_LINGER`. Called once per tick.
    pub fn prune(&mut self, monsters: &[MonsterSnap]) {
        self.prune_after(monsters, LATCH_LINGER);
    }

    /// The linger is a parameter so tests can end an encounter without
    /// sleeping through the real 10 s.
    fn prune_after(&mut self, monsters: &[MonsterSnap], linger: Duration) {
        for map in [&mut self.aggro, &mut self.swung] {
            map.retain(|e, seen| {
                if monsters.iter().any(|m| m.entity == *e) {
                    *seen = Instant::now();
                    true
                } else {
                    seen.elapsed() < linger
                }
            });
        }
    }

    fn aggro_latched(&self, entity: Entity) -> bool {
        self.aggro.contains_key(&entity)
    }

    /// Latch the aggro wake for this mob: once per encounter, not per tick.
    fn latch_aggro(&mut self, entity: Entity) {
        self.aggro.insert(entity, Instant::now());
    }

    /// True exactly once per encounter: the first defensive swing at this mob.
    fn first_swing(&mut self, entity: Entity) -> bool {
        self.swung.insert(entity, Instant::now()).is_none()
    }
}

/// Creeper keep-out: blast power 3 deals meaningful damage well past arm's
/// reach, and the fuse (~1.5 s) is far below a turn — inside this distance
/// the body backs off on its own.
const CREEPER_KEEP_OUT: f64 = 7.0;
/// Where the creeper backstep aims: comfortably past the keep-out, so one
/// walk clears the trigger instead of re-firing at every turn boundary.
const CREEPER_FLEE_TO: f64 = 12.0;
/// The firing band the cover reflex answers to — vanilla skeletons open fire
/// inside ~15 m.
const SHOOTER_RANGE: f64 = 16.0;
/// Inside this a shooter is the defensive swing's problem, not cover's.
const SHOOTER_MELEE: f64 = 4.0;
/// How far around his feet the cover search looks for a sightline-breaking
/// cell (Chebyshev, ±1 vertically).
const COVER_RADIUS: i32 = 8;
/// The cover search raycasts, so it runs at most this often, never per tick.
const COVER_SEARCH_CD: Duration = Duration::from_millis(700);

/// The creeper-distance rule, pure: the nearest creeper inside the keep-out,
/// if any. Distance alone decides — swelling is never waited for.
fn creeper_too_close(snap: &Snapshot) -> Option<&MonsterSnap> {
    snap.monsters
        .iter()
        .filter(|m| matches!(m.kind, EntityKind::Creeper))
        .filter(|m| m.dist < CREEPER_KEEP_OUT)
        .min_by(|a, b| a.dist.total_cmp(&b.dist))
}

/// The cover trigger, pure: the nearest bow/crossbow shooter in its firing
/// band. The monster list is LOS-gated at capture, so PRESENCE in the
/// snapshot is the clear sightline — which also makes the trigger clear
/// itself the moment standing behind cover actually breaks that line.
fn shooter_in_the_open(snap: &Snapshot) -> Option<&MonsterSnap> {
    snap.monsters
        .iter()
        .filter(|m| {
            matches!(
                m.kind,
                EntityKind::Skeleton | EntityKind::Stray | EntityKind::Bogged | EntityKind::Pillager
            )
        })
        .filter(|m| m.dist > SHOOTER_MELEE && m.dist < SHOOTER_RANGE)
        .min_by(|a, b| a.dist.total_cmp(&b.dist))
}

/// The point `dist` blocks straight away from a threat on the XZ plane —
/// shared by the low-health retreat and the creeper backstep.
fn away_from(pos: Vec3, threat: Vec3, dist: f64) -> (i32, i32) {
    let dx = pos.x - threat.x;
    let dz = pos.z - threat.z;
    let len = (dx * dx + dz * dz).sqrt().max(0.1);
    ((pos.x + dx / len * dist) as i32, (pos.z + dz / len * dist) as i32)
}

/// Nearest standable cell around `feet` the shooter cannot see — where the
/// cover step walks to. `sees` must be the SAME predicate the monster
/// capture gates on (`visibility::sees_entity` from the shooter's eye), so
/// arriving at the returned cell removes the shooter from the snapshot and
/// the trigger clears by itself. Closure-shaped for tests; `None` = the
/// area offers no cover, and what to do about that is not a reflex's call.
fn cover_cell(
    feet: BlockPos,
    sees: impl Fn(Vec3) -> bool,
    standable: impl Fn(BlockPos) -> bool,
) -> Option<BlockPos> {
    let mut cells: Vec<(i32, BlockPos)> = Vec::new();
    for dx in -COVER_RADIUS..=COVER_RADIUS {
        for dz in -COVER_RADIUS..=COVER_RADIUS {
            for dy in -1..=1i32 {
                if dx == 0 && dz == 0 {
                    continue;
                }
                let c = BlockPos::new(feet.x + dx, feet.y + dy, feet.z + dz);
                // Vertical moves cost pathfinding time — weigh them heavier
                // so flat cover wins ties.
                cells.push((dx * dx + dz * dz + dy * dy * 4, c));
            }
        }
    }
    cells.sort_by_key(|(d, _)| *d);
    cells
        .into_iter()
        .map(|(_, c)| c)
        .filter(|c| standable(*c))
        .find(|c| !sees(Vec3::new(c.x as f64 + 0.5, c.y as f64, c.z as f64 + 0.5)))
}

/// The aggro-wake trigger, pure: every hostile in the monster snapshot that is
/// closing on him and not yet latched. THE THREAT RANGE IS THE SNAPSHOT'S OWN
/// 24-BLOCK RADIUS (`build_snapshot`'s monster query cap): a hostile beyond it
/// is not tracked at all, so "in the snapshot and closing" is the earliest
/// moment the body can know a mob is coming. "Closing" is the observation's
/// own definition (`observe::approach` — radial velocity > 0.05 blocks/tick
/// toward him), the same computation that renders "Zombie S11 closing", so the
/// wake and the rendered line can never disagree. Under obs v2 the sight cone
/// gates this exactly as it gates `hostile_mobs` (a hostile behind his back
/// is not SEEN — its arrival at melee still wakes, via the first-swing path,
/// whose look_at turns him to face it). An active engine
/// engagement suppresses every aggro wake: the engine IS the brain's executed
/// decision, not a silence to interrupt.
fn aggro_wakes<'a>(
    snap: &'a Snapshot,
    watch: &ThreatWatch,
    engaged: bool,
    fov_gated: bool,
) -> Vec<&'a MonsterSnap> {
    if engaged || snap.dead {
        return Vec::new();
    }
    let Some(pos) = snap.pos else { return Vec::new() };
    snap.monsters
        .iter()
        .filter(|m| !watch.aggro_latched(m.entity))
        .filter(|m| crate::observe::approach(pos, m.pos, m.vel) == "closing")
        .filter(|m| !fov_gated || crate::observe::in_fov(pos, snap.yaw, m.pos))
        .collect()
}

/// Layer 1: runs every game tick right after the snapshot is rebuilt.
/// Pure code, no model — handles what an LLM is too slow for, and reports
/// what it did as events so the brain can react in character afterwards.
pub fn tick(bot: &Client, shared: &Shared) {
    let snap = shared.snapshot.lock().clone();

    // Death/respawn detection → wake the brain. Death is driven by azalea's
    // actual `Event::Death` (raised as `death_signal` by the client handler):
    // the old health≤0 snapshot edge lost the race against AutoRespawnPlugin,
    // which respawns before the 20 Hz tick ever sees health≤0, so real deaths
    // never reached the brain. Respawn is still edge-detected off the snapshot —
    // once the death has been reported, health/position recovering is the
    // reliable confirmation that AutoRespawnPlugin has put us back in the world.
    {
        use std::sync::atomic::Ordering;
        let died = shared.death_signal.swap(false, Ordering::Relaxed);
        let was_dead = shared.was_dead.load(Ordering::Relaxed);
        if died && !was_dead {
            shared.was_dead.store(true, Ordering::Relaxed);
            let cause = shared.death_cause.lock().take();
            // Read BEFORE the abort below clears the slot: this is the last
            // trace of what he was doing when it happened, and without it the
            // record of a death is a location and nothing else.
            let doing = shared.doing_label();
            // WHERE HE DIED, NOT WHERE HE WOKE UP. By the time this drains,
            // AutoRespawnPlugin has already moved him to the spawn point — the
            // very race documented above — so `snap.pos` names the respawn, and
            // reporting it would make both the death event and the death-site
            // pointer point at his own feet. The last position seen with no
            // death in flight is the honest answer, and it is what the drops
            // fell at.
            shared.send(GameEvent::Died { cause, pos: shared.last_alive_pos(), doing });
            // Resolve any in-flight goto/hunt now so the model reacts to the
            // death this turn instead of waiting out the activity's timeout.
            activity::abort(shared, bot, "you died");
            // Whatever reflex held the body died with him — after the respawn
            // he is neither fleeing nor swimming, and a lingering hold would
            // state a stale fact as a current one. (Read AFTER `doing_label`
            // above, so the death record still names it.)
            shared.clear_reflex_hold();
            // A combat engagement dies with him, quietly — the death event
            // above (whose `doing` was read before this clears the slot) is
            // the honest report. Done here because the death signal races
            // AutoRespawnPlugin: the snapshot may never show `dead`.
            crate::combat::ended_by_death(bot, shared);
        } else if was_dead && !snap.dead {
            shared.was_dead.store(false, Ordering::Relaxed);
            shared.send(GameEvent::Respawned { pos: snap.pos });
        } else if !was_dead && !snap.dead {
            // Alive, nothing in flight: this tick's position is a candidate
            // death site. Deliberately NOT updated on the death or respawn
            // ticks — those both read as the spawn point.
            shared.note_alive_pos(snap.pos);
        }
    }

    // Damage detection → wake the brain. (Not on the death tick — a fatal blow
    // is already reported as a death, not "took damage".)
    {
        let mut last = shared.last_health.lock();
        if !snap.dead && snap.health < *last - 0.01 {
            shared.send(GameEvent::Damaged { health: snap.health });
        }
        *last = snap.health;
    }

    // Aggro is a think trigger: a hostile starting to
    // come for him is a DECISION — engage, retreat, ignore — and decisions are
    // the brain's, so it is woken for a full plan-lane turn while the mob is
    // still at distance instead of the reflex resolving the encounter alone
    // at melee range. Once per mob-encounter (`ThreatWatch`); suppressed while
    // the combat engine fights (the engine is the executed decision). Placed
    // before the drowning escape on purpose — the head can think while the
    // body swims. Neither this wake nor the first-swing one below can stack
    // turns: the channel ping collapses at turn start and the plan-lane flag
    // is a single swap.
    {
        let engaged = crate::combat::engaged(shared);
        let mut watch = shared.threat_watch.lock();
        watch.prune(&snap.monsters);
        if let Some(pos) = snap.pos {
            let onsets: Vec<(Entity, String, String, u32)> =
                aggro_wakes(&snap, &watch, engaged, true)
                    .into_iter()
                    .map(|m| {
                        let dx = (m.pos.x - pos.x).round() as i32;
                        let dy = (m.pos.y - pos.y).round() as i32;
                        let dz = (m.pos.z - pos.z).round() as i32;
                        (
                            m.entity,
                            format!("{:?}", m.kind),
                            crate::activity::compass(dx, dy, dz),
                            pos.distance_to(m.pos).round() as u32,
                        )
                    })
                    .collect();
            for (entity, what, dir, dist) in onsets {
                watch.latch_aggro(entity);
                shared.note_threat_wake();
                shared.send(GameEvent::Threat { what, dir, dist });
            }
        }
    }

    // Drowning escape. Runs before the combat reflexes: a swing at a zombie is
    // worth nothing to a corpse, and this one owns the body while it runs.
    if drowning(bot, shared, &snap) {
        // The escape holds the movement keys: any engagement ends (reported
        // honestly), and a pending engage order is refused rather than left
        // hanging until he can breathe.
        crate::combat::preempted_by_reflex(shared);
        return;
    }

    // The combat engine (EMIL_COMBAT_ENGINE): serves the
    // brain's engage orders and sustains the engagement in flight. Runs after
    // the drowning escape (survival outranks a fight) and before the swing
    // and retreat reflexes below.
    crate::combat::tick(bot, shared, &snap);

    // Creeper distance: inside the keep-out the body backs off on its own,
    // at any health — the fuse is ~1.5 s and a turn is seconds. Suppressed
    // while the engine fights (its flinch owns creeper spacing then); the
    // defensive swing below still lands on one that is already on top of
    // him (knockback resets the fuse).
    if !crate::combat::engaged(shared)
        && !snap.dead
        && !shared.interrupt.load(std::sync::atomic::Ordering::Relaxed)
        && let (Some(bot_pos), Some(creeper)) = (snap.pos, creeper_too_close(&snap))
    {
        shared.interrupt.store(true, std::sync::atomic::Ordering::Relaxed);
        // What the body DOES, not why it is right — "keeping blast distance"
        // taught the blast radius, and this string reaches him through the
        // abort event (skills/harness-not-oracle).
        let reason = "preempted: backing away from the Creeper";
        activity::abort(shared, bot, reason);
        let (away_x, away_z) = away_from(bot_pos, creeper.pos, CREEPER_FLEE_TO);
        shared.note_reflex_hold(
            format!("backing away from the Creeper toward ({away_x}, {away_z})"),
        );
        bot.start_goto(XZGoal { x: away_x, z: away_z });
        shared.send(GameEvent::Reflex {
            name: "creeper_distance",
            detail: format!(
                "Creeper {:.1}m away, backing off to ~({away_x}, {away_z})",
                creeper.dist
            ),
        });
    }

    // Defensive swing: any hostile mob in melee range gets hit on cooldown.
    // (Player combat is deliberate — the hunt skill — never a reflex.) The
    // swing `look_at`s its target, so it is suppressed while an activity is
    // mid-aim, and it reports itself as an event: a silent swing left the
    // model reading combat aftermath it never saw happen. Suppressed
    // while an engagement runs, for the same reason as the aim gate: the
    // engine owns the crosshair and the attack cooldown, and a reflex swing
    // at a bystander would wrench both mid-fight.
    if !crate::combat::engaged(shared)
        && !bot.has_attack_cooldown()
        && let Some((mob, event)) = defensive_swing(&snap, activity::aiming(shared))
    {
        let target = EntityRef::new(bot.clone(), mob.entity);
        let _ = target.look_at();
        target.attack();
        // The reflex is last-ditch defense that also wakes the brain:
        // the defense becomes visible in `body.doing` (`defending_line` — a
        // fight the body is having shows where body work shows), and the FIRST
        // swing of an encounter forces a plan-lane turn — body holds the line,
        // head plans the next move. No engine gate needed here: this whole
        // branch is already suppressed while an engagement runs, and the
        // engine is the executed decision when it does.
        shared.note_defensive_swing(format!("{:?}", mob.kind));
        if shared.threat_watch.lock().first_swing(mob.entity) {
            shared.note_threat_wake();
        }
        shared.send(event);
    }

    // Low-health retreat: abort the current activity and run from the threat.
    if snap.health < 6.0
        && !shared.interrupt.load(std::sync::atomic::Ordering::Relaxed)
        && let (Some(bot_pos), Some(threat)) = (snap.pos, snap.monsters.iter().find(|m| m.dist < 10.0))
    {
        shared.interrupt.store(true, std::sync::atomic::Ordering::Relaxed);
        let reason = "preempted: retreating at low health";
        activity::abort(shared, bot, reason);
        let (away_x, away_z) = away_from(bot_pos, threat.pos, 12.0);
        // The hold's visibility (`Shared::reflex_hold`): calls killed while
        // the flee walk owns the body carry this reason instead of a generic
        // "reflex", and `body.doing` shows the flee itself.
        shared.note_reflex_hold(
            format!("fleeing the {:?} toward ({away_x}, {away_z})", threat.kind),
        );
        bot.start_goto(XZGoal { x: away_x, z: away_z });
        shared.send(GameEvent::Reflex {
            name: "low_health_retreat",
            detail: format!("health {:.1}, fleeing to ~({away_x}, {away_z})", snap.health),
        });
    }

    // Shooter cover: a bow/crossbow mob with a clear line on him gets that
    // line BROKEN — the body steps behind the nearest cell the shooter
    // cannot see. Melee-range shooters stay the defensive swing's; while
    // cover holds, the shooter drops out of the LOS-gated snapshot and the
    // trigger clears itself. Throttled: the cell search raycasts.
    if !crate::combat::engaged(shared)
        && !snap.dead
        && !shared.interrupt.load(std::sync::atomic::Ordering::Relaxed)
        && let (Some(bot_pos), Some(shooter)) = (snap.pos, shooter_in_the_open(&snap))
    {
        let due = {
            let mut at = shared.cover_search_at.lock();
            match *at {
                Some(t) if t.elapsed() < COVER_SEARCH_CD => false,
                _ => {
                    *at = Some(Instant::now());
                    true
                }
            }
        };
        if due && let Ok(world) = bot.world() {
            let world = world.read();
            let shooter_eye = crate::visibility::eye(shooter.pos);
            let air = |bp: BlockPos| {
                world.get_block_state(bp).is_some_and(|s| s.is_air())
            };
            let standable = |c: BlockPos| {
                air(c) && air(c.up(1)) && world.get_block_state(c.down(1)).is_some_and(|s| !s.is_air())
            };
            let sees = |feet: Vec3| crate::visibility::sees_entity(&world, shooter_eye, feet);
            if let Some(cell) = cover_cell(bot_pos.into(), sees, standable) {
                shared.interrupt.store(true, std::sync::atomic::Ordering::Relaxed);
                let kind = format!("{:?}", shooter.kind);
                let reason = "preempted: taking cover from a shooter";
                activity::abort(shared, bot, reason);
                shared.note_reflex_hold(
                    format!("stepping behind cover from the {kind} at ({},{},{})", cell.x, cell.y, cell.z),
                );
                bot.start_goto(RadiusGoal::new(cell.center(), 1.0f32));
                shared.send(GameEvent::Reflex {
                    name: "shooter_cover",
                    detail: format!(
                        "{kind} {:.0}m away with a clear line, moving behind cover at ({},{},{})",
                        shooter.dist, cell.x, cell.y, cell.z
                    ),
                });
            }
        }
    }

    // A retreat hold's WORK ends when its flee walk does: pathfinder idle
    // (arrived, stopped by a death, or out of route) means nothing is fleeing
    // any more, and `body.doing` claiming "fleeing" past that point would be
    // the harness stating a stale fact as a current one (the `defending_line`
    // lesson). But its ATTRIBUTION must outlive the walk: the interrupt
    // window stays open to the turn boundary, and the kills it deals in
    // between still need the holder's name. So: mark ended (stops `doing`
    // rendering), and remove only once the interrupt flag has been cleared by
    // a new turn. The 2 s
    // grace covers the gap between `start_goto` and `ExecutingPath` appearing
    // while the path is still being calculated. The drowning escape never
    // reaches this line while it runs (the early return above), and its hold
    // is cleared by its own `release`.
    {
        let mut hold = shared.reflex_hold.lock();
        if let Some(h) = hold.as_mut() {
            if !h.ended
                && h.started.elapsed() > Duration::from_secs(2)
                && bot.component::<ExecutingPath>().is_err()
            {
                h.ended = true;
            }
            if h.ended && !shared.interrupt.load(Ordering::Relaxed) {
                *hold = None;
            }
        }
    }
}

/// The drowning escape. Returns `true` while it owns the body — the rest of
/// the tick's reflexes are skipped then, and `activity::tick` steps nothing
/// (it reads the same `shared.swimming` flag).
///
/// Why this is a reflex and not a skill: the whole emergency is ten seconds
/// long, a brain turn is seconds, and the escape has to be re-aimed several
/// times a second against the current. Why it does not use `goto`: azalea's
/// pathfinder only ever stands on solid ground and has no vertical swim move,
/// so it cannot ascend through open water at all (see `swim.rs`).
fn drowning(bot: &Client, shared: &Shared, snap: &Snapshot) -> bool {
    let air = snap.air.unwrap_or(AIR_MAX);
    let engaged = shared.swimming.load(Ordering::Relaxed);
    let cooling = shared.swim_gave_up.lock().is_some_and(|t| t.elapsed() < GIVEUP_COOLDOWN);

    match breath(snap, engaged, !cooling) {
        Breath::Idle => return false,
        Breath::Engage => {
            // LOOK BEFORE TAKING THE BODY. An escape with nowhere to swim to
            // is not an escape, and holding the body then does not save him —
            // it stops the one thing that could, which is breaking his way
            // out.
            //
            // The gate is the conclusion, not a timer: the moment he opens a
            // path to air, the search finds it and the reflex engages
            // normally. Until then the cooldown throttles the re-search to
            // one per 30 s and he keeps the body throughout.
            let Some(pos) = snap.pos else { return false };
            let reachable = bot.world().ok().is_some_and(|world| {
                let plan = {
                    let world = world.read();
                    swim::escape(&crate::percept::LiveWorld(&world), BlockPos::from(pos))
                };
                worth_taking_the_body(plan.as_ref())
            });
            if !reachable {
                *shared.swim_gave_up.lock() = Some(std::time::Instant::now());
                shared.send(GameEvent::Reflex {
                    name: "swim_to_air",
                    detail: format!("air {air}/{AIR_MAX}, nowhere to swim to"),
                });
                return false;
            }
            // Take the body: the escape and a walking activity would otherwise
            // fight over the same keys, and the pathfinder would keep steering
            // him along a route that assumes he can breathe.
            shared.swimming.store(true, Ordering::Relaxed);
            shared.interrupt.store(true, Ordering::Relaxed);
            let reason = "preempted: out of air";
            activity::abort(shared, bot, reason);
            // Visibility for the whole escape (it outlives the turn, like the
            // `swimming` flag): calls killed meanwhile carry this reason, and
            // `body.doing` says the body is swimming instead of stalling
            // silently.
            shared.note_reflex_hold("swimming toward air".to_string());
            *shared.swim.lock() = Some(SwimRun::new());
        }
        Breath::Steer => {}
        Breath::Release { surfaced } => {
            // A death is already reported as a death; saying he surfaced when
            // he did not is the one thing this line must never do.
            let outcome = surfaced.then(|| {
                let run = shared.swim.lock();
                let secs = run.as_ref().map_or(0.0, |r| r.started.elapsed().as_secs_f32());
                let at = snap.pos.map(BlockPos::from).unwrap_or_default();
                format!("head above water at ({}, {}, {}) after {secs:.1}s", at.x, at.y, at.z)
            });
            release(bot, shared, outcome);
            return false;
        }
    }

    let Some(pos) = snap.pos else { return true };
    let feet = BlockPos::from(pos);

    // Plan, then steer. Both under the one lock: the run is tick-thread-only.
    let mut slot = shared.swim.lock();
    let Some(run) = slot.as_mut() else {
        drop(slot);
        release(bot, shared, None);
        return false;
    };

    if run.started.elapsed() > MAX_ESCAPE {
        let detail = format!("still under water after {}s, air {air}/{AIR_MAX}", MAX_ESCAPE.as_secs());
        drop(slot);
        *shared.swim_gave_up.lock() = Some(std::time::Instant::now());
        release(bot, shared, Some(detail));
        return false;
    }

    run.advance(feet);
    let stale = run.route.is_empty() || run.planned.elapsed() >= REPLAN;
    if stale && let Ok(world) = bot.world() {
        let plan = {
            let world = world.read();
            swim::escape(&crate::percept::LiveWorld(&world), feet)
        };
        let first_plan = run.target.is_none() && !run.reported_trapped;
        run.install(plan);
        run.advance(feet);
        // One line when the escape starts, and one more if it turns out there
        // is nothing to swim to. Not per replan: this fires at 2.5 Hz.
        let event = match (first_plan, run.trapped, run.reported_trapped) {
            (_, true, false) => {
                run.reported_trapped = true;
                Some(match run.target {
                    Some(t) => format!(
                        "air {air}/{AIR_MAX}, no air within {} blocks — heading for ({}, {}, {})",
                        swim::REACH_H, t.x, t.y, t.z
                    ),
                    None => format!("air {air}/{AIR_MAX}, nowhere to swim to"),
                })
            }
            (true, false, _) => run.target.map(|t| {
                format!("air {air}/{AIR_MAX}, swimming to ({}, {}, {})", t.x, t.y, t.z)
            }),
            _ => None,
        };
        if let Some(detail) = event {
            shared.send(GameEvent::Reflex { name: "swim_to_air", detail });
        }
    }

    let next = run.route.first().copied();
    drop(slot);
    steer(bot, pos, feet, next);
    true
}

/// Is this escape worth preempting him for? Only if it ends in AIR.
///
/// `swim::escape` returns a best effort when it is sealed in — the shallowest
/// cell it could reach, flagged `to_air: false`. Swimming to the shallowest
/// cell of a sealed shaft changes nothing about his breathing, so taking the
/// body for it buys nothing and costs him the dig that would open the shaft.
/// `None` (no room to move at all) is the same answer for the same reason.
fn worth_taking_the_body(plan: Option<&swim::Escape>) -> bool {
    plan.is_some_and(|e| e.to_air)
}

/// What the escape should do this tick.
#[derive(Debug, PartialEq, Eq)]
enum Breath {
    /// Not this reflex's problem.
    Idle,
    /// Take the body.
    Engage,
    /// Already holding it — keep swimming.
    Steer,
    /// Give it back. `surfaced` is false when the escape ended in a death.
    Release { surfaced: bool },
}

/// The trigger, pure for tests. Note what `air: None` means here: metadata
/// that has not arrived yet is a FULL breath, never an empty one — the same
/// rule `Snapshot::air` documents, pinned by a test, because the failure mode
/// is a bot that swims for the surface the instant he spawns.
fn breath(snap: &Snapshot, engaged: bool, enabled: bool) -> Breath {
    let air = snap.air.unwrap_or(AIR_MAX);
    if !engaged {
        if !enabled || snap.dead || snap.pos.is_none() || air > ENGAGE_AIR {
            return Breath::Idle;
        }
        return Breath::Engage;
    }
    if snap.dead {
        return Breath::Release { surfaced: false };
    }
    if air >= RELEASE_AIR {
        return Breath::Release { surfaced: true };
    }
    Breath::Steer
}

/// Hold the body on the next waypoint for one tick.
///
/// Vertical is the JUMP KEY, not the crosshair: azalea's water travel takes its
/// heading from the yaw alone (`azalea_entity::input_vector` ignores pitch), so
/// looking up and walking forward does not rise a single block. `set_jumping`
/// is +0.04 y per tick (vanilla `jump_in_liquid`) and crouch is the same
/// downward; between them they are the only vertical control there is.
fn steer(bot: &Client, pos: Vec3, feet: BlockPos, next: Option<BlockPos>) {
    let Some(target) = next else {
        // Nothing planned this tick (a replan found nothing, or he is standing
        // on the target): keep his head as high as it will go.
        let _ = bot.set_jumping(true);
        let _ = bot.set_crouching(false);
        bot.walk(WalkDirection::None);
        return;
    };
    let _ = bot.set_jumping(target.y >= feet.y);
    let _ = bot.set_crouching(target.y < feet.y);
    let center = target.center();
    let flat = ((center.x - pos.x).powi(2) + (center.z - pos.z).powi(2)).sqrt();
    if flat > 0.4 {
        // Yaw only matters, but aiming the whole head keeps the crosshair and
        // the body pointing at the same place.
        bot.look_at(center);
        bot.walk(WalkDirection::Forward);
    } else {
        // Straight up or straight down: walking forward would just grind him
        // against a wall.
        bot.walk(WalkDirection::None);
    }
}

/// Give the body back. Every key this reflex holds is released here — a jump
/// or a crouch that outlives the escape follows him for the rest of the
/// session (the lesson `set_sneak` learned the hard way).
fn release(bot: &Client, shared: &Shared, outcome: Option<String>) {
    bot.walk(WalkDirection::None);
    let _ = bot.set_jumping(false);
    // Down to the deliberate floor, not to false: a `sneak` the model holds
    // through an emergency is still held when the emergency ends.
    let _ = bot.set_crouching(shared.sneak_held.load(Ordering::Relaxed));
    *shared.swim.lock() = None;
    shared.swimming.store(false, Ordering::Relaxed);
    shared.interrupt.store(false, Ordering::Relaxed);
    shared.clear_reflex_hold();
    if let Some(detail) = outcome {
        shared.send(GameEvent::Reflex { name: "swim_to_air", detail });
    }
}

/// The defensive-swing decision, pure for tests: the nearest listed hostile
/// inside melee range, plus the event the swing reports. `None` while an
/// activity is mid-aim — the swing's own `look_at` would land the pending
/// click on the wrong block. Returns the whole `MonsterSnap` (not just
/// the entity id): the caller records who is being defended against.
fn defensive_swing(snap: &Snapshot, aiming: bool) -> Option<(&MonsterSnap, GameEvent)> {
    if aiming {
        return None;
    }
    let monster = snap.monsters.iter().find(|m| m.dist < 3.5)?;
    Some((
        monster,
        GameEvent::Reflex {
            name: "defensive_swing",
            detail: format!("swung at the {:?} {:.1}m away", monster.kind, monster.dist),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::{Breath, ThreatWatch, aggro_wakes, breath, defensive_swing, worth_taking_the_body};
    use crate::types::{Activity, ActivityRun, GameEvent, MonsterSnap, PlacePhase, Shared, Snapshot};
    use azalea::registry::builtin::EntityKind;
    use azalea::Vec3;
    use std::time::Duration;

    fn mob(kind: EntityKind, dist: f64) -> MonsterSnap {
        MonsterSnap {
            entity: azalea::ecs::entity::Entity::PLACEHOLDER,
            kind,
            pos: Vec3::new(dist, 64.0, 0.0),
            dist,
            vel: Vec3::default(),
            swelling: false,
        }
    }

    /// The creeper-distance rule: distance alone decides, only creepers
    /// count, and the nearest one names the trigger.
    #[test]
    fn a_creeper_inside_the_keep_out_triggers_the_backstep() {
        use super::{creeper_too_close, CREEPER_KEEP_OUT};
        let mut snap = Snapshot::default();
        snap.monsters = vec![
            mob(EntityKind::Zombie, 2.0),                      // melee, not a creeper
            mob(EntityKind::Creeper, CREEPER_KEEP_OUT + 0.1),  // outside: fine
        ];
        assert!(creeper_too_close(&snap).is_none());
        snap.monsters.push(mob(EntityKind::Creeper, 6.5));
        snap.monsters.push(mob(EntityKind::Creeper, 3.0));
        let hit = creeper_too_close(&snap).expect("inside the keep-out");
        assert_eq!(hit.dist, 3.0, "the nearest one names the trigger");
    }

    /// The cover trigger: bow/crossbow kinds only, in the firing band —
    /// melee-range shooters belong to the defensive swing, out-of-range ones
    /// to nobody.
    #[test]
    fn cover_answers_shooters_in_their_firing_band_only() {
        use super::{shooter_in_the_open, SHOOTER_MELEE, SHOOTER_RANGE};
        let mut snap = Snapshot::default();
        snap.monsters = vec![
            mob(EntityKind::Zombie, 10.0),                    // wrong kind
            mob(EntityKind::Skeleton, SHOOTER_MELEE - 0.5),   // the swing's problem
            mob(EntityKind::Skeleton, SHOOTER_RANGE + 1.0),   // out of its range
        ];
        assert!(shooter_in_the_open(&snap).is_none());
        snap.monsters.push(mob(EntityKind::Pillager, 12.0));
        snap.monsters.push(mob(EntityKind::Skeleton, 9.0));
        let hit = shooter_in_the_open(&snap).expect("a shooter with a line on him");
        assert_eq!(hit.dist, 9.0, "the nearest shooter names the trigger");
    }

    /// The cover cell: nearest standable cell the shooter cannot see; no
    /// hidden standable cell → None (what to do then is not a reflex's call).
    #[test]
    fn cover_cell_walks_to_the_nearest_hidden_standable_cell() {
        use super::cover_cell;
        use azalea::BlockPos;
        let feet = BlockPos::new(0, 64, 0);
        // Standable everywhere at his own level; the shooter sees every cell
        // with x >= -2 (a wall west of him hides the rest).
        let standable = |c: BlockPos| c.y == 64;
        let sees = |p: Vec3| p.x >= -2.0;
        let cell = cover_cell(feet, sees, standable).expect("the wall offers cover");
        assert_eq!(cell.y, 64, "standable rule respected");
        assert!((cell.x as f64) < -2.5, "the cell is genuinely hidden: {cell:?}");
        assert_eq!(cell, BlockPos::new(-3, 64, 0), "nearest hidden cell wins");
        // Everything visible → no cover to take.
        assert!(cover_cell(feet, |_| true, standable).is_none());
        // Nothing standable → no cover to take.
        assert!(cover_cell(feet, sees, |_| false).is_none());
    }

    /// The shared flee projection: straight away from the threat on XZ.
    #[test]
    fn away_from_projects_straight_out_of_the_threat() {
        use super::away_from;
        let (x, z) = away_from(Vec3::new(0.0, 64.0, 0.0), Vec3::new(-10.0, 64.0, 0.0), 12.0);
        assert_eq!((x, z), (12, 0), "east of a western threat");
        let (x, z) = away_from(Vec3::new(5.0, 64.0, 5.0), Vec3::new(5.0, 64.0, 15.0), 10.0);
        assert_eq!((x, z), (5, -5), "north of a southern threat");
    }

    /// A snapshot with him at the origin and one zombie 12 m due east (+X),

    /// moving with `vel` — `(-0.2, 0, 0)` walks it straight at him.
    fn threat_snap(vel: Vec3) -> (Snapshot, azalea::ecs::entity::Entity) {
        let mut world = azalea::ecs::world::World::new();
        let zombie = world.spawn_empty().id();
        let mut snap = Snapshot { pos: Some(Vec3::new(0.0, 64.0, 0.0)), ..Default::default() };
        snap.monsters.push(MonsterSnap {
            entity: zombie,
            kind: EntityKind::Zombie,
            pos: Vec3::new(12.0, 64.0, 0.0),
            dist: 12.0,
            vel,
            swelling: false,
        });
        (snap, zombie)
    }

    /// Aggro is a think trigger, once per mob-encounter: the
    /// first closing tick wakes, the latch silences the rest of the approach,
    /// and a mob gone past the linger and back is a new encounter that wakes
    /// again.
    #[test]
    fn aggro_wake_fires_once_per_encounter_and_rearms() {
        let (snap, zombie) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        let mut watch = ThreatWatch::default();
        let hits = aggro_wakes(&snap, &watch, false, false);
        assert_eq!(hits.len(), 1, "a closing hostile wakes the brain");
        assert_eq!(hits[0].entity, zombie);
        watch.latch_aggro(zombie);
        assert!(aggro_wakes(&snap, &watch, false, false).is_empty(), "once per encounter, not per tick");
        // Still in the snapshot: the prune refreshes the latch, never clears it.
        watch.prune(&snap.monsters);
        assert!(aggro_wakes(&snap, &watch, false, false).is_empty());
        // Gone past the linger (zero stands in for the real 10 s): encounter
        // over — the same mob coming back is news again.
        watch.prune_after(&[], Duration::ZERO);
        assert_eq!(
            aggro_wakes(&snap, &watch, false, false).len(),
            1,
            "a mob that left and returned is a new encounter"
        );
    }

    /// The wake's gates: an active engine engagement suppresses it (the engine
    /// IS the executed decision), a mob not coming for him is not a threat
    /// onset, a corpse decides nothing, and under the v2 sight cone a hostile
    /// behind his back is not SEEN (its melee arrival wakes via the
    /// first-swing path instead).
    #[test]
    fn aggro_wake_is_suppressed_by_engagement_and_needs_a_closing_seen_hostile() {
        let watch = ThreatWatch::default();
        let (closing, _) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        assert!(aggro_wakes(&closing, &watch, true, false).is_empty(), "engine engaged: no wake");
        let (leaving, _) = threat_snap(Vec3::new(0.2, 0.0, 0.0));
        assert!(aggro_wakes(&leaving, &watch, false, false).is_empty(), "leaving is not a threat onset");
        let (still, _) = threat_snap(Vec3::default());
        assert!(aggro_wakes(&still, &watch, false, false).is_empty(), "standing still is not either");
        let (mut dead, _) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        dead.dead = true;
        assert!(aggro_wakes(&dead, &watch, false, false).is_empty(), "a corpse decides nothing");
        // The zombie is due east; yaw 90° faces west — behind his back, unseen
        // under the cone. Yaw 270° faces east — seen, wake.
        let (mut cone, _) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        cone.yaw = Some(90.0);
        assert!(aggro_wakes(&cone, &watch, false, true).is_empty(), "behind the back is not seen (v2)");
        cone.yaw = Some(270.0);
        assert_eq!(aggro_wakes(&cone, &watch, false, true).len(), 1, "facing it: seen, wake");
    }

    /// The reflex-wake latch: the FIRST defensive swing of an encounter wakes
    /// the brain, the rest of the fight doesn't re-fire it, and — same rule as
    /// the aggro latch — a mob gone past the linger and back starts a new
    /// encounter.
    #[test]
    fn the_first_defensive_swing_of_an_encounter_wakes_once() {
        let (snap, zombie) = threat_snap(Vec3::default());
        let mut watch = ThreatWatch::default();
        assert!(watch.first_swing(zombie), "first swing wakes");
        assert!(!watch.first_swing(zombie), "the rest of the fight does not");
        // Present in the snapshot: prune keeps the latch.
        watch.prune_after(&snap.monsters, Duration::ZERO);
        assert!(!watch.first_swing(zombie));
        // Gone past the linger: re-armed.
        watch.prune_after(&[], Duration::ZERO);
        assert!(watch.first_swing(zombie), "a mob gone and back is a new encounter");
    }

    /// The swing is silent no more and never wrenches a pending aim —
    /// mid-aim it does not fire at all, and when it fires it carries the
    /// `Reflex` event the model reads next turn.
    #[test]
    fn defensive_swing_waits_out_aim_phases_and_reports_itself() {
        let mut world = azalea::ecs::world::World::new();
        let zombie = world.spawn_empty().id();
        let mut snap = Snapshot::default();
        snap.monsters.push(MonsterSnap {
            entity: zombie,
            kind: EntityKind::Zombie,
            pos: Vec3::new(2.0, 64.0, 0.0),
            dist: 2.0,
            vel: Vec3::default(),
            swelling: false,
        });

        // In reach and not aiming: swing, and say so.
        let (mob, event) = defensive_swing(&snap, false).expect("a swing");
        assert_eq!(mob.entity, zombie);
        match event {
            GameEvent::Reflex { name, detail } => {
                assert_eq!(name, "defensive_swing");
                assert!(detail.contains("Zombie"), "{detail}");
            }
            other => panic!("wrong event: {other:?}"),
        }
        // Mid-aim: no swing, no crosshair wrench.
        assert!(defensive_swing(&snap, true).is_none());
        // Out of melee range: nothing.
        snap.monsters[0].dist = 5.0;
        assert!(defensive_swing(&snap, false).is_none());

        // …and the aim gate itself reads the activity slot: a PlaceBlock in
        // its Look phase is aiming, an empty slot is not.
        let shared = Shared::default();
        assert!(!crate::activity::aiming(&shared));
        *shared.activity.lock() = Some(ActivityRun {
            kind: Activity::PlaceBlock {
                item: azalea::registry::builtin::ItemKind::Dirt,
                display: "Dirt".into(),
                pillar: false,
                target: azalea::BlockPos::new(0, 64, 0),
                against: None,
                wanted: 1,
                placed: 0,
                base_foot: None,
                start_foot: None,
                start_left: None,
                sneak: false,
                phase: PlacePhase::Look,
                phase_start: std::time::Instant::now(),
                acted: false,
                started_nav: false,
            },
            started: std::time::Instant::now(),
            done: None,
            from_queue: None,
            queue_label: None,
            queue_args: None,
            start_pos: None,
        });
        assert!(crate::activity::aiming(&shared));
    }

    fn swimming_snap(air: Option<i32>) -> Snapshot {
        Snapshot { air, pos: Some(Vec3::new(0.5, 62.0, 0.5)), ..Snapshot::default() }
    }

    /// THE ONE THAT MUST NOT REGRESS: a `Snapshot` with no air metadata yet is
    /// a full breath. `air` is an `Option` for exactly this reason — a numeric
    /// default would be 0, and every fresh snapshot would read as drowning.
    #[test]
    fn unknown_air_is_a_full_breath_not_an_empty_one() {
        assert_eq!(breath(&Snapshot::default(), false, true), Breath::Idle);
        assert_eq!(breath(&swimming_snap(None), false, true), Breath::Idle);
        // And the default Snapshot has no position either, which is its own
        // reason not to engage.
        assert_eq!(breath(&Snapshot { air: Some(10), ..Snapshot::default() }, false, true), Breath::Idle);
    }

    /// THE LIVE-LOCK. `breath` says "engage" purely from the air gauge; that is
    /// the trigger, not the decision. Taking the body is only worth it if the
    /// search ends in air, and when he is sealed in it does not — otherwise
    /// the reflex preempts the only action that would have made the escape
    /// possible.
    ///
    /// The gate is the search's own conclusion rather than a timer, so it
    /// re-arms by itself the moment he breaks through to air.
    #[test]
    fn a_sealed_in_escape_is_not_worth_taking_the_body_for() {
        use crate::percept::fake::FakeWorld;
        use azalea::registry::builtin::BlockKind as K;
        use azalea::BlockPos;

        // Water in a solid box, open to the sky. Walls and floor matter: an
        // unset cell in FakeWorld is air, so without them the "sealed" case
        // below just swims out sideways.
        let pool = || {
            let mut w = FakeWorld::new();
            for x in -4..=4 {
                for z in -4..=4 {
                    w.set(BlockPos::new(x, 59, z), K::Stone);
                    for y in 60..=72 {
                        if x.abs() > 3 || z.abs() > 3 {
                            w.set(BlockPos::new(x, y, z), K::Stone);
                        } else if y <= 70 {
                            w.set(BlockPos::new(x, y, z), K::Water);
                        }
                    }
                }
            }
            w
        };
        // A pool open to the sky: the search reaches air, so the reflex should
        // preempt him — that is the case it exists for.
        let plan = crate::swim::escape(&pool(), BlockPos::new(0, 61, 0));
        assert!(worth_taking_the_body(plan.as_ref()), "reachable air: take the body {plan:?}");

        // The same pool with a stone lid. The search still returns a best
        // effort — the shallowest cell it can reach — but it is not air, and
        // swimming to it changes nothing about his breathing.
        let mut sealed = pool();
        for x in -3..=3 {
            for z in -3..=3 {
                sealed.set(BlockPos::new(x, 71, z), K::Stone);
            }
        }
        let plan = crate::swim::escape(&sealed, BlockPos::new(0, 61, 0));
        assert!(plan.is_some(), "the search still reports a best effort");
        assert!(!worth_taking_the_body(plan.as_ref()), "sealed in: leave him the body {plan:?}");

        // Entombed with no room at all is the same answer for the same reason.
        assert!(!worth_taking_the_body(None));
    }

    /// The trigger and the hysteresis: it takes the body with two thirds of the
    /// breath gone and gives it back once the lungs are refilling — never on
    /// the same reading, or it would flap at 20 Hz.
    #[test]
    fn the_escape_engages_low_and_releases_high() {
        assert_eq!(breath(&swimming_snap(Some(201)), false, true), Breath::Idle);
        assert_eq!(breath(&swimming_snap(Some(200)), false, true), Breath::Engage);
        // Once engaged, that same 200 keeps it swimming rather than releasing.
        assert_eq!(breath(&swimming_snap(Some(200)), true, true), Breath::Steer);
        assert_eq!(breath(&swimming_snap(Some(289)), true, true), Breath::Steer);
        assert_eq!(
            breath(&swimming_snap(Some(290)), true, true),
            Breath::Release { surfaced: true }
        );
        // Disabled (EMIL_SWIM_REFLEX=0): never takes the body.
        assert_eq!(breath(&swimming_snap(Some(10)), false, false), Breath::Idle);
    }

    /// Drowned mid-escape: the body goes back, and the release says nothing
    /// about surfacing (the death event is the honest report).
    #[test]
    fn a_death_mid_escape_releases_without_claiming_he_surfaced() {
        let snap = Snapshot { dead: true, ..swimming_snap(Some(0)) };
        assert_eq!(breath(&snap, true, true), Breath::Release { surfaced: false });
        // And a corpse is never a reason to start one.
        assert_eq!(breath(&snap, false, true), Breath::Idle);
    }

    /// The current pushes him along the route faster than he steers it: the
    /// waypoints he has already passed go with the one he is standing in, so
    /// he never turns around to touch a cell he has drifted past.
    #[test]
    fn drifting_past_waypoints_drops_them_all() {
        let mut run = crate::swim::SwimRun::new();
        run.install(Some(crate::swim::Escape {
            route: (63..=67).map(|y| azalea::BlockPos::new(0, y, 0)).collect(),
            to_air: true,
        }));
        assert_eq!(run.target, Some(azalea::BlockPos::new(0, 67, 0)));
        // Swept two cells up in one tick.
        run.advance(azalea::BlockPos::new(0, 65, 0));
        assert_eq!(run.route, vec![azalea::BlockPos::new(0, 66, 0), azalea::BlockPos::new(0, 67, 0)]);
        // A cell that is not on the route at all (pushed sideways) leaves it
        // intact — the replan is what fixes that, not the drain.
        run.advance(azalea::BlockPos::new(3, 66, 1));
        assert_eq!(run.route.len(), 2);
        // No route at all reads as trapped, with nothing to name.
        run.install(None);
        assert!(run.trapped && run.target.is_none() && run.route.is_empty());
    }
}
