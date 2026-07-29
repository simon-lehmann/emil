use std::sync::atomic::Ordering;
use std::time::Duration;

use azalea::ecs::entity::Entity;
use azalea::pathfinder::PathfinderClientExt;
use azalea::pathfinder::goals::XZGoal;
use azalea::{BlockPos, Client, EntityRef, Vec3, WalkDirection};

use crate::activity;
use crate::swim::{self, SwimRun};
use crate::types::{GameEvent, Shared, Snapshot};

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
            // reporting it made both the death event and the death-site pointer
            // point at his own feet (live 2026-07-27: "drowned at (8,70,-2)"
            // while the items were at (18,12,1), and the pointer self-cleared
            // on the next observation). The last position seen with no death in
            // flight is the honest answer, and it is what the drops fell at.
            shared.send(GameEvent::Died { cause, pos: shared.last_alive_pos(), doing });
            // Resolve any in-flight goto/hunt now so the model reacts to the
            // death this turn instead of waiting out the activity's timeout.
            activity::abort(shared, bot, "you died");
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

    // Drowning escape. Runs before the combat reflexes: a swing at a zombie is
    // worth nothing to a corpse, and this one owns the body while it runs.
    if drowning(bot, shared, &snap) {
        return;
    }

    // Defensive swing: any hostile mob in melee range gets hit on cooldown.
    // (Player combat is deliberate — the hunt skill — never a reflex.) The
    // swing `look_at`s its target, so it is suppressed while an activity is
    // mid-aim — it used to wrench the crosshair straight through a Place/Use
    // Look phase — and it reports itself as an event: a silent swing left the
    // model reading combat aftermath it never saw happen (C19).
    if !bot.has_attack_cooldown()
        && let Some((entity, event)) = defensive_swing(&snap, activity::aiming(shared))
    {
        let target = EntityRef::new(bot.clone(), entity);
        let _ = target.look_at();
        target.attack();
        shared.send(event);
    }

    // Low-health retreat: abort the current activity and run from the threat.
    if snap.health < 6.0
        && !shared.interrupt.load(std::sync::atomic::Ordering::Relaxed)
        && let (Some(bot_pos), Some(threat)) = (snap.pos, snap.monsters.iter().find(|m| m.dist < 10.0))
    {
        shared.interrupt.store(true, std::sync::atomic::Ordering::Relaxed);
        activity::abort(shared, bot, "preempted: retreating at low health");
        let dx = bot_pos.x - threat.pos.x;
        let dz = bot_pos.z - threat.pos.z;
        let len = (dx * dx + dz * dz).sqrt().max(0.1);
        let away_x = (bot_pos.x + dx / len * 12.0) as i32;
        let away_z = (bot_pos.z + dz / len * 12.0) as i32;
        bot.start_goto(XZGoal { x: away_x, z: away_z });
        shared.send(GameEvent::Reflex {
            name: "low_health_retreat",
            detail: format!("health {:.1}, fleeing to ~({away_x}, {away_z})", snap.health),
        });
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

    match breath(snap, engaged, shared.swim_reflex() && !cooling) {
        Breath::Idle => return false,
        Breath::Engage => {
            // LOOK BEFORE TAKING THE BODY. An escape with nowhere to swim to
            // is not an escape, and holding the body then does not save him —
            // it stops the one thing that could, which is breaking his way
            // out.
            //
            // Live 2026-07-29, sealed in a flooded shaft: the reflex engaged,
            // aborted the dig ("preempted: out of air"), searched, found
            // nothing, held the body for its full 60 s cap, gave up, waited
            // out the 30 s cooldown and took it again — while a legal
            // underwater bare-handed Stone dig needs ~37.5 s (vanilla's ÷5
            // eyes-in-water, see `dig_slowdown`). The dig could never fit
            // between two escapes, so 7 of his 26 `hit` calls came back
            // `interrupted` and none of them could ever have completed.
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
            activity::abort(shared, bot, "preempted: out of air");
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
    let _ = bot.set_crouching(false);
    *shared.swim.lock() = None;
    shared.swimming.store(false, Ordering::Relaxed);
    shared.interrupt.store(false, Ordering::Relaxed);
    if let Some(detail) = outcome {
        shared.send(GameEvent::Reflex { name: "swim_to_air", detail });
    }
}

/// The defensive-swing decision, pure for tests: the nearest listed hostile
/// inside melee range, plus the event the swing reports. `None` while an
/// activity is mid-aim — the swing's own `look_at` would land the pending
/// click on the wrong block (C19).
fn defensive_swing(snap: &Snapshot, aiming: bool) -> Option<(Entity, GameEvent)> {
    if aiming {
        return None;
    }
    let monster = snap.monsters.iter().find(|m| m.dist < 3.5)?;
    Some((
        monster.entity,
        GameEvent::Reflex {
            name: "defensive_swing",
            detail: format!("swung at the {:?} {:.1}m away", monster.kind, monster.dist),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::{Breath, breath, defensive_swing, worth_taking_the_body};
    use crate::types::{Activity, ActivityRun, GameEvent, MonsterSnap, PlacePhase, Shared, Snapshot};
    use azalea::registry::builtin::EntityKind;
    use azalea::Vec3;

    /// C19: the swing is silent no more and never wrenches a pending aim —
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
        });

        // In reach and not aiming: swing, and say so.
        let (entity, event) = defensive_swing(&snap, false).expect("a swing");
        assert_eq!(entity, zombie);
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
            is_movement: false,
            from_queue: None,
            queue_label: None,
            queue_args: None,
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
    /// search ends in air, and when he is sealed in it does not.
    ///
    /// Live 2026-07-29, in a flooded shaft: engage → abort the dig
    /// ("preempted: out of air") → search → nothing → hold the body 60 s →
    /// give up → 30 s cooldown → engage again. A legal underwater bare-handed
    /// Stone dig takes ~37.5 s (vanilla's ÷5 for eyes-in-water, `dig_slowdown`),
    /// so it could never fit between two escapes: 7 of 26 `hit` calls came back
    /// `interrupted` and none of them could ever have finished. The reflex was
    /// preempting the only action that would have made the escape possible.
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
