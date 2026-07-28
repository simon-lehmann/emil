use azalea::ecs::entity::Entity;
use azalea::pathfinder::PathfinderClientExt;
use azalea::pathfinder::goals::XZGoal;
use azalea::{Client, EntityRef};

use crate::activity;
use crate::types::{GameEvent, Shared, Snapshot};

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
            // WHERE HE DIED, NOT WHERE HE WOKE UP. By the time this drains,
            // AutoRespawnPlugin has already moved him to the spawn point — the
            // very race documented above — so `snap.pos` names the respawn, and
            // reporting it made both the death event and the death-site pointer
            // point at his own feet (live 2026-07-27: "drowned at (8,70,-2)"
            // while the items were at (18,12,1), and the pointer self-cleared
            // on the next observation). The last position seen with no death in
            // flight is the honest answer, and it is what the drops fell at.
            shared.send(GameEvent::Died { cause, pos: shared.last_alive_pos() });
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
    use super::defensive_swing;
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
                sneak: false,
                phase: PlacePhase::Look,
                phase_start: std::time::Instant::now(),
                acted: false,
            },
            started: std::time::Instant::now(),
            done: None,
            is_movement: false,
            from_queue: None,
            queue_label: None,
        });
        assert!(crate::activity::aiming(&shared));
    }
}
