use azalea::pathfinder::PathfinderClientExt;
use azalea::pathfinder::goals::XZGoal;
use azalea::{Client, EntityRef};

use crate::activity;
use crate::types::{GameEvent, Shared};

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
            shared.send(GameEvent::Died { cause, pos: snap.pos });
            // Resolve any in-flight goto/hunt now so the model reacts to the
            // death this turn instead of waiting out the activity's timeout.
            activity::abort(shared, bot, "you died");
        } else if was_dead && !snap.dead {
            shared.was_dead.store(false, Ordering::Relaxed);
            shared.send(GameEvent::Respawned { pos: snap.pos });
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
    // (Player combat is deliberate — the hunt skill — never a reflex.)
    if !bot.has_attack_cooldown()
        && let Some(monster) = snap.monsters.iter().find(|m| m.dist < 3.5)
    {
        let target = EntityRef::new(bot.clone(), monster.entity);
        let _ = target.look_at();
        target.attack();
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
