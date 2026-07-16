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

    // Damage detection → wake the brain.
    {
        let mut last = shared.last_health.lock();
        if snap.health < *last - 0.01 {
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
