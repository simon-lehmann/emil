//! What happens TO his body, reported as events Clef reads under "What
//! happened": death, respawn, damage, and a hostile starting to close in.
//! Nothing here moves the body — Clef is the only driver.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use azalea::Client;
use azalea::ecs::entity::Entity;

use crate::types::{GameEvent, MonsterSnap, Shared, Snapshot};

/// How long a mob may be absent from the monster snapshot before its threat
/// latches re-arm. The per-tick monster list is line-of-sight gated, so a mob
/// pathing behind a tree flickers out for a moment — instant re-arm would
/// re-fire the wake on every flicker; a mob genuinely gone this long and back
/// is a new encounter.
const LATCH_LINGER: Duration = Duration::from_secs(10);

/// Per-mob once-per-encounter latch for the threat onset (a hostile started
/// closing). Keyed by entity id, tick-thread-only (`Shared::threat_watch`).
/// An entry survives snapshot absence for `LATCH_LINGER`, then the encounter
/// is over and its latch re-arms — a mob that leaves and returns, or a fresh
/// mob, is reported again.
#[derive(Default)]
pub struct ThreatWatch {
    /// Mobs already woken for at distance, with when each was last in the snapshot.
    aggro: HashMap<Entity, Instant>,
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
        for map in [&mut self.aggro] {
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

}

/// The threat-onset trigger, pure: every hostile in the monster snapshot that is
/// closing on him and not yet latched. THE THREAT RANGE IS THE SNAPSHOT'S OWN
/// 24-BLOCK RADIUS (`build_snapshot`'s monster query cap): a hostile beyond it
/// is not tracked at all, so "in the snapshot and closing" is the earliest
/// moment the body can know a mob is coming. "Closing" is the observation's
/// own definition (`observe::approach` — radial velocity > 0.05 blocks/tick
/// toward him), the same computation that renders "Zombie S11 closing", so the
/// event and the rendered line can never disagree. The sight cone gates it: a
/// hostile behind his back is not SEEN.
fn aggro_wakes<'a>(
    snap: &'a Snapshot,
    watch: &ThreatWatch,
    fov_gated: bool,
) -> Vec<&'a MonsterSnap> {
    if snap.dead {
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

/// Runs every game tick right after the snapshot is rebuilt.
pub fn tick(_bot: &Client, shared: &Shared) {
    let snap = shared.snapshot.lock().clone();

    // Death/respawn detection. Death is driven by azalea's
    // actual `Event::Death` (raised as `death_signal` by the client handler):
    // the old health≤0 snapshot edge lost the race against AutoRespawnPlugin,
    // which respawns before the 20 Hz tick ever sees health≤0, so real deaths
    // were never reported. Respawn is still edge-detected off the snapshot —
    // once the death has been reported, health/position recovering is the
    // reliable confirmation that AutoRespawnPlugin has put us back in the world.
    {
        use std::sync::atomic::Ordering;
        let died = shared.death_signal.swap(false, Ordering::Relaxed);
        let was_dead = shared.was_dead.load(Ordering::Relaxed);
        if died && !was_dead {
            shared.was_dead.store(true, Ordering::Relaxed);
            let cause = shared.death_cause.lock().take();
            let doing = shared.doing_label();
            // WHERE HE DIED, NOT WHERE HE WOKE UP. By the time this drains,
            // AutoRespawnPlugin has already moved him to the spawn point — the
            // very race documented above — so `snap.pos` names the respawn, and
            // reporting it would make both the death event and the death-site
            // pointer point at his own feet. The last position seen with no
            // death in flight is the honest answer, and it is what the drops
            // fell at.
            shared.send(GameEvent::Died { cause, pos: shared.last_alive_pos(), doing });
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

    // Damage detection. (Not on the death tick — a fatal blow
    // is already reported as a death, not "took damage".)
    {
        let mut last = shared.last_health.lock();
        if !snap.dead && snap.health < *last - 0.01 {
            shared.send(GameEvent::Damaged { health: snap.health });
        }
        *last = snap.health;
    }

    // Threat onset: a hostile starting to come for him is reported while it
    // is still at distance. Once per mob-encounter (`ThreatWatch`).
    {
        let mut watch = shared.threat_watch.lock();
        watch.prune(&snap.monsters);
        if let Some(pos) = snap.pos {
            let onsets: Vec<(Entity, String, String, u32)> =
                aggro_wakes(&snap, &watch, true)
                    .into_iter()
                    .map(|m| {
                        let dx = (m.pos.x - pos.x).round() as i32;
                        let dy = (m.pos.y - pos.y).round() as i32;
                        let dz = (m.pos.z - pos.z).round() as i32;
                        (
                            m.entity,
                            format!("{:?}", m.kind),
                            crate::snapshot::compass(dx, dy, dz),
                            pos.distance_to(m.pos).round() as u32,
                        )
                    })
                    .collect();
            for (entity, what, dir, dist) in onsets {
                watch.latch_aggro(entity);
                shared.send(GameEvent::Threat { what, dir, dist });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ThreatWatch, aggro_wakes};
    use crate::types::{MonsterSnap, Snapshot};
    use azalea::Vec3;
    use azalea::registry::builtin::EntityKind;
    use std::time::Duration;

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
        });
        (snap, zombie)
    }

    /// The threat onset fires once per mob-encounter: the first closing tick
    /// reports it, the latch silences the rest of the approach, and a mob gone
    /// past the linger and back is a new encounter.
    #[test]
    fn aggro_wake_fires_once_per_encounter_and_rearms() {
        let (snap, zombie) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        let mut watch = ThreatWatch::default();
        let hits = aggro_wakes(&snap, &watch, false);
        assert_eq!(hits.len(), 1, "a closing hostile is a threat onset");
        assert_eq!(hits[0].entity, zombie);
        watch.latch_aggro(zombie);
        assert!(aggro_wakes(&snap, &watch, false).is_empty(), "once per encounter, not per tick");
        // Still in the snapshot: the prune refreshes the latch, never clears it.
        watch.prune(&snap.monsters);
        assert!(aggro_wakes(&snap, &watch, false).is_empty());
        // Gone past the linger (zero stands in for the real 10 s): encounter
        // over — the same mob coming back is news again.
        watch.prune_after(&[], Duration::ZERO);
        assert_eq!(
            aggro_wakes(&snap, &watch, false).len(),
            1,
            "a mob that left and returned is a new encounter"
        );
    }

    /// The onset's gates: a mob not coming for him is not a threat onset, a
    /// corpse decides nothing, and under the sight cone a hostile behind his
    /// back is not SEEN.
    #[test]
    fn aggro_wake_needs_a_closing_seen_hostile() {
        let watch = ThreatWatch::default();
        let (leaving, _) = threat_snap(Vec3::new(0.2, 0.0, 0.0));
        assert!(aggro_wakes(&leaving, &watch, false).is_empty(), "leaving is not a threat onset");
        let (still, _) = threat_snap(Vec3::default());
        assert!(aggro_wakes(&still, &watch, false).is_empty(), "standing still is not either");
        let (mut dead, _) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        dead.dead = true;
        assert!(aggro_wakes(&dead, &watch, false).is_empty(), "a corpse decides nothing");
        // The zombie is due east; yaw 90° faces west — behind his back, unseen
        // under the cone. Yaw 270° faces east — seen, reported.
        let (mut cone, _) = threat_snap(Vec3::new(-0.2, 0.0, 0.0));
        cone.yaw = Some(90.0);
        assert!(aggro_wakes(&cone, &watch, true).is_empty(), "behind the back is not seen ");
        cone.yaw = Some(270.0);
        assert_eq!(aggro_wakes(&cone, &watch, true).len(), 1, "facing it: seen, reported");
    }
}
