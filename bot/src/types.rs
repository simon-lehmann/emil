use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use azalea::Vec3;
use azalea::ecs::entity::Entity;
use parking_lot::Mutex;
use tokio::sync::{mpsc, oneshot};

/// Events that wake the brain. The brain drains all pending events per
/// decision, so bursts collapse into one observation.
#[derive(Debug, Clone)]
pub enum GameEvent {
    Spawned,
    Chat { sender: String, content: String },
    /// A reflex preempted the current skill (name, human detail).
    Reflex { name: &'static str, detail: String },
    /// We took damage (new health value).
    Damaged { health: f32 },
    /// We died — the most important event in the NPC's life. `cause` is the
    /// vanilla death message if we parsed one; `pos` is where we fell.
    Died { cause: Option<String>, pos: Option<Vec3> },
    /// We respawned (auto-respawn is handled by azalea's AutoRespawnPlugin);
    /// `pos` is the new spawn position.
    Respawned { pos: Option<Vec3> },
}

/// Shared between the azalea event handler (sync-ish, per-tick) and the brain
/// task. Azalea clones State per event, so everything is Arc'd.
#[derive(Clone, Default)]
pub struct Shared {
    /// Brain wake-up channel; set once the brain task is spawned.
    pub tx: Arc<Mutex<Option<mpsc::UnboundedSender<GameEvent>>>>,
    /// Set by reflexes to preempt the currently running skill.
    pub interrupt: Arc<AtomicBool>,
    /// Health at the previous tick, for damage detection.
    pub last_health: Arc<Mutex<f32>>,
    /// Ensures the brain task is only spawned once across respawns.
    pub brain_started: Arc<AtomicBool>,
    /// True while events are queued that the brain hasn't seen yet — lets
    /// idle skills (wait) end early instead of sleeping through a chat.
    pub event_pending: Arc<AtomicBool>,
    /// Rolling log of recent chat lines (for the observation).
    pub recent_chat: Arc<Mutex<Vec<String>>>,
    /// Player names we've seen die since the last hunt checked — the reliable
    /// kill signal (death despawns the entity, so proximity alone can't tell a
    /// kill from an escape). Read via `take_deaths`.
    pub deaths: Arc<Mutex<Vec<String>>>,
    /// World snapshot, rebuilt on the tick thread. The brain and skills read
    /// this instead of querying the ECS — cross-task ECS locking deadlocks
    /// the client (learned the hard way).
    pub snapshot: Arc<Mutex<Snapshot>>,
    /// The currently executing tick-driven activity, if any.
    pub activity: Arc<Mutex<Option<ActivityRun>>>,
    /// Prevents overlapping tick bodies (handlers are spawned per event).
    pub tick_gate: Arc<Mutex<()>>,
    /// True while we were dead on the previous tick — edge-detects the
    /// death/respawn transitions on the tick thread (snapshot only).
    pub was_dead: Arc<AtomicBool>,
    /// Our own vanilla death message, stashed by the chat handler so the tick
    /// thread can attach it as the cause when it sees us die.
    pub death_cause: Arc<Mutex<Option<String>>>,
    /// Distance-scaled `goto` timeout ceiling, in seconds (EMIL_GOTO_TIMEOUT_CAP_S).
    /// Set once at startup; 0 until then.
    pub goto_cap_s: Arc<AtomicU64>,
    /// Per-turn movement-time budget, in milliseconds: total (reset target) and
    /// remaining. Charged on the tick thread as movement activities run, reset
    /// by the brain at the top of each turn. Caps how long one turn can spend
    /// walking so chat replies don't lag behind minutes of pathfinding.
    pub move_budget_total_ms: Arc<AtomicU64>,
    pub move_budget_remaining_ms: Arc<AtomicU64>,
}

/// Cheap copy of everything the brain/skills need to know about the world.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub pos: Option<Vec3>,
    pub health: f32,
    /// Food bar, 0..=20.
    pub hunger: u32,
    /// Currently held (hotbar-selected) item, e.g. "IronSword x1".
    pub held: Option<String>,
    /// Aggregated inventory contents (armor + main + offhand): (item, count).
    pub inventory: Vec<(String, i32)>,
    pub players: Vec<PlayerSnap>,
    pub monsters: Vec<MonsterSnap>,
    /// Whether we are currently dead (health ≤ 0 / azalea's `Dead` marker).
    pub dead: bool,
}

#[derive(Debug, Clone)]
pub struct PlayerSnap {
    pub name: String,
    pub entity: Entity,
    pub pos: Vec3,
    pub dist: f64,
    pub alive: bool,
}

#[derive(Debug, Clone)]
pub struct MonsterSnap {
    pub entity: Entity,
    pub pos: Vec3,
    pub dist: f64,
}

/// A long-running skill executed by the tick layer. The brain-side skill
/// installs one and awaits `done`; the tick handler steps it 20×/s and
/// resolves `done` with (message, is_error).
pub struct ActivityRun {
    pub kind: Activity,
    pub started: Instant,
    pub done: Option<oneshot::Sender<(String, bool)>>,
}

pub enum Activity {
    Hunt {
        target: String,
        last_seen: Instant,
        last_goto: Option<Instant>,
        swings: u32,
    },
    Goto {
        pos: Vec3,
        radius: f64,
        /// Whether we've told the pathfinder yet (set on first step).
        started_nav: bool,
        timeout_s: u64,
    },
}

impl Shared {
    pub fn send(&self, ev: GameEvent) {
        if let Some(tx) = self.tx.lock().as_ref() {
            self.event_pending.store(true, Ordering::Relaxed);
            let _ = tx.send(ev);
        }
    }

    /// Stash our own death message (from the chat handler) as the cause the
    /// tick thread will attach to the next death event.
    pub fn set_death_cause(&self, cause: String) {
        *self.death_cause.lock() = Some(cause);
    }

    /// Wire the movement knobs from config and prime the per-turn budget.
    pub fn set_move_config(&self, goto_cap_s: u64, turn_budget_s: u64) {
        self.goto_cap_s.store(goto_cap_s, Ordering::Relaxed);
        let ms = turn_budget_s.saturating_mul(1000);
        self.move_budget_total_ms.store(ms, Ordering::Relaxed);
        self.move_budget_remaining_ms.store(ms, Ordering::Relaxed);
    }

    pub fn goto_cap_s(&self) -> u64 {
        self.goto_cap_s.load(Ordering::Relaxed)
    }

    /// Refill the movement budget at the start of a brain turn.
    pub fn reset_move_budget(&self) {
        let total = self.move_budget_total_ms.load(Ordering::Relaxed);
        self.move_budget_remaining_ms.store(total, Ordering::Relaxed);
    }

    /// Deduct time a movement activity consumed (saturating at zero).
    pub fn charge_move_budget(&self, elapsed: Duration) {
        let ms = elapsed.as_millis() as u64;
        let _ = self.move_budget_remaining_ms.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |v| Some(v.saturating_sub(ms)),
        );
    }

    pub fn move_budget_exhausted(&self) -> bool {
        self.move_budget_remaining_ms.load(Ordering::Relaxed) == 0
    }

    /// Record a death and return whether `victim` is among the deaths we just
    /// drained (used by the hunt to detect its own kills).
    pub fn note_death(&self, victim: String) {
        self.deaths.lock().push(victim);
    }

    pub fn died_recently(&self, name: &str) -> bool {
        let mut deaths = self.deaths.lock();
        if let Some(i) = deaths.iter().position(|d| d == name) {
            deaths.remove(i);
            return true;
        }
        false
    }

    pub fn push_chat(&self, line: String) {
        let mut chat = self.recent_chat.lock();
        chat.push(line);
        let len = chat.len();
        if len > 12 {
            chat.drain(..len - 12);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_budget_charges_and_resets() {
        let s = Shared::default();
        s.set_move_config(120, 90);
        assert!(!s.move_budget_exhausted());
        assert_eq!(s.move_budget_remaining_ms.load(Ordering::Relaxed), 90_000);

        s.charge_move_budget(Duration::from_secs(30));
        assert_eq!(s.move_budget_remaining_ms.load(Ordering::Relaxed), 60_000);
        assert!(!s.move_budget_exhausted());

        // Overspend saturates at zero and marks the budget exhausted.
        s.charge_move_budget(Duration::from_secs(90));
        assert_eq!(s.move_budget_remaining_ms.load(Ordering::Relaxed), 0);
        assert!(s.move_budget_exhausted());

        s.reset_move_budget();
        assert_eq!(s.move_budget_remaining_ms.load(Ordering::Relaxed), 90_000);
        assert!(!s.move_budget_exhausted());
    }
}
