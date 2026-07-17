use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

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
            self.event_pending.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = tx.send(ev);
        }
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
