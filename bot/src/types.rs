use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use azalea::ecs::entity::Entity;
use azalea::registry::builtin::{BlockKind, EntityKind, ItemKind};
use azalea::{BlockPos, Vec3};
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
    /// vanilla death message if we parsed one; `pos` is where we fell; `doing`
    /// is the body action that was in flight at the time.
    ///
    /// `doing` exists because a death with no cause attached to it teaches
    /// nothing. After the 2026-07-28 fall at (-24,-59,12) the only record he
    /// kept was where he landed and what he had lost — so the next thing he did
    /// was dig down again. Where he was and what killed him are both facts the
    /// harness witnessed; what the body was mid-way through is the third, and
    /// it is the one that connects the death to the decision.
    Died { cause: Option<String>, pos: Option<Vec3>, doing: Option<String> },
    /// We respawned (auto-respawn is handled by azalea's AutoRespawnPlugin);
    /// `pos` is the new spawn position.
    Respawned { pos: Option<Vec3> },
    /// Something we were seeing (hostile mob / player) slipped behind cover —
    /// the ray to its last position is now blocked. The orienting cue of human
    /// vision: an attended object's sudden offset captures attention. It wakes
    /// the model; it never acts on its own (reflexes stay survival-only).
    LostSight { what: String, dir: String, dist: u32 },
    /// A hostile started closing on us (doctrine 2026-07-30: aggro is a think
    /// trigger). Fired by the tick thread once per mob-encounter, the moment a
    /// snapshot monster's velocity turns toward us — the earliest point at
    /// which engage/retreat/ignore is a decision worth a full-reasoning turn,
    /// instead of the reflex resolving the encounter in silence. `dir`/`dist`
    /// are the observation's own compass rendering, captured at onset.
    Threat { what: String, dir: String, dist: u32 },
    /// A QUEUED body action finished (Phase 6: movement yields the turn).
    /// Movement tools return an immediate ack; the real outcome arrives as this
    /// wake event once the tick thread finishes (or fails) the queued action.
    BodyDone { tool: &'static str, msg: String, is_error: bool },
    /// A harness-level notice surfaced to the model verbatim (e.g. the
    /// disconnect handoff: "you were disconnected mid-task; interrupted: ...").
    Notice(String),
}

/// How long after its last swing the defensive reflex still counts as
/// actively defending. Roughly two weapon cooldowns plus the mob's
/// re-approach: past this with no further swing, the fight has ended or moved
/// on, and claiming "defending yourself" would be the harness stating a stale
/// fact as a current one.
const DEFEND_LINGER: Duration = Duration::from_secs(3);

/// The defensive reflex's live defense, for visibility only (see
/// `Shared::defending`): who it last swung at and when. Freshness is judged by
/// `Shared::defending_line` against `DEFEND_LINGER`.
#[derive(Debug, Clone)]
pub struct Defending {
    /// PascalCase mob name ("Zombie") — the `{:?}` of its `EntityKind`.
    pub display: String,
    pub last_swing: Instant,
}

/// A reflex holding the body (low-health retreat, drowning escape), for
/// visibility only — the reflexes themselves stay in reflexes.rs. Two strings
/// because the same hold is reported in two places: `by` is the label an
/// interrupted call's result carries (the same string `activity::abort` was
/// called with), `doing` is the `body.doing` phrasing of what the body is
/// actually up to. Cleared when the hold demonstrably ends: the drowning
/// escape's `release`, the first stepped activity after it (the body is doing
/// model work again), or the flee walk's pathfinder going idle.
#[derive(Debug, Clone)]
pub struct ReflexHold {
    pub by: String,
    pub doing: String,
    pub started: Instant,
    /// The hold's WORK is over (flee walk finished) but the interrupt window
    /// it opened has not closed yet — calls killed in the remainder of the
    /// turn still carry `by`, while `doing` stops rendering (claiming
    /// "fleeing" after the walk ended would be a stale fact). Live
    /// 2026-07-30: a 12-block flee finished in ~2 s and the gotos the model
    /// issued TO ESCAPE, later that same turn, died anonymous again.
    pub ended: bool,
}

/// Shared between the azalea event handler (sync-ish, per-tick) and the brain
/// task. Azalea clones State per event, so everything is Arc'd.
#[derive(Clone, Default)]
pub struct Shared {
    /// Brain wake-up channel (pure waker); set once the brain task is spawned.
    /// The events themselves live in `event_buf` so they can also be drained
    /// MID-turn (injected into tool results) — the channel only wakes.
    pub tx: Arc<Mutex<Option<mpsc::UnboundedSender<()>>>>,
    /// Pending events the brain hasn't consumed yet. Drained at turn start
    /// (the observation's events list) and between tool rounds (mid-turn
    /// injection); each event is seen exactly once.
    pub event_buf: Arc<Mutex<Vec<GameEvent>>>,
    /// The standing plan (short todo list) the model maintains via `set_plan`.
    /// Rendered into every observation so cheap no-think act turns execute the
    /// next step instead of re-deriving goals from scratch; rewritten during
    /// full-reasoning plan turns. Write-through to `plan_file` so a restart
    /// resumes the same day-plan instead of waking up amnesiac.
    pub current_plan: Arc<Mutex<String>>,
    /// Persistence path for `current_plan` (set at startup; None in tests).
    pub plan_file: Arc<Mutex<Option<std::path::PathBuf>>>,
    /// Provenance + per-step status for `current_plan` (see `PlanMeta`).
    pub plan_meta: Arc<Mutex<PlanMeta>>,
    /// Per-signature failure counts since the last plan turn. A no-think act
    /// loop has no self-reflection: the same failing call can repeat
    /// indefinitely (8× `craft StonePickaxe` → "have 0, need 3", 2026-07-21).
    /// Keyed by failure-signature hash — NOT a consecutive streak, because the
    /// loop interleaves the failing craft with successful gotos and a
    /// consecutive counter never reaches the threshold (observed same night).
    /// Three failures of any one signature escalate the next safe turn into a
    /// forced full-reasoning plan turn, which clears the map. Values carry the
    /// last raw error alongside the count so the escalation event can state it
    /// verbatim (A-O1) — the signature hash is one-way.
    pub failure_counts: Arc<Mutex<std::collections::HashMap<u64, (u32, String)>>>,
    /// Set by reflexes to preempt the currently running skill.
    pub interrupt: Arc<AtomicBool>,
    /// The deliberately held shift key (the `sneak` tool). A floor, not a
    /// pulse: `activity::set_sneak` ORs mechanism sneaks onto it and the tick
    /// re-asserts it whenever no reflex holds the body, so an activity ending
    /// (whose unconditional release predates this key) cannot silently drop a
    /// sneak the model chose to hold. Written by the brain task, applied to
    /// the ECS on the tick thread only.
    pub sneak_held: Arc<AtomicBool>,
    /// The drowning escape, while one is running (see `reflexes::drowning`).
    /// TICK-THREAD-ONLY: written and read on the 20 Hz tick and nowhere else.
    pub swim: Arc<Mutex<Option<crate::swim::SwimRun>>>,
    /// "The drowning reflex owns the body" — read by `activity::tick`, which
    /// steps nothing and pops nothing while it is set. A separate atomic from
    /// `interrupt` because `interrupt` is cleared by the brain at every turn
    /// start, and an escape outlives a turn.
    pub swimming: Arc<AtomicBool>,
    /// `EMIL_SWIM_REFLEX=0` kill switch, stored INVERTED so the all-false
    /// `Default` (tests) keeps the reflex on, matching the config default.
    pub swim_off: Arc<AtomicBool>,
    /// When the escape last gave up (its runaway cap). Without this the cap
    /// releases the body for exactly one tick and re-engages on the next —
    /// a "cap" that caps nothing while still aborting the model's plan every
    /// minute. During the cooldown the emergency is the model's to handle.
    pub swim_gave_up: Arc<Mutex<Option<Instant>>>,
    /// The combat engagement in flight, if any (`combat::CombatRun`).
    /// Written on the tick thread only; brain-side readers (observation,
    /// death label, the `hit` skill's engine gate) only render from it.
    pub combat: Arc<Mutex<Option<crate::combat::CombatRun>>>,
    /// `EMIL_COMBAT_ENGINE` (Config::combat_engine) — stored plainly, NOT
    /// inverted like `swim_off`: the engine is off by default, so the
    /// all-false `Default` (tests) matches the config default.
    pub combat_engine_on: Arc<AtomicBool>,
    /// Set by the tick thread when a threat wake fires (a hostile started
    /// closing, or the defensive reflex landed the first swing of an
    /// encounter); consumed once at the next turn start, where it forces the
    /// plan lane the same way the unsafe failure-escalation bar does. A flag,
    /// not a queue: however many wakes land before the brain gets there, they
    /// buy exactly one forced plan turn — wakes never stack turns.
    pub threat_wake: Arc<AtomicBool>,
    /// Per-mob once-per-encounter latches for the threat wakes (see
    /// `reflexes::ThreatWatch`). Tick-thread-only.
    pub threat_watch: Arc<Mutex<crate::reflexes::ThreatWatch>>,
    /// The defensive reflex's live state: the mob it last swung at and when.
    /// The reflex itself stays stateless per tick; this is only its
    /// VISIBILITY — `body.doing` and the death record read it through
    /// `defending_line`, so a fight the body is having shows where body work
    /// shows, never only as aftermath events.
    pub defending: Arc<Mutex<Option<Defending>>>,
    /// The reflex currently holding the body, if any (see `ReflexHold`).
    /// Written on the tick thread; the observation and the interrupt-kill in
    /// `activity::tick` only render from it. Without it, a call issued while
    /// the body was fleeing died with an unlabeled "something else took over"
    /// and nothing in the next observation said the hold was still on — 103 of
    /// 151 interruption results in one live day were that unlabeled kind
    /// (2026-07-30).
    pub reflex_hold: Arc<Mutex<Option<ReflexHold>>>,
    /// Health at the previous tick, for damage detection.
    pub last_health: Arc<Mutex<f32>>,
    /// Ensures the brain task is only spawned once across respawns.
    pub brain_started: Arc<AtomicBool>,
    /// Monotonic count of events pushed into `event_buf`, bumped under the
    /// buffer lock. Paired with `event_drained_epoch` (its value at the last
    /// drain, snapshotted under the same lock) it answers "is anything queued
    /// the brain hasn't seen?" — see `events_pending`. An epoch pair instead
    /// of a clearable bool (A9): the old flag was cleared unconditionally
    /// after drains, and a send racing that clear vanished from `wait`'s view.
    pub event_epoch: Arc<AtomicU64>,
    pub event_drained_epoch: Arc<AtomicU64>,
    /// Rolling log of recent chat lines (for the observation).
    pub recent_chat: Arc<Mutex<Vec<String>>>,
    /// Per-target cooldown for LostSight events, keyed by the rendered name —
    /// a mob strafing a pillar edge would otherwise flap the event at 20 Hz.
    pub lost_sight_cd: Arc<Mutex<HashMap<String, Instant>>>,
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
    /// Queued body actions (Phase 6). Movement tools enqueue here and return an
    /// immediate ack; the tick pump pops the next item when the current activity
    /// finishes and posts `GameEvent::BodyDone` per completion. A failure
    /// flushes the remainder (the model re-plans against reality).
    pub body_queue: Arc<Mutex<VecDeque<QueuedBody>>>,
    /// Monotonic brain-turn counter (bumped at each turn start). Queue items
    /// carry the seq they were enqueued under: the first enqueue of a NEWER
    /// turn flushes older items — each turn's plan supersedes the last, while
    /// same-turn enqueues append (that IS the plan). Chat-only turns never
    /// touch the queue.
    pub turn_seq: Arc<AtomicU64>,
    /// Prevents overlapping tick bodies (handlers are spawned per event).
    pub tick_gate: Arc<Mutex<()>>,
    /// True while we were dead on the previous tick — edge-detects the
    /// death/respawn transitions on the tick thread (snapshot only).
    pub was_dead: Arc<AtomicBool>,
    /// Our own vanilla death message, stashed by the chat handler so the tick
    /// thread can attach it as the cause when it sees us die.
    pub death_cause: Arc<Mutex<Option<String>>>,
    /// Set by the client event handler when azalea fires `Event::Death` — the
    /// authoritative death signal. The old health≤0 snapshot edge loses the race
    /// against azalea's AutoRespawnPlugin (which respawns before the 20 Hz tick
    /// ever observes health≤0), so the tick thread consumes this flag instead of
    /// edge-detecting `dead`. The handler only touches this atomic, never the ECS.
    pub death_signal: Arc<AtomicBool>,
    /// The last position observed while alive with no death in flight — i.e.
    /// WHERE HE DIED, once one is. The tick that drains `death_signal` cannot
    /// use `snapshot.pos` for this: AutoRespawnPlugin has already put him back
    /// at spawn by then, so the death site recorded the RESPAWN point, sat
    /// within the 3-block "arrived" radius of itself, and cleared on the very
    /// first observation after every death. The pointer that exists to send
    /// him back for his items fired 0 times in the 2026-07-27 drowning.
    pub last_alive_pos: Arc<Mutex<Option<Vec3>>>,
    /// Distance-scaled `goto` timeout ceiling, in seconds (EMIL_GOTO_TIMEOUT_CAP_S).
    /// Set once at startup; 0 until then.
    pub goto_cap_s: Arc<AtomicU64>,
    /// Monotonic count of chat lines seen — bumped by `send` for every
    /// `GameEvent::Chat`, whoever sent it. `wait{until:"chat"}` compares this
    /// against its enqueue-time snapshot instead of consuming events: the
    /// event buffer belongs to the brain, and a body-side drain would eat
    /// lines the next turn was owed.
    pub chat_epoch: Arc<AtomicU64>,
    /// Wall-clock hang net for `wait`, in seconds (EMIL_WAIT_CAP_S). 0 (the
    /// test `Default`) reads as the config default — see `wait_cap_s()`.
    pub wait_cap_s: Arc<AtomicU64>,
    /// Throttle for the `nearby_blocks` world sweep — a block scan is far more
    /// expensive than the entity/inventory reads `build_snapshot` otherwise
    /// does, so it runs at most a few times a second and the last result is
    /// cached and reused between scans.
    pub nearby_cache: Arc<Mutex<Vec<BlockSnap>>>,
    pub nearby_scan_at: Arc<Mutex<Option<Instant>>>,
    /// Where the bot stood when the cached sweep was taken. The throttle alone
    /// was a correctness bug, not just a staleness one: a cached list built
    /// several blocks ago answered the observation while the mine planner
    /// raycast from the CURRENT eye, and the two contradicted each other in the
    /// same turn (OBSERVATION_OVERHAUL.md P0, finding (a)). Moving invalidates.
    pub nearby_scan_pos: Arc<Mutex<Option<Vec3>>>,
    /// Observation-shape flags, installed from `Config` at startup (see
    /// `Shared::set_observation_config`). `no_imperatives` is stored inverted so
    /// the all-false `Default` is the v1 behaviour.
    pub obs_v2: Arc<AtomicBool>,
    pub no_imperatives: Arc<AtomicBool>,
    /// Craft prerequisite chain (`Config::craft_chain`, A12) — stored inverted
    /// so the all-false `Default` keeps the chain on, matching the config
    /// default.
    pub craft_chain_off: Arc<AtomicBool>,
    /// The frozen per-turn perception (`percept::build`) behind the same
    /// throttle. `nearby_blocks` is a *view* of this, not a parallel scan.
    pub visible_cache: Arc<Mutex<Arc<crate::percept::VisibleSet>>>,
    /// Stable `#N` object numbering across turns — a reference the model wrote
    /// down last turn has to still mean the same tree this turn.
    pub object_ids: Arc<Mutex<crate::percept::Ids>>,
    /// Memory tier for the surface map: the top block of every column the eye
    /// has actually reached, keyed by world (x, z). Columns out of sight render
    /// dimmed from here instead of as unknown. Pruned to a window around the
    /// bot; only ever written from cells that passed the sight gate.
    pub seen_columns: Arc<Mutex<HashMap<(i32, i32), (BlockKind, i32)>>>,
    /// Cache + throttle for the long-range horizon scan (see
    /// `activity::horizon`): per-compass-direction "what's the first thing
    /// sight hits out to ~96 blocks". Empty = indoors/underground (no sky).
    pub horizon_cache: Arc<Mutex<Vec<String>>>,
    pub horizon_scan_at: Arc<Mutex<Option<Instant>>>,
    /// The diary, for the observation's `memories` table of contents. Recall
    /// only ever shows him 5 query-matched snippets, so without this he writes
    /// memories blind and re-remembers the same thing forever (60 copies of one
    /// title in the live diary). A cheap Clone handle; None in tests.
    /// Arc'd, not a plain field: `Shared` is cloned into the tick handler and
    /// the brain task, so a value written after a clone would be invisible to
    /// the other copies.
    pub diary: Arc<Mutex<Option<lc_rag::DiaryStore>>>,
    /// (max lines, max chars per line) for that index — see `Config`. The
    /// all-zero `Default` means "no index", which is what tests get.
    pub memory_index_caps: Arc<Mutex<(usize, usize)>>,
    /// Cross-turn salience memory for the attention ranking (perception Phase 2).
    /// BRAIN-THREAD-ONLY: written and read exclusively inside `observe::observation`
    /// (once per decision). Deliberately NOT inside `Snapshot` — it is not a
    /// per-snapshot score that must ride the whole-struct swap; only one thread
    /// ever touches it, so there is no torn-read hazard against the tick swap.
    pub salience_ledger: Arc<Mutex<SalienceLedger>>,
    /// Throttle + cache for the slow-cadence entity sweep (passive animals,
    /// dropped items, player intent). Dropped items are the most numerous,
    /// uncapped entity class in Minecraft, so these newer/numerous classes never
    /// touch the 20 Hz survival path — they run behind this gate (mirroring
    /// `nearby_scan_at`/`nearby_cache`), hard-capped and throttled. Folded into
    /// the Snapshot on the tick thread; never a parallel reader-visible cell.
    pub entity_scan_at: Arc<Mutex<Option<Instant>>>,
    pub entity_cache: Arc<Mutex<EntityScan>>,
    /// Finished-smelt hint surfaced in the observation's `furnace_ready`. Set on
    /// the tick thread by the `craft` furnace path whenever it reads a non-empty
    /// furnace result slot, cleared once collected. azalea doesn't sync furnace
    /// contents until the container is opened, so this only refreshes when the
    /// bot actually opens a furnace during a craft (documented limitation).
    pub furnace_ready: Arc<Mutex<Option<String>>>,
    /// Furnace GUI gauges (flame + progress arrow) from
    /// `ClientboundContainerSetData`, written by the `main.rs` packet hook —
    /// azalea's own `container_set_data` handler is a no-op stub at this rev.
    /// The server only streams these while the container screen is open, and
    /// property ids are menu-type-specific, so readers must check that
    /// `container_id` matches the currently open `Inventory::id` AND that the
    /// open menu is a furnace before trusting the values.
    pub furnace_gauge: Arc<Mutex<Option<FurnaceGauge>>>,
    /// Latest `ClientboundMerchantOffers` seen, flattened to plain owned data
    /// by the `main.rs` packet hook (the raw packet carries an unsafe
    /// data-component union not worth storing across threads). Cleared before
    /// `interact_entity` opens a villager so a stale list from a previous
    /// interaction can't leak in; one bot has at most one interaction in
    /// flight, so last-writer-wins is sufficient correlation.
    pub trade_offers: Arc<Mutex<Option<Vec<TradeOfferSnap>>>>,
    /// Day clock anchor from `ClientboundSetTime`, written by the `main.rs`
    /// packet hook — azalea's own `set_time` handler is a no-op stub at this
    /// rev, so this is the only way to know night from day (H-6, 2026-07-21).
    /// The 26.x protocol sends SetTime ONCE (plus on rate changes) and expects
    /// the client to advance the clock locally at `rate` ticks/tick — storing
    /// the raw value froze the observed time for entire sessions ("wait until
    /// sunrise" against a clock that never moved, live 2026-07-22). Read via
    /// `Shared::day_time_now()`, which extrapolates. `None` until the first
    /// time packet lands.
    pub day_time: Arc<Mutex<Option<DayClock>>>,
    /// Where we last died, surfaced in every observation until recovered or
    /// expired — dropped items despawn, and without this pointer the model
    /// treats "cut another tree" as progress while its whole inventory rots at
    /// the death site (live, 2026-07-22: died to a Phantom, never went back).
    pub death_site: Arc<Mutex<Option<DeathSite>>>,
    /// Every death this NPC has had, oldest first — the durable half of the
    /// pair above. Loaded at startup and appended on each death
    /// (`note_death_record`). Not to be confused with `deaths`, which is the
    /// hunt-kill signal for OTHER players.
    pub death_log: Arc<Mutex<Vec<DeathRecord>>>,
    /// Where `deaths` is persisted (`<diary_dir>/<name>.deaths.jsonl`). None
    /// in tests, which keeps the ledger in memory.
    pub deaths_path: Arc<Mutex<Option<std::path::PathBuf>>>,
    /// Throttle + cache for the craftable-now sweep (tick thread; the menu and
    /// station lookup live there). Restrictions-as-visible-state: the model
    /// sees what is currently craftable instead of probing `craft` for errors.
    pub craftable_at: Arc<Mutex<Option<Instant>>>,
    pub craftable_cache: Arc<Mutex<Vec<String>>>,
    /// Coverage layer of the cognitive map: every 16×16 column (chunk) the bot
    /// has ever stood in this session. Rendered per compass sector in the
    /// observation (`explored`) so exploration is frontier-directed instead of
    /// a random walk — the agent can see which directions are UNKNOWN.
    /// (GraphEQA-style frontier+landmark memory; research digest 2026-07-22.)
    pub visited_cols: Arc<Mutex<std::collections::HashSet<(i32, i32)>>>,
    /// Spatial memory of notable blocks the eye has actually seen (fed by the
    /// nearby_blocks sweep). A human remembers where the forest is after
    /// looking at it once; without this, "in sight right now" was Emil's
    /// entire world and standing in a pit made him forget every tree he
    /// stared at all night (live, 2026-07-22). Honest: only ever written from
    /// sightings that passed the line-of-sight gate.
    pub block_sightings: Arc<Mutex<HashMap<BlockKind, Vec<(BlockPos, Instant)>>>>,
    /// Pre-dispatch circuit breaker: exact repeated calls that keep failing
    /// while nothing about the bot changed are refused instead of re-executed.
    /// Keyed by (tool, args) hash. The safe-turn escalation above
    /// (`failure_counts`) waits for a safe moment; this one works mid-loop —
    /// the 485× identical `use_item` night loop (live, 2026-07-22) ran
    /// entirely in unsafe turns where escalation never fired.
    ///
    /// WITHIN-TURN ONLY: cleared at every turn boundary (`clear_call_breakers`).
    /// What it exists to stop is a model hammering one call across the rounds of
    /// a single response, blind to results it hasn't re-read. Once the turn ends
    /// the premises it held are gone: the next turn opens with a fresh
    /// observation and a fresh decision, and refusing that decision's first call
    /// on a streak from before it was made is the harness answering a question
    /// the model never asked again.
    pub call_breaker: Arc<Mutex<std::collections::HashMap<u64, CallFailure>>>,
    /// Second breaker stage, keyed by (tool, item-ish arg, digit-stripped
    /// error) instead of exact args: coordinate-varying spam evades the exact
    /// breaker entirely (247× `place_block Torch` at climbing y — "you don't
    /// have any Torch" — live 2026-07-23, zero exact repeats). Same premises
    /// rule (position/inventory unchanged), higher threshold. Within-turn only,
    /// same as `call_breaker`.
    pub error_breaker: Arc<Mutex<std::collections::HashMap<(String, String), CallFailure>>>,
}

/// How long a breaker entry stays armed with no fresh failure feeding it. Past
/// this, the streak is stale: the world has moved on (mobs wander, gravity
/// blocks fall, water spreads, the light changes) even when the bot's own
/// position and inventory have not, and a call that was hopeless a minute ago
/// deserves another attempt. This is the escape hatch that makes the breaker
/// un-deadlockable — see `CallFailure::last_at`.
pub const BREAKER_STALE_AFTER: Duration = Duration::from_secs(60);

/// Same-error failures across DIFFERENT targets before the error-signature
/// breaker refuses the verb. Raised from 4: this key is (tool, subject), and
/// for the position-addressed verbs there IS no subject — `hit {target:...}`
/// carries no item/kind/entity/name, so every `hit` in the world shares one
/// entry and four unlucky coordinates disable the verb outright. Probing a few
/// wrong blocks is how anyone finds the right one; it should cost patience,
/// not the tool.
pub const ERROR_BREAKER_THRESHOLD: u32 = 8;

/// How long a dropped item survives on the ground before it despawns (vanilla:
/// 6000 ticks = 5 minutes). This is the entire budget for walking back after a
/// death, and it is why the death site is surfaced in the observation at all.
pub const ITEM_DESPAWN_S: u64 = 5 * 60;

/// One death, kept for good (see `Shared::note_death_record`). Distinct from
/// `DeathSite`, which is the five-minute "your stuff is over there" pointer:
/// this outlives the drops, the session, and the process.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DeathRecord {
    /// Where he died — rounded, because a block is the resolution that matters.
    pub pos: Option<(i32, i32, i32)>,
    /// The vanilla death message, verbatim.
    pub cause: Option<String>,
    /// What the body was in the middle of (`Activity::doing_phrase`).
    pub doing: Option<String>,
    /// Wall-clock, so the ledger survives a restart with its order intact.
    pub unix_s: u64,
}

impl DeathRecord {
    /// One line of fact, for the observation. Reports only what was recorded —
    /// a missing cause says so rather than being smoothed over.
    pub fn line(&self) -> String {
        let mut s = match self.pos {
            Some((x, y, z)) => format!("({x},{y},{z})"),
            None => "position not recorded".to_string(),
        };
        match &self.cause {
            Some(c) => s.push_str(&format!(": {c}")),
            None => s.push_str(": no death message"),
        }
        if let Some(d) = &self.doing {
            s.push_str(&format!(" — you were {d}"));
        }
        s
    }
}

/// A death we haven't dealt with yet (see `Shared::death_site`).
#[derive(Debug, Clone)]
pub struct DeathSite {
    pub pos: Vec3,
    pub at: Instant,
    /// The vanilla death message, carried so the pointer that is rendered for
    /// the next five minutes says what happened and not only where. The
    /// `Died` event states the cause once and is gone by the next turn; this
    /// is the copy he can still read while walking back.
    pub cause: Option<String>,
}

/// Provenance and per-step status for the standing plan. A bare free-text plan
/// has no "next" pointer (the model re-executed finished steps for whole
/// sessions, live 2026-07-22) and no visible age (a plan written two lives ago
/// about coordinates that no longer exist read as current). Persisted as JSON
/// alongside the plan text; legacy plain-text plan files load with default
/// meta and `from_previous_session` set.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PlanMeta {
    /// Unix seconds when the plan was set (0 = unknown/legacy file).
    pub set_at_epoch: u64,
    /// Block position of the bot when the plan was set.
    pub set_pos: Option<(i32, i32, i32)>,
    /// 1-based numbers of steps checked off via `plan_step_done`.
    pub done: std::collections::BTreeSet<u32>,
    /// True when the plan predates this session (reloaded from disk at
    /// startup — the bot has disconnected since it was written).
    #[serde(default)]
    pub from_previous_session: bool,
    /// Per-step completion evidence (step number → predicate), written by
    /// `set_plan`. Steps without one (legacy plan files) are only ever
    /// checked off manually via `plan_step_done`.
    #[serde(default)]
    pub done_when: std::collections::BTreeMap<u32, DoneWhen>,
}

/// World-checkable completion evidence for one plan step. The model names the
/// evidence when it writes the plan; the harness only ever *evaluates* it
/// against the snapshot (position, inventory, the visible pass) and stamps the
/// step `[done]` when it holds. A goal ends on evidence or explicit
/// replacement — never implicitly (live 2026-07-28: "pillar up" with no
/// endpoint ran 20 calls without progress and nothing surfaced that).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DoneWhen {
    /// Feet cross the target level. Direction comes from where the plan was
    /// written: below the target = climbing to it, above = descending to it.
    ReachY { y: i32 },
    /// A block whose kind name contains `block` (case-insensitive) is in the
    /// visible pass.
    SeeBlock { block: String },
    /// Inventory totals ≥ `count` items whose name contains `item`.
    HaveItem { item: String, count: i32 },
    /// Within `within` blocks of (x,y,z).
    Near { x: i32, y: i32, z: i32, within: f64 },
}

impl DoneWhen {
    /// Does the predicate hold, given current feet position, inventory, the
    /// visible pass, and the y the plan was written at (for ReachY direction)?
    fn holds(
        &self,
        pos: Option<Vec3>,
        inventory: &[(String, i32)],
        visible: &crate::percept::VisibleSet,
        set_y: Option<i32>,
    ) -> bool {
        match self {
            DoneWhen::ReachY { y } => {
                let Some(p) = pos else { return false };
                let now = p.y.floor() as i32;
                match set_y {
                    Some(start) if start < *y => now >= *y,
                    Some(start) if start > *y => now <= *y,
                    _ => now == *y,
                }
            }
            DoneWhen::SeeBlock { block } => {
                let want = block.to_ascii_lowercase();
                visible.blocks.iter().any(|b| {
                    format!("{:?}", b.kind).to_ascii_lowercase().contains(&want)
                })
            }
            DoneWhen::HaveItem { item, count } => {
                let want = item.to_ascii_lowercase();
                let have: i32 = inventory
                    .iter()
                    .filter(|(k, _)| k.to_ascii_lowercase().contains(&want))
                    .map(|(_, n)| *n)
                    .sum();
                have >= *count
            }
            DoneWhen::Near { x, y, z, within } => {
                let Some(p) = pos else { return false };
                let c = Vec3::new(*x as f64 + 0.5, *y as f64, *z as f64 + 0.5);
                p.distance_to(c) <= within.max(0.5)
            }
        }
    }

    /// The predicate plus where the world currently stands on it, as facts —
    /// `done when y≥68; you: y=12`. Rendered onto open steps only.
    fn rendered(
        &self,
        pos: Option<Vec3>,
        inventory: &[(String, i32)],
        set_y: Option<i32>,
    ) -> String {
        match self {
            DoneWhen::ReachY { y } => {
                let cmp = match set_y {
                    Some(start) if start > *y => '≤',
                    _ => '≥',
                };
                match pos {
                    Some(p) => format!("done when y{cmp}{y}; you: y={}", p.y.floor() as i32),
                    None => format!("done when y{cmp}{y}"),
                }
            }
            DoneWhen::SeeBlock { block } => format!("done when {block} is in view"),
            DoneWhen::HaveItem { item, count } => {
                let want = item.to_ascii_lowercase();
                let have: i32 = inventory
                    .iter()
                    .filter(|(k, _)| k.to_ascii_lowercase().contains(&want))
                    .map(|(_, n)| *n)
                    .sum();
                format!("done at {count}x {item}; have {have}")
            }
            DoneWhen::Near { x, y, z, within } => match pos {
                Some(p) => {
                    let c = Vec3::new(*x as f64 + 0.5, *y as f64, *z as f64 + 0.5);
                    format!(
                        "done within {within:.0}m of ({x},{y},{z}); you: {:.0}m away",
                        p.distance_to(c)
                    )
                }
                None => format!("done within {within:.0}m of ({x},{y},{z})"),
            },
        }
    }
}

/// On-disk shape of persisted spatial memory (`<name>.spatial.json`):
/// explored chunk columns + block sightings as (KindDebugName, x, y, z, age_s).
#[derive(serde::Serialize, serde::Deserialize)]
struct SpatialFile {
    visited: Vec<(i32, i32)>,
    sightings: Vec<(String, i32, i32, i32, u64)>,
}

/// On-disk shape of the persisted plan (`<name>.plan.txt`): text + meta.
#[derive(serde::Serialize, serde::Deserialize)]
struct PlanFile {
    plan: String,
    #[serde(default)]
    meta: PlanMeta,
}

/// `"3. Craft a pickaxe"` / `"3) Craft"` → `Some(3)`; unnumbered lines → None.
fn parse_step_no(line: &str) -> Option<u32> {
    // A status prefix from `plan_rendered` may still be there when the model
    // echoes its own rendered plan back through set_plan.
    let t = line.trim_start();
    let t = t.strip_prefix("[done]").or_else(|| t.strip_prefix("[next]")).unwrap_or(t).trim_start();
    let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let rest = &t[digits.len()..];
    // Keycap-emoji numbering: the model writes step 1 as "1️⃣" — an ASCII digit
    // plus U+FE0F (variation selector) and U+20E3 (combining keycap) — where the
    // parser wanted "1." or "1)". Unrecognized, a whole plan has zero steps: no
    // [next] marker ever appears and every plan_step_done answers "you have no
    // standing plan" against a plan sitting right there in the observation
    // (live 2026-07-26).
    let keycap = rest.starts_with('\u{fe0f}') || rest.starts_with('\u{20e3}');
    let rest = rest.trim_start_matches(['\u{fe0f}', '\u{20e3}']);
    // A separator is still required, so an ordinary line ("3 planks + 2 sticks")
    // is not mistaken for step 3.
    let numbered = if keycap {
        rest.is_empty() || rest.starts_with(char::is_whitespace)
    } else {
        rest.starts_with(['.', ')', ':'])
    };
    if !numbered {
        return None;
    }
    digits.parse().ok()
}

/// The numbered steps of a plan, in file order, as `(number, full line)`.
fn plan_steps(plan: &str) -> Vec<(u32, String)> {
    plan.lines()
        .filter_map(|l| parse_step_no(l).map(|n| (n, l.trim().to_string())))
        .collect()
}

/// Day-clock anchor (see `Shared::day_time`): the last `SetTime` state plus
/// when it arrived, so the current tick can be extrapolated client-side.
#[derive(Debug, Clone)]
pub struct DayClock {
    /// Clock ticks at the moment the packet arrived.
    pub base_ticks: u64,
    /// Clock ticks advanced per game tick (1.0 normally; 0.0 when the day
    /// cycle is frozen, e.g. `doDaylightCycle false`).
    pub rate: f32,
    /// Wall-clock arrival of the anchor.
    pub at: Instant,
}

/// The four furnace-screen gauge values a player sees: the flame (fuel burn
/// left on the item currently lit) and the progress arrow (current item), in
/// game ticks. Vanilla furnace property ids: 0 lit-time-remaining, 1 lit-total,
/// 2 cooking-progress, 3 cooking-total (200 for a plain furnace).
#[derive(Debug, Clone, Copy, Default)]
pub struct FurnaceGauge {
    /// `Inventory::id` of the screen these values belong to.
    pub container_id: i32,
    /// Ticks of burn left on the current fuel (the flame gauge); 0 = not lit.
    pub lit_remaining: u16,
    /// Total burn ticks of the fuel that lit the flame.
    pub lit_total: u16,
    /// Cooking ticks accumulated on the current item (the arrow).
    pub progress: u16,
    /// Cooking ticks per item on this station.
    pub total: u16,
}

/// Failure record for one exact (tool, args) call signature.
#[derive(Debug, Clone)]
pub struct CallFailure {
    pub count: u32,
    pub last_error: String,
    /// Bot position at the last failure — moving invalidates reach/visibility
    /// premises ("too far", "can't see"), so a moved bot gets a fresh attempt.
    pub last_pos: Option<Vec3>,
    /// Inventory hash at the last failure — a changed inventory invalidates
    /// prerequisite premises ("don't have X", "not enough Y").
    pub last_inv: u64,
    /// When the last failure landed. The premise checks above (moved, inventory
    /// changed) are both things the bot must ACT to satisfy — and when the
    /// blocked verb is the only one that could act, they are unreachable and
    /// the block is permanent. That is not hypothetical: walled into deepslate
    /// at (66,-46,4) with four failed `hit`s behind him, Emil could not move
    /// without breaking a block and could not break a block without moving, so
    /// every `hit` for the next seventeen minutes was refused before dispatch
    /// (live 2026-07-27). A breaker gets to say "not like that, not right now";
    /// it does not get to say "never again".
    pub last_at: Instant,
}

/// One villager trade offer, flattened from `ClientboundMerchantOffers` into
/// plain owned fields (see `Shared::trade_offers`).
#[derive(Debug, Clone)]
pub struct TradeOfferSnap {
    pub cost_a: (ItemKind, i32),
    pub cost_b: Option<(ItemKind, i32)>,
    pub result: (ItemKind, i32),
    pub out_of_stock: bool,
    pub uses: i32,
    pub max_uses: i32,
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
    /// Notable blocks near the bot (ores, logs, water/lava, functional blocks),
    /// priority-ordered (ores/stations first) then nearest-first, cap
    /// `NEARBY_CAP`. Carries the absolute `BlockPos` (not a pre-rendered
    /// string) so the salience ledger can key a block by position — a stationary
    /// ore must not look "new" every turn just because the bot moved and its
    /// rendered `DIR dist` shifted. Rendered to `"Kind DIR dist"` in `observe`.
    /// Recomputed on a throttle (see `Shared::nearby_scan_at`), not every tick.
    ///
    /// Since the observation overhaul this is a *derived view* of
    /// `visible.blocks` (tier-ordered, capped) rather than its own world sweep —
    /// there is exactly one visibility computation per turn.
    pub nearby_blocks: Vec<BlockSnap>,
    /// The single per-turn visibility pass: what the eye reached, grouped into
    /// referenceable objects, plus the surface/underfoot/audio layers. Read by
    /// the renderer AND by every tool that resolves a target, so the two can
    /// never disagree (OBSERVATION_OVERHAUL.md P1).
    /// Behind an `Arc`: the whole `Snapshot` is cloned twice per 20 Hz tick
    /// (once out of the sweep cache, once into `Shared::snapshot`), and the
    /// layers are the only part of it big enough for that to matter.
    pub visible: Arc<crate::percept::VisibleSet>,
    /// Long-range per-direction sightlines ("NW: BirchLog ~42m", "E: open
    /// 96m+"), only when the bot has sky access. NEARBY_RADIUS bounds what the
    /// notable sweep lists, but a player on the surface sees a hundred blocks —
    /// without this the model was told to "walk 30+ blocks toward trees" it
    /// had no way to aim at (live 2026-07-22).
    pub horizon: Vec<String>,
    /// What the bot could craft RIGHT NOW (grid recipes: materials in
    /// inventory, required station within reach). Restrictions shown as
    /// state, not discovered through `craft` errors. Entries like
    /// `"StonePickaxe"`; a `"… (needs a crafting table nearby)"` suffix marks
    /// material-complete outputs whose station is missing. Throttled sweep.
    pub craftable: Vec<String>,
    /// Worn armor as `[head, chest, legs, feet]`, `"-"` for an empty slot,
    /// with a durability/enchantment suffix when notable (see
    /// `activity::item_nbt_suffix`). Rebuilt every tick from the player menu's
    /// armor slots. Feeds `equip`.
    pub armor: Vec<String>,
    /// Finished furnace output the model can collect, e.g. `"IronIngot x5"`.
    /// Present only when a `craft` furnace interaction last read a non-empty
    /// furnace result slot; `None` otherwise (azalea doesn't sync furnace
    /// contents passively, so this can't come from a plain block sweep).
    pub furnace_ready: Option<String>,
    /// Whether we are currently dead (health ≤ 0 / azalea's `Dead` marker).
    pub dead: bool,
    /// Passive animals near the bot, nearest-first, hard-capped (ANIMAL_CAP).
    /// Slow-cadence capture (see `Shared::entity_scan_at`); Phase 1 has no
    /// salience ranking (that is Phase 2).
    pub animals: Vec<AnimalSnap>,
    /// In-range animals dropped past the cap — the identity-preserving "+N far"
    /// tail count.
    pub animals_more: u32,
    /// Dropped items on the ground near the bot, nearest-first, hard-capped
    /// (ITEM_CAP). Slow-cadence capture (items are the most numerous class).
    pub items: Vec<ItemSnap>,
    /// In-range dropped items dropped past the cap (identity-preserving tail).
    pub items_more: u32,
    /// Villagers, wandering traders, and iron golems near the bot, nearest-first,
    /// hard-capped (VILLAGER_CAP). Slow-cadence capture — visible targets for a
    /// trading tool (built by a parallel track).
    pub villagers: Vec<AnimalSnap>,
    /// In-range villagers dropped past the cap (identity-preserving tail).
    pub villagers_more: u32,
    /// Boats and minecarts near the bot, nearest-first, hard-capped (VEHICLE_CAP).
    /// Slow-cadence capture — visible targets for a riding tool.
    pub vehicles: Vec<AnimalSnap>,
    /// In-range vehicles dropped past the cap (identity-preserving tail).
    pub vehicles_more: u32,
    /// Dimension the bot is currently in (`"overworld"`, `"the_nether"`,
    /// `"the_end"`), read from the `WorldName` entity component. `None` only
    /// when the bot has no world yet (spawning/disconnected).
    pub dimension: Option<String>,
    /// Biome at the bot's feet (e.g. `"Plains"`, `"Desert"`), resolved from the
    /// server's data-driven biome registry. `None` before the registry sync
    /// resolves or with no position.
    pub biome: Option<String>,
    /// Day-time tick within the 24000-tick Minecraft day (see
    /// `Shared::day_time`); `None` until the first `SetTime` packet.
    pub day_time: Option<u64>,
    /// Breath left, 0..=300 (vanilla `AirSupply`: one point per tick with his
    /// head under water, +4 per tick out of it). `None` until the first entity
    /// -data packet lands — deliberately NOT a number, because the drowning
    /// reflex reads this and a `Default` of 0 would read as "out of air" and
    /// have him swimming for the surface on every fresh `Snapshot`.
    pub air: Option<i32>,
    /// Self-hazard / homeostatic tags (e.g. `"poison"`, `"on_fire"`, `"low_air"`,
    /// `"inventory_full"`). Empty = none. Read from the bot's own entity on the
    /// fast path (self-state, no entity scan).
    pub hazards: Vec<String>,
    /// What the crosshair is on, from the same hit-result the body clicks with
    /// (CONTROLS_OVERHAUL.md §6). `None` = the ray misses everything within
    /// reach, which is why a bare `use` falls through to the held item.
    pub focus: Option<crate::controls::Focus>,
    /// The body's own look yaw (degrees, vanilla convention: 0 = south/+Z,
    /// increasing clockwise), from the bot's `LookDirection`. Anchors the
    /// entity sight cone (P15/D-cone). `None` before the first component read
    /// — an absent yaw must never blind, so the cone stays open then.
    pub yaw: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct PlayerSnap {
    pub name: String,
    pub entity: Entity,
    pub pos: Vec3,
    pub dist: f64,
    pub alive: bool,
    /// Slow-cadence intent: `Physics.velocity` (blocks/tick). `None` until the
    /// throttled entity sweep has seen this player, so it rides the swap and
    /// never forces a fast-path read.
    pub vel: Option<Vec3>,
    /// Slow-cadence intent: `LookDirection` yaw (degrees). `None` until seen.
    pub yaw: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct MonsterSnap {
    pub entity: Entity,
    /// Registry kind of the mob (e.g. `Blaze`, `Zombie`) — feeds `hunt_mob`'s
    /// nearest-of-kind target selection and its result/error messages.
    pub kind: EntityKind,
    pub pos: Vec3,
    pub dist: f64,
    /// `Physics.velocity` (blocks/tick). Read on the fast path as a wider
    /// projection on the existing distance-capped monster query (one extra Copy
    /// component, no new scan). Feeds the Phase-4 looming term and the observe
    /// "closing" marker.
    pub vel: Vec3,
    /// A creeper mid-swell (`SwellDir > 0` or ignited) — the hiss a player
    /// flinches from, read off the same monster query (two optional metadata
    /// components, no new scan). Always `false` for every other mob kind.
    /// Feeds the combat engine's creeper flinch (`combat::flinch_trigger`).
    pub swelling: bool,
}

/// A passive animal near the bot (slow-cadence capture). Carries the entity id
/// for the Phase-2 identity ledger.
#[derive(Debug, Clone)]
pub struct AnimalSnap {
    /// Stable identity for the salience ledger (per-entity habituation/novelty).
    pub entity: Entity,
    /// Registry kind (e.g. `Cow`, `Chicken`).
    pub kind: EntityKind,
    pub pos: Vec3,
    pub dist: f64,
}

/// A dropped item stack on the ground (slow-cadence capture).
#[derive(Debug, Clone)]
pub struct ItemSnap {
    /// Stable identity for the salience ledger (per-entity habituation/novelty).
    pub entity: Entity,
    /// Dropped stack item kind (e.g. `Coal`).
    pub kind: ItemKind,
    /// Stack size on the ground.
    pub count: i32,
    pub pos: Vec3,
    pub dist: f64,
}

/// Slow-cadence intent for one player, cached by entity between entity sweeps.
#[derive(Clone)]
pub struct PlayerIntent {
    /// `Physics.velocity` (blocks/tick).
    pub vel: Vec3,
    /// `LookDirection` yaw (degrees).
    pub yaw: f32,
}

/// A notable block near the bot (slow-cadence sweep). Carries the absolute
/// position so the salience ledger keys it by identity; the compass `DIR dist`
/// string is rendered from `pos` in `observe`, not stored (it changes as the bot
/// moves and would make a stationary block look new every turn).
#[derive(Debug, Clone)]
pub struct BlockSnap {
    pub pos: BlockPos,
    pub kind: BlockKind,
}

/// Cached result of the throttled slow-cadence entity sweep (animals, dropped
/// items, player intent). Mirrors `nearby_cache`: rebuilt on the throttle,
/// reused between scans, folded into the Snapshot on the tick thread (never a
/// parallel reader-visible cell).
#[derive(Default, Clone)]
pub struct EntityScan {
    pub animals: Vec<AnimalSnap>,
    /// In-range animals dropped past ANIMAL_CAP (identity-preserving tail).
    pub animals_more: u32,
    pub items: Vec<ItemSnap>,
    pub items_more: u32,
    /// Villagers, wandering traders, iron golems (see `Snapshot::villagers`).
    pub villagers: Vec<AnimalSnap>,
    pub villagers_more: u32,
    /// Boats, minecarts (see `Snapshot::vehicles`).
    pub vehicles: Vec<AnimalSnap>,
    pub vehicles_more: u32,
    /// Per-player intent keyed by entity, attached to `PlayerSnap` each tick.
    pub player_intent: Vec<(Entity, PlayerIntent)>,
}

/// Stable identity of a percept for the salience ledger. Entities key on the
/// azalea `Entity` (a generational index — a re-spawned mob or re-dropped item
/// compares unequal and is correctly a NEW percept); blocks key on `BlockPos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PerceptId {
    Animal(Entity),
    Item(Entity),
    Block(BlockPos),
}

/// A coarse snapshot of a percept's salient state. A change between turns is what
/// counts as "surprise" — the percept moved a distance band, or its category
/// state changed (e.g. a dropped stack grew). Deliberately coarse so ordinary
/// jitter (a cow taking one step) does not register as novelty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PerceptFingerprint {
    /// Distance bucket (`dist / DIST_BAND`, saturated) — closing in registers.
    pub dist_band: u8,
    /// Category-specific state byte (e.g. dropped-stack count band). 0 when the
    /// category has no extra state worth tracking.
    pub state: u8,
    /// What the percept IS (`observe::kind_tag` of its kind label). The id says
    /// WHERE (position/entity); without the kind here, dirt dug away to expose
    /// stone at the same position never registered as surprise (P5).
    pub kind: u64,
}

/// Per-percept cross-turn memory. Feeds recency (turns since first seen) and
/// inhibition-of-return / habituation (a percept surfaced turn after turn without
/// being acted on is progressively suppressed).
#[derive(Debug, Clone, Copy)]
pub struct PerceptRecord {
    pub first_seen_turn: u64,
    pub last_seen_turn: u64,
    /// Reserved: diverges from `last_seen_turn` only once membership trimming
    /// lands (a percept can be *seen* but ranked out of the prompt). Equal to
    /// `last_seen_turn` today, since every scored percept is also surfaced.
    #[allow(dead_code)]
    pub last_surfaced_turn: u64,
    /// Consecutive turns surfaced without a fingerprint change or action — drives
    /// habituation. Reset by novelty (fingerprint change) or an action on it.
    pub surfaced_streak: u32,
    /// Reserved: set once tool-result plumbing feeds "the model acted on this
    /// percept" back into the ledger (a later phase). Resets habituation.
    pub acted: bool,
    pub fingerprint: PerceptFingerprint,
}

/// Cross-turn salience memory (perception Phase 2). BRAIN-THREAD-ONLY — see the
/// `Shared::salience_ledger` doc. `turn` advances once per decision; stale
/// records (not seen for a while) are pruned so the map can't grow unbounded.
#[derive(Debug, Default)]
pub struct SalienceLedger {
    pub turn: u64,
    pub records: HashMap<PerceptId, PerceptRecord>,
}

/// A long-running skill executed by the tick layer. The brain-side skill
/// installs one and awaits `done`; the tick handler steps it 20×/s and
/// resolves `done` with (message, is_error).
pub struct ActivityRun {
    pub kind: Activity,
    pub started: Instant,
    /// Present for AWAITED body actions (eat/craft/equip …): the skill blocks on
    /// this oneshot. Queued (async) movement runs carry `from_queue` instead and
    /// report through `GameEvent::BodyDone`.
    pub done: Option<oneshot::Sender<(String, bool)>>,
    /// True for activities that pathfind. (The per-turn movement budget is gone
    /// — Phase 6; movement yields the turn instead of being budget-gated.)
    pub is_movement: bool,
    /// Set when this run was popped from `body_queue` (tool name + the brain
    /// turn_seq it was enqueued under): on completion the pump posts
    /// `BodyDone { tool, .. }` instead of resolving a oneshot; the seq drives
    /// the re-plan rule for in-flight runs.
    pub from_queue: Option<(&'static str, u64)>,
    /// Human label carried from the queue ("walking to (120, 64, -30)") for the
    /// observation's `body.doing` line. None for awaited actions.
    pub queue_label: Option<String>,
    /// The arguments of the call that queued this run, carried so the eventual
    /// FAILURE can be attributed to that call in the circuit breaker. Without
    /// it a queued action's outcome is unattributable: the ack said `ok:true`,
    /// so the breaker saw a success, and the failure arriving a second later
    /// had no call to hang on (live 2026-07-29: `hit{"target":"#16"}` 39 times
    /// at a tree 6 m overhead, every one answered `queued` and every one
    /// failing `unreachable` about a second later).
    pub queue_args: Option<serde_json::Value>,
}

/// A body action waiting its turn on the tick thread (Phase 6 queue).
pub struct QueuedBody {
    pub kind: Activity,
    /// Tool name for the eventual `BodyDone` event ("goto", "mine_block", …).
    pub tool: &'static str,
    /// Short human label for the observation's `queued` list ("mine 3 OakLog").
    pub label: String,
    /// Brain-turn sequence this was enqueued under (re-plan rule).
    pub turn_seq: u64,
    /// The queueing call's arguments — see `ActivityRun::queue_args`.
    pub args: serde_json::Value,
}

/// Sub-state for the `Mine` activity's per-block walk→dig loop.
///
/// There is no `Plan` phase: the targets are resolved by the tool, from the
/// visibility pass the model read. A body phase that re-derives its own targets
/// is a body phase that can disagree with the observation, which is how "a
/// SpruceLog is 2m away" and "no SpruceLog in sight within 32 blocks" once
/// landed in the same turn.
#[derive(Clone, Copy, PartialEq)]
pub enum MinePhase {
    /// Pathfinding to reach the current target block.
    Reach,
    /// Standing in reach, breaking the current target block.
    Dig,
    /// Block broke but its drop wasn't auto-collected: take one bounded step
    /// onto the mined block's cell to pull a drop that landed just outside
    /// vanilla's ~1-block pickup radius, then advance.
    Collect,
}

/// Sub-state for the `Eat` activity (hold-slot → start-use → chew animation).
#[derive(Clone, Copy, PartialEq)]
pub enum EatPhase {
    /// Resolve the food, select its hotbar slot.
    Select,
    /// Slot is now held; fire the use action.
    Use,
    /// Chewing through the ~1.8s vanilla eat animation.
    Chew,
}

/// Where a recipe is made. `Inventory2x2` uses the always-open player crafting
/// grid (no station, no packet); the others need a block within reach.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Station {
    /// 2×2 grid in the player's own inventory (planks, sticks, table, torch).
    Inventory2x2,
    /// 3×3 grid — needs a `CraftingTable` in reach.
    Table3x3,
    /// Smelting — needs a `Furnace` in reach.
    Furnace,
}

/// Sub-state for the `Craft` activity. Grid recipes flow
/// Plan→(Open)→Fill→Await→Close; smelt recipes flow Plan→Open→Smelt→Close.
#[derive(Clone, Copy, PartialEq)]
pub enum CraftPhase {
    /// Look the recipe up, validate ingredients + station reachability.
    Plan,
    /// Interacting with a table/furnace block, waiting for its menu to open.
    Open,
    /// Placing this batch's ingredients into the grid cells.
    Fill,
    /// Waiting for the server to populate the result slot, then taking it.
    Await,
    /// Furnace: collect finished output and/or load ingredient + fuel.
    Smelt,
    /// Close the station container (table/furnace only).
    Close,
}

/// Sub-state for the `PlaceBlock` activity. Targeted placement flows
/// Plan→Reach→Look→Place→Verify; pillar-up runs entirely in the `Pillar` phase,
/// one jump-and-place per layer.
#[derive(Clone, Copy, PartialEq)]
pub enum PlacePhase {
    /// Validate (item held, target empty, a face to place against).
    Plan,
    /// Walk until the face we mean to click is within arm's reach. Every other
    /// block-addressing activity already walks — `hit` has `MinePhase::Reach`,
    /// `use`-on-a-block and the chest share `reach_block_step` — and targeted
    /// placement was the one that refused from where it stood instead
    /// (2026-07-29). Standing still is not a fact about the world.
    Reach,
    /// Look at the target and wait for the crosshair hit-result to settle on
    /// the face we're clicking (raycast miss ⇒ no line of sight).
    Look,
    /// Fire the plain `start_use_item` place, then let it settle.
    Place,
    /// Re-read the target block: non-air ⇒ placed, still air ⇒ didn't register.
    Verify,
    /// Pillar-up: jump and place under the feet, repeated per layer.
    Pillar,
}

/// Sub-state for the `UseBlock` activity.
#[derive(Clone, Copy, PartialEq)]
pub enum UsePhase {
    /// Walk into interaction reach of the target block.
    Reach,
    /// Look at the block and fire the right-click.
    Act,
    /// Let the interaction land (door swings, menu opens) before reporting.
    Settle,
}

/// Sub-state for the `UseItem` activity. Block-target mode flows
/// Plan→Look→Use→Settle; bare use is the same minus a real look target
/// (`Look` just aims at `aim`, if any) and may add a `Use`-phase hold before
/// releasing (bow draw).
#[derive(Clone, Copy, PartialEq)]
pub enum UseItemPhase {
    /// Hold the item, validate the block target is in reach (if any).
    Plan,
    /// Look at the block target, or the bare-use aim entity if given.
    Look,
    /// Fire the use (block_interact or start_use_item); hold for `hold_ms`
    /// then release before advancing.
    Use,
    /// Let the interaction land before reporting.
    Settle,
}

/// Sub-state for the `InteractEntity` activity.
#[derive(Clone, Copy, PartialEq)]
pub enum InteractPhase {
    /// Resolve the target entity (skipped for `dismount`).
    Plan,
    /// Fire the right-click (or crouch-toggle for dismount).
    Act,
    /// Let the interaction land (menu open / mount / sneak) before reading it.
    Settle,
    /// Waiting for the merchant's offers packet to arrive.
    TradeList,
    /// Move the offer's cost items into the payment slots.
    TradeFill,
    /// Wait for the result slot to populate, then take it.
    TradeAwait,
    /// Close whatever container we opened, before reporting.
    Close,
}

/// Sub-state for the `Chest` activity. Flows Reach→Open→Transfer→Report.
#[derive(Clone, Copy, PartialEq)]
pub enum ChestPhase {
    /// Walk into interaction reach of the container block.
    Reach,
    /// Right-click it and wait for the container menu to open.
    Open,
    /// Shift-click the requested stacks in/out (paced per tick).
    Transfer,
    /// Read the final contents, close, and report the diff.
    Report,
}

/// Sub-state for the `Equip` activity.
#[derive(Clone, Copy, PartialEq)]
pub enum EquipPhase {
    /// Resolve the item/slot and fire the swap click(s).
    Act,
    /// Let the swap settle a couple of ticks, then report.
    Settle,
}

/// What a body-side `wait` is waiting FOR. The vocabulary is deliberately
/// tiny and mechanical — observable world facts only. "Morning" is the
/// day-clock entering [0, 12000); "chat" is any chat line arriving (whether
/// it answers him is his judgement to make on the wake turn, not the
/// harness's); seconds are GAME seconds, measured off the day clock so a
/// fast-ticking server compresses the wait instead of desyncing it.
#[derive(Clone, Copy, PartialEq)]
pub enum WaitUntil {
    Morning,
    Chat,
    GameSeconds(u64),
}

pub enum Activity {
    /// Body-side pause (the `goto` pattern applied to time): hold the slot
    /// doing nothing until the condition holds, the wall cap passes, or a
    /// reflex takes the body. State lives here, not in `ActivityRun`, so a
    /// pause/resume (`install_with` pushing the run back onto the queue)
    /// keeps the accumulated game time and the ABSOLUTE cap — a wait must
    /// never stretch because something briefly interleaved with it.
    Wait {
        until: WaitUntil,
        /// `Shared::chat_epoch` at enqueue; a bump since means a line arrived.
        chat_epoch_start: u64,
        /// Day-clock reading at the previous step, for wrap-aware deltas.
        last_day_time: Option<u64>,
        /// Game ticks accumulated across steps (survives pause/resume).
        ticks_elapsed: u64,
        /// Absolute wall-clock hang net, set at enqueue (EMIL_WAIT_CAP_S).
        cap_at: Instant,
    },
    Hunt {
        target: String,
        last_seen: Instant,
        last_goto: Option<Instant>,
        swings: u32,
    },
    /// Fight the nearest mob of `kind`: chase and melee it until it dies,
    /// escapes, or we're endangered. Mirrors `Hunt`'s chase/attack loop but
    /// tracks a mob `Entity` (mobs have no death-message signal), detects the
    /// kill when the target leaves the monster snapshot from melee range, and
    /// reports drops by an inventory diff (like `mine_block`).
    HuntMob {
        /// The specific mob entity we locked onto (nearest of the kind at start).
        target: Entity,
        /// PascalCase kind name for the result/error messages.
        kind_display: String,
        /// Last time the target was seen in the snapshot (escape timeout).
        last_seen: Instant,
        /// Last time we (re-)pathed toward the moving target.
        last_goto: Option<Instant>,
        /// Melee swings that landed on cooldown (for parity with `Hunt`).
        swings: u32,
        /// Last observed distance to the target — a kill is inferred when the
        /// target vanishes from the snapshot while it was in melee range.
        last_dist: f64,
        /// Last observed position — disambiguates a vanish at melee range:
        /// last spot visible+empty = dead; ray blocked = slipped behind cover.
        last_pos: Option<Vec3>,
        /// Inventory snapshot at the start, for the drop diff on a kill.
        inv_before: Option<Vec<(String, i32)>>,
        /// Set when the kill is detected; the report waits a beat so freshly
        /// dropped items auto-collect before the diff is taken.
        kill_at: Option<Instant>,
        /// `Some(n)` = this is a bounded `hit`, not a hunt: land at most `n`
        /// swings, never pursue past the short hit bound, and report the
        /// swings that landed (D-hitent). `None` = `hunt`, pursuit-until-dead.
        max_swings: Option<u32>,
    },
    Goto {
        pos: Vec3,
        radius: f64,
        /// Whether we've told the pathfinder yet (set on first step).
        started_nav: bool,
        timeout_s: u64,
        /// May the pathfinder break blocks in the way (`allow_break` arg →
        /// `PathfinderOpts::allow_mining`). azalea's default is `true`, so the
        /// tool already digs; `false` lets the model opt out (don't tunnel
        /// through a player's build). Absent in old traces ⇒ defaults to `true`.
        allow_break: bool,
        /// True once the pathfinder reported a *partial* path this run
        /// (`ExecutingPath.is_path_partial`) — the signal that it gave up before
        /// the goal. Sampled each tick while executing (the component is removed
        /// once the path ends), then used to classify the failure reason.
        saw_partial: bool,
        /// Last position that counted as progress and when it was recorded —
        /// the stuck detector. A pathfinder that finds no route ("No best node
        /// found") can churn against a wall for the full multi-minute timeout;
        /// no net movement for STUCK_WINDOW ends the walk with a classified
        /// failure instead (live 2026-07-22: 4× "goto timed out", zero travel).
        progress: Option<(Vec3, Instant)>,
        /// `follow` sets this to the player's name: while the walk runs, the
        /// goal re-aims at that player's current snapshot position whenever
        /// they move, and the timeout stretches with the new distance. A
        /// one-shot walk to where a player STOOD is stale the moment they
        /// move (live 2026-07-28: every follow ended timeout / arrived-at-
        /// nobody / unreachable-on-a-stale-voxel). Player gone from the
        /// snapshot ⇒ keep walking to their last seen position.
        track_player: Option<String>,
    },
    /// Break the listed blocks: walk into reach, equip the best tool Emil is
    /// carrying, swing, and report which positions are verifiably gone plus what
    /// the drops added.
    ///
    /// The target list is always resolved BEFORE the activity is installed, from
    /// the same visibility pass the observation was rendered from — `hit` names
    /// percepts (`#3`, `underfoot`, coordinates), it never searches. That is why
    /// this variant has no `kind`/`radius`/`replans`: there is nothing to look
    /// for, so "no X in sight within N blocks" is structurally unreachable
    /// (CONTROLS_OVERHAUL.md §8).
    Mine {
        /// PascalCase kind for messages — from the object label, or read off the
        /// first target when the call named bare coordinates.
        kind_display: String,
        /// Remaining blocks to break (front = current target).
        targets: Vec<BlockPos>,
        /// Positions VERIFIED gone (re-read as air after the swing). The result's
        /// `broke` fact, and the reason a break can no longer be asserted.
        broke: Vec<BlockPos>,
        /// How many blocks were requested.
        wanted: usize,
        /// How many blocks have actually been broken so far.
        mined: usize,
        /// The tool the body equipped for this run, if it found one worth
        /// equipping. Reported so a swing that yielded nothing can say whether
        /// it was for want of a tool or for want of the right tier.
        tool: Option<ItemKind>,
        /// Total inventory item count at the start, for the drop diff.
        got_before: Option<i32>,
        /// Total inventory item count snapshotted when the current target's dig
        /// began, so a broken block whose drop didn't auto-collect can be
        /// detected (no gain) and chased with a short step in `Collect`.
        dig_base: Option<i32>,
        phase: MinePhase,
        /// Whether the pathfinder has been told about the current target.
        started_nav: bool,
        /// When the current phase began (per-target reach/dig timeout).
        phase_start: Instant,
        /// When `start_mining` was last issued for the CURRENT target, and how
        /// many times it has been issued. A dig is a held left-click, not a
        /// click: azalea only reports `is_mining()` once its `Mining` component
        /// exists, which is at least one game tick after the start is written
        /// (the event is read in `Update`, the component inserted in the next
        /// `GameTick`). A `!is_mining() → start_mining` gate therefore re-fires
        /// into that gap, and every re-fire is a fresh StartDestroyBlock that
        /// zeroes the progress the last one had built — the block breaks in the
        /// end (the budget is generous) but he stands there tapping it.
        /// Cleared whenever the target changes.
        dig_started: Option<Instant>,
        dig_starts: u32,
        /// Sweep wall-clock cap (ms), derived from goto_cap_s at install — the
        /// body's own bound now that the per-turn movement budget is gone; a
        /// capped sweep stops with a partial-ok and the model re-plans.
        cap_ms: u64,
        /// Bare-coordinate targets only: the eye must see the block before the
        /// dig starts, with the same refusal `use` gives (C9 — no x-ray mining
        /// of remembered coords). Object/underfoot targets came out of the
        /// visibility pass the model just read, so they skip the re-check.
        require_los: bool,
    },
    /// Eat a food item from the hotbar (named, or best-nutrition auto-pick),
    /// holding through the vanilla eat animation, then report the new hunger.
    Eat {
        /// Folded (snake_case) requested food, or None to auto-pick the best.
        want: Option<String>,
        /// PascalCase name of the food actually eaten, for the message.
        display: String,
        phase: EatPhase,
        hunger_before: u32,
        /// When `start_use_item` was fired, for the chew-animation timer.
        use_at: Option<Instant>,
    },
    /// Make `wanted` of an item on the grid (2×2 / 3×3) or in a furnace. The
    /// recipes are re-looked-up from `output` each step via
    /// `skills::recipes_for`, so the enum only carries runtime state.
    Craft {
        /// Recipe output item (the table key).
        output: ItemKind,
        /// Index into `recipes_for(output)` chosen at Plan (first satisfiable
        /// grid recipe, else the furnace path) — an output can have several
        /// recipes since full-parity loading.
        recipe_i: Option<usize>,
        /// PascalCase output name for messages.
        output_display: String,
        /// Requested output count.
        wanted: u32,
        /// Which station this recipe uses.
        station: Station,
        /// The station block (3×3 / furnace), located at Plan; None for 2×2.
        station_pos: Option<BlockPos>,
        /// Output item count in the inventory when the craft began (for the diff).
        made_before: Option<u32>,
        /// Furnace collect message half, carried into the final report.
        collected_msg: Option<String>,
        phase: CraftPhase,
        /// Whether we've fired the block-interact to open the station yet.
        opened: bool,
        /// When the current phase began (open/await timeouts).
        phase_start: Instant,
        /// Fill cursor: the pattern cell currently being loaded. Grid fills are
        /// paced a few clicks per tick (a count=64 craft is hundreds of clicks),
        /// so the cursor persists across ticks instead of blocking one tick.
        fill_i: usize,
        /// Fill cursor: batches already placed into the current cell.
        fill_b: u32,
    },
    /// Equip an item to its natural slot (hold / offhand / armor), or with no
    /// item auto-equip the best armor. Drives inventory clicks on the tick thread.
    Equip {
        /// Folded (snake_case) requested item, or None to auto-equip best armor.
        want: Option<String>,
        /// PascalCase requested name, for error messages.
        display: String,
        /// Message computed at Act time, reported after the settle wait.
        result: Option<(String, bool)>,
        phase: EquipPhase,
        phase_start: Instant,
    },
    /// Place a block from the hotbar at coordinates (targeted), or pillar
    /// straight up under the feet. Both modes hold the item first (hotbar-only;
    /// `equip` is the backpack→hotbar mover) and run on the tick thread.
    PlaceBlock {
        /// The hotbar item to place, resolved from the model-facing name.
        item: ItemKind,
        /// PascalCase display name for messages.
        display: String,
        /// True = pillar-up mode; false = targeted placement.
        pillar: bool,
        /// Targeted: the empty cell the new block should occupy. (Unused in
        /// pillar mode, but kept concrete so the enum carries no Option noise.)
        target: BlockPos,
        /// Targeted: the solid neighbor whose face we click, resolved at Plan.
        against: Option<BlockPos>,
        /// Pillar: requested layers (1..=4); targeted leaves this 1.
        wanted: u32,
        /// How many layers have actually been placed (pillar) / 1 on a targeted
        /// success — drives the partial "out of {item}" report.
        placed: u32,
        /// Pillar: the foot block we place under next. Re-derived from the
        /// body's ACTUAL position every layer — never marched optimistically on
        /// the click count, or a jump that never cleared aims the next click at
        /// solid rock above his head.
        base_foot: Option<BlockPos>,
        /// Pillar: the feet cell the climb started from, captured once. The
        /// report measures the rise against this rather than counting clicks —
        /// climbing is only climbing if he is higher than when he began.
        start_foot: Option<BlockPos>,
        /// Pillar: how many of `item` he carried when the climb started, so the
        /// report can separate "nothing happened" from "blocks left the
        /// inventory and I am still no higher".
        start_left: Option<i64>,
        /// Sneak while placing, so a face belonging to an interactable block
        /// (chest, furnace, door) takes the block instead of opening its screen.
        /// The same suppressor `UseItem::sneak` documents; set by the harness.
        sneak: bool,
        phase: PlacePhase,
        phase_start: Instant,
        /// Whether the look/use/interact packet for the current sub-step has been
        /// fired yet (each sub-step is fire-once then wait-and-check).
        acted: bool,
        /// Targeted: whether the walk into reach has been started. Also the
        /// one-shot guard on the Look-phase retry — a crosshair that will not
        /// settle earns exactly one attempt to go stand somewhere else, never
        /// a walk/aim cycle.
        started_nav: bool,
    },
    /// Right-click a block in sight (doors, gates, levers, buttons, beds, ...).
    /// Walks into reach first; the target must pass the LOS gate at install.
    UseBlock {
        pos: BlockPos,
        /// PascalCase kind of the clicked block, learned at Act for the report.
        display: String,
        phase: UsePhase,
        started_nav: bool,
        phase_start: Instant,
        /// The block's state right before the click, so the report can say
        /// whether the click verifiably changed anything (C7: a re-read where
        /// the client can see, `verified:false` where it can't).
        state_before: Option<azalea::block::BlockState>,
    },
    /// Open a chest-like container in sight and move whole stacks: `put` stores
    /// inventory stacks in, `take` pulls container stacks out. Reports what
    /// actually moved plus the container's remaining contents.
    Chest {
        pos: BlockPos,
        /// Folded (snake_case) kinds to store, with requested counts.
        put: Vec<(String, u32)>,
        /// Folded (snake_case) kinds to take, with requested counts.
        take: Vec<(String, u32)>,
        phase: ChestPhase,
        started_nav: bool,
        /// Whether the block-interact to open the container has been fired.
        opened: bool,
        phase_start: Instant,
        /// Per-kind player-inventory counts at Open, for the what-moved diff.
        inv_before: Option<Vec<(String, i32)>>,
    },
    /// Toss items from the inventory onto the ground (give/discard). Paced
    /// drop-clicks on the tick thread; no movement.
    DropItem {
        /// Folded (snake_case) requested item.
        want: String,
        /// PascalCase name for messages.
        display: String,
        /// How many to drop.
        wanted: u32,
        /// How many drop-CLICKS have been issued so far — a claim about our
        /// packets, not the world; the report diffs the inventory (C7).
        dropped: u32,
        /// Inventory count of the item before the first click, for the
        /// verified "dropped N" diff.
        count_before: Option<i32>,
        /// Settle deadline after the last click, before the report.
        done_at: Option<Instant>,
    },
    /// Use a held item: on a block (bucket fill/empty, flint & steel — including
    /// lighting a nether portal frame, bone meal, shears), or bare (fishing rod
    /// cast/reel, ender pearl throw, bow draw+release). The item must already
    /// be in the hotbar (see `equip`) — mirrors `PlaceBlock`'s hold-first model.
    UseItem {
        item: ItemKind,
        /// PascalCase name for messages.
        display: String,
        /// Block-target mode (bucket/flint-and-steel/bone-meal/shears); `None`
        /// is bare use (rod/pearl/bow).
        target: Option<BlockPos>,
        /// Bare-use only: look at this entity before using (aim a bow/pearl).
        aim: Option<Entity>,
        /// Bare-use only: hold before releasing (bow draw power), 0 = instant tap.
        hold_ms: u64,
        /// Sneak while using, suppressing the focused block's own interaction.
        ///
        /// This is vanilla's right-click priority made usable: without it, using
        /// the held item while looking at a chest opens the chest instead, which
        /// is the whole reason `use` carries `intent` (CONTROLS_OVERHAUL.md §2).
        /// Set by the harness when the focus would intercept, never by the model
        /// — sneaking is mechanism, and mechanism belongs to the body.
        sneak: bool,
        phase: UseItemPhase,
        phase_start: Instant,
        /// Whether the current sub-step's action has been fired yet.
        acted: bool,
        /// Block-target mode: the target's state right before the use fired,
        /// so the report can say whether the click verifiably changed it (C7).
        state_before: Option<azalea::block::BlockState>,
        /// The held stack (kind, count) right before the use fired — the
        /// second witness for "did anything happen": a fired arrow or a
        /// consumed bone-meal shows up here even when the block re-read
        /// misses it. Both witnesses silent + a cell target = no_effect
        /// (the pillar-loop lie, live 2026-07-28 and drill 2026-07-31:
        /// 40+ ok:true/verified:false no-ops with a pickaxe in hand).
        held_before: Option<(azalea::registry::Item, i32)>,
    },
    /// Right-click a named/nearest entity: mount a boat/minecart, open villager
    /// trading (list offers, or buy one by `trade_index`), or feed/tame an
    /// animal (equip the food first). `dismount` skips targeting entirely and
    /// crouches to leave whatever we're riding.
    InteractEntity {
        /// Raw model-facing target: exact player username, or an entity kind
        /// (e.g. Villager, Boat, Cow). Ignored when `dismount`.
        query: String,
        radius: f64,
        /// Buy this villager trade offer (0-based, from a prior list call).
        trade_index: Option<u32>,
        dismount: bool,
        /// Resolved at Plan: the entity actually clicked.
        target: Option<Entity>,
        /// PascalCase kind of the resolved target, for messages.
        display: String,
        phase: InteractPhase,
        phase_start: Instant,
        acted: bool,
        /// Merchant offers snapshot taken once at Classify, so a slow-arriving
        /// packet on a LATER interaction can't race this one's read.
        offers: Option<Vec<TradeOfferSnap>>,
        /// Held count of the traded result item at TradeFill, for the diff.
        result_before: i32,
    },
}

impl Activity {
    /// What the body is in the middle of, in the words the model reads. Only
    /// QUEUED runs carry a human label (`ActivityRun::queue_label`), and the
    /// activity that is most likely to be in flight when he dies is an awaited
    /// one — breaking a block already at arm's length dispatches in-turn — so
    /// without this a death during the swing that opened the floor reports
    /// nothing at all. Phrased to slot after "you were …".
    pub fn doing_phrase(&self) -> String {
        let at = |p: &BlockPos| format!("({},{},{})", p.x, p.y, p.z);
        match self {
            Activity::Wait { until, .. } => match until {
                WaitUntil::Morning => "waiting for morning".to_string(),
                WaitUntil::Chat => "waiting for a reply".to_string(),
                WaitUntil::GameSeconds(n) => format!("waiting (~{n}s)"),
            },
            Activity::Hunt { target, .. } => format!("hunting {target}"),
            Activity::HuntMob { kind_display, .. } => format!("fighting a {kind_display}"),
            Activity::Goto { pos, .. } => {
                format!("walking to ({:.0},{:.0},{:.0})", pos.x, pos.y, pos.z)
            }
            Activity::Mine { kind_display, targets, .. } => match targets.first() {
                Some(p) if kind_display.is_empty() => format!("breaking the block at {}", at(p)),
                Some(p) => format!("breaking {kind_display} at {}", at(p)),
                None => "breaking blocks".to_string(),
            },
            Activity::Eat { display, .. } => format!("eating {display}"),
            Activity::Craft { .. } => "crafting".to_string(),
            Activity::Equip { .. } => "equipping something".to_string(),
            Activity::PlaceBlock { display, pillar: true, .. } => {
                format!("climbing on placed {display}")
            }
            Activity::PlaceBlock { display, target, .. } => {
                format!("placing {display} at {}", at(target))
            }
            Activity::UseBlock { display, pos, .. } => format!("using the {display} at {}", at(pos)),
            Activity::Chest { .. } => "at a container".to_string(),
            Activity::DropItem { .. } => "dropping something".to_string(),
            Activity::UseItem { display, .. } => format!("using {display}"),
            Activity::InteractEntity { query, .. } => format!("interacting with {query}"),
        }
    }
}

/// THE failure-signature normalizer (HARNESS_FIXPLAN A8): digit-stripped
/// result text, capped at 120 chars post-strip. Every layer that keys on a
/// repeated failure — the turn fuse, the error breaker, the escalation
/// streak — must derive its key through this one function, or the keys
/// diverge and a loop one layer counts is invisible to the next ("no OakLog
/// within 7m" vs "within 12m" hashing apart is exactly that bug). Delegates
/// to the turn fuse's own key derivation so bot and agent can never drift.
pub fn normalize_failure_key(content: &str) -> String {
    lc_agent::failure_signature_key(content)
}

impl Shared {
    /// Install the observation-shape flags (`EMIL_OBS_V2`,
    /// `EMIL_PROGRESSION_IMPERATIVES`) so `observe` can read them without a
    /// `Config`. Set once at startup; the defaults (v1 layout, imperatives on)
    /// are what an unconfigured `Shared` in a test sees.
    /// Wire the diary into the observation's memory index. Called once at
    /// brain start, before the handle is cloned into the agent.
    pub fn set_memory_index(&self, diary: lc_rag::DiaryStore, max_entries: usize, line_chars: usize) {
        *self.diary.lock() = Some(diary);
        *self.memory_index_caps.lock() = (max_entries, line_chars);
    }

    /// `(title — hook)` lines for the observation, plus how many distinct
    /// titles did not fit. Empty when unconfigured (tests) or when he has
    /// written nothing yet.
    pub fn memory_index(&self) -> (Vec<String>, usize) {
        let (max_entries, line_chars) = *self.memory_index_caps.lock();
        if max_entries == 0 || line_chars == 0 {
            return (Vec::new(), 0);
        }
        match self.diary.lock().as_ref() {
            Some(d) => d.index(max_entries, line_chars),
            None => (Vec::new(), 0),
        }
    }

    pub fn set_observation_config(&self, obs_v2: bool, imperatives: bool) {
        self.obs_v2.store(obs_v2, Ordering::Relaxed);
        // Stored inverted so an unconfigured `Shared` (all-false Default, as in
        // tests) means the v1 behaviour: imperatives on.
        self.no_imperatives.store(!imperatives, Ordering::Relaxed);
    }

    pub fn obs_v2(&self) -> bool {
        self.obs_v2.load(Ordering::Relaxed)
    }

    pub fn progression_imperatives(&self) -> bool {
        !self.no_imperatives.load(Ordering::Relaxed)
    }

    /// Install the craft prerequisite-chain flag from `Config` (A12 — the
    /// knob used to be an env read inside the craft tool, invisible to the
    /// episode header's provenance stamp).
    pub fn set_craft_chain(&self, on: bool) {
        self.craft_chain_off.store(!on, Ordering::Relaxed);
    }

    /// Install the drowning-escape flag from `Config` (stored inverted, see
    /// `swim_off`).
    pub fn set_swim_reflex(&self, on: bool) {
        self.swim_off.store(!on, Ordering::Relaxed);
    }

    pub fn swim_reflex(&self) -> bool {
        !self.swim_off.load(Ordering::Relaxed)
    }

    /// Install the combat-engine flag from `Config` (A12: the knob lives in
    /// Config so the episode header stamps it; this is only the runtime copy).
    pub fn set_combat_engine(&self, on: bool) {
        self.combat_engine_on.store(on, Ordering::Relaxed);
    }

    pub fn combat_engine(&self) -> bool {
        self.combat_engine_on.load(Ordering::Relaxed)
    }

    /// A threat wake fired (tick thread): the next turn runs in the plan lane.
    pub fn note_threat_wake(&self) {
        self.threat_wake.store(true, Ordering::Relaxed);
    }

    /// Consume the threat wake at turn start. One swap, however many wakes
    /// landed since the last turn — the flag buys one plan turn, never a stack.
    pub fn take_threat_wake(&self) -> bool {
        self.threat_wake.swap(false, Ordering::Relaxed)
    }

    /// The defensive reflex landed a swing at `display` just now (tick thread).
    pub fn note_defensive_swing(&self, display: String) {
        *self.defending.lock() = Some(Defending { display, last_swing: Instant::now() });
    }

    /// The plain fact for `body.doing` and the death record while the
    /// defensive reflex is actively holding a mob off — its last swing was
    /// within `DEFEND_LINGER`. A stale entry reads as `None`: the defense
    /// ended with the danger, and there is nothing to clear.
    pub fn defending_line(&self) -> Option<String> {
        self.defending
            .lock()
            .as_ref()
            .filter(|d| d.last_swing.elapsed() < DEFEND_LINGER)
            .map(|d| format!("defending yourself against the {}", d.display))
    }

    /// A reflex took the body (tick thread). `by` is the same label the
    /// in-flight activity's abort carried, so every report of this hold names
    /// it identically; `doing` is the `body.doing` phrasing.
    pub fn note_reflex_hold(&self, by: &str, doing: String) {
        *self.reflex_hold.lock() =
            Some(ReflexHold { by: by.to_string(), doing, started: Instant::now(), ended: false });
    }

    /// The hold ended (escape released, model work stepping again, flee walk
    /// done). Idempotent — clearing an empty slot is nothing.
    pub fn clear_reflex_hold(&self) {
        *self.reflex_hold.lock() = None;
    }

    /// The label an interrupted call's result carries while a reflex holds the
    /// body — the reflex's own abort reason, not a generic "reflex".
    pub fn reflex_hold_by(&self) -> Option<String> {
        self.reflex_hold.lock().as_ref().map(|h| h.by.clone())
    }

    /// The bare `body.doing`/death-record fact while a reflex holds the body.
    /// `None` once the hold's work has ended — attribution (`by`) outlives the
    /// work, the "doing" claim must not.
    pub fn reflex_hold_doing(&self) -> Option<String> {
        self.reflex_hold.lock().as_ref().filter(|h| !h.ended).map(|h| h.doing.clone())
    }

    /// `reflex_hold_doing` with the hold's age, matching the queued-run
    /// `body.doing` format.
    pub fn reflex_hold_line(&self) -> Option<String> {
        self.reflex_hold
            .lock()
            .as_ref()
            .filter(|h| !h.ended)
            .map(|h| format!("{} ({}s in)", h.doing, h.started.elapsed().as_secs()))
    }

    pub fn craft_chain(&self) -> bool {
        !self.craft_chain_off.load(Ordering::Relaxed)
    }

    pub fn send(&self, ev: GameEvent) {
        // Counted before the tx guard so a chat line is never invisible to a
        // pending `wait{until:"chat"}` just because no brain is wired (tests).
        if matches!(ev, GameEvent::Chat { .. }) {
            self.chat_epoch.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(tx) = self.tx.lock().as_ref() {
            {
                // Epoch bumped under the buffer lock (A9): a drain holding the
                // same lock can never observe the event without its bump, and
                // a send can never land invisibly between take and snapshot.
                let mut buf = self.event_buf.lock();
                buf.push(ev);
                self.event_epoch.fetch_add(1, Ordering::SeqCst);
            }
            let _ = tx.send(());
        }
    }

    /// Take every pending event (turn start or mid-turn injection) and mark
    /// them seen by snapshotting the epoch — under the same lock sends bump
    /// it, so a send racing the drain stays pending (A9). There is no other
    /// way to mark events seen: the old post-drain flag clear is gone.
    pub fn drain_events(&self) -> Vec<GameEvent> {
        let mut buf = self.event_buf.lock();
        let drained = std::mem::take(&mut *buf);
        self.event_drained_epoch.store(self.event_epoch.load(Ordering::SeqCst), Ordering::SeqCst);
        drained
    }

    /// True while events are queued that no drain has consumed yet (the A9
    /// epoch pair; its race test pins the invariant). No production caller
    /// since `wait` moved body-side — kept as the pair's one honest probe.
    #[allow(dead_code)]
    pub fn events_pending(&self) -> bool {
        self.event_epoch.load(Ordering::SeqCst) != self.event_drained_epoch.load(Ordering::SeqCst)
    }

    /// Stash our own death message (from the chat handler) as the cause the
    /// tick thread will attach to the next death event.
    pub fn set_death_cause(&self, cause: String) {
        *self.death_cause.lock() = Some(cause);
    }

    /// Wire the movement knobs from config. (The per-turn movement budget is
    /// gone — Phase 6: movement yields the turn instead of being budget-gated;
    /// per-activity timeouts derived from `goto_cap_s` are the body's bound.)
    pub fn set_move_config(&self, goto_cap_s: u64) {
        self.goto_cap_s.store(goto_cap_s, Ordering::Relaxed);
    }

    /// The `wait` hang net (seconds). The all-zero test `Default` reads as
    /// the config default rather than "give up instantly".
    pub fn wait_cap_s(&self) -> u64 {
        match self.wait_cap_s.load(Ordering::Relaxed) {
            0 => 720,
            v => v,
        }
    }

    pub fn set_wait_cap(&self, secs: u64) {
        self.wait_cap_s.store(secs, Ordering::Relaxed);
    }

    pub fn goto_cap_s(&self) -> u64 {
        self.goto_cap_s.load(Ordering::Relaxed)
    }

    /// Bump the brain-turn sequence at each turn start; queue items are tagged
    /// with the seq current at enqueue time (re-plan rule: a newer turn's first
    /// enqueue flushes older items).
    pub fn bump_turn_seq(&self) -> u64 {
        self.turn_seq.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn current_turn_seq(&self) -> u64 {
        self.turn_seq.load(Ordering::Relaxed)
    }

    /// Remember a position observed while alive. Called from the tick ONLY when
    /// no death is in flight, so the value survives the death/respawn window
    /// intact and still names the spot where the items dropped.
    pub fn note_alive_pos(&self, pos: Option<Vec3>) {
        if let Some(p) = pos {
            *self.last_alive_pos.lock() = Some(p);
        }
    }

    /// Where he was standing before the death that is being reported now.
    /// `None` only if he died before any tick ever saw him alive.
    pub fn last_alive_pos(&self) -> Option<Vec3> {
        *self.last_alive_pos.lock()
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

    /// Track a tool result for the identical-failure loop breaker. Successes
    /// of OTHER tools don't erase evidence of a stuck one; a success only
    /// clears its own tool's failure signatures (the craft that finally works
    /// forgives the craft that kept failing). Returns the updated count for
    /// this failure signature (0 on success). Signatures hash the NORMALIZED
    /// content (A8): the turn fuse counts "no OakLog within 7m/12m" as one
    /// loop, so the escalation streak must too — hashing the raw text let
    /// per-attempt numbers hide a fixation from this layer while the fuse
    /// burned the turn on it.
    pub fn note_tool_result(&self, name: &str, content: &str, is_error: bool) -> u32 {
        use std::hash::{Hash, Hasher};
        let sig_of = |name: &str, content: &str| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (name, content).hash(&mut h);
            h.finish()
        };
        let mut counts = self.failure_counts.lock();
        if !is_error {
            // Cheap tool-name scoping: signatures embed the name, so success
            // clears by re-hashing known failure contents is impossible —
            // instead a success wipes the whole map only when it's the same
            // tool that was failing most. Simplest sufficient rule: leave the
            // map alone; plan turns clear it. (A tool that eventually
            // succeeded stops adding counts naturally.)
            return 0;
        }
        let sig = sig_of(name, &normalize_failure_key(content));
        // Bound the map — a chaotic turn can't grow it without limit.
        if counts.len() > 32 {
            counts.clear();
        }
        let e = counts.entry(sig).or_insert((0, String::new()));
        e.0 += 1;
        e.1 = content.chars().take(160).collect();
        e.0
    }

    /// Consume the failure record if any signature warrants escalation (≥3).
    /// Returns the count and the streak's last raw error text.
    pub fn take_failure_escalation(&self) -> Option<(u32, String)> {
        self.take_failure_escalation_at(3)
    }

    /// Consume the failure record if any signature has failed `threshold`+
    /// times. Unsafe turns use a higher threshold than safe ones: reasoning
    /// with a mob nearby is a risk, but a night-long identical-failure loop is
    /// how the bot dies to a Phantom mid-loop (live, 2026-07-22).
    pub fn take_failure_escalation_at(&self, threshold: u32) -> Option<(u32, String)> {
        let mut counts = self.failure_counts.lock();
        let max = counts.values().max_by_key(|(c, _)| *c).cloned();
        match max {
            Some((c, last)) if c >= threshold => {
                counts.clear();
                Some((c, last))
            }
            _ => None,
        }
    }

    /// Plan turns start with a clean slate — the whole point of forcing one.
    pub fn clear_failure_counts(&self) {
        self.failure_counts.lock().clear();
        self.clear_call_breakers();
    }

    /// Disarm both breakers. Called at every turn boundary (see the field docs):
    /// a breaker is a within-turn device, and a streak that outlives the turn
    /// that built it refuses the FIRST call of a turn the model just reasoned
    /// its way into — the model reads a fresh observation, decides, and is told
    /// "already failed 3 times" before anything ran (live 2026-07-28). Cross-turn
    /// fixation is `failure_counts`' job, and that survives this: it escalates to
    /// a plan turn instead of refusing the call.
    pub fn clear_call_breakers(&self) {
        self.call_breaker.lock().clear();
        self.error_breaker.lock().clear();
    }

    /// Key for the error breaker: the tool plus whatever names its subject
    /// (item/kind/entity/name arg). Coordinates deliberately excluded — they
    /// are the axis the spam varies on.
    fn subject_sig(name: &str, args: &serde_json::Value) -> (String, String) {
        let subject = ["item", "kind", "entity", "name"]
            .iter()
            .find_map(|k| args.get(*k).and_then(serde_json::Value::as_str))
            .unwrap_or_default();
        (name.to_string(), subject.to_string())
    }

    /// Digit-stripped error text: "too far (14m)" and "too far (9m)" must
    /// collapse into one signature or per-attempt numbers defeat the breaker.
    fn err_sig(content: &str) -> String {
        normalize_failure_key(content)
    }

    fn call_sig(name: &str, args: &serde_json::Value) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (name, args.to_string()).hash(&mut h);
        h.finish()
    }

    fn inv_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (item, n) in &self.snapshot.lock().inventory {
            (item, n).hash(&mut h);
        }
        h.finish()
    }

    /// Circuit breaker, checked BEFORE dispatching a tool call: if this exact
    /// (tool, args) call has already failed ≥3 times and neither the bot's
    /// position (>2 blocks) nor its inventory changed since the last failure,
    /// the call is refused — same premises, same result. Returns the refusal
    /// message; `None` means run it.
    pub fn check_call_blocked(&self, name: &str, args: &serde_json::Value) -> Option<String> {
        let sig = Self::call_sig(name, args);
        let breaker = self.call_breaker.lock();
        let f = breaker.get(&sig)?;
        if f.count < 3 {
            return None;
        }
        if f.last_at.elapsed() > BREAKER_STALE_AFTER {
            return None; // stale streak — the world has had time to change
        }
        let pos = self.snapshot.lock().pos;
        let moved = match (pos, f.last_pos) {
            (Some(a), Some(b)) => a.distance_to(b) > 2.0,
            _ => false,
        };
        if moved || self.inv_hash() != f.last_inv {
            return None; // premises changed — let it try again
        }
        Some(format!(
            "not executed — this exact {name} call has failed {} times with position and \
             inventory unchanged; last error: \"{}\"",
            f.count, f.last_error
        ))
    }

    /// Error-signature stage of the breaker: the same tool, on the same
    /// subject item, failing with the same (digit-stripped) error ≥4 times
    /// with position and inventory unchanged — regardless of the other args.
    /// Catches coordinate-varying spam the exact breaker can't (each call
    /// hashes differently). Checked from the same Guarded wrapper.
    pub fn check_error_blocked(&self, name: &str, args: &serde_json::Value) -> Option<String> {
        let key = Self::subject_sig(name, args);
        let breaker = self.error_breaker.lock();
        let f = breaker.get(&key)?;
        if f.count < ERROR_BREAKER_THRESHOLD {
            return None;
        }
        if f.last_at.elapsed() > BREAKER_STALE_AFTER {
            return None; // stale streak — the world has had time to change
        }
        let pos = self.snapshot.lock().pos;
        let moved = match (pos, f.last_pos) {
            (Some(a), Some(b)) => a.distance_to(b) > 2.0,
            _ => false,
        };
        if moved || self.inv_hash() != f.last_inv {
            return None;
        }
        let subject = if key.1.is_empty() { String::new() } else { format!(" with {}", key.1) };
        Some(format!(
            "not executed — {name}{subject} has failed {} times with the same error across \
             different targets; last error: \"{}\"",
            f.count, f.last_error
        ))
    }

    /// Record a dispatched call's outcome for the circuit breaker. A success
    /// clears its own signature; a failure bumps the count and re-stamps the
    /// premises (position + inventory) it failed under.
    pub fn note_call_outcome(&self, name: &str, args: &serde_json::Value, content: &str, is_error: bool) {
        // An interrupted call never ran to a verdict — a reflex (or a death)
        // took the body out from under it — so its outcome proves nothing
        // about the call itself, in either direction. Counting it as a failure
        // turned "the body was busy" into a `repeated_call` refusal claiming
        // the call "already failed from this same state" — false on both
        // clauses, 120 such refusals in one live day (2026-07-30). Not
        // counting it as a success either: an interrupted streak-holder must
        // not wipe a real streak.
        if is_error && content.contains("\"cause\":\"interrupted\"") {
            return;
        }
        let sig = Self::call_sig(name, args);
        let key = Self::subject_sig(name, args);
        let mut breaker = self.call_breaker.lock();
        let mut err_breaker = self.error_breaker.lock();
        if !is_error {
            breaker.remove(&sig);
            err_breaker.remove(&key);
            return;
        }
        // Bound the maps — a chaotic session can't grow them without limit.
        if breaker.len() > 64 {
            breaker.clear();
        }
        if err_breaker.len() > 64 {
            err_breaker.clear();
        }
        let pos = self.snapshot.lock().pos;
        let inv = self.inv_hash();
        let e = breaker.entry(sig).or_insert(CallFailure {
            count: 0,
            last_error: String::new(),
            last_pos: pos,
            last_inv: inv,
            last_at: Instant::now(),
        });
        // A streak that went quiet long enough to go stale starts over rather
        // than resuming where it left off — otherwise a single fresh failure
        // re-arms a block built minutes ago, and the decay buys nothing.
        if e.last_at.elapsed() > BREAKER_STALE_AFTER {
            e.count = 0;
        }
        e.count += 1;
        e.last_error = content.chars().take(160).collect();
        e.last_pos = pos;
        e.last_inv = inv;
        e.last_at = Instant::now();
        // Error-signature stage: count same-tool/same-subject/same-error
        // failures across DIFFERENT args. A changed error text resets the
        // streak (progress of a sort — a new failure mode is new information).
        let sig_now = Self::err_sig(content);
        let e = err_breaker.entry(key).or_insert(CallFailure {
            count: 0,
            last_error: String::new(),
            last_pos: pos,
            last_inv: inv,
            last_at: Instant::now(),
        });
        if Self::err_sig(&e.last_error) != sig_now || e.last_at.elapsed() > BREAKER_STALE_AFTER {
            e.count = 0;
        }
        e.count += 1;
        e.last_error = content.chars().take(160).collect();
        e.last_pos = pos;
        e.last_inv = inv;
        e.last_at = Instant::now();
    }

    /// Mark the bot's current column visited (cheap; called from the tick
    /// snapshot build). The set grows by chunks actually walked, so it stays
    /// small for any realistic session.
    pub fn note_visit(&self, pos: Vec3) {
        self.visited_cols.lock().insert(((pos.x.floor() as i32) >> 4, (pos.z.floor() as i32) >> 4));
    }

    /// Point the death ledger at its file and load what is already there.
    /// Called once at startup, beside the plan and the spatial memory.
    pub fn open_death_log(&self, path: std::path::PathBuf) {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            let mut log = self.death_log.lock();
            for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                match serde_json::from_str::<DeathRecord>(line) {
                    Ok(r) => log.push(r),
                    Err(e) => tracing::warn!("death log line unreadable: {e}"),
                }
            }
            tracing::info!("death log: {} previous death(s)", log.len());
        }
        *self.deaths_path.lock() = Some(path);
    }

    /// Record a death, durably.
    ///
    /// THE POINT: until this landed, a death's cause had a lifetime of one
    /// turn. `GameEvent::Died` states it once and is gone; the death-site
    /// pointer expires with the item-despawn clock five minutes later; and the
    /// only durable channel — his own memory — is written by the `remember`
    /// tool, which he mostly does not call. Live 2026-07-28 he fell at
    /// (-24,-59,12) and lost everything, and the single `remember` in 4549
    /// actions recorded where he landed and what he had lost, no cause. The
    /// next thing he did was dig down again.
    ///
    /// Three witnessed facts and nothing else: where, what the server said
    /// killed him, and what his body was mid-way through. No lesson is drawn
    /// and no technique named — that would be the harness teaching the game
    /// (.claude/skills/harness-not-oracle), and the conclusion is his to reach.
    /// It is also NOT written into his memory: A17 reserves that store for his
    /// own voice, and a harness-authored "I died…" would come back to him as
    /// something he thinks he remembered.
    pub fn note_death_record(
        &self,
        pos: Option<Vec3>,
        cause: Option<String>,
        doing: Option<String>,
    ) {
        let rec = DeathRecord {
            pos: pos.map(|p| (p.x.round() as i32, p.y.round() as i32, p.z.round() as i32)),
            cause,
            doing,
            unix_s: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        };
        // Append before anything else can fail: a crash right after a death is
        // exactly the case this record exists for.
        if let Some(path) = self.deaths_path.lock().as_ref() {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            match (serde_json::to_string(&rec), std::fs::OpenOptions::new().create(true).append(true).open(path)) {
                (Ok(json), Ok(mut f)) => {
                    use std::io::Write as _;
                    if let Err(e) = writeln!(f, "{json}") {
                        tracing::warn!("death log append failed: {e}");
                    }
                }
                (Err(e), _) => tracing::warn!("death record serialize failed: {e}"),
                (_, Err(e)) => tracing::warn!("death log unopenable: {e}"),
            }
        }
        self.death_log.lock().push(rec);
    }

    /// The last `n` deaths, most recent first, each as one line of fact.
    pub fn recent_deaths(&self, n: usize) -> Vec<String> {
        self.death_log.lock().iter().rev().take(n).map(DeathRecord::line).collect()
    }

    /// Save spatial memory (explored chunk columns + block sightings) to
    /// `path`. Called from the SIGTERM handoff: restarts used to wipe the
    /// exploration ledger while the plan persisted — the inverted half of
    /// persistence (every restart re-read "nowhere yet — every direction is
    /// unexplored", live 2026-07-22). Sighting freshness is stored as age so
    /// `Instant` survives the roundtrip.
    pub fn save_spatial(&self, path: &std::path::Path) {
        let visited: Vec<(i32, i32)> = self.visited_cols.lock().iter().copied().collect();
        let sightings: Vec<(String, i32, i32, i32, u64)> = self
            .block_sightings
            .lock()
            .iter()
            .flat_map(|(kind, v)| {
                let name = format!("{kind:?}");
                v.iter()
                    .map(move |(p, at)| (name.clone(), p.x, p.y, p.z, at.elapsed().as_secs()))
            })
            .collect();
        let file = SpatialFile { visited, sightings };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        match serde_json::to_string(&file) {
            Ok(json) => {
                if let Err(e) = std::fs::write(path, json) {
                    tracing::warn!("spatial save failed ({}): {e}", path.display());
                }
            }
            Err(e) => tracing::warn!("spatial serialize failed: {e}"),
        }
    }

    /// Load spatial memory saved by `save_spatial`. Live sightings have no
    /// time window — they die by disproof (P4) or the per-kind cap — so the
    /// 1h staleness cut below is this function's own restart policy: a
    /// sighting more than an hour old at load time predates the downtime and
    /// is dropped rather than resumed. The rest resume with age preserved.
    /// (The old comment cited a `remembered_block` 1h window; no such
    /// function or window exists — HARNESS_FIXPLAN D6.)
    pub fn load_spatial(&self, path: &std::path::Path) {
        use std::str::FromStr;
        let Ok(raw) = std::fs::read_to_string(path) else { return };
        let Ok(file) = serde_json::from_str::<SpatialFile>(&raw) else {
            tracing::warn!("spatial file unreadable ({}) — starting fresh", path.display());
            return;
        };
        self.visited_cols.lock().extend(file.visited);
        let now = Instant::now();
        let mut mem = self.block_sightings.lock();
        for (name, x, y, z, age_s) in file.sightings {
            if age_s >= 60 * 60 {
                continue;
            }
            let Ok(kind) = BlockKind::from_str(&crate::skills::fold_name(&name)) else { continue };
            let at = now.checked_sub(Duration::from_secs(age_s)).unwrap_or(now);
            mem.entry(kind).or_default().push((BlockPos::new(x, y, z), at));
        }
        // Restore newest-first order per kind (insertion above is unordered).
        for v in mem.values_mut() {
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.truncate(8);
        }
    }

    /// Fold a batch of line-of-sight-verified block sightings into spatial
    /// memory. Per kind: dedupe by position, newest first, capped so the map
    /// stays bounded.
    pub fn note_block_sightings<I: IntoIterator<Item = (BlockKind, BlockPos)>>(&self, it: I) {
        const PER_KIND_CAP: usize = 8;
        let now = Instant::now();
        let mut mem = self.block_sightings.lock();
        for (kind, pos) in it {
            let v = mem.entry(kind).or_default();
            v.retain(|(p, _)| *p != pos);
            v.insert(0, (pos, now));
            v.truncate(PER_KIND_CAP);
        }
    }

    /// Remove one remembered sighting: the eye resolved `pos` and `kind` is no
    /// longer there (disproof — HARNESS_FIXPLAN P4). Pure mutation hook; the
    /// perception pass decides WHEN a memory counts as disproven. Returns
    /// whether a sighting was actually removed; an empty kind entry is dropped
    /// so "no sightings" and "kind never seen" stay the same state.
    pub fn remove_block_sighting(&self, kind: BlockKind, pos: BlockPos) -> bool {
        let mut mem = self.block_sightings.lock();
        let Some(v) = mem.get_mut(&kind) else { return false };
        let before = v.len();
        v.retain(|(p, _)| *p != pos);
        let removed = v.len() < before;
        if v.is_empty() {
            mem.remove(&kind);
        }
        removed
    }

    /// Drop surface-column memories far enough away that they can no longer
    /// appear on any grid the bot could render from here. Memory is a tier of
    /// the observation, not an archive.
    pub fn prune_seen_columns(&self, at: Vec3) {
        const KEEP_RADIUS: i32 = 64;
        let mut cols = self.seen_columns.lock();
        if cols.len() < 8192 {
            return;
        }
        let (cx, cz) = (at.x.floor() as i32, at.z.floor() as i32);
        cols.retain(|(x, z), _| (x - cx).abs() <= KEEP_RADIUS && (z - cz).abs() <= KEEP_RADIUS);
    }

    /// What the eye once saw on top of this world column, if anything.
    pub fn remembered_column(&self, x: i32, z: i32) -> Option<BlockKind> {
        self.seen_columns.lock().get(&(x, z)).map(|(k, _)| *k)
    }


    /// Stamp where we just died (drops a fresh site over any older one — the
    /// newest death is the one with recoverable items).
    pub fn set_death_site(&self, pos: Vec3, cause: Option<String>) {
        *self.death_site.lock() = Some(DeathSite { pos, at: Instant::now(), cause });
    }

    /// What the body is in the middle of, as the observation would name it —
    /// the queue label for a queued run, else the activity's own variant. Read
    /// at the death tick, where it is the only remaining trace of the decision
    /// that got him killed (`GameEvent::Died::doing`).
    pub fn doing_label(&self) -> Option<String> {
        // A combat engagement is body work too — a death mid-fight must say
        // so, or the record is a location and nothing else.
        if let Some(label) = crate::combat::death_label(self) {
            return Some(label);
        }
        // A reflex holding the body outranks whatever sits (starved) in the
        // activity slot: a death mid-flee or mid-escape must say so, and the
        // stalled activity wasn't what the body was doing.
        if let Some(line) = self.reflex_hold_doing() {
            return Some(line);
        }
        {
            let slot = self.activity.lock();
            if let Some(run) = slot.as_ref() {
                return run.queue_label.clone().or_else(|| Some(run.kind.doing_phrase()));
            }
        }
        // The defensive reflex mid-defense is body work too: a death then must
        // say so ("you were defending yourself against the Zombie at the
        // time") — before this, a death with only the reflex in flight
        // recorded a location and nothing else.
        self.defending_line()
    }

    /// The unresolved death site, if it is still worth acting on. Clears
    /// itself once the bot has reached it (within 3 blocks — the reminder's
    /// job is done; the `items` percepts take over from there) or once the
    /// drops are gone (stop steering at a ghost).
    ///
    /// That deadline is the vanilla despawn timer, 5 minutes from the moment
    /// the items hit the ground — not the 15 it used to be, which kept the
    /// pointer up for ten minutes after there was anything left to walk back
    /// to. The window is genuinely short: it is the whole reason the pointer
    /// exists rather than being left to memory.
    pub fn active_death_site(&self, bot_pos: Option<Vec3>) -> Option<(Vec3, u64, Option<String>)> {
        let mut slot = self.death_site.lock();
        let site = slot.as_ref()?;
        let age_s = site.at.elapsed().as_secs();
        let arrived = bot_pos.is_some_and(|p| p.distance_to(site.pos) <= 3.0);
        if arrived || age_s > ITEM_DESPAWN_S {
            *slot = None;
            return None;
        }
        Some((site.pos, age_s, site.cause.clone()))
    }

    /// Replace the standing plan (clearing per-step status, stamping fresh
    /// provenance) and write it through to disk (best-effort — a failed write
    /// keeps the in-memory plan authoritative for this run).
    pub fn set_plan(
        &self,
        plan: &str,
        pos: Option<(i32, i32, i32)>,
        done_when: std::collections::BTreeMap<u32, DoneWhen>,
    ) {
        *self.current_plan.lock() = plan.to_string();
        *self.plan_meta.lock() = PlanMeta {
            set_at_epoch: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            set_pos: pos,
            done: Default::default(),
            from_previous_session: false,
            done_when,
        };
        self.persist_plan();
    }

    /// Evaluate every open step's `done_when` against the current snapshot and
    /// stamp the ones whose evidence holds. Called once per observation build —
    /// this is the harness's verify half of the contract (his call named the
    /// evidence; the world confirms it).
    pub fn verify_plan(&self) {
        let (pos, inventory, visible) = {
            let snap = self.snapshot.lock();
            (snap.pos, snap.inventory.clone(), snap.visible.clone())
        };
        let mut newly_done = false;
        {
            let mut meta = self.plan_meta.lock();
            let set_y = meta.set_pos.map(|(_, y, _)| y);
            let open: Vec<(u32, DoneWhen)> = meta
                .done_when
                .iter()
                .filter(|(n, _)| !meta.done.contains(n))
                .map(|(n, p)| (*n, p.clone()))
                .collect();
            for (n, pred) in open {
                if pred.holds(pos, &inventory, &visible, set_y) {
                    meta.done.insert(n);
                    newly_done = true;
                }
            }
        }
        if newly_done {
            self.persist_plan();
        }
    }

    pub fn plan(&self) -> String {
        self.current_plan.lock().clone()
    }

    /// Mark one 1-based numbered step done. Returns the next open step's text
    /// (`Ok(None)` = every numbered step is done), or an error naming the
    /// valid step numbers.
    pub fn mark_plan_step_done(&self, step: u32) -> Result<Option<String>, String> {
        let plan = self.plan();
        let steps = plan_steps(&plan);
        if steps.is_empty() {
            return Err("you have no standing plan — set one with set_plan".to_string());
        }
        if !steps.iter().any(|(n, _)| *n == step) {
            let nums: Vec<String> = steps.iter().map(|(n, _)| n.to_string()).collect();
            return Err(format!("no step {step} in the plan — steps are {}", nums.join(", ")));
        }
        let next = {
            let mut meta = self.plan_meta.lock();
            meta.done.insert(step);
            steps.iter().find(|(n, _)| !meta.done.contains(n)).map(|(_, t)| t.clone())
        };
        self.persist_plan();
        Ok(next)
    }

    /// The plan as the model sees it: each numbered line prefixed with its
    /// status (`[done]` / `[next]`), plus a provenance line — how old the plan
    /// is, where it was written, and whether a disconnect happened since.
    pub fn plan_rendered(&self) -> String {
        let plan = self.plan();
        if plan.is_empty() {
            return plan;
        }
        // Snapshot values for the done_when fact suffixes; taken before the
        // meta lock (verify_plan uses the same order).
        let (pos, inventory) = {
            let snap = self.snapshot.lock();
            (snap.pos, snap.inventory.clone())
        };
        let meta = self.plan_meta.lock().clone();
        let set_y = meta.set_pos.map(|(_, y, _)| y);
        let steps = plan_steps(&plan);
        let next = steps.iter().map(|(n, _)| *n).find(|n| !meta.done.contains(n));
        let mut out: Vec<String> = Vec::new();
        for line in plan.lines() {
            let n = parse_step_no(line);
            // Open steps carry their completion evidence + where the world
            // currently stands on it (facts only — the predicate is his own).
            let suffix = n
                .filter(|n| !meta.done.contains(n))
                .and_then(|n| meta.done_when.get(&n))
                .map(|p| format!(" ({})", p.rendered(pos, &inventory, set_y)))
                .unwrap_or_default();
            match n {
                Some(n) if meta.done.contains(&n) => out.push(format!("[done] {line}")),
                Some(n) if Some(n) == next => out.push(format!("[next] {line}{suffix}")),
                Some(_) => out.push(format!("{line}{suffix}")),
                None => out.push(line.to_string()),
            }
        }
        let mut stamp: Vec<String> = Vec::new();
        if meta.set_at_epoch > 0 {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(meta.set_at_epoch);
            let mins = now.saturating_sub(meta.set_at_epoch) / 60;
            stamp.push(if mins < 60 {
                format!("set {mins}m ago")
            } else {
                format!("set {}h{}m ago", mins / 60, mins % 60)
            });
        }
        if let Some((x, y, z)) = meta.set_pos {
            stamp.push(format!("at ({x},{y},{z})"));
        }
        if meta.from_previous_session {
            // Fact only (harness-not-oracle): what to do about a stale plan is
            // his call — "check it still applies" was advice.
            stamp.push("you've disconnected since".to_string());
        }
        if !stamp.is_empty() {
            out.push(format!("(plan {})", stamp.join(", ")));
        }
        out.join("\n")
    }

    /// Load the persisted plan + meta at startup. Accepts the JSON format and,
    /// for files written before meta existed, plain text. Anything loaded here
    /// predates this session, so `from_previous_session` is always set.
    pub fn load_plan(&self, path: &std::path::Path) {
        let Ok(raw) = std::fs::read_to_string(path) else { return };
        let (plan, mut meta) = match serde_json::from_str::<PlanFile>(&raw) {
            Ok(f) => (f.plan, f.meta),
            Err(_) => (raw.trim().to_string(), PlanMeta::default()),
        };
        meta.from_previous_session = true;
        *self.current_plan.lock() = plan;
        *self.plan_meta.lock() = meta;
    }

    fn persist_plan(&self) {
        if let Some(path) = self.plan_file.lock().as_ref() {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let file = PlanFile {
                plan: self.plan(),
                meta: self.plan_meta.lock().clone(),
            };
            match serde_json::to_string_pretty(&file) {
                Ok(json) => {
                    if let Err(e) = std::fs::write(path, json) {
                        tracing::warn!("plan write failed ({}): {e}", path.display());
                    }
                }
                Err(e) => tracing::warn!("plan serialize failed: {e}"),
            }
        }
    }

    /// Current day-time tick (0..24000), extrapolated from the last `SetTime`
    /// anchor at 20 game ticks per wall-clock second times the server's rate.
    /// `None` until the first time packet lands.
    pub fn day_time_now(&self) -> Option<u64> {
        let clock = self.day_time.lock().clone()?;
        let advanced = (clock.at.elapsed().as_secs_f64() * 20.0 * clock.rate as f64) as u64;
        Some((clock.base_ticks + advanced) % 24000)
    }

    /// True when `msg` is a near-duplicate of something we ourselves said
    /// recently (the `<you (...)>` lines the chat handler stashes). Guards both
    /// chat paths against the acknowledge-loop failure mode: a model that keeps
    /// re-answering its recall/idle context re-says the same line every turn.
    pub fn is_repeat_chat(&self, msg: &str) -> bool {
        let candidate = chat_tokens(msg);
        if candidate.is_empty() {
            return false;
        }
        let chat = self.recent_chat.lock();
        chat.iter()
            .filter_map(|l| l.strip_prefix("<you ").and_then(|r| r.split_once("> ")).map(|(_, m)| m))
            .any(|own| {
                let prev = chat_tokens(own);
                if prev.is_empty() {
                    return false;
                }
                let shared = candidate.iter().filter(|t| prev.contains(*t)).count();
                let union = candidate.len() + prev.len() - shared;
                shared * 10 >= union * 7 // token-set Jaccard ≥ 0.7
            })
    }
}

/// Lowercased alphanumeric token set for repeat-chat comparison.
fn chat_tokens(s: &str) -> std::collections::HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threat wake is a single consumed flag: bursts collapse to one
    /// forced plan turn, and the turn that reads it clears it — wakes never
    /// stack turns (doctrine 2026-07-30).
    #[test]
    fn the_threat_wake_flag_is_consumed_once() {
        let s = Shared::default();
        assert!(!s.take_threat_wake(), "nothing raised: nothing to take");
        s.note_threat_wake();
        s.note_threat_wake(); // a burst of wakes before the brain gets there
        assert!(s.take_threat_wake(), "one plan turn bought");
        assert!(!s.take_threat_wake(), "…and exactly one");
    }

    /// The defense's visibility is a LIVE fact: fresh after a swing (and the
    /// death record reads the same words), gone once the last swing is stale —
    /// there is nothing to clear, staleness IS the end of the claim.
    #[test]
    fn defending_line_reports_only_a_live_defense() {
        let s = Shared::default();
        assert!(s.defending_line().is_none());
        assert!(s.doing_label().is_none());
        s.note_defensive_swing("Zombie".into());
        assert_eq!(s.defending_line().as_deref(), Some("defending yourself against the Zombie"));
        // A death mid-defense records what the body was doing.
        assert_eq!(s.doing_label().as_deref(), Some("defending yourself against the Zombie"));
        // Stale (past DEFEND_LINGER): the fight ended or moved on.
        s.defending.lock().as_mut().unwrap().last_swing =
            Instant::now() - DEFEND_LINGER - Duration::from_millis(1);
        assert!(s.defending_line().is_none(), "a stale swing is not a live defense");
        assert!(s.doing_label().is_none());
    }

    /// A QUEUED call's failure must reach the breaker, and its ack must not
    /// clear it. Live 2026-07-29: `hit{"target":"#16"}` at a birch trunk 6 m
    /// overhead, 39 times — every call answered `ok:true, queued`, every one
    /// failing `unreachable` about a second later, and the breaker never once
    /// armed, because the only thing it ever saw was the ack. He stood under
    /// the tree tapping at it.
    ///
    /// The two halves are tested together because either alone still loops:
    /// counting the failures but clearing on each ack nets to zero.
    #[test]
    fn a_queued_calls_failure_arms_the_breaker_and_its_ack_does_not_clear_it() {
        let s = Shared::default();
        let args = serde_json::json!({"target": "#16"});
        let ack = r#"{"ok":true,"queued":"breaking #16 (BirchTree)","position":0}"#;
        let err = r#"{"ok":false,"block":"BirchLog","broke":[],"got":0,"cause":"unreachable"}"#;
        // The ack is not an outcome — Guarded skips the breaker for it.
        assert!(crate::controls::is_queue_ack(ack), "the ack shape must be recognised");
        assert!(!crate::controls::is_queue_ack(err), "a real outcome is not an ack");
        for _ in 0..3 {
            // What the pump does when the body reports the failure.
            s.note_call_outcome("hit", &args, err, true);
        }
        let msg = s
            .check_call_blocked("hit", &args)
            .expect("three async failures of the same call must block the fourth");
        assert!(msg.contains("3 times") && msg.contains("unreachable"), "{msg}");
        // And the streak survives further acks: the old path called
        // note_call_outcome(.., is_error=false) on every one of them, which
        // removed the signature and reset the count to zero.
        assert!(
            s.check_call_blocked("hit", &args).is_some(),
            "an ack must not disarm a streak the body's failures built"
        );
    }

    /// An interrupted call never ran — a reflex took the body out from under
    /// it — so it must not arm the breaker. Live 2026-07-30: retrying a `goto`
    /// into a low-health flee (rational — the walk was cut down, not proven
    /// wrong) built a streak, and the breaker then refused the same call with
    /// "already failed from this same state" — 120 such refusals in one day,
    /// each one a false claim about a call that was never tested. Nor may an
    /// interruption CLEAR a real streak: it says nothing in that direction
    /// either.
    #[test]
    fn call_breaker_ignores_interrupted_outcomes() {
        let s = Shared::default();
        let args = serde_json::json!({"target": "-31,63,26", "allow_break": true});
        let cut = r#"{"ok":false,"by":"preempted: retreating at low health","cause":"interrupted","note":"something else took over"}"#;
        for _ in 0..5 {
            s.note_call_outcome("goto", &args, cut, true);
        }
        assert!(
            s.check_call_blocked("goto", &args).is_none(),
            "interruptions are not failures of the call — no streak"
        );
        assert!(s.check_error_blocked("goto", &args).is_none(), "nor for the error breaker");
        // A real streak stands through an interruption.
        let err = r#"{"ok":false,"at":[-3,60,-20],"cause":"unreachable","note":"no route reached it"}"#;
        for _ in 0..3 {
            s.note_call_outcome("goto", &args, err, true);
        }
        assert!(s.check_call_blocked("goto", &args).is_some(), "three real failures block");
        s.note_call_outcome("goto", &args, cut, true);
        assert!(
            s.check_call_blocked("goto", &args).is_some(),
            "an interruption must not disarm a streak real failures built"
        );
    }

    /// The hold is the reflex's visibility: `by` labels the kills, `doing`
    /// (with its age) is the `body.doing` line and the death record, and a
    /// cleared hold leaves nothing behind.
    #[test]
    fn reflex_hold_labels_kills_and_body_doing_until_cleared() {
        let s = Shared::default();
        assert!(s.reflex_hold_by().is_none());
        assert!(s.reflex_hold_line().is_none());
        s.note_reflex_hold(
            "preempted: retreating at low health",
            "fleeing the Zombie toward (-34, 37)".to_string(),
        );
        assert_eq!(s.reflex_hold_by().as_deref(), Some("preempted: retreating at low health"));
        assert_eq!(
            s.reflex_hold_line().as_deref(),
            Some("fleeing the Zombie toward (-34, 37) (0s in)")
        );
        // The death record names the hold, not the starved activity slot.
        assert_eq!(s.doing_label().as_deref(), Some("fleeing the Zombie toward (-34, 37)"));
        // Work over, interrupt window still open: `by` keeps labeling kills,
        // the "doing" claim stops (it would be a stale fact).
        s.reflex_hold.lock().as_mut().unwrap().ended = true;
        assert_eq!(s.reflex_hold_by().as_deref(), Some("preempted: retreating at low health"));
        assert!(s.reflex_hold_line().is_none(), "an ended hold is not 'doing' anything");
        assert!(s.doing_label().is_none());
        s.clear_reflex_hold();
        assert!(s.reflex_hold_by().is_none());
        assert!(s.doing_label().is_none());
    }

    #[test]
    fn call_breaker_blocks_third_identical_failure_until_premises_change() {
        let s = Shared::default();
        let args = serde_json::json!({"item": "BirchLog", "x": -16, "y": 53, "z": 21});
        let err = "don't have BirchLog in your hotbar — equip it first";
        for _ in 0..2 {
            assert!(s.check_call_blocked("use_item", &args).is_none());
            s.note_call_outcome("use_item", &args, err, true);
        }
        assert!(s.check_call_blocked("use_item", &args).is_none(), "2 failures: still allowed");
        s.note_call_outcome("use_item", &args, err, true);
        let msg = s.check_call_blocked("use_item", &args).expect("3rd identical failure blocks");
        assert!(msg.contains("3 times"), "{msg}");
        assert!(msg.contains(err), "refusal quotes the underlying error: {msg}");
        // Different args are a different signature — never blocked.
        let other = serde_json::json!({"item": "Cobblestone"});
        assert!(s.check_call_blocked("use_item", &other).is_none());
        // Inventory change invalidates the premises — allowed again.
        s.snapshot.lock().inventory.push(("BirchLog".into(), 1));
        assert!(s.check_call_blocked("use_item", &args).is_none(), "inventory changed: retry ok");
        // A success clears the signature entirely.
        s.note_call_outcome("use_item", &args, "used", false);
        s.snapshot.lock().inventory.clear();
        assert!(s.check_call_blocked("use_item", &args).is_none());
    }

    #[test]
    fn error_breaker_blocks_coordinate_varying_spam() {
        // The live 2026-07-23 shape: place_block Torch at y=57,58,59,… — every
        // call a fresh exact-breaker signature, every result the same "you
        // don't have any Torch". The error breaker must stop the streak.
        let s = Shared::default();
        s.snapshot.lock().pos = Some(Vec3 { x: 0.0, y: 64.0, z: 0.0 });
        let err = "you don't have any Torch — get some first";
        let first = 57;
        let last = first + ERROR_BREAKER_THRESHOLD as i64;
        for y in first..last {
            let args = serde_json::json!({"item": "Torch", "x": -16, "y": y, "z": 22});
            assert!(s.check_call_blocked("place_block", &args).is_none(), "exact breaker can't see this");
            assert!(s.check_error_blocked("place_block", &args).is_none(), "under threshold at y={y}");
            s.note_call_outcome("place_block", &args, err, true);
        }
        let next = serde_json::json!({"item": "Torch", "x": -16, "y": last, "z": 22});
        let msg = s
            .check_error_blocked("place_block", &next)
            .expect("the threshold-th same-error failure blocks");
        assert!(
            msg.contains("Torch") && msg.contains(&format!("{ERROR_BREAKER_THRESHOLD} times")),
            "{msg}"
        );
        // A different item is a different subject — allowed.
        let dirt = serde_json::json!({"item": "Dirt", "x": -16, "y": 61, "z": 22});
        assert!(s.check_error_blocked("place_block", &dirt).is_none());
        // Numbers inside the error must not defeat the signature.
        let s2 = Shared::default();
        s2.snapshot.lock().pos = Some(Vec3 { x: 0.0, y: 64.0, z: 0.0 });
        for i in 0..ERROR_BREAKER_THRESHOLD as usize {
            let d = [14, 9, 11, 7][i % 4];
            let args = serde_json::json!({"item": "Bucket", "x": i, "y": 60, "z": 0});
            s2.note_call_outcome("use_item_on_block", &args, &format!("too far to use Bucket there ({d}m, reach ~4.5m)"), true);
        }
        assert!(s2.check_error_blocked("use_item_on_block", &serde_json::json!({"item":"Bucket","x":9,"y":60,"z":0})).is_some());
        // Inventory change lifts the block (he finally got torches).
        s.snapshot.lock().inventory.push(("Torch".into(), 4));
        assert!(s.check_error_blocked("place_block", &next).is_none());
        // A changed error text resets the streak: new failure mode, new info.
        let s3 = Shared::default();
        s3.snapshot.lock().pos = Some(Vec3 { x: 0.0, y: 64.0, z: 0.0 });
        for y in 0..3 {
            let args = serde_json::json!({"item": "Torch", "y": y});
            s3.note_call_outcome("place_block", &args, "you don't have any Torch — get some first", true);
        }
        s3.note_call_outcome("place_block", &serde_json::json!({"item":"Torch","y":9}),
            "can't see (0,9,0) from here", true);
        assert!(s3.check_error_blocked("place_block", &serde_json::json!({"item":"Torch","y":10})).is_none(),
            "error changed → streak reset");
    }

    #[test]
    fn call_breaker_unblocks_after_moving() {
        let s = Shared::default();
        s.snapshot.lock().pos = Some(Vec3 { x: 0.0, y: 64.0, z: 0.0 });
        let args = serde_json::json!({"x": -11, "y": 62, "z": 23});
        for _ in 0..3 {
            s.note_call_outcome("use_chest", &args, "you can't see (-11,62,23) from here", true);
        }
        assert!(s.check_call_blocked("use_chest", &args).is_some());
        // Moving >2 blocks invalidates reach/visibility premises.
        s.snapshot.lock().pos = Some(Vec3 { x: 5.0, y: 64.0, z: 0.0 });
        assert!(s.check_call_blocked("use_chest", &args).is_none());
    }

    /// A breaker is a within-turn device. Live 2026-07-28: Emil reasoned out
    /// that his CraftingTable was in the backpack rather than the hotbar,
    /// opened the next turn acting on that, and the FIRST call of that turn
    /// came back `repeated_call` — refused on a streak built before he had
    /// read the observation he was now answering. The turn boundary disarms it.
    #[test]
    fn a_breaker_streak_does_not_survive_the_turn_that_built_it() {
        let s = Shared::default();
        s.snapshot.lock().pos = Some(Vec3 { x: 0.0, y: 64.0, z: 0.0 });
        let args = serde_json::json!({"intent": "hand", "item": "CraftingTable", "target": "0,63,0"});
        let err = r#"{"ok":false,"note":"CraftingTable is in your backpack, not your hotbar"}"#;
        for _ in 0..ERROR_BREAKER_THRESHOLD {
            s.note_call_outcome("use", &args, err, true);
        }
        assert!(s.check_call_blocked("use", &args).is_some(), "blocked inside the turn");
        assert!(s.check_error_blocked("use", &args).is_some(), "blocked inside the turn");

        // Next turn. Nothing about the world has changed — he has not moved and
        // his inventory is identical — but the decision behind the call has.
        s.clear_call_breakers();
        assert!(s.check_call_blocked("use", &args).is_none(), "a new turn's first call runs");
        assert!(s.check_error_blocked("use", &args).is_none(), "a new turn's first call runs");
    }

    /// A breaker may say "not like that, not right now". It may not say "never
    /// again". Live 2026-07-27: sealed in deepslate at (66,-46,4), `hit` was
    /// blocked, and both release conditions — move more than 2 blocks, change
    /// inventory — required the blocked verb to satisfy. Seventeen minutes of
    /// pre-dispatch refusals with no path out that did not run through the one
    /// tool he was banned from. Time alone has to lift it.
    #[test]
    fn a_breaker_block_goes_stale_instead_of_lasting_forever() {
        let s = Shared::default();
        s.snapshot.lock().pos = Some(Vec3 { x: 66.0, y: -46.0, z: 4.0 });
        let args = serde_json::json!({"target": "66,-45,4"});
        let err = r#"{"ok":false,"at":[66,-45,4],"cause":"no_target","note":"not in sight"}"#;
        for _ in 0..ERROR_BREAKER_THRESHOLD {
            s.note_call_outcome("hit", &args, err, true);
        }
        assert!(s.check_call_blocked("hit", &args).is_some(), "fresh streak blocks the exact call");
        assert!(s.check_error_blocked("hit", &args).is_some(), "fresh streak blocks the verb");

        // He has not moved and has gained nothing — he cannot, without `hit`.
        // Only the clock advances.
        let stale = Instant::now() - BREAKER_STALE_AFTER - Duration::from_secs(1);
        for f in s.call_breaker.lock().values_mut() {
            f.last_at = stale;
        }
        for f in s.error_breaker.lock().values_mut() {
            f.last_at = stale;
        }
        assert!(
            s.check_call_blocked("hit", &args).is_none(),
            "a stale exact-call block lifts on its own"
        );
        assert!(
            s.check_error_blocked("hit", &args).is_none(),
            "a stale verb block lifts on its own"
        );

        // And the streak restarts from zero rather than re-arming on one more
        // failure — otherwise the decay buys a single attempt and nothing more.
        s.note_call_outcome("hit", &args, err, true);
        assert!(
            s.check_error_blocked("hit", &args).is_none(),
            "the next failure starts a new streak, it does not resume the old one"
        );
    }

    #[test]
    fn breaker_refusals_state_call_count_and_last_error_without_advice() {
        // A-O3: both breaker stages report facts — the call name, the
        // identical-failure count, and the last error verbatim. The old
        // paragraphs went on to prescribe what to do about it ("fix the
        // missing prerequisite", "update your plan with set_plan").
        let advice = ["set_plan", "prerequisite", "Do something", "WILL fail", "first"];
        let s = Shared::default();
        let args = serde_json::json!({"item": "Stick"});
        let err = "not enough OakPlanks — have 0, need 2";
        for _ in 0..3 {
            s.note_call_outcome("craft", &args, err, true);
        }
        let msg = s.check_call_blocked("craft", &args).expect("exact breaker trips at 3");
        assert!(msg.contains("craft") && msg.contains("3 times") && msg.contains(err), "{msg}");
        for a in advice {
            assert!(!msg.contains(a), "advice residue {a:?} in: {msg}");
        }
        // further failures reach the error-signature stage's own, higher bar
        for _ in 3..ERROR_BREAKER_THRESHOLD {
            s.note_call_outcome("craft", &args, err, true);
        }
        let other = serde_json::json!({"item": "Stick", "count": 2});
        let msg = s
            .check_error_blocked("craft", &other)
            .expect("error breaker trips at its threshold");
        assert!(
            msg.contains("craft")
                && msg.contains(&format!("{ERROR_BREAKER_THRESHOLD} times"))
                && msg.contains(err),
            "{msg}"
        );
        for a in advice {
            assert!(!msg.contains(a), "advice residue {a:?} in: {msg}");
        }
    }

    /// The name used to overclaim — nothing in here ever disproved anything
    /// (the review's D6 finding). Now it does: the forget half runs the real
    /// decision path (`percept::disproven_sightings` on a revisit pass) into
    /// the removal hook.
    #[test]
    fn block_sightings_remember_dedupe_and_forget_disproven() {
        let s = Shared::default();
        let a = BlockPos::new(2, 64, 1);
        let b = BlockPos::new(40, 64, 1);
        s.note_block_sightings([(BlockKind::BirchLog, a), (BlockKind::BirchLog, b)]);
        // Re-seeing `a` moves it to freshest, no duplicate.
        s.note_block_sightings([(BlockKind::BirchLog, a)]);
        assert_eq!(s.block_sightings.lock()[&BlockKind::BirchLog].len(), 2);
        // Freshest first — `known_places` renders in this order.
        assert_eq!(s.block_sightings.lock()[&BlockKind::BirchLog][0].0, a);
        assert_eq!(s.block_sightings.lock()[&BlockKind::BirchLog][1].0, b);
        // Unknown kind: nothing remembered.
        assert!(!s.block_sightings.lock().contains_key(&BlockKind::DiamondOre));

        // Forget-disproven: revisit `a` in a world where the birch is gone.
        // The pass resolves the position as empty and its verdict drives the
        // hook; `b`, beyond resolving range, keeps its memory.
        let w = {
            let mut w = crate::percept::fake::FakeWorld::new();
            w.ground(63, 10, BlockKind::GrassBlock);
            w
        };
        let mut ids = crate::percept::Ids::default();
        let set =
            crate::percept::build(&w, Vec3 { x: 0.5, y: 64.0, z: 0.5 }, &mut ids, |_, _, _, _| {});
        let remembered: Vec<(BlockKind, BlockPos)> = {
            let mem = s.block_sightings.lock();
            mem.iter().flat_map(|(k, v)| v.iter().map(move |&(p, _)| (*k, p))).collect()
        };
        let verdicts = crate::percept::disproven_sightings(&set, &remembered);
        assert_eq!(verdicts, vec![(BlockKind::BirchLog, a)], "only `a` was resolved");
        for (kind, pos) in verdicts {
            assert!(s.remove_block_sighting(kind, pos));
        }
        let mem = s.block_sightings.lock();
        assert_eq!(mem[&BlockKind::BirchLog].len(), 1);
        assert_eq!(mem[&BlockKind::BirchLog][0].0, b, "unresolved memory survives");
    }

    #[test]
    fn remove_block_sighting_deletes_only_the_disproven_position() {
        let s = Shared::default();
        let gone = BlockPos::new(-16, 62, 20);
        let still = BlockPos::new(-10, 63, 25);
        s.note_block_sightings([(BlockKind::BirchLog, gone), (BlockKind::BirchLog, still)]);

        assert!(s.remove_block_sighting(BlockKind::BirchLog, gone));
        {
            let mem = s.block_sightings.lock();
            let v = &mem[&BlockKind::BirchLog];
            assert_eq!(v.len(), 1);
            assert_eq!(v[0].0, still);
        }

        // Removing what isn't remembered is a no-op, for kind and pos alike.
        assert!(!s.remove_block_sighting(BlockKind::BirchLog, gone));
        assert!(!s.remove_block_sighting(BlockKind::DiamondOre, gone));

        // The last sighting of a kind takes the kind's entry with it —
        // "empty vec" must not become a third state next to "never seen".
        assert!(s.remove_block_sighting(BlockKind::BirchLog, still));
        assert!(!s.block_sightings.lock().contains_key(&BlockKind::BirchLog));
    }

    /// Pins the shared failure-key normalizer every repeated-failure layer
    /// derives its key through: digits stripped (per-attempt numbers collapse
    /// into one signature), then capped at 120 chars.
    #[test]
    fn normalize_failure_key_strips_digits_and_caps_length() {
        assert_eq!(normalize_failure_key("too far (14m)"), normalize_failure_key("too far (9m)"));
        assert_eq!(normalize_failure_key("too far (14m)"), "too far (m)");
        assert_ne!(
            normalize_failure_key("no OakLog within reach"),
            normalize_failure_key("no BirchLog within reach")
        );
        // Cap counts post-strip chars: 130 digits + 130 'a's keep all 120 'a's.
        let long = format!("{}{}", "7".repeat(130), "a".repeat(130));
        assert_eq!(normalize_failure_key(&long), "a".repeat(120));
        // The error breaker's signature IS the normalizer (behavior unchanged
        // by the A8 hook extraction).
        assert_eq!(Shared::err_sig("you can't see (-11,62,23) from here"), normalize_failure_key("you can't see (-11,62,23) from here"));
    }

    /// A death has to outlive the drops. The site pointer is a five-minute
    /// "your stuff is over there" note; the ledger is the answer to "has this
    /// killed me before", and before it existed the answer was always no —
    /// `GameEvent::Died` states the cause for one turn and `remember` is a
    /// tool he mostly does not call (one write in 4549 actions, 2026-07-28).
    #[test]
    fn a_death_is_recorded_with_its_cause_and_what_he_was_doing() {
        let dir = std::env::temp_dir().join(format!("emil-deaths-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("Emil.deaths.jsonl");

        let s = Shared::default();
        s.open_death_log(path.clone());
        s.note_death_record(
            Some(Vec3 { x: -24.0, y: -59.0, z: 12.0 }),
            Some("Emil fell from a high place".into()),
            Some("breaking the block at (-24,-60,12)".into()),
        );

        let line = s.recent_deaths(3).first().cloned().expect("one death recorded");
        assert!(line.contains("(-24,-59,12)"), "where: {line}");
        assert!(line.contains("fell from a high place"), "what killed him: {line}");
        assert!(line.contains("breaking the block at (-24,-60,12)"), "what he was doing: {line}");

        // And it survives the process — which is the entire point: the death
        // that teaches is the one still on file next session.
        let fresh = Shared::default();
        fresh.open_death_log(path);
        assert_eq!(fresh.recent_deaths(3), s.recent_deaths(3), "the ledger reloads from disk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Most recent first, and capped — the observation carries a short tail,
    /// not a biography.
    #[test]
    fn the_death_ledger_reports_newest_first() {
        let s = Shared::default();
        for y in [70.0, 60.0, 50.0, 40.0] {
            s.note_death_record(Some(Vec3 { x: 0.0, y, z: 0.0 }), None, None);
        }
        let recent = s.recent_deaths(3);
        assert_eq!(recent.len(), 3, "capped at the asked-for tail");
        assert!(recent[0].contains("(0,40,0)"), "newest first: {recent:?}");
        assert!(recent[2].contains("(0,60,0)"), "oldest of the tail last: {recent:?}");
        // A death with nothing recorded says so rather than inventing a cause.
        assert!(recent[0].contains("no death message"), "{recent:?}");
    }

    #[test]
    fn death_site_surfaces_then_clears_on_arrival() {
        let s = Shared::default();
        let site = Vec3 { x: -15.0, y: 66.0, z: 9.0 };
        s.set_death_site(site, Some("Emil fell from a high place".into()));
        let far = Some(Vec3 { x: 30.0, y: 64.0, z: 0.0 });
        let (pos, _age, cause) = s.active_death_site(far).expect("fresh death site is active");
        assert_eq!(pos.x, -15.0);
        // Reaching the site (within 3 blocks) resolves it — and it stays gone.
        let near = Some(Vec3 { x: -14.0, y: 66.0, z: 8.0 });
        assert!(s.active_death_site(near).is_none(), "arrival clears the site");
        assert!(s.active_death_site(far).is_none(), "cleared for good");
    }

    /// The 2026-07-27 regression, at the layer that caused it: the death site
    /// must be the place he DIED, not the place he woke up. Stamping the
    /// respawn point put the site inside its own 3-block arrival radius, so
    /// `active_death_site` cleared it against the very next observation and the
    /// pointer never rendered once across 66 post-death turns.
    #[test]
    fn death_site_stamped_at_the_respawn_point_would_clear_itself_immediately() {
        let s = Shared::default();
        let spawn = Vec3 { x: 8.0, y: 70.0, z: -2.0 };
        let where_he_died = Vec3 { x: 18.0, y: 12.0, z: 1.0 };

        // What the bug did: stamp where he is NOW (already respawned).
        s.set_death_site(spawn, None);
        assert!(
            s.active_death_site(Some(spawn)).is_none(),
            "a site stamped at the respawn point is dead on arrival — this is the bug"
        );

        // What the fix does: stamp the last position seen alive.
        s.note_alive_pos(Some(where_he_died));
        s.set_death_site(s.last_alive_pos().expect("a live tick recorded a position"), None);
        let (pos, _, _) = s
            .active_death_site(Some(spawn))
            .expect("the site survives the respawn and points back at the drops");
        assert_eq!((pos.x, pos.y, pos.z), (18.0, 12.0, 1.0));
    }

    #[test]
    fn digit_varying_failures_escalate_before_the_default_fuse() {
        // A8: the escalation streak keys through normalize_failure_key,
        // exactly like the turn fuse — "no OakLog within 7m/12m/9m" is ONE
        // failure repeating. It must reach the escalation threshold (3)
        // before the default turn fuse (4, config.rs `turn_fuse`) would end
        // the turn; with raw-content hashing these three hashed apart and the
        // fuse burned the turn on a loop this layer never saw.
        let s = Shared::default();
        assert_eq!(s.note_tool_result("mine", "no OakLog within 7m", true), 1);
        assert_eq!(s.note_tool_result("mine", "no OakLog within 12m", true), 2);
        assert_eq!(s.note_tool_result("mine", "no OakLog within 9m", true), 3);
        assert_eq!(
            s.take_failure_escalation(),
            Some((3, "no OakLog within 9m".to_string())),
            "escalates at 3, before the fuse's 4 — carrying the streak's last raw error"
        );
    }

    #[test]
    fn send_racing_the_post_drain_window_still_reads_pending_for_wait() {
        // A9: the old bool flag was cleared unconditionally by the brain
        // AFTER draining; a send landing between the drain and that clear
        // vanished and `wait` slept through the event. The epoch pair has no
        // clear to race: only a drain (which consumes the buffer) marks
        // events seen, so the interleaving drain → send → (former clear
        // point) leaves the event visible.
        let s = Shared::default();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        *s.tx.lock() = Some(tx);
        s.send(GameEvent::Spawned);
        assert!(s.events_pending());
        assert_eq!(s.drain_events().len(), 1);
        assert!(!s.events_pending(), "drained — nothing pending");
        // the racing send, after the drain returned
        s.send(GameEvent::Spawned);
        assert!(s.events_pending(), "a post-drain send must stay visible to wait");
        assert_eq!(s.drain_events().len(), 1);
        assert!(!s.events_pending());
        // an empty drain marks nothing extra as seen
        assert_eq!(s.drain_events().len(), 0);
        s.send(GameEvent::Spawned);
        assert!(s.events_pending());
    }

    #[test]
    fn escalation_thresholds_scale_with_safety() {
        let s = Shared::default();
        for _ in 0..4 {
            s.note_tool_result("craft", "not enough Stick — have 0, need 2", true);
        }
        // 4 identical failures: below the unsafe bar, above the safe one.
        assert!(s.take_failure_escalation_at(6).is_none(), "unsafe bar (6) not met");
        assert_eq!(
            s.take_failure_escalation_at(3),
            Some((4, "not enough Stick — have 0, need 2".to_string())),
            "safe bar (3) met"
        );
        assert!(s.take_failure_escalation_at(3).is_none(), "consumed");
    }

    #[test]
    fn repeat_chat_catches_acknowledge_loop_but_not_fresh_lines() {
        let s = Shared::default();
        s.push_chat(
            "<you (Emil)> Got it, thanks! I’ll keep stacking logs to raise the platform \
             above 24 blocks, light up nearby caves, and keep my hunger and saturation topped up."
                .into(),
        );
        // the real spam from ep-1784660439: same plan re-acknowledged with shuffled wording
        assert!(s.is_repeat_chat(
            "Got it, thanks! I’ll start stacking logs to get the platform high enough, \
             light up nearby caves, and keep my hunger and saturation topped up."
        ));
        // fresh content passes
        assert!(!s.is_repeat_chat("found a village across the river, heading over"));
        // other people's lines never count as our own
        s.push_chat("<M1neBot> emil, stop yapping go do something".into());
        assert!(!s.is_repeat_chat("emil, stop yapping go do something"));
    }

    #[test]
    fn turn_seq_bumps_monotonically() {
        let s = Shared::default();
        assert_eq!(s.current_turn_seq(), 0);
        assert_eq!(s.bump_turn_seq(), 1);
        assert_eq!(s.bump_turn_seq(), 2);
        assert_eq!(s.current_turn_seq(), 2);
    }

    #[test]
    fn step_numbers_parse_from_numbered_lines_only() {
        assert_eq!(parse_step_no("1. Mine dirt"), Some(1));
        assert_eq!(parse_step_no("  12) Craft planks"), Some(12));
        assert_eq!(parse_step_no("Mine dirt"), None);
        assert_eq!(parse_step_no("1 Mine dirt"), None);
        assert_eq!(parse_step_no(""), None);
    }

    #[test]
    fn plan_render_marks_done_and_next_and_stamps_provenance() {
        let s = Shared::default();
        s.set_plan("1. Get logs\n2. Craft planks\n3. Craft table", Some((-15, 56, 23)), Default::default());
        s.mark_plan_step_done(1).unwrap();
        let r = s.plan_rendered();
        assert!(r.contains("[done] 1. Get logs"), "{r}");
        assert!(r.contains("[next] 2. Craft planks"), "{r}");
        assert!(!r.contains("[next] 3."), "{r}");
        assert!(r.contains("set 0m ago"), "{r}");
        assert!(r.contains("at (-15,56,23)"), "{r}");
        assert!(!r.contains("disconnected"), "{r}");
        // A reloaded plan stamps the disconnect as a fact only — no advice
        // clause riding the provenance line (harness-not-oracle).
        s.plan_meta.lock().from_previous_session = true;
        let r = s.plan_rendered();
        assert!(r.contains("you've disconnected since"), "{r}");
        assert!(!r.contains("check"), "advice clause survived: {r}");
    }

    /// done_when: he names the evidence, the world confirms it. Open steps
    /// render the predicate + current standing as facts; verify_plan stamps a
    /// step the moment its evidence holds.
    #[test]
    fn done_when_evidence_stamps_steps_and_renders_facts() {
        let s = Shared::default();
        let mut dw = std::collections::BTreeMap::new();
        dw.insert(1, DoneWhen::HaveItem { item: "Cobblestone".into(), count: 3 });
        dw.insert(2, DoneWhen::ReachY { y: 68 });
        s.set_plan("1. Mine cobblestone\n2. Pillar to the surface", Some((0, 12, 0)), dw);
        {
            let mut snap = s.snapshot.lock();
            snap.inventory = vec![("Cobblestone".into(), 2)];
            snap.pos = Some(Vec3::new(0.5, 12.0, 0.5));
        }
        s.verify_plan();
        let r = s.plan_rendered();
        assert!(r.contains("[next] 1. Mine cobblestone (done at 3x Cobblestone; have 2)"), "{r}");
        assert!(r.contains("2. Pillar to the surface (done when y≥68; you: y=12)"), "{r}");
        // The evidence arrives: the count is met, then the climb completes.
        s.snapshot.lock().inventory = vec![("Cobblestone".into(), 3)];
        s.verify_plan();
        let r = s.plan_rendered();
        assert!(r.contains("[done] 1. Mine cobblestone"), "{r}");
        assert!(r.contains("[next] 2."), "{r}");
        s.snapshot.lock().pos = Some(Vec3::new(0.5, 68.0, 0.5));
        s.verify_plan();
        assert!(s.plan_rendered().contains("[done] 2. Pillar to the surface"));
    }

    /// Descending goals invert the comparison: written above the target,
    /// reach_y means climb DOWN to it, and passing through doesn't false-fire
    /// on the way up later.
    #[test]
    fn done_when_reach_y_direction_comes_from_set_pos() {
        let s = Shared::default();
        let mut dw = std::collections::BTreeMap::new();
        dw.insert(1, DoneWhen::ReachY { y: -20 });
        s.set_plan("1. Dig down to the ore band", Some((0, 64, 0)), dw);
        s.snapshot.lock().pos = Some(Vec3::new(0.5, 30.0, 0.5));
        s.verify_plan();
        let r = s.plan_rendered();
        assert!(r.contains("done when y≤-20; you: y=30"), "{r}");
        s.snapshot.lock().pos = Some(Vec3::new(0.5, -21.0, 0.5));
        s.verify_plan();
        assert!(s.plan_rendered().contains("[done] 1."));
    }

    #[test]
    fn plan_step_done_validates_and_reports_next() {
        let s = Shared::default();
        assert!(s.mark_plan_step_done(1).is_err()); // no plan yet
        s.set_plan("1. A\n2. B", None, Default::default());
        assert!(s.mark_plan_step_done(9).unwrap_err().contains("steps are 1, 2"));
        assert_eq!(s.mark_plan_step_done(1).unwrap().as_deref(), Some("2. B"));
        assert_eq!(s.mark_plan_step_done(2).unwrap(), None);
        // set_plan clears the done set.
        s.set_plan("1. C", None, Default::default());
        assert!(s.plan_rendered().contains("[next] 1. C"));
    }

    /// Keycap-emoji numbering is real model output, not a typo: without it the
    /// plan has no steps at all — no [next] marker, and plan_step_done answers
    /// "you have no standing plan" while the plan is right there (live 2026-07-26).
    #[test]
    fn plan_steps_parse_keycap_emoji_numbering() {
        let s = Shared::default();
        s.set_plan("1\u{fe0f}\u{20e3} Mine BirchLogs\n2\u{fe0f}\u{20e3} Craft Planks", None, Default::default());
        assert_eq!(s.mark_plan_step_done(1).unwrap().as_deref(), Some("2\u{fe0f}\u{20e3} Craft Planks"));
        let r = s.plan_rendered();
        assert!(r.contains("[done] 1\u{fe0f}\u{20e3} Mine BirchLogs"), "{r}");
        assert!(r.contains("[next] 2\u{fe0f}\u{20e3} Craft Planks"), "{r}");
    }

    #[test]
    fn plan_step_parser_still_ignores_unnumbered_lines() {
        assert_eq!(parse_step_no("3. Craft a pickaxe"), Some(3));
        assert_eq!(parse_step_no("10) Sleep"), Some(10));
        assert_eq!(parse_step_no("2: Chop wood"), Some(2));
        assert_eq!(parse_step_no("[next] 4. Mine stone"), Some(4));
        assert_eq!(parse_step_no("3 planks + 2 sticks"), None);
        assert_eq!(parse_step_no("- gather wood"), None);
        assert_eq!(parse_step_no("(plan set 2m ago, at (1,2,3))"), None);
    }

    #[test]
    fn spatial_memory_roundtrips_through_disk() {
        let dir = std::env::temp_dir().join(format!("emil-spatial-test-{}", std::process::id()));
        let path = dir.join("Emil.spatial.json");
        let s = Shared::default();
        s.visited_cols.lock().extend([(0, 0), (3, -2)]);
        s.note_block_sightings([(BlockKind::BirchLog, BlockPos::new(-17, 55, 22))]);
        s.save_spatial(&path);

        let fresh = Shared::default();
        fresh.load_spatial(&path);
        assert_eq!(fresh.visited_cols.lock().len(), 2);
        let hit = fresh.block_sightings.lock()[&BlockKind::BirchLog][0].0;
        assert_eq!(hit, BlockPos::new(-17, 55, 22));
        // Missing file is a silent no-op.
        Shared::default().load_spatial(&dir.join("nope.json"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_file_roundtrips_and_legacy_text_loads() {
        let dir = std::env::temp_dir().join(format!("emil-plan-test-{}", std::process::id()));
        let path = dir.join("Emil.plan.txt");
        let s = Shared::default();
        *s.plan_file.lock() = Some(path.clone());
        s.set_plan("1. A\n2. B", Some((1, 2, 3)), Default::default());
        s.mark_plan_step_done(1).unwrap();

        let fresh = Shared::default();
        fresh.load_plan(&path);
        let r = fresh.plan_rendered();
        assert!(r.contains("[done] 1. A"), "{r}");
        assert!(r.contains("disconnected"), "{r}");

        // Pre-meta plain-text file still loads as the plan body.
        std::fs::write(&path, "1. Old style\n").unwrap();
        let legacy = Shared::default();
        legacy.load_plan(&path);
        assert!(legacy.plan_rendered().contains("[next] 1. Old style"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
