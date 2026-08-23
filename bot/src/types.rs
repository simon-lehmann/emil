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
    /// A player spoke. `id` is the message's chat-inbox id: the same number
    /// the observation's `chat` list renders (`[c3] <bob> …`) and the one
    /// `chat{reply_to}` answers — one id follows the message through every
    /// surface it appears on.
    Chat { sender: String, content: String, id: u64 },
    /// A server broadcast (death message, join/leave, advancement) — already
    /// labeled by `main::label_system_line`. News, not conversation: it has
    /// no sender to answer, so it rides `events` once and is gone, and it is
    /// pushed QUIET (no brain wake) — the server talking to everyone is not
    /// worth a turn on its own.
    Server { line: String },
    /// A reflex preempted the current skill (name, human detail).
    Reflex { name: &'static str, detail: String },
    /// We took damage (new health value).
    Damaged { health: f32 },
    /// We died — the most important event in the NPC's life. `cause` is the
    /// vanilla death message if we parsed one; `pos` is where we fell; `doing`
    /// is the body action that was in flight at the time.
    ///
    /// `doing` exists because a death with no cause attached to it teaches
    /// nothing. Where he was and what killed him are both facts the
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
    /// A hostile started closing on us (aggro is a think trigger). Fired by
    /// the tick thread once per mob-encounter, the moment a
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
/// visibility only — the reflexes themselves stay in reflexes.rs. `doing` is
/// the `body.doing` phrasing of what the body is actually up to. It once also
/// carried `by`, the label an interrupted call's result took; that field is
/// gone with the rationale it carried (2026-08-12, item 5) — results now say
/// `by:"reflex"` flat, because WHY a reflex fired is a lesson and the harness
/// does not teach the game. Cleared when the hold demonstrably ends: the
/// drowning escape's `release`, the first stepped activity after it (the body
/// is doing model work again), or the flee walk's pathfinder going idle.
#[derive(Debug, Clone)]
pub struct ReflexHold {
    pub doing: String,
    pub started: Instant,
    /// The hold's WORK is over (flee walk finished) but the interrupt window
    /// it opened has not closed yet — `doing` stops rendering here (claiming
    /// "fleeing" after the walk ended would be a stale fact).
    pub ended: bool,
}

/// One unanswered player message in the chat inbox: the id the model answers
/// by (`chat{reply_to:"c3"}`) and the line exactly as the observation shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatMsg {
    pub id: u64,
    pub line: String,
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
    /// indefinitely.
    /// Keyed by failure-signature hash — NOT a consecutive streak, because the
    /// loop interleaves the failing craft with successful gotos and a
    /// consecutive counter never reaches the threshold.
    /// Three failures of any one signature escalate the next safe turn into a
    /// forced full-reasoning plan turn, which clears the map. Values carry the
    /// last raw error alongside the count so the escalation event can state it
    /// verbatim (A-O1) — the signature hash is one-way.
    pub failure_counts: Arc<Mutex<std::collections::HashMap<u64, (u32, String)>>>,
    /// The SUCCESS half of the same breaker, and a separate map because the two
    /// answer different questions. `failure_counts` asks "is the same error
    /// coming back"; this asks "is the same CALL coming back with the same
    /// answer". The distinction is load-bearing: `lc-agent`'s `turn_fuse_ok`
    /// already counts repeated successes, but it resets per turn and
    /// `single_call` makes a turn one call, so it can never reach 2. A chest
    /// `transfer` that reports "empty" is a true success, so nothing in the
    /// failure path ever saw the 61 identical calls it took to notice (live,
    /// 2026-08-12).
    ///
    /// Keyed on (tool, arguments, raw result) rather than the normalized error
    /// key: digit-stripping is right for errors ("no OakLog within 7m/12m" is
    /// one loop) and wrong here, since it would collapse `arrived` at two
    /// different places into one signature and escalate an honest walk.
    pub repeat_counts: Arc<Mutex<std::collections::HashMap<u64, (u32, String)>>>,
    /// The previous round's thinking, verbatim, for the next observation to
    /// carry. Emil is served one call per turn and his thinking is erased from
    /// history by the chat template, so without this every act turn re-derives
    /// its intent from scratch off an observation that hasn't changed — which
    /// is how the same call comes back sixty times (live, 2026-08-12).
    ///
    /// One round only, and overwritten each time: this is short-term
    /// continuity, NOT a standing instruction. The standing plan already
    /// occupies that role, and pinning intent harder is what made the loop
    /// self-sustaining in the first place.
    pub last_reasoning: Arc<Mutex<String>>,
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
    /// stored NON-inverted: the engine is off by default, so the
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
    /// and nothing in the next observation said the hold was still on.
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
    /// Rolling log of recent chat lines. NOT rendered (the
    /// observation's chat surface is the inbox below) — this store backs the
    /// self-repeat guard (`is_repeat_chat`), which needs his own lines too.
    pub recent_chat: Arc<Mutex<Vec<String>>>,
    /// The chat INBOX: player messages waiting for an answer.
    /// Each carries the id the observation renders (`[c3] <bob> …`) and
    /// `chat{reply_to:"c3"}` clears. FIFO-capped: real chat scrolls, and an
    /// ignored line must not pin context forever.
    pub chat_inbox: Arc<Mutex<Vec<ChatMsg>>>,
    /// Monotonic id source for `chat_inbox` — ids are never reused, so a
    /// reply to a scrolled-off message fails as `unknown` instead of hitting
    /// a recycled slot.
    pub chat_msg_seq: Arc<AtomicU64>,
    /// Observation delta-render bookkeeping: when set, the next
    /// observation re-renders every gated section in full. Set by the window
    /// backstop (a trim/reset dropped history) and on a failed turn (its
    /// observation may never have reached history); consumed at render.
    pub obs_reexpand: Arc<AtomicBool>,
    /// This turn runs the plan lane (full reasoning). Reference sections
    /// (`memories`, `deaths`) re-render there even when unchanged — plan
    /// turns are where informed writes and stock-taking happen. Stored by
    /// the brain before each render; true on every turn when two-speed is
    /// off.
    pub plan_turn: Arc<AtomicBool>,
    /// Same, for the `deaths` ledger.
    pub deaths_rendered: Arc<Mutex<Option<u64>>>,
    /// Per-target cooldown for LostSight events, keyed by the rendered name —
    /// a mob strafing a pillar edge would otherwise flap the event at 20 Hz.
    pub lost_sight_cd: Arc<Mutex<HashMap<String, Instant>>>,
    /// The server's live locator-bar transmissions (`ClientboundWaypoint`),
    /// flattened to plain data and keyed by the subject player's uuid (as
    /// u128). Written by the packet hook in main.rs — azalea's own `waypoint`
    /// handler is a no-op stub, the `merchant_offers` situation — and folded
    /// into `Snapshot::locator` on the tick thread. A player the server
    /// untracks (left transmit range, sneaking — vanilla's own locator-bar
    /// exclusions) leaves the map, so who is hidden is the game's decision,
    /// never the harness's.
    pub player_waypoints: Arc<Mutex<HashMap<u128, WaypointPoint>>>,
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
    /// at spawn by then, so the death site would record the RESPAWN point, sit
    /// within the 3-block "arrived" radius of itself, and clear on the very
    /// first observation after every death.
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
    /// raycast from the CURRENT eye, and the two contradicted each other in
    /// the same turn. Moving invalidates.
    pub nearby_scan_pos: Arc<Mutex<Option<Vec3>>>,
    /// The frozen per-turn perception (`percept::build`) behind the same
    /// throttle. `nearby_blocks` is a *view* of this, not a parallel scan.
    pub visible_cache: Arc<Mutex<Arc<crate::percept::VisibleSet>>>,
    /// The ambient panorama (`pano::sweep`), rebuilt behind the same
    /// throttle/movement gate as `visible_cache`. `None` until the first sweep.
    pub pano_cache: Arc<Mutex<Option<Arc<crate::pano::PanoFrame>>>>,
    /// The frame the model was last actually SHOWN (set when the observation
    /// renders `see`). Cell ids resolve against THIS, never against a fresher
    /// sweep — the body may have moved since he read the matrix, and `6.15`
    /// must keep meaning the block that obs displayed at 6.15.
    pub pano_rendered: Arc<Mutex<Option<Arc<crate::pano::PanoFrame>>>>,
    /// Stable `#N` object numbering across turns — a reference the model wrote
    /// down last turn has to still mean the same tree this turn.
    pub object_ids: Arc<Mutex<crate::percept::Ids>>,
    /// Throttle for the shooter-cover reflex's cell search (`reflexes`): the
    /// search raycasts, so it runs at most once per its cooldown, not per
    /// 20 Hz tick.
    pub cover_search_at: Arc<Mutex<Option<Instant>>>,
    /// Throttle + cache for the slow-cadence entity sweep (passive animals,
    /// dropped items, player intent). Dropped items are the most numerous,
    /// uncapped entity class in Minecraft, so these newer/numerous classes never
    /// touch the 20 Hz survival path — they run behind this gate (mirroring
    /// `nearby_scan_at`/`nearby_cache`), hard-capped and throttled. Folded into
    /// the Snapshot on the tick thread; never a parallel reader-visible cell.
    pub entity_scan_at: Arc<Mutex<Option<Instant>>>,
    pub entity_cache: Arc<Mutex<EntityScan>>,
    /// Stable per-entity handles for the animals percept (H-P):
    /// assigned in first-seen order, never reused within a session, so
    /// `Sheep#2` names the same sheep on every later turn it is visible.
    /// Entries are never removed — `len() + 1` is always the next handle.
    pub entity_handles: Arc<Mutex<std::collections::HashMap<Entity, u32>>>,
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
    /// rev, so this is the only way to know night from day (H-6).
    /// The 26.x protocol sends SetTime ONCE (plus on rate changes) and expects
    /// the client to advance the clock locally at `rate` ticks/tick — storing
    /// the raw value would freeze the observed time for entire sessions. Read
    /// via `Shared::day_time_now()`, which extrapolates. `None` until the
    /// first time packet lands.
    pub day_time: Arc<Mutex<Option<DayClock>>>,
    /// Where we last died, surfaced in every observation until recovered or
    /// expired — dropped items despawn, and without this pointer the model
    /// treats "cut another tree" as progress while its whole inventory rots at
    /// the death site.
    pub death_site: Arc<Mutex<Option<DeathSite>>>,
    /// Every death this NPC has had, oldest first — the durable half of the
    /// pair above. Loaded at startup and appended on each death
    /// (`note_death_record`). Not to be confused with `deaths`, which is the
    /// hunt-kill signal for OTHER players.
    pub death_log: Arc<Mutex<Vec<DeathRecord>>>,
    /// Where `deaths` is persisted (`<diary_dir>/<name>.deaths.jsonl`). None
    /// in tests, which keeps the ledger in memory.
    pub deaths_path: Arc<Mutex<Option<std::path::PathBuf>>>,
    /// Coverage layer of the cognitive map: every 16×16 column (chunk) the bot
    /// has ever stood in this session. Rendered per compass sector in the
    /// observation (`explored`) so exploration is frontier-directed instead of
    /// a random walk — the agent can see which directions are UNKNOWN.
    /// (GraphEQA-style frontier+landmark memory.)
    pub visited_cols: Arc<Mutex<std::collections::HashSet<(i32, i32)>>>,
    /// Spatial memory of notable blocks the eye has actually seen (fed by the
    /// nearby_blocks sweep). A human remembers where the forest is after
    /// looking at it once; without this, "in sight right now" was Emil's
    /// entire world and standing in a pit made him forget every tree he
    /// stared at all night. Honest: only ever written from
    /// sightings that passed the line-of-sight gate.
    pub block_sightings: Arc<Mutex<BlockSightings>>,
    /// Pre-dispatch circuit breaker: exact repeated calls that keep failing
    /// while nothing about the bot changed are refused instead of re-executed.
    /// Keyed by (tool, args) hash. The safe-turn escalation above
    /// (`failure_counts`) waits for a safe moment; this one works mid-loop,
    /// covering unsafe turns where escalation never fires.
    ///
    /// WITHIN-TURN ONLY: cleared at every turn boundary (`clear_call_breakers`).
    /// What it exists to stop is a model hammering one call across the rounds of
    /// a single response, blind to results it hasn't re-read. Once the turn ends
    /// the premises it held are gone: the next turn opens with a fresh
    /// observation and a fresh decision, and refusing that decision's first call
    /// on a streak from before it was made is the harness answering a question
    /// the model never asked again.
    pub call_breaker: Breaker<u64>,
    /// Second breaker stage, keyed by (tool, item-ish arg, digit-stripped
    /// error) instead of exact args: coordinate-varying spam evades the exact
    /// breaker entirely. Same premises rule (position/inventory unchanged),
    /// higher threshold. Within-turn only,
    /// same as `call_breaker`.
    pub error_breaker: Breaker<(String, String)>,
}

/// A repeat-call breaker table: streak state per key, shared with the tick side.
pub type Breaker<K> = Arc<Mutex<std::collections::HashMap<K, CallFailure>>>;

/// Remembered block sightings per kind, newest-first, capped per kind.
pub type BlockSightings = HashMap<BlockKind, Vec<(BlockPos, Instant)>>;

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
/// sessions) and no visible age (a plan written two lives ago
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
    /// 1-based step numbers abandoned via `plan_step_impossible`, each with the
    /// reason he gave. A step whose premise the world refuted can otherwise
    /// only leave the plan by a full `set_plan` rewrite — and a rewrite
    /// re-derives from the same memories, so it comes straight back (live,
    /// 2026-08-12: 241 distinct plans, every one of them re-deriving "get iron
    /// gear from the base chest" for a chest that was empty).
    #[serde(default)]
    pub abandoned: std::collections::BTreeMap<u32, String>,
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
/// replacement — never implicitly.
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
    // standing plan" against a plan sitting right there in the observation.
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
    /// the block would be permanent. A breaker gets to say "not like that, not
    /// right now"; it does not get to say "never again".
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
    /// Locator-bar entries (perception parity): players the SERVER is
    /// transmitting a waypoint for — `ClientboundWaypoint`, the packet feed
    /// behind the vanilla HUD locator bar — who are NOT in `players`. The
    /// visible list renders a seen player with position and intent already;
    /// duplicating them here would spend tokens saying less, so this channel
    /// exists for the unseen ones. The model only ever reads a direction
    /// (plus a coarse above/below); the exact `pos`, when the transmission
    /// carried one, is body-side (follow's tracking walk) and never rendered.
    pub locator: Vec<LocatorSnap>,
    pub monsters: Vec<MonsterSnap>,
    /// Notable blocks near the bot (ores, logs, water/lava, functional blocks),
    /// priority-ordered (ores/stations first) then nearest-first, cap
    /// `NEARBY_CAP`. Carries the absolute `BlockPos` (not a pre-rendered
    /// string) so a stationary block keeps one identity as the bot moves.
    /// Recomputed on a throttle (see `Shared::nearby_scan_at`), not every tick.
    ///
    /// Since the observation overhaul this is a *derived view* of
    /// `visible.blocks` (tier-ordered, capped) rather than its own world sweep —
    /// there is exactly one visibility computation per turn.
    pub nearby_blocks: Vec<BlockSnap>,
    /// The single per-turn visibility pass: what the eye reached, grouped into
    /// referenceable objects, plus the surface/underfoot/audio layers. Read by
    /// the renderer AND by every tool that resolves a target, so the two can
    /// never disagree (P1).
    /// Behind an `Arc`: the whole `Snapshot` is cloned twice per 20 Hz tick
    /// (once out of the sweep cache, once into `Shared::snapshot`), and the
    /// layers are the only part of it big enough for that to matter.
    pub visible: Arc<crate::percept::VisibleSet>,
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
    /// Slow-cadence capture (see `Shared::entity_scan_at`).
    pub animals: Vec<AnimalSnap>,
    /// Villagers, wandering traders, and iron golems near the bot, nearest-first,
    /// hard-capped (VILLAGER_CAP). Slow-cadence capture — visible targets for a
    /// trading tool (built by a parallel track).
    pub villagers: Vec<AnimalSnap>,
    /// Boats and minecarts near the bot, nearest-first, hard-capped (VEHICLE_CAP).
    /// Slow-cadence capture — visible targets for a riding tool.
    pub vehicles: Vec<AnimalSnap>,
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
    /// What the crosshair is on, from the same hit-result the body clicks
    /// with. `None` = the ray misses everything within
    /// reach, which is why a bare `use` falls through to the held item.
    pub focus: Option<crate::controls::Focus>,
    /// The body's own look yaw (degrees, vanilla convention: 0 = south/+Z,
    /// increasing clockwise), from the bot's `LookDirection`. Anchors the
    /// entity sight cone (P15/D-cone). `None` before the first component read
    /// — an absent yaw must never blind, so the cone stays open then.
    pub yaw: Option<f32>,
    /// The ambient panorama, from `Shared::pano_cache` (same throttle as
    /// `visible`). `None` in tests and before the first sweep.
    pub pano: Option<Arc<crate::pano::PanoFrame>>,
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

/// One flattened server waypoint transmission (see `Shared::player_waypoints`).
/// Vanilla degrades precision with distance — an exact position near, a chunk
/// farther out, a bare horizontal angle beyond that. Stored exactly as sent:
/// the harness must not upgrade what the server chose to transmit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaypointPoint {
    /// Exact position (near range).
    Pos(Vec3),
    /// Chunk coordinates only (mid range).
    Chunk { x: i32, z: i32 },
    /// Horizontal angle only (far range), radians, vanilla yaw convention
    /// (0 = +Z/south, clockwise — the convention every other yaw in the
    /// protocol uses; the packet documents no other).
    Azimuth(f32),
}

/// One locator entry on the `Snapshot` (see `Snapshot::locator`).
#[derive(Debug, Clone, PartialEq)]
pub struct LocatorSnap {
    pub name: String,
    /// 8-way compass tag from the bot, `activity::compass` vocabulary
    /// ("NE", "up", "down", …) — the rendered direction.
    pub dir: String,
    /// Vertical offset in blocks, only when the transmission carried a full
    /// position. Feeds the above/below marker at render time; the number
    /// itself never reaches the prompt.
    pub dy: Option<i32>,
    /// BODY-SIDE ONLY: the transmitted position, for `follow`'s tracking
    /// walk. Never rendered — the model gets the direction, like the HUD bar.
    pub pos: Option<Vec3>,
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

/// A passive animal near the bot (slow-cadence capture).
#[derive(Debug, Clone)]
pub struct AnimalSnap {
    /// Stable identity across sweeps (a re-spawned mob compares unequal).
    pub entity: Entity,
    /// Registry kind (e.g. `Cow`, `Chicken`).
    pub kind: EntityKind,
    pub pos: Vec3,
    pub dist: f64,
    /// Stable session-scoped handle (`Sheep#2`) accepted by entity targets,
    /// so a call can name THIS animal rather than "the nearest of its kind"
    /// (H-P). None on the lists that don't carry handles yet (villagers,
    /// vehicles).
    pub handle: Option<u32>,
}

/// Slow-cadence intent for one player, cached by entity between entity sweeps.
#[derive(Clone)]
pub struct PlayerIntent {
    /// `Physics.velocity` (blocks/tick).
    pub vel: Vec3,
    /// `LookDirection` yaw (degrees).
    pub yaw: f32,
}

/// A notable block near the bot (slow-cadence sweep).
#[derive(Debug, Clone)]
pub struct BlockSnap {
    pub kind: BlockKind,
}

/// Cached result of the throttled slow-cadence entity sweep (animals, dropped
/// items, player intent). Mirrors `nearby_cache`: rebuilt on the throttle,
/// reused between scans, folded into the Snapshot on the tick thread (never a
/// parallel reader-visible cell).
#[derive(Default, Clone)]
pub struct EntityScan {
    pub animals: Vec<AnimalSnap>,
    /// Villagers, wandering traders, iron golems (see `Snapshot::villagers`).
    pub villagers: Vec<AnimalSnap>,
    /// Boats, minecarts (see `Snapshot::vehicles`).
    pub vehicles: Vec<AnimalSnap>,
    /// Per-player intent keyed by entity, attached to `PlayerSnap` each tick.
    pub player_intent: Vec<(Entity, PlayerIntent)>,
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
    /// had no call to hang on.
    pub queue_args: Option<serde_json::Value>,
    /// Where the body stood at this run's FIRST tick — never at enqueue (a
    /// queued walk can start seconds later from somewhere else). Set once by
    /// `activity::step`; movement results read it to report the walk's actual
    /// progress toward the target as facts (`closer_by_m` / `remaining_m`),
    /// so a best-effort walk that stopped short still states how far it got.
    pub start_pos: Option<Vec3>,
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
    /// placement was the one that refused from where it stood instead.
    /// Standing still is not a fact about the world.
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
    /// Walk to a block target that is further away than an arm (the same
    /// `reach_block_step` `use{intent:"focus"}` and the chest already use).
    Reach,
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

/// A running wait's accounting, created by `activity::step` on the wait's
/// FIRST body tick — never at enqueue. Every baseline here dates from when
/// the wait actually starts: captured at enqueue, a wait queued behind a
/// two-minute goto completed instantly with `ok:true, waited_s:120`, and a
/// chat line that arrived while it was still queued (already visible in his
/// obs) counted as the wake.
pub struct WaitState {
    /// `Shared::chat_epoch` at the first body tick; a bump since means a
    /// line arrived after the wait started.
    pub chat_epoch_start: u64,
    /// Day-clock reading at the previous step, for wrap-aware deltas.
    pub last_day_time: Option<u64>,
    /// Game ticks accumulated across steps (survives pause/resume).
    pub ticks_elapsed: u64,
    /// Consecutive zero-delta body ticks — the frozen-day-clock detector
    /// (`activity::wait_ticks_credit`).
    pub still_ticks: u32,
    /// Absolute wall-clock hang net (EMIL_WAIT_CAP_S), from the first tick.
    pub cap_at: Instant,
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
        /// `None` until the wait's first body tick — baselines belong to
        /// when the wait STARTS, not to the ack (see `WaitState`). `Some`
        /// survives pause/resume, so accumulated game time and the ABSOLUTE
        /// cap hold across an interleaved awaited action.
        state: Option<WaitState>,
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
        /// swings and report the swings that landed (D-hitent). `None` =
        /// `hunt`, pursuit-until-dead.
        max_swings: Option<u32>,
        /// For a bounded `hit` ordered from beyond the short hit bound: the
        /// target's distance when the order was given. The body walks in and
        /// swings; the target fleeing past this distance (+ flee margin) ends
        /// the hit (`activity::hit_bail_bound`). `None` = ordered in reach,
        /// the short bound applies unchanged.
        approach_from: Option<f64>,
        /// Jump-crit bookkeeping (`activity::crit_step`): when the swing's
        /// setup jump was keyed, `None` outside a pending jump. A melee
        /// swing jumps on the cooldown-ready tick and strikes on the falling
        /// tick — a falling attack crits, the way a player swings.
        crit_jump_at: Option<Instant>,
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
        /// failure instead.
        progress: Option<(Vec3, Instant)>,
        /// `follow` sets this to the player's name: while the walk runs, the
        /// goal re-aims at that player's current snapshot position whenever
        /// they move, and the timeout stretches with the new distance. A
        /// one-shot walk to where a player STOOD is stale the moment they
        /// move. Player gone from the snapshot ⇒ keep walking to their last
        /// seen position.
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
    /// for, so "no X in sight within N blocks" is structurally unreachable.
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
        /// How many members have been sent to the BACK of the list after the
        /// walk failed to reach them, rather than dropped.
        ///
        /// A tree is the case that made this necessary: the top of a trunk is
        /// out of reach until the logs under it are gone, so a single pass that
        /// discards whatever it cannot reach right now leaves the canopy
        /// hanging in the air — the exact "half-chopped tree" the real server
        /// keeps collecting. Deferring instead of dropping lets
        /// the geometry change under the loop. Bounded: each member gets at
        /// most `MINE_DEFER_CAP` second chances across the whole sweep, so an
        /// honestly unreachable block still ends the run with `unreachable`
        /// instead of cycling until the wall-clock cap.
        deferred: u32,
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
        /// is the whole reason `use` carries `intent`.
        /// Set by the harness when the focus would intercept, never by the model
        /// — sneaking is mechanism, and mechanism belongs to the body.
        sneak: bool,
        phase: UseItemPhase,
        phase_start: Instant,
        /// Whether the current sub-step's action has been fired yet.
        acted: bool,
        /// Block-target mode: whether the walk to the target has been started
        /// (the `reach_block_step` one-attempt contract).
        started_nav: bool,
        /// Block-target mode: the target's state right before the use fired,
        /// so the report can say whether the click verifiably changed it (C7).
        state_before: Option<azalea::block::BlockState>,
        /// The held stack (kind, count, damage) right before the use fired —
        /// the second witness for "did anything happen": a fired arrow or a
        /// consumed bone-meal shows up here even when the block re-read
        /// misses it, and a durability tick (flint & steel lights the CELL
        /// NEXT TO the clicked block, so the block re-read sees nothing) is
        /// an effect the count alone misses. All witnesses silent =
        /// no_effect, cell target or bare.
        held_before: Option<(ItemKind, i32, Option<i32>)>,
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

/// THE failure-signature normalizer (A8): digit-stripped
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
    pub fn note_reflex_hold(&self, doing: String) {
        *self.reflex_hold.lock() =
            Some(ReflexHold { doing, started: Instant::now(), ended: false });
    }

    /// The hold ended (escape released, model work stepping again, flee walk
    /// done). Idempotent — clearing an empty slot is nothing.
    pub fn clear_reflex_hold(&self) {
        *self.reflex_hold.lock() = None;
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

    /// Buffer an event WITHOUT waking the brain: it rides along with whatever
    /// wakes the next turn. For news that is not worth a turn of its own —
    /// server broadcasts talking to everyone. Same lock discipline as `send`
    /// (epoch bumped under the buffer lock, A9).
    pub fn send_quiet(&self, ev: GameEvent) {
        if self.tx.lock().is_some() {
            let mut buf = self.event_buf.lock();
            buf.push(ev);
            self.event_epoch.fetch_add(1, Ordering::SeqCst);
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

    /// How many unanswered messages the inbox holds before the oldest scrolls
    /// off. Real chat scrolls; a line he chose not to answer must not pin
    /// observation tokens forever.
    pub const CHAT_INBOX_CAP: usize = 8;

    /// How much of the previous round's thinking the next observation carries.
    /// Enough for the conclusion it reached; short enough that it can't crowd
    /// out the panorama at ~11.5k est tokens of context.
    pub const LAST_REASONING_CHARS: usize = 400;

    /// A player message arrives: assign it the id every surface will use
    /// (events, the observation's `chat` list, `reply_to`) and shelve it until
    /// it is answered or scrolls off. Returns the id. Ids start at 1 and are
    /// never reused.
    pub fn push_inbox(&self, sender: &str, content: &str) -> u64 {
        let id = self.chat_msg_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let mut inbox = self.chat_inbox.lock();
        inbox.push(ChatMsg { id, line: format!("<{sender}> {content}") });
        let len = inbox.len();
        if len > Self::CHAT_INBOX_CAP {
            inbox.drain(..len - Self::CHAT_INBOX_CAP);
        }
        id
    }

    /// Answering clears: drop the message with this id. False = no such
    /// message (never issued, already answered, or scrolled off) — the
    /// caller reports that fact, nothing more.
    pub fn clear_inbox_msg(&self, id: u64) -> bool {
        let mut inbox = self.chat_inbox.lock();
        let before = inbox.len();
        inbox.retain(|m| m.id != id);
        inbox.len() < before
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
            //
            // The repeated-SUCCESS half is counted by `note_repeat_call`, off
            // the arguments this function never sees.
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

    /// Count a SUCCESSFUL call that returned the same answer to the same
    /// arguments — the cross-turn half of `turn_fuse_ok`. Returns the updated
    /// count for this (tool, args, result) signature.
    ///
    /// Deliberately not digit-normalized (see the `repeat_counts` field doc):
    /// this signature must separate two different walks that both `arrived`,
    /// and only fire when the call and its answer are BOTH unchanged.
    pub fn note_repeat_call(&self, name: &str, args: &str, content: &str) -> u32 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (name, args, content).hash(&mut h);
        let sig = h.finish();
        let mut counts = self.repeat_counts.lock();
        // Bound the map, same rule as the failure side.
        if counts.len() > 32 {
            counts.clear();
        }
        let e = counts.entry(sig).or_insert((0, String::new()));
        e.0 += 1;
        e.1 = format!("{name} {args} → {content}").chars().take(160).collect();
        e.0
    }

    /// Consume the repeat record if the same call+answer has come back
    /// `threshold`+ times. Looser than the failure bar by design: a repeated
    /// success is usually a job mid-swing, and only becomes evidence of
    /// fixation once the world has stopped answering differently.
    pub fn take_repeat_escalation_at(&self, threshold: u32) -> Option<(u32, String)> {
        let mut counts = self.repeat_counts.lock();
        let max = counts.values().max_by_key(|(c, _)| *c).cloned();
        match max {
            Some((c, last)) if c >= threshold => {
                counts.clear();
                Some((c, last))
            }
            _ => None,
        }
    }

    /// Consume the failure record if any signature warrants escalation (≥3).
    /// Returns the count and the streak's last raw error text.
    pub fn take_failure_escalation(&self) -> Option<(u32, String)> {
        self.take_failure_escalation_at(3)
    }

    /// Consume the failure record if any signature has failed `threshold`+
    /// times. Unsafe turns use a higher threshold than safe ones: reasoning
    /// with a mob nearby is a risk, but a night-long identical-failure loop is
    /// how the bot dies to a Phantom mid-loop.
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

    /// Store the round's thinking for the next observation (see the field doc).
    /// Capped: the point is the through-line, not a transcript, and the
    /// observation is re-served every round.
    pub fn set_last_reasoning(&self, text: &str) {
        let t = text.trim();
        if t.is_empty() {
            return;
        }
        // The tail, not the head: a think ends on what it decided to do.
        let kept: String = if t.chars().count() > Self::LAST_REASONING_CHARS {
            let skip = t.chars().count() - Self::LAST_REASONING_CHARS;
            t.chars().skip(skip).collect()
        } else {
            t.to_string()
        };
        *self.last_reasoning.lock() = kept;
    }

    /// Take the stored thinking for rendering — consumed, so a turn that
    /// produced none shows none rather than repeating a stale one.
    pub fn take_last_reasoning(&self) -> String {
        std::mem::take(&mut *self.last_reasoning.lock())
    }

    /// Plan turns start with a clean slate — the whole point of forcing one.
    pub fn clear_failure_counts(&self) {
        self.failure_counts.lock().clear();
        self.repeat_counts.lock().clear();
        self.clear_call_breakers();
    }

    /// Disarm both breakers. Called at every turn boundary (see the field docs):
    /// a breaker is a within-turn device, and a streak that outlives the turn
    /// that built it refuses the FIRST call of a turn the model just reasoned
    /// its way into — the model reads a fresh observation, decides, and is told
    /// "already failed 3 times" before anything ran. Cross-turn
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
        // clauses. Not counting it as a success either: an interrupted
        // streak-holder must not wipe a real streak.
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
    /// tool, which he mostly does not call.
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
    /// `path`. Called from the SIGTERM handoff, so the exploration ledger
    /// persists across restarts the same way the plan does. Sighting
    /// freshness is stored as age so `Instant` survives the roundtrip.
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
            v.sort_by_key(|e| std::cmp::Reverse(e.1));
            v.truncate(8);
        }
    }

    /// Fold one server waypoint transmission into the locator store
    /// (`player_waypoints`). `Some` = track/update with the flattened point;
    /// `None` = the server untracked this player (vanilla does that when they
    /// sneak, among other exclusions) or sent an empty payload — either way
    /// there is no fact left to state, so the entry dies.
    pub fn apply_waypoint(&self, uuid: u128, point: Option<WaypointPoint>) {
        let mut wp = self.player_waypoints.lock();
        match point {
            Some(p) => {
                wp.insert(uuid, p);
            }
            None => {
                wp.remove(&uuid);
            }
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
        // time").
        self.defending_line()
    }

    /// The unresolved death site, if it is still worth acting on. Clears
    /// itself once the bot has reached it (within 3 blocks — the reminder's
    /// job is done; the `items` percepts take over from there) or once the
    /// drops are gone (stop steering at a ghost).
    ///
    /// That deadline is the vanilla despawn timer, 5 minutes from the moment
    /// the items hit the ground. The window is genuinely short: it is the
    /// whole reason the pointer exists rather than being left to memory.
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
            // A fresh plan carries no abandonments: a rewrite is his explicit
            // statement that these are the steps now.
            abandoned: Default::default(),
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
            return Err("you have no standing plan".to_string());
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

    /// Abandon one numbered step: it stops being a candidate for `[next]` and
    /// renders `[dropped]` with his stated reason. Same shape as
    /// `mark_plan_step_done` — the only difference is which set it lands in,
    /// because "I finished this" and "this cannot be finished" are different
    /// facts and the plan must be able to say both.
    pub fn mark_plan_step_impossible(
        &self,
        step: u32,
        why: &str,
    ) -> Result<Option<String>, String> {
        let plan = self.plan();
        let steps = plan_steps(&plan);
        if steps.is_empty() {
            return Err("you have no standing plan".to_string());
        }
        if !steps.iter().any(|(n, _)| *n == step) {
            let nums: Vec<String> = steps.iter().map(|(n, _)| n.to_string()).collect();
            return Err(format!("no step {step} in the plan — steps are {}", nums.join(", ")));
        }
        let next = {
            let mut meta = self.plan_meta.lock();
            meta.abandoned.insert(step, why.chars().take(120).collect());
            steps
                .iter()
                .find(|(n, _)| !meta.done.contains(n) && !meta.abandoned.contains_key(n))
                .map(|(_, t)| t.clone())
        };
        self.persist_plan();
        Ok(next)
    }

    /// The plan as the model sees it: each numbered line prefixed with its
    /// status (`[done]` / `[next]` / `[dropped]`), plus a provenance line — how
    /// old the plan is, where it was written, and whether a disconnect happened
    /// since.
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
        // An abandoned step is as closed as a done one for the purpose of
        // finding [next] — otherwise dropping a step would leave it sitting at
        // the head of the plan forever.
        let next = steps
            .iter()
            .map(|(n, _)| *n)
            .find(|n| !meta.done.contains(n) && !meta.abandoned.contains_key(n));
        let mut out: Vec<String> = Vec::new();
        for line in plan.lines() {
            let n = parse_step_no(line);
            // Open steps carry their completion evidence + where the world
            // currently stands on it (facts only — the predicate is his own).
            let suffix = n
                .filter(|n| !meta.done.contains(n) && !meta.abandoned.contains_key(n))
                .and_then(|n| meta.done_when.get(&n))
                .map(|p| format!(" ({})", p.rendered(pos, &inventory, set_y)))
                .unwrap_or_default();
            match n {
                // His own reason, verbatim — the harness states that the step
                // was dropped and why he said so, and nothing more.
                Some(n) if meta.abandoned.contains_key(&n) => {
                    out.push(format!("[dropped] {line} — {}", meta.abandoned[&n]))
                }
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
    /// tool he mostly does not call.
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

    /// The chat inbox: ids are monotonic and never reused, a
    /// reply clears exactly its message, and the FIFO cap makes old
    /// small-talk scroll off instead of pinning observation tokens.
    #[test]
    fn the_chat_inbox_ids_clear_and_scroll() {
        let s = Shared::default();
        let a = s.push_inbox("bob", "hi Emil");
        let b = s.push_inbox("ann", "got dirt?");
        assert!(b > a, "ids are monotonic");

        assert!(s.clear_inbox_msg(a), "answering clears");
        assert!(!s.clear_inbox_msg(a), "a second answer to the same id is a fact, not a hit");
        assert_eq!(s.chat_inbox.lock().len(), 1);

        // Flood past the cap: the oldest (b) scrolls off, and clearing it
        // reports gone.
        for i in 0..Shared::CHAT_INBOX_CAP {
            s.push_inbox("bob", &format!("line {i}"));
        }
        let inbox = s.chat_inbox.lock().clone();
        assert_eq!(inbox.len(), Shared::CHAT_INBOX_CAP);
        assert!(inbox.iter().all(|m| m.id != b), "the oldest scrolled off: {inbox:?}");
        drop(inbox);
        assert!(!s.clear_inbox_msg(b));
    }

    /// `send_quiet` buffers without waking: the event is in the next drain,
    /// but no wake pulse hits the brain channel.
    #[test]
    fn send_quiet_buffers_without_waking() {
        let s = Shared::default();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        *s.tx.lock() = Some(tx);
        s.send_quiet(GameEvent::Server { line: "[server] bob left the game".into() });
        assert!(rx.try_recv().is_err(), "quiet means no wake");
        let drained = s.drain_events();
        assert_eq!(drained.len(), 1, "but the event is there on the next turn");
    }

    #[test]
    fn death_site_surfaces_then_clears_on_arrival() {
        let s = Shared::default();
        let site = Vec3 { x: -15.0, y: 66.0, z: 9.0 };
        s.set_death_site(site, Some("Emil fell from a high place".into()));
        let far = Some(Vec3 { x: 30.0, y: 64.0, z: 0.0 });
        let (pos, _age, _cause) = s.active_death_site(far).expect("fresh death site is active");
        assert_eq!(pos.x, -15.0);
        // Reaching the site (within 3 blocks) resolves it — and it stays gone.
        let near = Some(Vec3 { x: -14.0, y: 66.0, z: 8.0 });
        assert!(s.active_death_site(near).is_none(), "arrival clears the site");
        assert!(s.active_death_site(far).is_none(), "cleared for good");
    }

    /// The death site must be the place he DIED, not the place he woke up:
    /// stamping the respawn point would put the site inside its own 3-block
    /// arrival radius, clearing it against the very next observation.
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

    /// A step the world refuted leaves the plan without a rewrite, and says so
    /// in his own words. Before this, the only exit was `set_plan`, which
    /// re-derived the same step from the same memories.
    #[test]
    fn an_impossible_step_drops_out_of_the_plan_with_his_reason() {
        let s = Shared::default();
        s.set_plan(
            "1. Walk to base\n2. Get iron gear from the base chest\n3. Eat",
            Some((0, 64, 0)),
            Default::default(),
        );
        s.mark_plan_step_done(1).unwrap();
        let next = s.mark_plan_step_impossible(2, "the chest is empty").unwrap();
        assert_eq!(next.as_deref(), Some("3. Eat"), "the drop hands back the next open step");
        let r = s.plan_rendered();
        assert!(r.contains("[dropped] 2. Get iron gear from the base chest — the chest is empty"), "{r}");
        assert!(r.contains("[next] 3. Eat"), "a dropped step stops being next: {r}");
        assert!(!r.contains("[next] 2."), "{r}");
        // Unknown steps are refused with the facts, same as plan_step_done.
        assert!(s.mark_plan_step_impossible(9, "nope").is_err());
        // A rewrite is his explicit statement of the steps NOW: no abandonment
        // survives it to silently close a step he just wrote.
        s.set_plan("1. Get iron gear from the base chest", Some((0, 64, 0)), Default::default());
        let r = s.plan_rendered();
        assert!(r.contains("[next] 1."), "a rewrite starts clean: {r}");
        assert!(!r.contains("[dropped]"), "{r}");
    }

    /// The cross-turn repeat breaker: the same call answered the same way is
    /// fixation once it stops being a job mid-swing. `turn_fuse_ok` cannot see
    /// this — it resets per turn, and single-call turns are one call long.
    #[test]
    fn identical_successful_calls_escalate_across_turns() {
        let s = Shared::default();
        let args = r#"{"target":"chest","take":[{"item":"IronPickaxe"}]}"#;
        let res = "nothing moved. Chest now holds: empty";
        for expect in 1..=3 {
            assert_eq!(s.note_repeat_call("transfer", args, res), expect);
            assert!(s.take_repeat_escalation_at(4).is_none(), "not yet at the bar");
        }
        assert_eq!(s.note_repeat_call("transfer", args, res), 4);
        let (n, last) = s.take_repeat_escalation_at(4).expect("the fourth identical call escalates");
        assert_eq!(n, 4);
        assert!(last.contains("transfer"), "{last}");
        // Consumed, like the failure side.
        assert!(s.take_repeat_escalation_at(4).is_none());
    }

    /// Two different walks that both report `arrived` are not a loop. This is
    /// why the repeat signature keeps its digits while the failure signature
    /// strips them.
    #[test]
    fn the_same_answer_to_different_arguments_is_not_a_repeat() {
        let s = Shared::default();
        for target in ["-30,64,226", "10,70,-5", "4,64,8", "99,64,1"] {
            let args = format!(r#"{{"target":"{target}"}}"#);
            assert_eq!(s.note_repeat_call("goto", &args, "arrived"), 1);
        }
        assert!(s.take_repeat_escalation_at(4).is_none(), "four honest walks are not fixation");
    }

    /// A think survives exactly one round, and only the tail — the part that
    /// says what it decided.
    #[test]
    fn the_last_think_is_handed_over_once_and_capped() {
        let s = Shared::default();
        s.set_last_reasoning("  the chest was empty, so I should look elsewhere  ");
        assert_eq!(s.take_last_reasoning(), "the chest was empty, so I should look elsewhere");
        assert_eq!(s.take_last_reasoning(), "", "consumed — a stale think is never re-served");
        s.set_last_reasoning("   ");
        assert_eq!(s.take_last_reasoning(), "", "a blank think stores nothing");
        let long: String = std::iter::repeat_n('a', 500).chain("DECIDED".chars()).collect();
        s.set_last_reasoning(&long);
        let got = s.take_last_reasoning();
        assert_eq!(got.chars().count(), Shared::LAST_REASONING_CHARS);
        assert!(got.ends_with("DECIDED"), "the tail is what's kept: {got}");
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
    /// "you have no standing plan" while the plan is right there.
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

        // The SEED file the stage runner writes (run_stages.sh, seeds[].plan +
        // seeds[].done_when) must deserialize as a PlanFile with its evidence
        // intact — hand-built JSON, so nothing here is guaranteed by the
        // round-trip above. The done_when keys are strings in JSON against a
        // BTreeMap<u32, _>, which is exactly where a silent serde disagreement
        // would leave every seeded step evidence-free.
        std::fs::write(
            &path,
            r#"{"plan":"1. the field by the water is sown\n2. get a crop off it",
                "meta":{"set_at_epoch":1786268461,"set_pos":null,"done":[],
                        "from_previous_session":true,
                        "done_when":{"2":{"kind":"have_item","item":"Wheat","count":3}}}}"#,
        )
        .unwrap();
        let seeded = Shared::default();
        seeded.load_plan(&path);
        assert_eq!(
            seeded.plan_meta.lock().done_when.get(&2),
            Some(&DoneWhen::HaveItem { item: "Wheat".into(), count: 3 }),
            "seed done_when lost on load",
        );
        let r = seeded.plan_rendered();
        assert!(r.contains("[next] 1."), "{r}");
        assert!(r.contains("Wheat"), "evidence not rendered onto the open step: {r}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
