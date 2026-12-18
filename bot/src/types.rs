use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use azalea::ecs::entity::Entity;
use azalea::registry::builtin::{BlockKind, EntityKind};
use azalea::{BlockPos, Vec3};
use parking_lot::Mutex;

/// What happened to him, buffered in `Shared::event_buf` and drained by the
/// Clef driver into its "What happened" context each step.
#[derive(Debug, Clone)]
pub enum GameEvent {
    Spawned,
    /// A server broadcast (death message, join/leave, advancement) — already
    /// labeled by `main::label_system_line`.
    Server { line: String },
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
    /// vision: an attended object's sudden offset captures attention.
    LostSight { what: String, dir: String, dist: u32 },
    /// A hostile started closing on us. Fired by the tick thread once per
    /// mob-encounter, the moment a snapshot monster's velocity turns toward
    /// us. `dir`/`dist` are the observation's own compass rendering, captured
    /// at onset.
    Threat { what: String, dir: String, dist: u32 },
}

/// One unanswered player message in the chat inbox: the id the model answers
/// by (`chat{reply_to:"c3"}`) and the line exactly as the observation shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatMsg {
    pub id: u64,
    pub line: String,
}

/// Shared between the azalea event handler (sync-ish, per-tick) and the Clef
/// driver task. Azalea clones State per event, so everything is Arc'd.
#[derive(Clone, Default)]
pub struct Shared {
    /// The Clef driver (clef.rs): the control in flight, run
    /// on the tick thread, and the pose the tick refreshes for the eye camera.
    pub clef_run: Arc<Mutex<Option<crate::clef::Run>>>,
    pub clef_pose: Arc<Mutex<crate::clef::Pose>>,
    /// Pending events Clef hasn't read yet, drained once per Clef step.
    pub event_buf: Arc<Mutex<Vec<GameEvent>>>,
    /// Per-mob once-per-encounter latches for the threat onset (see
    /// `vitals::ThreatWatch`). Tick-thread-only.
    pub threat_watch: Arc<Mutex<crate::vitals::ThreatWatch>>,
    /// Health at the previous tick, for damage detection.
    pub last_health: Arc<Mutex<f32>>,
    /// Ensures the driver is only started once across respawns.
    pub driver_started: Arc<AtomicBool>,
    /// The chat INBOX: player messages waiting for an answer.
    /// Each carries the id the observation renders (`[c3] <bob> …`) and
    /// `chat{reply_to:"c3"}` clears. FIFO-capped: real chat scrolls, and an
    /// ignored line must not pin context forever.
    pub chat_inbox: Arc<Mutex<Vec<ChatMsg>>>,
    /// Monotonic id source for `chat_inbox` — ids are never reused, so a
    /// reply to a scrolled-off message fails as `unknown` instead of hitting
    /// a recycled slot.
    pub chat_msg_seq: Arc<AtomicU64>,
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
    /// World snapshot, rebuilt on the tick thread. The driver and observation read
    /// this instead of querying the ECS — cross-task ECS locking deadlocks
    /// the client (learned the hard way).
    pub snapshot: Arc<Mutex<Snapshot>>,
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
    /// Throttle + cache for the slow-cadence entity sweep (passive animals,
    /// dropped items, player intent). Dropped items are the most numerous,
    /// uncapped entity class in Minecraft, so these newer/numerous classes never
    /// touch the 20 Hz survival path — they run behind this gate (mirroring
    /// `nearby_scan_at`/`nearby_cache`), hard-capped and throttled. Folded into
    /// the Snapshot on the tick thread; never a parallel reader-visible cell.
    pub entity_scan_at: Arc<Mutex<Option<Instant>>>,
    pub entity_cache: Arc<Mutex<EntityScan>>,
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
    /// Where `deaths` is persisted (`<memories_dir>/<name>.deaths.jsonl`). None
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
}


/// Remembered block sightings per kind, newest-first, capped per kind.
pub type BlockSightings = HashMap<BlockKind, Vec<(BlockPos, Instant)>>;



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




/// Cheap copy of everything the driver and observation need to know about the world.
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
    /// `snapshot::item_nbt_suffix`). Rebuilt every tick from the player menu's
    /// armor slots. Feeds `equip`.
    pub armor: Vec<String>,
    /// Whether we are currently dead (health ≤ 0 / azalea's `Dead` marker).
    pub dead: bool,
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
    /// 8-way compass tag from the bot, `snapshot::compass` vocabulary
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
    /// Per-player intent keyed by entity, attached to `PlayerSnap` each tick.
    pub player_intent: Vec<(Entity, PlayerIntent)>,
}




















impl Shared {
















    pub fn send(&self, ev: GameEvent) {
        self.event_buf.lock().push(ev);
    }
    pub fn drain_events(&self) -> Vec<GameEvent> {
        let mut buf = self.event_buf.lock();
        std::mem::take(&mut *buf)
    }


    /// Stash our own death message (from the chat handler) as the cause the
    /// tick thread will attach to the next death event.
    pub fn set_death_cause(&self, cause: String) {
        *self.death_cause.lock() = Some(cause);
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




    /// How many unanswered messages the inbox holds before the oldest scrolls
    /// off. Real chat scrolls; a line he chose not to answer must not pin
    /// observation tokens forever.
    pub const CHAT_INBOX_CAP: usize = 8;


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
        let run = self.clef_run.lock();
        run.as_ref().and_then(|r| crate::clef::control_id(r.control()))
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









    /// Current day-time tick (0..24000), extrapolated from the last `SetTime`
    /// anchor at 20 game ticks per wall-clock second times the server's rate.
    /// `None` until the first time packet lands.
    pub fn day_time_now(&self) -> Option<u64> {
        self.clock_now().map(|t| t % 24000)
    }

    /// The day clock in ticks since day 0 began: `/ 24000` is the day number,
    /// `% 24000` the time within it.
    pub fn clock_now(&self) -> Option<u64> {
        let clock = self.day_time.lock().clone()?;
        let advanced = (clock.at.elapsed().as_secs_f64() * 20.0 * clock.rate as f64) as u64;
        Some(clock.base_ticks + advanced)
    }

}


#[cfg(test)]
mod tests {
    use super::*;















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


















}
