//! The body-level combat engine — a brain-directed engagement, sustained at
//! reflex timescale (STAGE_PLAN.md §2 P8, §11 decision 5).
//!
//! Division of labour, and it is strict: **the brain owns target and posture —
//! engage, disengage, hold ground, reposition. The body owns the fight.** The
//! model cannot fight at 20 Hz — a turn is seconds, an attack-cooldown window
//! is twelve ticks, and an arrow crosses the gap in under a second — so once
//! the brain directs `hit` — or `hunt`, the surface's own chase-it-down verb
//! for a target beyond reach — at a hostile mob (with `EMIL_COMBAT_ENGINE=1`),
//! this module sustains the whole engagement the way a practiced player would:
//!
//! - face and track the target continuously;
//! - swing exactly on the attack-cooldown window (weapon attack-speed aware —
//!   [`azalea::Client::has_attack_cooldown`] reads the held item's attack-speed
//!   attribute), never spam-tapping;
//! - melee mobs get the hit-and-jump-back rhythm: land the hit, back out of
//!   the mob's reach, re-approach timed to the next cooldown window;
//! - ranged mobs get aggressive gap-closing with lateral jump-strafe weaving;
//! - a swelling creeper (the target or a bystander) triggers the flinch: an
//!   immediate backstep out of blast radius. That is reflex-legal — players
//!   flinch — and it ENDS the engagement: whether to re-engage is posture,
//!   and posture is the brain's.
//!
//! The engine never picks a target and never flees. It ends only when the
//! target is down or lost, when the fight stalls past its bounds, when a
//! survival reflex takes the body, or when the brain issues any new body
//! action (movement, dig, place, use, or `hit` at something else — a new
//! order supersedes the old one, the same rule the body queue lives by).
//!
//! Honesty (the project's #1 recurring bug class): the engage ack — whichever
//! verb ordered it — states only that the engagement STARTED (`engaging` —
//! verified against the snapshot on the tick thread before the ack is sent,
//! and shaped as an ack so the repeated-call breaker never reads it as an
//! outcome). The real outcome arrives as a `BodyDone` wake when the engagement
//! ends, attributed to the originating call — under the originating call's own
//! tool name — exactly as queued actions are. `swings` counts attack
//! packets sent on cooldown — a swing is a fact; a hit landing is not
//! observable and is never claimed. "Down" is claimed only by the same
//! disambiguation rule the hunt uses: the target left the world at melee
//! range while its last spot was in plain sight. Drops are an inventory
//! diff, baselined at first engagement range (C7), never asserted.
//!
//! Everything decision-shaped in here is pure — no `Client`, no ECS — so the
//! spacing table, the flinch trigger and the end conditions are unit-testable
//! without a server (`swim.rs` is the structural template).

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use azalea::ecs::entity::Entity;
use azalea::registry::builtin::EntityKind;
use azalea::{BlockPos, Client, EntityRef, SprintDirection, Vec3, WalkDirection};

use crate::activity;
use crate::controls::{self, Cause};
use crate::types::{GameEvent, MonsterSnap, Shared, Snapshot};

// ---------------------------------------------------------------------------
// Tunable constants — the whole tuning surface, in one place. Every distance
// is blocks (m), every duration wall clock. The values are conservative first
// guesses reasoned from vanilla numbers; the ones marked LIVE-TUNE need a
// server session (or a combat stage rollout batch) to settle.
// ---------------------------------------------------------------------------

/// Swing range: inside this the swing is taken. Deliberately under
/// `activity::ENTITY_REACH` (4.0, which carries float/ping slack) — a swing
/// released at the slack edge whiffs. LIVE-TUNE against actual hit registration.
pub const STRIKE_RANGE: f64 = 3.0;
/// Melee spacing: the backstep runs until the mob is at least this far away —
/// just past a zombie's effective attack range, so a cooldown spent here is a
/// cooldown the mob cannot spend on him. LIVE-TUNE (knockback makes this
/// interact with the backstep duration).
pub const MELEE_HOLD_DIST: f64 = 4.5;
/// Re-approach lead: start closing when this many cooldown ticks remain, so
/// arrival at `STRIKE_RANGE` coincides with the window opening (1.5 m of gap
/// at sprint ≈ 5–6 ticks). LIVE-TUNE.
pub const REAPPROACH_LEAD_TICKS: usize = 8;
/// Melee approach breaks into a sprint beyond this gap; nearer, plain walking
/// keeps the re-approach controllable.
pub const SPRINT_FROM: f64 = 6.0;
/// Jump-strafe weave cadence vs ranged mobs: how long each lateral leg lasts
/// before flipping. A skeleton's draw-fire cycle is ~1 s; flipping faster than
/// it can lead the aim is the point. LIVE-TUNE against arrow hit rates.
pub const STRAFE_FLIP: Duration = Duration::from_millis(700);
/// The "jump" of hit-and-jump-back: jumping is held for this long at the start
/// of each backstep (a hop clears the mob's lunge), then the backstep is flat.
pub const BACKSTEP_JUMP: Duration = Duration::from_millis(300);
/// Creeper flinch trigger: a swelling creeper within this range starts the
/// backstep. Vanilla's explosion (power 3) deals damage out to ~7 blocks.
pub const CREEPER_FLINCH_RADIUS: f64 = 7.0;
/// The flinch backstep ends (and the engagement with it) once the creeper is
/// this far away — past the damage radius with a little margin.
pub const CREEPER_CLEAR: f64 = 8.5;
/// How far away a target may be for a `hit`-ordered engagement to START. The
/// engine gap-closes (that is the ranged micro), so this is not arm's reach —
/// but it must stay inside the 24-block monster snapshot radius or the target
/// could be ordered and never tracked.
pub const ENGAGE_MAX_START: f64 = 20.0;
/// How far away a target may be for a `hunt`-ordered engagement to START.
/// DECISION (2026-07-30, hunt routing): `hunt` is the chase-it-down verb — by
/// its contract, any hostile he can NAME is a legitimate start — and naming
/// one requires it to be in the monster snapshot, which is hard-capped at 24
/// blocks (the per-tick monster scan in activity.rs). So the bound IS the
/// snapshot radius: wider would order targets the engine cannot track, and
/// narrower would introduce an `out_of_reach` refusal `hunt` has never given
/// (its observable refusals are no_target / timeout / interrupted — preserved;
/// with this value the range check can never fire on the hunt path, and it
/// survives only as a belt against the snapshot radius drifting).
pub const HUNT_ENGAGE_MAX_START: f64 = 24.0;
/// A target that leaves the world inside this range, with its last spot in
/// plain sight, is down — the same cutoff and the same visible-vs-covered
/// disambiguation the hunt uses (`activity::MOB_KILL_RANGE`).
pub const KILL_RANGE: f64 = 4.5;
/// A target unseen for this long is lost and the engagement ends. Shorter
/// than the hunt's 15 s: an engagement holds the body, and the brain should
/// get it back promptly. LIVE-TUNE.
pub const LOST_WINDOW: Duration = Duration::from_secs(8);
/// Stall bound: no closing progress for this long while out of swing range
/// ends the engagement as unreachable (the engine steers straight — it has no
/// pathfinder, deliberately, so a fence between him and the target must end
/// the fight rather than grind against it). LIVE-TUNE.
pub const STUCK_WINDOW: Duration = Duration::from_secs(5);
/// How much the best-yet distance must improve to count as progress.
pub const STUCK_EPSILON: f64 = 0.5;
/// Runaway cap on the whole engagement — the body is never held longer than
/// this on one order.
pub const ENGAGE_CAP: Duration = Duration::from_secs(60);
/// After the target goes down, wait this long before the drop diff so drops
/// auto-collect first (mirrors the hunt's `MOB_DROP_SETTLE`).
pub const DROP_SETTLE: Duration = Duration::from_millis(800);

// ---------------------------------------------------------------------------
// The pure decision surface
// ---------------------------------------------------------------------------

/// How the engagement spaces itself, decided by what the target shoots with.
/// This is body knowledge in the same sense as tool ranking (`best_tool_for`):
/// it picks the footwork, it teaches nothing — no string derived from it ever
/// reaches the model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Style {
    /// Hit-and-jump-back: trade swings without standing in the mob's reach.
    Melee,
    /// Close the gap fast and unpredictably; distance is the enemy's friend.
    Ranged,
}

/// The start bound, decided by the verb that gave the order: `hit` is a swing
/// at something near (tight bound), `hunt` a pursuit (the snapshot radius —
/// see `HUNT_ENGAGE_MAX_START`'s decision note). Pure, so the pairing is
/// pinned by a test rather than by the call sites staying in sync.
pub fn max_start_for(tool: &str) -> f64 {
    if tool == "hunt" { HUNT_ENGAGE_MAX_START } else { ENGAGE_MAX_START }
}

/// The projectile mobs get the gap-closing treatment; everything else is
/// spacing-based melee. (A drowned may carry a trident, but azalea exposes no
/// cheap held-item read for mobs, so it fights as the melee mob it usually is.)
pub fn style_of(kind: EntityKind) -> Style {
    match kind {
        EntityKind::Skeleton
        | EntityKind::Stray
        | EntityKind::Bogged
        | EntityKind::Pillager
        | EntityKind::Witch
        | EntityKind::Blaze
        | EntityKind::Ghast => Style::Ranged,
        _ => Style::Melee,
    }
}

/// What the body should do this tick, target in sight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    /// In range with the cooldown window open: swing.
    Strike,
    /// Close the distance. `weave` = lateral jump-strafe legs (arrow dodging).
    Approach { sprint: bool, weave: bool },
    /// Back out of the mob's reach, facing it.
    BackOff,
    /// Keep station until the cooldown window nears. `weave` keeps the
    /// lateral movement up in close quarters against a ranged mob.
    Hold { weave: bool },
}

/// The spacing table — the engine's whole fight, as a pure function of the
/// distance and the weapon-aware cooldown clock (`cooldown_ticks` = game ticks
/// until full attack strength; 0 = the window is open).
pub fn fight_step(style: Style, dist: f64, cooldown_ticks: usize) -> Step {
    match style {
        Style::Melee => {
            if dist <= STRIKE_RANGE {
                if cooldown_ticks == 0 {
                    Step::Strike
                } else {
                    // The hit landed (or the window is shut): get out of the
                    // mob's reach instead of trading face-tank damage.
                    Step::BackOff
                }
            } else if cooldown_ticks <= REAPPROACH_LEAD_TICKS {
                // The window opens about when the gap closes.
                Step::Approach { sprint: dist > SPRINT_FROM, weave: false }
            } else if dist < MELEE_HOLD_DIST {
                // Cooling and still inside the mob's lunge: keep backing.
                Step::BackOff
            } else {
                Step::Hold { weave: false }
            }
        }
        Style::Ranged => {
            if dist <= STRIKE_RANGE {
                if cooldown_ticks == 0 {
                    Step::Strike
                } else {
                    // Never back off from an archer — distance is its weapon,
                    // not his. Stay on top of it, keep moving laterally.
                    Step::Hold { weave: true }
                }
            } else {
                Step::Approach { sprint: true, weave: true }
            }
        }
    }
}

/// The flinch trigger, pure: the nearest swelling creeper inside the blast
/// radius, target or bystander. `swelling` is read off creeper metadata on the
/// tick thread (`SwellDir`/`IsIgnited` — the same hiss a player flinches from).
pub fn flinch_trigger(monsters: &[MonsterSnap]) -> Option<&MonsterSnap> {
    monsters
        .iter()
        .filter(|m| m.kind == EntityKind::Creeper && m.swelling && m.dist < CREEPER_FLINCH_RADIUS)
        .min_by(|a, b| a.dist.total_cmp(&b.dist))
}

/// What a target's absence from the snapshot means, pure. Same disambiguation
/// as the hunt (amendment 2026-07-19 #2): last spot visible and empty at melee
/// range ⇒ he watched it drop; ray blocked ⇒ it slipped behind cover, wait;
/// anything else waits out the lost window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LostVerdict {
    /// Keep the engagement — it may re-emerge.
    Wait,
    /// It left the world under his eyes at melee range: down.
    TargetDown,
    /// Unseen past the window: the engagement ends, target lost.
    Lost,
}

pub fn lost_verdict(gone_for: Duration, last_dist: f64, last_pos_visible: bool) -> LostVerdict {
    if last_dist <= KILL_RANGE && last_pos_visible {
        return LostVerdict::TargetDown;
    }
    if gone_for > LOST_WINDOW {
        return LostVerdict::Lost;
    }
    LostVerdict::Wait
}

/// The supersede rule, pure: any body work the brain has issued — an installed
/// activity or a queued plan — outranks the engagement. The brain owns
/// posture; its newest order wins, exactly as in the queue's re-plan rule.
pub fn superseded(activity_installed: bool, queue_populated: bool) -> bool {
    activity_installed || queue_populated
}

// ---------------------------------------------------------------------------
// The engagement in flight
// ---------------------------------------------------------------------------

/// One engagement, owned by the tick thread (brain-side readers only render).
#[derive(Debug)]
pub struct CombatRun {
    /// The specific entity the brain named — never re-targeted by the body.
    pub target: Entity,
    pub kind: EntityKind,
    /// PascalCase display name for reports ("Zombie").
    pub display: String,
    /// The verb that ordered the engagement ("hit" or "hunt") — the completion
    /// is reported under this tool name, since it is the call the model made.
    pub tool: &'static str,
    /// The originating call's args, verbatim, so the completion is attributed
    /// to the call that asked for it (the queued-ack breaker lesson).
    pub args: serde_json::Value,
    pub started: Instant,
    /// Attack packets sent on cooldown. A swing is a fact; a hit is not.
    pub swings: u32,
    pub last_seen: Instant,
    pub last_pos: Option<Vec3>,
    pub last_dist: f64,
    /// Weave state: current lateral leg and when it started.
    pub strafe_left: bool,
    pub strafe_flip: Instant,
    /// When the current backstep began (the hop window), `None` outside one.
    pub backstep_at: Option<Instant>,
    /// Best (closest) distance so far and when it was set — the stall bound.
    pub best_dist: f64,
    pub best_at: Instant,
    /// Where the swelling creeper was when the flinch began.
    pub flinch_from: Option<Vec3>,
    /// Set when the target is judged down; the report waits `DROP_SETTLE`.
    pub down_at: Option<Instant>,
    /// Inventory at first engagement range, for the drop diff (C7).
    pub inv_before: Option<Vec<(String, i32)>>,
}

impl CombatRun {
    fn new(
        target: Entity,
        kind: EntityKind,
        display: String,
        tool: &'static str,
        dist: f64,
        args: serde_json::Value,
    ) -> Self {
        let now = Instant::now();
        Self {
            target,
            kind,
            display,
            tool,
            args,
            started: now,
            swings: 0,
            last_seen: now,
            last_pos: None,
            last_dist: dist,
            strafe_left: false,
            strafe_flip: now,
            backstep_at: None,
            best_dist: dist,
            best_at: now,
            flinch_from: None,
            down_at: None,
            inv_before: None,
        }
    }
}

/// An engagement order from the brain thread, answered on the next tick — the
/// same hand-off pattern as `activity::request_ping`: the skill task never
/// touches the ECS, and the ack it returns has been verified against the
/// world by the tick thread, so "engaging" is a fact when the model reads it.
pub struct EngageOrder {
    pub target: Entity,
    pub display: String,
    /// The verb that gave the order ("hit" or "hunt"): decides the start bound
    /// (`max_start_for`) and names the completion row.
    pub tool: &'static str,
    pub args: serde_json::Value,
}

static ENGAGE_REQ: parking_lot::Mutex<
    Option<(EngageOrder, tokio::sync::oneshot::Sender<(String, bool)>)>,
> = parking_lot::Mutex::new(None);

/// Ask the tick thread to start an engagement; the receiver resolves with the
/// ack (or refusal) once the tick has verified the target. Called from the
/// brain task. A second request before the first was served replaces it.
pub fn request_engage(order: EngageOrder) -> tokio::sync::oneshot::Receiver<(String, bool)> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    *ENGAGE_REQ.lock() = Some((order, tx));
    rx
}

fn take_engage_req() -> Option<(EngageOrder, tokio::sync::oneshot::Sender<(String, bool)>)> {
    ENGAGE_REQ.lock().take()
}

/// Whether an engagement is in flight (read by the defensive-swing gate — the
/// engine owns the crosshair and the cooldown while it fights).
pub fn engaged(shared: &Shared) -> bool {
    shared.combat.lock().is_some()
}

/// The observation's `body.doing` line while an engagement runs — facts only:
/// who, for how long, how many swings were sent.
pub fn doing_line(shared: &Shared) -> Option<String> {
    shared.combat.lock().as_ref().map(|r| {
        format!(
            "engaging the {} ({}s in, {} swings)",
            r.display,
            r.started.elapsed().as_secs(),
            r.swings
        )
    })
}

/// The death-record label (`GameEvent::Died::doing`), same register as the
/// hunt's `doing_phrase`.
pub fn death_label(shared: &Shared) -> Option<String> {
    shared.combat.lock().as_ref().map(|r| format!("fighting the {}", r.display))
}

/// Death ends the engagement QUIETLY — the death event is the honest line
/// (the swim reflex's rule), and it already carries `doing: "fighting the X"`
/// read before this clears the slot. Called on the authoritative death-signal
/// tick, which races AutoRespawnPlugin so `Snapshot::dead` may never read
/// true; the in-step `snap.dead` check is the belt, this is the braces.
pub fn ended_by_death(bot: &Client, shared: &Shared) {
    if shared.combat.lock().take().is_some() {
        release(bot);
    }
}

/// A survival reflex owns the body (drowning): answer any pending engage
/// request honestly and end the engagement. Keys are NOT touched here — the
/// reflex that took the body is steering them and releases them itself.
pub fn preempted_by_reflex(shared: &Shared) {
    if let Some((_, tx)) = take_engage_req() {
        let _ = tx.send(
            controls::Outcome::fail_phrased(Cause::Interrupted).fact("by", "reflex").render(),
        );
    }
    if let Some(run) = shared.combat.lock().take() {
        finish(
            shared,
            &run,
            controls::Outcome::fail_phrased(Cause::Interrupted)
                .fact("by", "reflex")
                .fact("target", run.display.clone())
                .fact("swings", run.swings),
        );
    }
}

// ---------------------------------------------------------------------------
// The tick
// ---------------------------------------------------------------------------

/// Runs every game tick from `reflexes::tick`, after the drowning reflex has
/// declined the body. Serves pending engage orders, then steps the engagement.
pub fn tick(bot: &Client, shared: &Shared, snap: &Snapshot) {
    if let Some((order, tx)) = take_engage_req() {
        let reply = begin(bot, shared, snap, order);
        let _ = tx.send(reply);
    }
    step(bot, shared, snap);
}

/// Verify and start an engagement. The reply is the ordering call's result
/// (`hit` or `hunt`), so every sentence of it must be true at the moment it
/// is sent.
fn begin(bot: &Client, shared: &Shared, snap: &Snapshot, order: EngageOrder) -> (String, bool) {
    // Re-issuing `hit` at the target already being fought is not a new order:
    // acknowledge without restarting (the enqueue dedupe rule, C11).
    {
        let slot = shared.combat.lock();
        if let Some(run) = slot.as_ref() {
            if run.target == order.target {
                return controls::Outcome::ok()
                    .fact("already_engaging", run.display.clone())
                    .fact("seconds_in", run.started.elapsed().as_secs())
                    .render();
            }
        }
    }
    let Some(m) = snap.monsters.iter().find(|m| m.entity == order.target) else {
        // Between the brain's snapshot and this tick the target left sight (or
        // the world). Nothing started; the refusal says so.
        return controls::Outcome::fail_phrased(Cause::NoTarget)
            .fact("target", order.display)
            .render();
    };
    let max_start = max_start_for(order.tool);
    if m.dist > max_start {
        return activity::out_of_reach(m.dist, max_start)
            .fact("target", order.display)
            .render();
    }
    // The engagement is the brain's newest body order: whatever the body was
    // doing is superseded, exactly as a new turn's queue supersedes the old
    // plan. `abort` resolves the in-flight action as interrupted, flushes the
    // queue, and says so in one event.
    if shared.activity.lock().is_some() || !shared.body_queue.lock().is_empty() {
        activity::abort(shared, bot, &format!("engaging the {}", order.display));
    }
    let dist = m.dist;
    // Switching targets ends the previous engagement quietly — the brain just
    // ordered the switch, so the new ack is the news.
    let mut slot = shared.combat.lock();
    let display = order.display.clone();
    *slot = Some(CombatRun::new(order.target, m.kind, order.display, order.tool, dist, order.args));
    controls::Outcome::ok()
        .fact("engaging", display)
        .fact("dist_m", dist.round() as i64)
        .render()
}

/// One tick of the engagement.
fn step(bot: &Client, shared: &Shared, snap: &Snapshot) {
    let mut slot = shared.combat.lock();
    let Some(run) = slot.as_mut() else { return };

    // --- Quiet ends: someone else already reported the news. ---
    // Death: the death event is the honest line (the swim reflex's rule).
    if snap.dead {
        *slot = None;
        release(bot);
        return;
    }
    // Superseded: the brain issued new body work; its own result is the news.
    if superseded(shared.activity.lock().is_some(), !shared.body_queue.lock().is_empty()) {
        *slot = None;
        release(bot);
        return;
    }
    // --- Loud end: a reflex took the body out from under the fight. ---
    if shared.interrupt.load(Ordering::Relaxed) || shared.swimming.load(Ordering::Relaxed) {
        let run = slot.take().expect("checked Some above");
        drop(slot);
        release(bot);
        finish(
            shared,
            &run,
            controls::Outcome::fail_phrased(Cause::Interrupted)
                .fact("by", "reflex")
                .fact("target", run.display.clone())
                .fact("swings", run.swings),
        );
        return;
    }
    let Some(my_pos) = snap.pos else { return };

    // --- Creeper flinch: target or bystander, the hiss preempts the fight. ---
    if run.flinch_from.is_none() {
        if let Some(c) = flinch_trigger(&snap.monsters) {
            run.flinch_from = Some(c.pos);
        }
    }
    if let Some(from) = run.flinch_from {
        let d = my_pos.distance_to(from);
        // Re-locate the creeper if it is still tracked (it walks); fall back
        // to where it was when the flinch began.
        let live = snap
            .monsters
            .iter()
            .find(|m| m.kind == EntityKind::Creeper && m.swelling && m.pos.distance_to(from) < 4.0);
        let clear = d >= CREEPER_CLEAR || live.is_none();
        if clear {
            let run = slot.take().expect("checked Some above");
            drop(slot);
            release(bot);
            finish(
                shared,
                &run,
                controls::Outcome::fail_phrased(Cause::Interrupted)
                    .fact("by", "creeper swelling")
                    .fact("creeper", controls::pos_json(BlockPos::from(from)))
                    .fact("target", run.display.clone())
                    .fact("dist_m", d.round() as i64)
                    .fact("swings", run.swings),
            );
            return;
        }
        let away_from = live.map(|c| c.pos).unwrap_or(from);
        drop(slot);
        // Backstep facing the creeper — a player flinches, they don't turn
        // their back on it.
        bot.look_at(away_from);
        bot.walk(WalkDirection::Backward);
        let _ = bot.set_jumping(false);
        return;
    }

    // --- Track the target. ---
    match snap.monsters.iter().find(|m| m.entity == run.target) {
        Some(m) => {
            run.last_seen = Instant::now();
            run.last_pos = Some(m.pos);
            run.last_dist = m.dist;
            run.down_at = None;
            if m.dist <= STRIKE_RANGE + 1.0 && run.inv_before.is_none() {
                // Drop-diff baseline at first engagement range, not at order
                // time — pickups from the approach never inflate `got` (C7).
                run.inv_before = Some(snap.inventory.clone());
            }
            if m.dist < run.best_dist - STUCK_EPSILON {
                run.best_dist = m.dist;
                run.best_at = Instant::now();
            }
            // The runaway cap: the body is never held past this on one order.
            if run.started.elapsed() > ENGAGE_CAP {
                let run = slot.take().expect("checked Some above");
                drop(slot);
                release(bot);
                finish(
                    shared,
                    &run,
                    controls::Outcome::fail_phrased(Cause::Timeout)
                        .fact("target", run.display.clone())
                        .fact("after_s", ENGAGE_CAP.as_secs())
                        .fact("dist_m", run.last_dist.round() as i64)
                        .fact("swings", run.swings),
                );
                return;
            }
            // The stall bound: steering is straight-line (no pathfinder, by
            // design) — a fight that cannot close ends instead of grinding.
            if m.dist > STRIKE_RANGE && run.best_at.elapsed() > STUCK_WINDOW {
                let run = slot.take().expect("checked Some above");
                drop(slot);
                release(bot);
                finish(
                    shared,
                    &run,
                    controls::Outcome::fail_phrased(Cause::Unreachable)
                        .fact("target", run.display.clone())
                        .fact("dist_m", run.last_dist.round() as i64)
                        .fact("swings", run.swings),
                );
                return;
            }
            let cooldown = bot.attack_cooldown_remaining_ticks();
            let decided = fight_step(style_of(run.kind), m.dist, cooldown);
            act(bot, run, m.entity, decided);
        }
        None => {
            // Target gone from the snapshot: down, hiding, or lost.
            if let Some(t) = run.down_at {
                if t.elapsed() >= DROP_SETTLE {
                    let run = slot.take().expect("checked Some above");
                    drop(slot);
                    release(bot);
                    let drops = run
                        .inv_before
                        .as_deref()
                        .map(|b| activity::inv_gain(b, &snap.inventory))
                        .unwrap_or_default();
                    let mut out = controls::Outcome::ok()
                        .fact("target", run.display.clone())
                        .fact("down", true)
                        .fact("swings", run.swings)
                        .fact("seconds", run.started.elapsed().as_secs());
                    if !drops.is_empty() {
                        out = out.fact("got", serde_json::json!(drops));
                    }
                    finish(shared, &run, out);
                }
                // Settling: stand still, let the drops come to him.
                return;
            }
            let visible = match (run.last_pos, bot.world()) {
                (Some(lp), Ok(world)) => {
                    crate::visibility::sees_entity(&world.read(), crate::visibility::eye(my_pos), lp)
                }
                _ => false,
            };
            match lost_verdict(run.last_seen.elapsed(), run.last_dist, visible) {
                LostVerdict::TargetDown => {
                    run.down_at = Some(Instant::now());
                    drop(slot);
                    bot.walk(WalkDirection::None);
                    let _ = bot.set_jumping(false);
                }
                LostVerdict::Lost => {
                    let run = slot.take().expect("checked Some above");
                    drop(slot);
                    release(bot);
                    finish(
                        shared,
                        &run,
                        controls::Outcome::fail_phrased(Cause::NoTarget)
                            .fact("target", run.display.clone())
                            .fact("unseen_s", LOST_WINDOW.as_secs())
                            .fact("swings", run.swings),
                    );
                }
                LostVerdict::Wait => {
                    // Hold station facing where it was last seen; it may
                    // step back out of cover.
                    let face = run.last_pos;
                    drop(slot);
                    bot.walk(WalkDirection::None);
                    let _ = bot.set_jumping(false);
                    if let Some(p) = face {
                        bot.look_at(p);
                    }
                }
            }
        }
    }
}

/// Execute one decided [`Step`] — the only place the engagement touches the
/// movement keys. The crosshair tracks the target on every path (that is the
/// "face/track continuously" half of the spec), and the swing itself is gated
/// on the live cooldown even though the decision already was: the clock is
/// authoritative, the table is advisory.
fn act(bot: &Client, run: &mut CombatRun, target: Entity, step: Step) {
    let tref = EntityRef::new(bot.clone(), target);
    let _ = tref.look_at();
    if !matches!(step, Step::BackOff) {
        run.backstep_at = None;
    }
    match step {
        Step::Strike => {
            bot.walk(WalkDirection::None);
            let _ = bot.set_jumping(false);
            if !bot.has_attack_cooldown() {
                tref.attack();
                run.swings += 1;
            }
        }
        Step::Approach { sprint, weave } => {
            let dir = if weave {
                if run.strafe_flip.elapsed() >= STRAFE_FLIP {
                    run.strafe_left = !run.strafe_left;
                    run.strafe_flip = Instant::now();
                }
                if run.strafe_left { WalkDirection::ForwardLeft } else { WalkDirection::ForwardRight }
            } else {
                WalkDirection::Forward
            };
            if sprint {
                bot.sprint(match dir {
                    WalkDirection::ForwardLeft => SprintDirection::ForwardLeft,
                    WalkDirection::ForwardRight => SprintDirection::ForwardRight,
                    _ => SprintDirection::Forward,
                });
            } else {
                bot.walk(dir);
            }
            // Weaving is JUMP-strafing: the hop is part of the dodge.
            let _ = bot.set_jumping(weave);
        }
        Step::BackOff => {
            let started = *run.backstep_at.get_or_insert_with(Instant::now);
            bot.walk(WalkDirection::Backward);
            // The "jump" of hit-and-jump-back: a hop at the start of the
            // backstep, flat retreat after.
            let _ = bot.set_jumping(started.elapsed() < BACKSTEP_JUMP);
        }
        Step::Hold { weave } => {
            if weave {
                if run.strafe_flip.elapsed() >= STRAFE_FLIP {
                    run.strafe_left = !run.strafe_left;
                    run.strafe_flip = Instant::now();
                }
                bot.walk(if run.strafe_left { WalkDirection::Left } else { WalkDirection::Right });
                let _ = bot.set_jumping(true);
            } else {
                bot.walk(WalkDirection::None);
                let _ = bot.set_jumping(false);
            }
        }
    }
}

/// Give the movement keys back. Every key this engine holds is released here —
/// the same rule the swim reflex learned the hard way (a jump that outlives
/// its owner follows him for the rest of the session).
fn release(bot: &Client) {
    bot.walk(WalkDirection::None);
    let _ = bot.set_jumping(false);
}

/// Report the engagement's end: the outcome is attributed to the call that
/// started it — under that call's own tool name, `hit` or `hunt` (so the
/// repeated-call breaker sees the truth, not the ack) — and delivered as the
/// same `BodyDone` wake a queued action's completion uses. Quiet ends
/// (superseded, death) never come here.
fn finish(shared: &Shared, run: &CombatRun, outcome: controls::Outcome) {
    let (msg, is_error) = outcome.render();
    shared.note_call_outcome(run.tool, &run.args, &msg, is_error);
    shared.send(GameEvent::BodyDone { tool: run.tool, msg, is_error });
}

#[cfg(test)]
mod tests {
    use super::*;
    use azalea::Vec3;

    fn creeper(dist: f64, swelling: bool) -> MonsterSnap {
        MonsterSnap {
            entity: azalea::ecs::entity::Entity::PLACEHOLDER,
            kind: EntityKind::Creeper,
            pos: Vec3::new(dist, 64.0, 0.0),
            dist,
            vel: Vec3::default(),
            swelling,
        }
    }

    /// The constants must relate to each other or the state machine livelocks:
    /// the swing range under the entity reach slack, the backstep target past
    /// the strike range, the flinch clearing past the trigger, and the start
    /// bound inside the 24-block monster snapshot radius.
    #[test]
    fn the_constants_hold_their_ordering() {
        assert!(STRIKE_RANGE < activity::ENTITY_REACH);
        assert!(MELEE_HOLD_DIST > STRIKE_RANGE);
        assert!(CREEPER_CLEAR > CREEPER_FLINCH_RADIUS);
        assert!(ENGAGE_MAX_START <= 24.0, "monsters beyond 24m never enter the snapshot");
        assert!(HUNT_ENGAGE_MAX_START <= 24.0, "monsters beyond 24m never enter the snapshot");
        assert!(
            HUNT_ENGAGE_MAX_START >= ENGAGE_MAX_START,
            "hunt is the chase verb — it may never start tighter than hit"
        );
        assert!(KILL_RANGE >= STRIKE_RANGE, "a swing-range vanish must be judgeable");
    }

    /// The start bound follows the ordering verb: `hit` is a swing order at
    /// something near; `hunt` is a pursuit, so any hostile the snapshot can
    /// name (≤ the 24-block monster radius) is a legitimate start — which also
    /// means the hunt path can never emit an `out_of_reach` refusal `hunt`
    /// itself has never given (its taxonomy is preserved).
    #[test]
    fn the_start_bound_follows_the_ordering_verb() {
        assert_eq!(max_start_for("hit"), ENGAGE_MAX_START);
        assert_eq!(max_start_for("hunt"), HUNT_ENGAGE_MAX_START);
        assert!(
            max_start_for("hunt") >= 24.0,
            "every snapshot monster must be a startable hunt: no out_of_reach on this path"
        );
    }

    /// ATTRIBUTION: the completion is reported under the tool name of the call
    /// that ordered the engagement. A `hunt`-ordered fight must end as a `hunt`
    /// row — both in the `BodyDone` wake and in the breaker's ledger — because
    /// that is the call the model made (the queued-ack breaker lesson).
    #[test]
    fn the_completion_is_attributed_to_the_ordering_verb() {
        for tool in ["hit", "hunt"] {
            let shared = Shared::default();
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            *shared.tx.lock() = Some(tx);
            let args = serde_json::json!({"target": "Zombie"});
            let run = CombatRun::new(
                Entity::PLACEHOLDER,
                EntityKind::Zombie,
                "Zombie".into(),
                tool,
                4.0,
                args.clone(),
            );
            finish(
                &shared,
                &run,
                controls::Outcome::fail_phrased(Cause::NoTarget).fact("target", "Zombie"),
            );
            let events = shared.drain_events();
            match &events[..] {
                [GameEvent::BodyDone { tool: t, is_error: true, .. }] => {
                    assert_eq!(*t, tool, "the wake carries the ordering verb's name")
                }
                other => panic!("expected one BodyDone, got {other:?}"),
            }
            // The breaker ledger keys on the same name: three attributed
            // failures block THAT call, not a `hit` the model never made.
            finish(
                &shared,
                &run,
                controls::Outcome::fail_phrased(Cause::NoTarget).fact("target", "Zombie"),
            );
            finish(
                &shared,
                &run,
                controls::Outcome::fail_phrased(Cause::NoTarget).fact("target", "Zombie"),
            );
            assert!(
                shared.check_call_blocked(tool, &args).is_some(),
                "{tool}: three attributed failures must arm the breaker under this name"
            );
            let other = if tool == "hit" { "hunt" } else { "hit" };
            assert!(
                shared.check_call_blocked(other, &args).is_none(),
                "{tool}: the streak must not leak onto {other}"
            );
        }
    }

    /// The cooldown window IS the swing gate: at strike range the table swings
    /// exactly when zero ticks remain and never earlier — the spam-tap this
    /// engine exists to end.
    #[test]
    fn a_swing_waits_for_the_cooldown_window() {
        for style in [Style::Melee, Style::Ranged] {
            assert_eq!(fight_step(style, 2.5, 0), Step::Strike, "{style:?}");
            for ticks in [1, 4, 12] {
                assert_ne!(fight_step(style, 2.5, ticks), Step::Strike, "{style:?} at {ticks}");
            }
        }
    }

    /// The melee rhythm: hit → jump back out of the mob's reach → hold off →
    /// re-approach timed so the gap closes as the window opens.
    #[test]
    fn the_melee_rhythm_hits_and_jumps_back() {
        // Just swung (cooldown full): back out of reach.
        assert_eq!(fight_step(Style::Melee, 2.5, 12), Step::BackOff);
        // Still cooling and still inside the mob's lunge: keep backing.
        assert_eq!(fight_step(Style::Melee, 4.0, 12), Step::BackOff);
        // Cooling at a safe distance: hold, don't orbit pointlessly.
        assert_eq!(fight_step(Style::Melee, 5.0, 12), Step::Hold { weave: false });
        // Window nearing: close the gap so arrival meets the cooldown.
        assert_eq!(
            fight_step(Style::Melee, 5.0, REAPPROACH_LEAD_TICKS),
            Step::Approach { sprint: false, weave: false }
        );
        // A big gap with an open window is closed at a sprint.
        assert_eq!(
            fight_step(Style::Melee, 8.0, 0),
            Step::Approach { sprint: true, weave: false }
        );
    }

    /// The ranged fight: distance is the archer's weapon, so the engine never
    /// backs off — it closes at a sprint with jump-strafe weaving, and keeps
    /// the lateral movement up even in close quarters between swings.
    #[test]
    fn the_ranged_fight_closes_the_gap_weaving() {
        for dist in [15.0, 10.0, 5.0, 3.5] {
            assert_eq!(
                fight_step(Style::Ranged, dist, 6),
                Step::Approach { sprint: true, weave: true },
                "at {dist}m"
            );
        }
        // On top of it, cooling: weave in place, never retreat.
        assert_eq!(fight_step(Style::Ranged, 2.5, 8), Step::Hold { weave: true });
        // No distance/cooldown combination ever backs off from an archer.
        for dist in [1.0, 2.5, 3.5, 8.0, 15.0] {
            for ticks in [0, 3, 12] {
                assert_ne!(fight_step(Style::Ranged, dist, ticks), Step::BackOff);
            }
        }
    }

    /// Style is derived from the mob kind: the projectile mobs get the
    /// gap-closing treatment, everything else the spacing rhythm.
    #[test]
    fn style_is_derived_from_the_mob_kind() {
        for k in [
            EntityKind::Skeleton,
            EntityKind::Stray,
            EntityKind::Bogged,
            EntityKind::Pillager,
            EntityKind::Witch,
            EntityKind::Blaze,
        ] {
            assert_eq!(style_of(k), Style::Ranged, "{k:?}");
        }
        for k in [
            EntityKind::Zombie,
            EntityKind::Creeper,
            EntityKind::Spider,
            EntityKind::Drowned,
            EntityKind::Enderman,
        ] {
            assert_eq!(style_of(k), Style::Melee, "{k:?}");
        }
    }

    /// The flinch fires on a SWELLING creeper inside blast radius — target or
    /// bystander — and on nothing else. A calm creeper is a melee mob.
    #[test]
    fn a_swelling_creeper_triggers_the_flinch() {
        // Swelling, in radius: flinch.
        let mobs = [creeper(5.0, true)];
        assert!(flinch_trigger(&mobs).is_some());
        // Calm at arm's length: no flinch (never-melee-a-creeper is the
        // BRAIN's lesson to learn, not this engine's to enforce).
        let mobs = [creeper(2.0, false)];
        assert!(flinch_trigger(&mobs).is_none());
        // Swelling but out of blast radius: no flinch.
        let mobs = [creeper(CREEPER_FLINCH_RADIUS + 1.0, true)];
        assert!(flinch_trigger(&mobs).is_none());
        // A swelling zombie is not a thing; the trigger keys on the kind.
        let mut z = creeper(2.0, true);
        z.kind = EntityKind::Zombie;
        assert!(flinch_trigger(&[z]).is_none());
        // Nearest of two swelling creepers wins.
        let mobs = [creeper(6.0, true), creeper(3.0, true)];
        let hit = flinch_trigger(&mobs).expect("one of them");
        assert!((hit.dist - 3.0).abs() < 1e-9);
    }

    /// End conditions for a vanished target — the hunt's own disambiguation:
    /// gone at melee range with the last spot in plain sight is DOWN; behind
    /// cover is a wait; unseen past the window is lost.
    #[test]
    fn a_vanished_target_is_down_hiding_or_lost() {
        let short = Duration::from_secs(1);
        let long = LOST_WINDOW + Duration::from_secs(1);
        // Watched it drop at melee range.
        assert_eq!(lost_verdict(short, 2.0, true), LostVerdict::TargetDown);
        // Slipped behind cover at melee range: wait, it may re-emerge.
        assert_eq!(lost_verdict(short, 2.0, false), LostVerdict::Wait);
        // Vanished at distance (visible or not): wait out the window…
        assert_eq!(lost_verdict(short, 10.0, true), LostVerdict::Wait);
        assert_eq!(lost_verdict(short, 10.0, false), LostVerdict::Wait);
        // …then it is lost.
        assert_eq!(lost_verdict(long, 10.0, false), LostVerdict::Lost);
        assert_eq!(lost_verdict(long, 10.0, true), LostVerdict::Lost);
    }

    /// The supersede rule: any brain-issued body work ends the engagement —
    /// the brain owns posture. Talking (chat/wait/remember) installs nothing
    /// and queues nothing, so it leaves the fight running.
    #[test]
    fn any_new_body_order_supersedes_the_engagement() {
        assert!(!superseded(false, false), "talking leaves the fight running");
        assert!(superseded(true, false), "an awaited action ends it");
        assert!(superseded(false, true), "a queued plan ends it");
        assert!(superseded(true, true));
    }

    /// HONESTY: the engagement ack is an ACK — the breaker must never read
    /// `{"ok":true,"engaging":…}` as a completed outcome and clear a failure
    /// streak (the queued-ack hole, 2026-07-29, closed for queue acks and
    /// closed here for engage acks).
    #[test]
    fn the_engagement_ack_is_an_ack_not_an_outcome() {
        assert!(controls::is_queue_ack(r#"{"ok":true,"engaging":"Zombie","dist_m":4}"#));
        assert!(controls::is_queue_ack(
            r#"{"ok":true,"already_engaging":"Zombie","seconds_in":12}"#
        ));
        // A real completion is not an ack.
        assert!(!controls::is_queue_ack(
            r#"{"ok":true,"target":"Zombie","down":true,"swings":7,"seconds":12}"#
        ));
        // Neither is a refusal.
        assert!(!controls::is_queue_ack(
            r#"{"ok":false,"target":"Zombie","cause":"no_target","note":"not in sight"}"#
        ));
    }
}
