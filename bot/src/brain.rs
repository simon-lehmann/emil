use std::time::Duration;

use async_trait::async_trait;
use azalea::Client;
use lc_agent::Agent;
use lc_core::{
    Action, Compressor, Context, Decision, Error as AgentError, EventSink, PermissionChoice,
    Policy, ToolResult,
};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::episode::EpisodeLog;
use crate::observe::observation;
use crate::types::{GameEvent, Shared};

/// How long the NPC sits on a silent event channel before waking itself. An
/// NPC living its own life re-evaluates even when nothing happens to it.
const IDLE_WAKE: Duration = Duration::from_secs(45);
/// Minecraft chat messages cap at 256 chars.
const CHAT_LIMIT: usize = 256;
/// Compaction horizon: how many recent messages survive a compact.
const MAX_HISTORY_MESSAGES: usize = 48;
/// Max event lines surfaced to the model per turn before the low-priority tail is
/// collapsed into one overflow summary. Directed player speech is never truncated.
const MAX_EVENTS: usize = 8;
/// Timeout on the one-shot `/models` liveness probe used to confirm the LLM is
/// actually down before the brain gives up and exits (not just slow).
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// Distinct process exit code for "gave up after sustained LLM-transport
/// failures and confirmed the endpoint is unreachable" — lets live.sh's
/// restart loop and its LLM preflight (curl .../models) gate a restart on the
/// server actually coming back, instead of respawning into the same wall.
pub const LLM_UNREACHABLE_EXIT_CODE: i32 = 42;
/// Distinct process exit code for "the brain task is gone" — a panic inside it,
/// or the run loop returning. The brain is a spawned task, so its death kills
/// only the task: without this the process stays up, stays connected, and keeps
/// answering every liveness check the supervisor has while Emil stands still.
pub const BRAIN_DEAD_EXIT_CODE: i32 = 43;
/// The two-speed lane pick, pure: a full-reasoning plan turn fires when one is
/// due at a safe moment, when the identical-failure escalation trips, or when
/// the body raised a threat wake — a hostile started closing on him, or the
/// defensive reflex landed its first swing of an encounter. The threat wake
/// rides the SAME forced-plan path the unsafe
/// escalation bar uses: "it's not safe" is precisely the case the plan lane
/// exists for — the engage/retreat/ignore decision should happen while the
/// mob is still at distance, not after the reflex has silently resolved the
/// fight. The wake never stacks turns: it is a single consumed flag, and the
/// turn it forces is the one that would have run anyway.
fn plan_lane(plan_due: bool, stuck: bool, threat_wake: bool) -> bool {
    plan_due || stuck || threat_wake
}

/// How many times the same call may come back with the same successful answer
/// before the next safe turn is forced to re-plan. Looser than the ×3 failure
/// bar because a repeated success is usually a job mid-swing — but not by much,
/// because the failure mode it exists for ran 61 deep (live, 2026-08-12).
const REPEAT_ESCALATION: u32 = 4;

/// Layer 3: the deliberation loop. Event-driven and perpetual; each wake is
/// one lc-agent turn in which the model may chain several tool calls.
pub struct Brain {
    pub bot: Client,
    pub shared: Shared,
    pub agent: Agent,
    pub log: std::sync::Arc<EpisodeLog>,
    /// A plan turn becomes due every this many turns (sooner when the standing
    /// plan is empty); it still waits for a safe moment.
    pub plan_every: u64,
    pub act_params: lc_core::SamplingParams,
    pub plan_params: lc_core::SamplingParams,
    /// The LLM's OpenAI-compatible base URL — reused for the `/models`
    /// liveness probe after sustained transport failures.
    pub llm_base_url: String,
    /// Consecutive transport-level failures before probing and, if the LLM
    /// is confirmed unreachable, exiting (EMIL_TRANSPORT_FAIL_THRESHOLD).
    pub transport_fail_threshold: u32,
}

impl Brain {
    pub async fn run(mut self, mut rx: mpsc::UnboundedReceiver<()>) {
        tracing::info!("brain started (lc-agent loop)");
        // Mid-turn injection: between tool rounds the agent asks for anything
        // that happened while the tools ran. Same drain, same renderer as the
        // turn-start path, so an event is seen exactly once — either injected
        // mid-turn or in the next observation, never both.
        {
            let shared = self.shared.clone();
            let me = self.bot.username();
            let log = self.log.clone();
            self.agent.set_midturn_injector(Box::new(move || {
                let raw = shared.drain_events();
                if raw.is_empty() {
                    return None;
                }
                log_life_events(&log, &shared, &raw);
                let lines = summarize_events(&raw, &me);
                let mut s = String::new();
                for l in &lines {
                    s.push_str("\n[meanwhile] ");
                    s.push_str(l);
                }
                Some(s)
            }));
        }
        // Sustained-outage watchdog: counts consecutive transport-level
        // failures (connection refused/reset, 5xx, timeout) across turns.
        // Ordinary model-output errors (bad JSON, malformed tool args, 4xx)
        // never touch this counter, so a chatty-but-areal server can't trip it.
        //
        // A HUNG server (accepts TCP then goes silent, or stalls mid-stream —
        // the realistic vLLM/GPU-wedge mode on this box) never returns Err on
        // its own, so `agent.turn` alone could await forever and this counter
        // would never move. lc-provider's per-read socket timeout
        // (READ_TIMEOUT there) converts such hangs into transport errors that
        // land in the Err arm below and feed this same counter — the hang
        // path and the error path share one exit-42 watchdog.
        let mut consecutive_transport_failures: u32 = 0;
        // First-turn perception gate below runs once: after any wake where the
        // sightings populated (or the grace expired), an empty nearby_blocks is
        // world truth (open ocean, plains), not a race — never wait again.
        let mut perception_gated = false;
        loop {
            // An idle timeout still takes a turn — the wake itself is no
            // longer narrated to him (the events cut): a quiet moment shows
            // as an observation with nothing new in it.
            match tokio::time::timeout(IDLE_WAKE, rx.recv()).await {
                Ok(Some(())) => {}
                Ok(None) => break, // channel closed
                Err(_) => {}
            }
            // Collapse queued wakes; the buffer holds the actual events.
            while rx.try_recv().is_ok() {}
            // Every wake takes a turn, mid-execution included (the 2026-08-09
            // part-5 verdict: free wakes, constrained only by the one-call
            // turn). A mid-execution turn CAN re-plan — the first enqueue of
            // a new turn flushes the in-flight plan (Phase 6 re-plan rule) —
            // and under the single-call turn shape that is a decision, not
            // the old distracted batch.
            // Never take a turn on an empty or half-built world snapshot. The
            // first wake can beat the tick thread: position arrives first, the
            // perception layers (nearby_blocks, horizon) lag a few seconds
            // behind. A turn taken in that gap grounds the model on "biome +
            // see nothing + own nothing" — and on a surface spawn inside a 3D
            // cave-biome region ("DripstoneCaves" at y=77 under open sky) it
            // confabulated being trapped underground and `remember`ed it,
            // poisoning every later recall while the real obs from turn 2 on
            // showed a SpruceLog 2 m away (bench-20260723-150819/-155625).
            // Wait for a position, then give the block sightings a bounded
            // grace to populate; a genuinely barren area proceeds after the
            // grace rather than never acting.
            {
                let mut waited = 0u32;
                while self.shared.snapshot.lock().pos.is_none() && waited < 100 {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    waited += 1;
                }
                if self.shared.snapshot.lock().pos.is_none() {
                    tracing::warn!("skipping turn: world snapshot not ready (no position yet)");
                    continue;
                }
                if !perception_gated {
                    let mut grace = 0u32;
                    while self.shared.snapshot.lock().nearby_blocks.is_empty() && grace < 80 {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        grace += 1;
                    }
                    if grace > 0 {
                        tracing::info!("first-perception grace: waited {}ms for block sightings", grace * 100);
                    }
                    perception_gated = true;
                }
            }
            let raw = self.shared.drain_events();
            log_life_events(&self.log, &self.shared, &raw);
            // (No pending-flag clear here: `drain_events` snapshots the event
            // epoch itself, and the old unconditional clear was the A9 race —
            // a send landing between the drain and the clear vanished from
            // `wait`'s view.)
            // A new turn starts with a clean interrupt flag and a fresh turn
            // sequence — body actions enqueued this turn carry the new seq, so
            // the first enqueue supersedes any older plan (Phase 6 re-plan rule).
            self.shared.interrupt.store(false, std::sync::atomic::Ordering::Relaxed);
            self.shared.bump_turn_seq();
            // Both circuit breakers disarm here too. They are within-turn
            // devices: a streak carried across the boundary refuses the first
            // call of a turn the model has just reasoned its way into, off
            // premises from before it read this observation. Fixation ACROSS
            // turns stays covered by `failure_counts`, which forces a plan
            // turn rather than refusing.
            self.shared.clear_call_breakers();

            // The events cut (2026-08-10): the observation carries no event
            // feed — his senses (panorama, sounds, chat inbox, deaths) are
            // the world channel. What survives into `meanwhile` is not
            // perception: late results of QUEUED calls (BodyDone) and
            // harness notices (the disconnect handoff), the same lines the
            // mid-turn injector delivers under the same tag.
            // `Reflex` rides with them: the body moving on its own is not
            // perception either, it is a late result of HIS order — the same
            // category as BodyDone. Dropping it here made prompt.rs's "you are
            // told when one fired" false for exactly the case the queue makes
            // common: a reflex that fires between turns, with no mid-turn
            // injector running to catch it (live 2026-08-12).
            let meanwhile: Vec<String> = raw
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        GameEvent::BodyDone { .. } | GameEvent::Notice(_) | GameEvent::Reflex { .. }
                    )
                })
                .map(describe)
                .collect();
            // Two-speed mode pick. Safety comes from the same snapshot the
            // observation renders: any visible hostile, low vitals, or damage
            // in this burst means act-now — reasoning is a luxury for safe
            // moments. Plan turns come due on a cadence (immediately while the
            // plan is empty) and get an explicit nudge event so the model knows
            // this turn is FOR planning.
            {
                // The threat wake (reflexes: aggro onset / first defensive
                // swing) is consumed here, once — whatever the mob does next,
                // this buys exactly one plan-lane turn.
                let threat_wake = self.shared.take_threat_wake();
                let (safe, planning) = {
                    let snap = self.shared.snapshot.lock();
                    let hurt = raw.iter().any(|e| {
                        matches!(e, GameEvent::Damaged { .. } | GameEvent::Died { .. })
                    });
                    let safe = snap.monsters.is_empty()
                        && snap.health >= 14.0
                        && snap.hunger >= 8
                        && !hurt;
                    let due = self.shared.plan().is_empty()
                        || self.shared.current_turn_seq().is_multiple_of(self.plan_every.max(1));
                    (safe, safe && due)
                };
                // Loop breaker: ≥3 identical tool failures force a reasoning
                // turn at the next safe moment — a terse act loop can't
                // reflect its way out of a prerequisite it keeps missing.
                // Unsafe turns escalate too, at a higher bar.
                // Two ways to be stuck, and they need separate evidence. The
                // failure streak is a call that keeps NOT working; the repeat
                // streak is a call that keeps working and changing nothing.
                // Both end in the same place: one forced reasoning turn.
                let stuck = if safe {
                    self.shared
                        .take_failure_escalation()
                        .or_else(|| self.shared.take_repeat_escalation_at(REPEAT_ESCALATION))
                } else {
                    self.shared
                        .take_failure_escalation_at(6)
                        .or_else(|| self.shared.take_repeat_escalation_at(REPEAT_ESCALATION * 2))
                };
                let lane_plan = plan_lane(planning, stuck.is_some(), threat_wake);
                // The observation's delta-rendered reference sections
                // (memories, deaths) re-render on plan turns — the renderer
                // reads this flag.
                self.shared.plan_turn.store(lane_plan, std::sync::atomic::Ordering::Relaxed);
                if lane_plan {
                    self.agent.set_params(self.plan_params.clone());
                    self.shared.clear_failure_counts();
                    self.log.event("turn_mode", "plan");
                } else {
                    self.agent.set_params(self.act_params.clone());
                    self.log.event("turn_mode", if safe { "act" } else { "act (unsafe)" });
                }
            }
            let obs = observation(&self.shared, &meanwhile).to_string();
            self.log.turn(&obs);
            let chat_bot = self.bot.clone();
            let mut sink = NpcSink {
                log: &self.log,
                shared: &self.shared,
                speak: Box::new(move |msg: &str| chat_bot.chat(msg)),
                round_text: String::new(),
                recog: crate::speculate::Recognizer::new(),
                pending_specs: Vec::new(),
                last_call_args: String::new(),
            };
            let turn_result = self.agent.turn(&obs, &mut sink).await;
            sink.flush_speculations();
            // D-text (A16): the turn's last round has no next round boundary
            // to flush it — fire the same per-round speech path at turn end.
            // Covers the final response, a fuse/rejection-stopped last round,
            // and text the stream-error salvage recorded.
            sink.speak_round_text();
            match turn_result {
                Ok(_) => {
                    consecutive_transport_failures = 0;
                }
                Err(e) => {
                    tracing::warn!("model error: {e}");
                    self.log.event("model_error", &e.to_string());
                    // A failed turn may never have written its observation to
                    // history (provisional input is discarded on transport
                    // errors) — whatever the delta renderer counted as
                    // "already shown" this turn may be lost with it. The next
                    // observation re-renders every gated section in full.
                    self.shared.obs_reexpand.store(true, std::sync::atomic::Ordering::Relaxed);
                    if is_transport_failure(&e) {
                        consecutive_transport_failures += 1;
                        tracing::warn!(
                            "transport-level LLM failure ({consecutive_transport_failures}/{})",
                            self.transport_fail_threshold
                        );
                        if consecutive_transport_failures >= self.transport_fail_threshold {
                            if probe_llm_alive(&self.llm_base_url).await {
                                tracing::warn!(
                                    "LLM /models still reachable despite {consecutive_transport_failures} \
                                     consecutive transport failures — not exiting, resetting counter"
                                );
                                consecutive_transport_failures = 0;
                            } else {
                                tracing::error!(
                                    "LLM at {} unreachable after {consecutive_transport_failures} \
                                     consecutive transport failures — exiting so live.sh restarts and \
                                     gates on the server coming back",
                                    self.llm_base_url
                                );
                                self.log.event(
                                    "llm_unreachable_exit",
                                    &format!(
                                        "{consecutive_transport_failures} consecutive transport \
                                         failures, base_url={}",
                                        self.llm_base_url
                                    ),
                                );
                                std::process::exit(LLM_UNREACHABLE_EXIT_CODE);
                            }
                        }
                    } else {
                        consecutive_transport_failures = 0;
                    }
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
            }
        }
        tracing::info!("brain stopped (event channel closed)");
    }

}

/// True only for transport-level failures — connection refused/reset, DNS/
/// connect errors, timeouts, or a 5xx response — never for ordinary
/// model-output problems (bad JSON, malformed tool call, a 4xx from a
/// malformed/oversized request). Those come back as `Error::Provider` from
/// lc-provider (reqwest transport errors and non-2xx bodies alike); anything
/// else (`Io`, `Serde`, `Cancelled`) is local/content and never counts.
fn is_transport_failure(e: &AgentError) -> bool {
    let AgentError::Provider(msg) = e else { return false };
    is_transport_message(msg)
}

/// `lc-provider` formats an HTTP error response as `"<code> <reason>: <body>"`
/// (reqwest's `StatusCode` `Display`) and a transport-layer error as
/// `reqwest::Error::to_string()`. 5xx and the transport markers below are
/// outages; 4xx (bad request, auth, unknown model) is a config/content
/// problem, not a dead server, so it's deliberately excluded.
///
/// BODY-PHASE failures count too: a server that dies MID-generation (vLLM
/// OOM-killed while streaming — the documented failure mode on this box)
/// surfaces from lc-provider's chunk loop as reqwest's decode error, whose
/// `Display` in reqwest 0.12 is exactly "error decoding response body" with
/// NO source chain — none of the connect-phase markers ever appear in it.
fn is_transport_message(msg: &str) -> bool {
    let status = msg.split_whitespace().next().and_then(|s| s.parse::<u16>().ok());
    if matches!(status, Some(500..=599)) {
        return true;
    }
    let lower = msg.to_lowercase();
    const TRANSPORT_MARKERS: [&str; 12] = [
        "error sending request",
        "error trying to connect",
        "connection refused",
        "connection reset",
        "operation timed out",
        "timed out",
        "dns error",
        "tcp connect error",
        // Mid-stream / body-phase failures (see doc comment above).
        "error decoding response body",
        "request or response body error",
        "connection closed before message completed",
        "incomplete message",
    ];
    TRANSPORT_MARKERS.iter().any(|m| lower.contains(m))
}

/// The per-turn context hash (docs/INTERFACES.md §2, `context` rows): sha256,
/// full 64 lowercase hex chars, over the UTF-8 bytes of the compact
/// serialization of the request body's `"messages"` value — produced by
/// lc-provider's own serializer, so the hashed bytes are the wire's, never a
/// parallel rendering that could drift from it.
pub(crate) fn context_hash(ctx: &lc_core::Context) -> String {
    use sha2::{Digest, Sha256};
    let msgs = lc_provider::messages_json(&ctx.system, &ctx.messages);
    let bytes = serde_json::to_string(&msgs).unwrap_or_default();
    Sha256::digest(bytes.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// One-shot liveness probe: is the LLM's OpenAI-compatible `/models` endpoint
/// reachable right now? Mirrors live.sh's own preflight check.
async fn probe_llm_alive(base_url: &str) -> bool {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let client = match reqwest::Client::builder().timeout(PROBE_TIMEOUT).build() {
        Ok(c) => c,
        Err(_) => return false,
    };
    matches!(client.get(&url).send().await, Ok(resp) if resp.status().is_success())
}

/// Life-and-death events get a standalone row in the episode log (deaths are
/// the most important thing that happens to the NPC — worth an explicit
/// record, not just a line buried in an observation or tool result). Runs on
/// both drain paths: turn start and mid-turn injection. Also stamps the
/// death site into `Shared` so every observation until recovery/expiry
/// carries a "get your stuff back" pointer (observe.rs).
fn log_life_events(log: &EpisodeLog, shared: &Shared, raw: &[GameEvent]) {
    for ev in raw {
        match ev {
            GameEvent::Died { cause, pos, doing } => {
                log.event("died", &describe(ev));
                if let Some(p) = pos {
                    shared.set_death_site(*p, cause.clone());
                }
                // The durable record, kept BY the harness and attributed to it
                // (A17 forbids this file from writing in his voice — memory is
                // his, and its only author is the `remember` tool). See
                // `Shared::note_death_record`: the death site above expires in
                // five minutes, and until this landed that was the entire
                // lifetime of the fact that he had died at all.
                shared.note_death_record(*pos, cause.clone(), doing.clone());
            }
            GameEvent::Respawned { .. } => log.event("respawned", &describe(ev)),
            // Telemetry only (never rendered from here). Until this landed the
            // reflex layer was invisible to the episode: 8303 turns and 102
            // deaths carried zero reflex rows, so "how often does a reflex cut
            // a plan down" was unanswerable from the record.
            GameEvent::Reflex { name, detail } => log.event("reflex", &format!("{name}: {detail}")),
            // Queued-body failures land here, not in tool_finished — without
            // this they evade the identical-failure escalation entirely (a
            // mine that keeps failing "no X in sight" would loop forever).
            GameEvent::BodyDone { tool, msg, is_error: true } => {
                let streak = shared.note_tool_result(tool, msg, true);
                if streak >= 3 {
                    tracing::warn!("identical body failure ×{streak}: {tool} — escalating");
                }
            }
            _ => {}
        }
    }
}

fn fmt_pos(pos: &Option<azalea::Vec3>) -> String {
    match pos {
        Some(p) => format!(" at ({:.0}, {:.0}, {:.0})", p.x, p.y, p.z),
        None => String::new(),
    }
}

fn describe(ev: &GameEvent) -> String {
    match ev {
        GameEvent::Spawned => "you spawned into the world".into(),
        // The inbox id leads the line — the same `[c3]` the observation's
        // `chat` list shows, so a mid-turn `[meanwhile]` arrival is already
        // answerable by id without waiting for the next observation.
        GameEvent::Chat { sender, content, id } => format!("[c{id}] <{sender}> {content}"),
        // Already labeled by `main::label_system_line` — verbatim.
        GameEvent::Server { line } => line.clone(),
        GameEvent::Reflex { name, detail } => format!("reflex fired: {name} ({detail})"),
        GameEvent::Damaged { health } => format!("you took damage, health now {health:.1}"),
        GameEvent::Died { cause, pos, doing } => {
            let mut s = match cause {
                Some(c) => format!("you died: {c}{}", fmt_pos(pos)),
                None => format!("you died{}", fmt_pos(pos)),
            };
            if let Some(d) = doing {
                s.push_str(&format!(" — you were {d} at the time"));
            }
            s
        }
        GameEvent::Respawned { pos } => format!("you respawned{}", fmt_pos(pos)),
        GameEvent::LostSight { what, dir, dist } => {
            format!("lost sight of {what} — slipped behind cover {dir}{dist}")
        }
        // Onset-tense on purpose: the wake fires the moment the closing starts,
        // and by the time the line is read the mob has moved — the observation's
        // own `hostile_mobs` line carries its current state.
        GameEvent::Threat { what, dir, dist } => {
            format!("the {what} {dir}{dist} started closing in on you")
        }
        GameEvent::BodyDone { tool, msg, is_error } => {
            if *is_error {
                format!("{tool} failed: {msg}")
            } else {
                format!("{tool} done: {msg}")
            }
        }
        GameEvent::Notice(msg) => msg.clone(),
    }
}

/// Importance tiers for the per-turn event burst — higher sorts first. Derived
/// `Ord` follows declaration order (Ambient lowest … Death highest). Directed
/// player speech sits above generic world/ambient noise so "players come first"
/// (prompt.rs) survives the flatten; the survival cluster (damage/reflex/death)
/// tops the list.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Rank {
    Ambient,
    World,
    DirectedChat,
    /// A hostile started closing (the aggro think-trigger) — survival cluster,
    /// so it survives truncation and sorts above conversation, below the
    /// hits-already-landing tier.
    Threat,
    Damage,
    Reflex,
    Respawn,
    Death,
}

/// Coarse Phase-0 heuristic for whether a chat line is aimed at us: it names us,
/// or it's a question. Richer directedness (imperatives, speaker history) is
/// Phase 2 of the attention design.
fn chat_is_directed(content: &str, me: &str) -> bool {
    content.to_lowercase().contains(&me.to_lowercase()) || content.trim_end().ends_with('?')
}

/// Collapse a drained event burst into a compact, importance-ranked, length-capped
/// list of lines for the observation. Repeated damage is folded into one line, and
/// same-name reflexes into a `(xN)` count — the two classes that otherwise dominate
/// the token budget. The low-priority tail past `MAX_EVENTS` becomes one overflow
/// summary, but anything at `DirectedChat` or above is never truncated.
fn summarize_events(raw: &[GameEvent], me: &str) -> Vec<String> {
    let mut rows: Vec<(Rank, String)> = Vec::new();
    let mut damage_hits: usize = 0;
    let mut damage_health: f32 = 0.0;
    // Coalesce same-name reflexes: (name, count, latest detail).
    let mut reflexes: Vec<(&'static str, usize, String)> = Vec::new();

    for ev in raw {
        match ev {
            GameEvent::Damaged { health } => {
                damage_hits += 1;
                damage_health = *health;
            }
            GameEvent::Reflex { name, detail } => {
                if let Some(r) = reflexes.iter_mut().find(|r| r.0 == *name) {
                    r.1 += 1;
                    r.2 = detail.clone();
                } else {
                    reflexes.push((name, 1, detail.clone()));
                }
            }
            GameEvent::Died { .. } => rows.push((Rank::Death, describe(ev))),
            GameEvent::Respawned { .. } => rows.push((Rank::Respawn, describe(ev))),
            GameEvent::Spawned => rows.push((Rank::World, describe(ev))),
            // The orienting cue: worth surfacing above ambient chatter, but it
            // never outranks a player talking to us or the survival cluster.
            GameEvent::LostSight { .. } => rows.push((Rank::World, describe(ev))),
            // The aggro onset (once per mob-encounter, so no coalescing).
            GameEvent::Threat { .. } => rows.push((Rank::Threat, describe(ev))),
            GameEvent::Chat { sender, content, .. } => {
                // Own messages never rank as directed (belt-and-braces: the
                // event source already drops them — self-chat loop).
                let rank = if sender != me && chat_is_directed(content, me) {
                    Rank::DirectedChat
                } else {
                    Rank::Ambient
                };
                rows.push((rank, describe(ev)));
            }
            // Server broadcasts: news about the world, ambient-adjacent but
            // named — a death message must survive better than small talk.
            GameEvent::Server { .. } => rows.push((Rank::World, describe(ev))),
            // Plan progress (Phase 6): completion of a queued body action. A
            // failure ranks with directed chat — the plan is dead and the model
            // must re-decide; successes are informative but not urgent.
            GameEvent::BodyDone { is_error, .. } => {
                let rank = if *is_error { Rank::DirectedChat } else { Rank::World };
                rows.push((rank, describe(ev)));
            }
            // Harness notices carry context the model can't reconstruct (what
            // a disconnect interrupted) — keep them above ambient chatter.
            GameEvent::Notice(_) => rows.push((Rank::World, describe(ev))),
        }
    }

    match damage_hits {
        0 => {}
        1 => rows.push((Rank::Damage, format!("you took damage, health now {damage_health:.1}"))),
        n => rows.push((Rank::Damage, format!("took {n} hits, health now {damage_health:.1}"))),
    }
    for (name, count, detail) in reflexes {
        let line = if count == 1 {
            format!("reflex fired: {name} ({detail})")
        } else {
            format!("reflex fired: {name} ({detail}) (x{count})")
        };
        rows.push((Rank::Reflex, line));
    }

    // Sort most-important-first; the sort is stable, so arrival order is kept
    // within a tier.
    rows.sort_by_key(|r| std::cmp::Reverse(r.0));

    // Never truncate directed speech or the survival cluster.
    let protected = rows.iter().filter(|(r, _)| *r >= Rank::DirectedChat).count();
    let keep = MAX_EVENTS.max(protected);
    if rows.len() > keep {
        let overflow = rows.split_off(keep);
        let ambient = overflow.iter().filter(|(r, _)| *r == Rank::Ambient).count();
        let other = overflow.len() - ambient;
        let mut parts = Vec::new();
        if ambient > 0 {
            parts.push(format!("{ambient} ambient chat"));
        }
        if other > 0 {
            parts.push(format!("{other} other"));
        }
        rows.push((Rank::World, format!("(+{} more events: {})", overflow.len(), parts.join(", "))));
    }

    rows.into_iter().map(|(_, line)| line).collect()
}

/// Every skill is a plain in-world action — nothing to gate. Reflexes and the
/// server are the real safety layer, not a permission prompt nobody answers.
pub struct AllowAll;

impl Policy for AllowAll {
    fn check(&self, _action: &Action) -> Decision {
        Decision::Allow
    }
}

/// Keeps the perpetual conversation bounded: `compress` is a passthrough;
/// `compact` (invoked by the agent's window backstop) drops the oldest
/// messages past a horizon, never splitting an assistant tool-call from its
/// tool results. Without this, observations accumulate until every turn
/// overflows the context window — an NPC session never "ends".
///
/// This horizon bounds message COUNT only; the size guarantee lives in the
/// agent's window backstop, which trims/resets by token estimate when a
/// horizon's worth of fat messages still exceeds the window.
pub struct HorizonCompressor;

impl Compressor for HorizonCompressor {
    fn compress(&self, ctx: Context) -> Context {
        ctx
    }

    fn on_append(&self, history: &mut Vec<lc_core::Message>) {
        strip_stale_panoramas(history);
    }

    fn compact(&self, mut ctx: Context) -> Context {
        if ctx.messages.len() <= MAX_HISTORY_MESSAGES {
            return ctx;
        }
        let mut cut = ctx.messages.len() - MAX_HISTORY_MESSAGES;
        while cut < ctx.messages.len() && ctx.messages[cut].role == lc_core::Role::Tool {
            cut += 1;
        }
        ctx.messages.drain(..cut);
        ctx
    }
}

/// Sight is CURRENT-frame only: the newest user message keeps its `see`
/// panorama; every older turn's copy is removed from the history as soon as
/// the new observation lands.
///
/// Why: the matrix is dense symbol cells (`G6u-23.20`) that tokenize at well
/// under 2 chars/token, while the window guard prices everything at a blind
/// 4 chars/token — so each retained frame is undercounted ~3×, and a history
/// holding several frames sailed past the guard straight into the serve
/// window (400 `input_tokens`, live 2026-08-10). A stale frame is also just
/// noise: it describes where he STOOD, not where he stands.
///
/// Applied to the HISTORY, not the request view (`Compressor::on_append`).
/// A request-only strip left the full frames in `history`, which is what the
/// window guard measures — so the guard trimmed against a phantom ~3× the
/// real request. The episode log keeps the full record either way; the
/// session rows now hold the stripped form, and `context_sent` still fires
/// after compress, so recorded = served holds.
fn strip_stale_panoramas(messages: &mut [lc_core::Message]) {
    let newest = messages
        .iter()
        .rposition(|m| m.role == lc_core::Role::User && m.content.contains("\"see\""));
    let Some(newest) = newest else { return };
    for (i, m) in messages.iter_mut().enumerate() {
        if i == newest || m.role != lc_core::Role::User || !m.content.contains("\"see\"") {
            continue;
        }
        if let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&m.content)
            && let Some(o) = v.as_object_mut()
            && o.remove("see").is_some()
            && let Ok(s) = serde_json::to_string(&v) {
                m.content = s;
            }
    }
}

/// Routes agent progress to tracing and the episode log, and owns the NPC's
/// speech: each round's text goes to game chat when the round completes
/// (D-text, A16), so recorded speech IS actual speech at round granularity.
/// Permission prompts are unreachable (AllowAll) but answered permissively
/// for safety.
struct NpcSink<'a> {
    log: &'a EpisodeLog,
    shared: &'a Shared,
    /// Chat-line sender — `bot.chat` in production, a collector in tests.
    speak: Box<dyn Fn(&str) + Send + 'a>,
    /// Text deltas of the current model round, flushed at its round boundary.
    round_text: String,
    /// Live recognizer over the reasoning stream (speculation telemetry).
    recog: crate::speculate::Recognizer,
    /// Mentions from completed reasoning rounds, awaiting a matching tool call.
    pending_specs: Vec<crate::speculate::Mention>,
    /// The in-flight call's arguments, stashed by `tool_started` because the
    /// repeated-success signature needs them and `tool_finished` is handed only
    /// the result. Single-call turns mean at most one is ever outstanding.
    last_call_args: String,
}

impl NpcSink<'_> {
    /// Speak the completed round's text (D-text, A16). Near-repeats of our
    /// own recent lines are suppressed — the acknowledge-loop guard (a model
    /// re-answering recall/idle context every turn spams the server) — but
    /// still recorded: the model said them either way.
    fn speak_round_text(&mut self) {
        let text = std::mem::take(&mut self.round_text);
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let msg: String = text.chars().take(CHAT_LIMIT).collect();
        if self.shared.is_repeat_chat(&msg) {
            self.log.event(
                "chat_suppressed",
                "round text nearly identical to a recent own chat line — not broadcast",
            );
        } else {
            (self.speak)(&msg);
        }
        self.log.text(text);
    }

    /// Match a starting tool call against pending reasoning mentions: same
    /// tool and the same canonical name as the call's item/block argument.
    /// When the call carries no name argument, the mention's token must
    /// appear among the call's argument values (A19) — a bare tool-name match
    /// counted every `use` call as a fulfilled prediction.
    fn match_speculation(&mut self, name: &str, input: &Value) {
        // With stream-dispatch a call can start while its round's reasoning is
        // still only in the recognizer — pull current mentions in first.
        self.pending_specs.extend(self.recog.drain_mentions());
        let arg = input["kind"].as_str().or_else(|| input["item"].as_str());
        let hit = self.pending_specs.iter().position(|m| {
            if m.tool != name {
                return false;
            }
            let mentioned = m.resolved.as_deref().unwrap_or(&m.raw);
            match arg {
                Some(arg) => crate::skills::canon(mentioned) == crate::skills::canon(arg),
                None => args_contain_name(input, mentioned),
            }
        });
        if let Some(i) = hit {
            let m = self.pending_specs.remove(i);
            self.log.speculation(
                m.tool,
                &m.raw,
                m.resolved.as_deref(),
                true,
                Some(m.at.elapsed().as_millis() as u64),
            );
        }
    }

    /// End of turn: leftover mentions never matched a real call.
    fn flush_speculations(&mut self) {
        self.pending_specs.extend(self.recog.take_round());
        for m in self.pending_specs.drain(..) {
            self.log.speculation(m.tool, &m.raw, m.resolved.as_deref(), false, None);
        }
    }
}

/// True when any string value in the call's arguments canon-matches `name` —
/// the arg-overlap requirement for speculation matches on calls that carry no
/// item/kind argument (A19).
fn args_contain_name(input: &Value, name: &str) -> bool {
    match input {
        Value::String(s) => crate::skills::canon(s) == crate::skills::canon(name),
        Value::Object(o) => o.values().any(|v| args_contain_name(v, name)),
        Value::Array(a) => a.iter().any(|v| args_contain_name(v, name)),
        _ => false,
    }
}

#[async_trait]
impl EventSink for NpcSink<'_> {
    fn text(&mut self, delta: &str) {
        tracing::debug!("model text: {delta}");
        self.round_text.push_str(delta);
    }

    fn reasoning_delta(&mut self, delta: &str) {
        self.recog.push_delta(delta);
    }

    fn reasoning(&mut self, text: &str) {
        tracing::debug!("model reasoning: {text}");
        self.log.reasoning(text);
        // Hand the round's thinking to the next observation. The chat template
        // strips `<think>` blocks and `reasoning_content` from history
        // outright (measured against the live endpoint, 2026-08-12), so the
        // only surviving carrier is text — and the assistant slot is the wrong
        // one, because assistant text is what gets SPOKEN. The observation is
        // the honest channel: it already is the harness telling him what is
        // true, and it re-renders every round instead of compounding.
        self.shared.set_last_reasoning(text);
        // Round complete: mentions become matchable against this round's calls.
        self.pending_specs.extend(self.recog.take_round());
    }

    fn tool_started(&mut self, name: &str, input: &Value) {
        tracing::info!("action: {name} {input}");
        self.match_speculation(name, input);
        self.log.action(name, input);
        self.last_call_args = input.to_string();
    }

    fn tool_finished(&mut self, name: &str, result: &ToolResult) {
        tracing::info!(
            "result ({}): {}",
            if result.is_error { "err" } else { "ok" },
            result.content
        );
        self.log.result(name, &result.content, result.is_error);
        let streak = self.shared.note_tool_result(name, &result.content, result.is_error);
        if streak >= 3 {
            tracing::warn!("identical failure ×{streak}: {name} — escalating to a plan turn");
        }
        // The success half: the same call answered the same way. Counted here
        // rather than in `note_tool_result` because the signature needs the
        // arguments, which only `tool_started` sees.
        if !result.is_error {
            let args = std::mem::take(&mut self.last_call_args);
            let n = self.shared.note_repeat_call(name, &args, &result.content);
            if n >= REPEAT_ESCALATION {
                tracing::warn!(
                    "identical successful call ×{n}: {name} — escalating to a plan turn"
                );
            }
        }
    }

    fn tool_cancelled(&mut self, name: &str, result: &ToolResult) {
        tracing::info!("result (cancelled): {}", result.content);
        self.log.result_cancelled(name, &result.content);
        // Deliberately NOT note_tool_result: nothing ran, so there is no
        // identical-failure evidence here — and one aborted batch emits the same
        // cancellation text several times, which would trip the ×3 escalation on
        // the strength of a single real error.
    }

    fn round_started(&mut self, n: usize) {
        // Round n starting means round n-1 is complete — its text is spoken
        // now (D-text, A16) instead of silently riding in history while the
        // body worked for minutes.
        if n > 1 {
            self.speak_round_text();
        }
        self.log.round(n);
    }

    fn window_op(&mut self, op: &lc_core::WindowOp) {
        // Trim/reset DROP whole messages — earlier full renders of the
        // delta-rendered observation sections (memories, deaths, chat) may be
        // gone with them, so the next observation re-expands in full. An
        // evict only stubs tool outputs; user messages survive it.
        if matches!(op, lc_core::WindowOp::Trim { .. } | lc_core::WindowOp::Reset { .. }) {
            self.shared.obs_reexpand.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.log.window(op);
    }

    fn context_sent(&mut self, ctx: &lc_core::Context) {
        self.log.context(&context_hash(ctx), ctx.token_estimate());
    }

    fn injected(&mut self, text: &str) {
        self.log.injection(text);
    }

    fn nudge(&mut self, text: &str) {
        self.log.turn_nudge(text);
    }

    fn truncated_call(&mut self, id: &str, name: &str, raw_args: &str, _reason: &str) {
        // The reason already rides in the error result row; the event row's
        // job is the raw fragment (A10).
        self.log.truncated_call(id, name, raw_args);
    }

    fn notice(&mut self, msg: &str) {
        // Every notice becomes an `event` row and nothing more (A17): the
        // reset marker in history plus that row are the full record. Memory
        // entries are Emil's own words via the `remember` tool, never
        // harness-authored first-person prose planted for later recall.
        tracing::info!("agent: {msg}");
        self.log.event("notice", msg);
    }

    async fn ask_permission(&mut self, _action: &Action) -> PermissionChoice {
        PermissionChoice::AllowOnce
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the NEWEST user message keeps its `see`; older frames are removed
    /// from the request, everything that is not an obs with a panorama is
    /// untouched byte-for-byte.
    #[test]
    fn stale_panoramas_are_stripped_from_the_request() {
        let obs = |n: u32| {
            format!("{{\"you\":{{\"health\":{n}}},\"see\":[\"legend: G=GrassBlock\",\"[ G1u-1.1 ]\"]}}")
        };
        let mut messages = vec![
            lc_core::Message::user(obs(1)),
            lc_core::Message::assistant("ok"),
            lc_core::Message::user("[meanwhile] goto done: {}"),
            lc_core::Message::user(obs(2)),
            lc_core::Message::assistant("ok"),
            lc_core::Message::user(obs(3)),
        ];
        strip_stale_panoramas(&mut messages);
        let see_count = messages.iter().filter(|m| m.content.contains("\"see\"")).count();
        assert_eq!(see_count, 1, "exactly the newest frame survives");
        assert!(messages[5].content.contains("\"see\""), "…and it is the newest");
        // The stripped obs are still valid JSON with the rest intact.
        let v: serde_json::Value = serde_json::from_str(&messages[0].content).unwrap();
        assert_eq!(v["you"]["health"], 1);
        assert!(v.get("see").is_none());
        // Non-obs user messages are byte-identical.
        assert_eq!(messages[2].content, "[meanwhile] goto done: {}");

        // A history whose only frame is the newest is left alone entirely.
        let mut solo = vec![lc_core::Message::user(obs(9))];
        let before = solo[0].content.clone();
        strip_stale_panoramas(&mut solo);
        assert_eq!(solo[0].content, before);
    }

    /// The whole point of the move: it is the HISTORY that shrinks, via the
    /// trait hook the agent calls, so the window guard prices what ships.
    #[test]
    fn on_append_strips_the_history_and_compress_is_a_passthrough() {
        let obs = |n: u32| {
            format!("{{\"you\":{{\"health\":{n}}},\"see\":[\"legend: G=GrassBlock\",\"[ G1u-1.1 ]\"]}}")
        };
        let mut history = vec![
            lc_core::Message::user(obs(1)),
            lc_core::Message::assistant("ok"),
            lc_core::Message::user(obs(2)),
        ];
        let newest = history[2].content.clone();
        Compressor::on_append(&HorizonCompressor, &mut history);
        assert_eq!(
            history.iter().filter(|m| m.content.contains("\"see\"")).count(),
            1,
            "the history itself, not just the request, holds one frame"
        );
        assert_eq!(history[2].content, newest, "the just-appended obs is untouched");

        // compress no longer removes anything, so guarded == served.
        let ctx = Context { system: "s".into(), messages: history.clone(), tools: vec![] };
        assert_eq!(HorizonCompressor.compress(ctx).messages, history);
    }

    fn temp_log() -> EpisodeLog {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "emil-brain-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        EpisodeLog::create(dir.to_str().unwrap(), "Test", "m", "sys", true, 0, serde_json::json!({}))
            .unwrap()
    }

    fn collecting_sink<'a>(
        log: &'a EpisodeLog,
        shared: &'a Shared,
        spoken: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) -> NpcSink<'a> {
        NpcSink {
            log,
            shared,
            speak: Box::new(move |msg: &str| spoken.lock().unwrap().push(msg.to_string())),
            round_text: String::new(),
            recog: crate::speculate::Recognizer::new(),
            pending_specs: Vec::new(),
            last_call_args: String::new(),
        }
    }

    #[test]
    fn each_rounds_text_is_spoken_when_the_round_completes() {
        // D-text (A16): intermediate-round text was recorded in history but
        // never reached game chat — the model "spoke" only at turn end.
        // Round boundaries flush speech; the turn-end flush covers the last
        // round; recorded (episode `text` rows) == spoken.
        let log = temp_log();
        let shared = Shared::default();
        let spoken = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = collecting_sink(&log, &shared, spoken.clone());
        sink.round_started(1);
        sink.text("clearing ");
        sink.text("the ledge first");
        sink.round_started(2); // round 1 complete → its text goes out now
        assert_eq!(*spoken.lock().unwrap(), vec!["clearing the ledge first".to_string()]);
        sink.text("platform is safe");
        sink.speak_round_text(); // turn end: the last round's boundary
        assert_eq!(
            *spoken.lock().unwrap(),
            vec!["clearing the ledge first".to_string(), "platform is safe".to_string()]
        );
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&log.path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let texts: Vec<&str> =
            rows.iter().filter(|r| r["kind"] == "text").map(|r| r["text"].as_str().unwrap()).collect();
        assert_eq!(
            texts,
            vec!["clearing the ledge first", "platform is safe"],
            "recorded speech == actual speech"
        );
    }

    #[test]
    fn nameless_call_matches_speculation_only_on_arg_overlap() {
        // A19: the old `_ => true` arm matched a mention against ANY call of
        // the same tool — every `use` call counted as a fulfilled prediction.
        // A call without an item/kind argument matches only when the
        // mentioned name appears among its argument values.
        let log = temp_log();
        let shared = Shared::default();
        let spoken = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = collecting_sink(&log, &shared, spoken);
        sink.pending_specs.push(crate::speculate::Mention {
            tool: "use",
            raw: "OakDoor".into(),
            resolved: Some("OakDoor".into()),
            at: std::time::Instant::now(),
        });
        sink.match_speculation("use", &serde_json::json!({"intent": "hand"}));
        assert_eq!(sink.pending_specs.len(), 1, "no arg overlap — the mention must not match");
        sink.match_speculation("use", &serde_json::json!({"intent": "focus", "target": "OakDoor"}));
        assert!(sink.pending_specs.is_empty(), "arg overlap consumes the mention");
    }

    #[test]
    fn harness_authors_no_first_person_memory_entries() {
        // A17: memory is Emil's own voice — the only writer is the `remember`
        // tool; the event row is the whole record now. (Needle assembled so
        // this test's own source can't match.)
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/brain.rs"),
        )
        .unwrap();
        let needle = concat!("di", "ary");
        assert!(
            !src.to_lowercase().contains(needle),
            "brain.rs must not touch the NPC's memory store"
        );
    }



    #[test]
    fn a_threat_wake_forces_the_plan_lane() {
        // The aggro/first-swing wake rides the SAME
        // forced-plan path as the unsafe escalation bar — unsafe and not due,
        // it is still a full-reasoning turn, because deciding about the mob is
        // what that lane exists for.
        assert!(plan_lane(false, false, true), "a threat wake alone forces the plan lane");
        assert!(plan_lane(false, true, false), "the escalation bar still does");
        assert!(plan_lane(true, false, false), "a due safe plan turn still does");
        assert!(!plan_lane(false, false, false), "an ordinary unsafe turn stays in the act lane");
    }

    #[test]
    fn a_threat_onset_states_the_fact_and_ranks_with_the_survival_cluster() {
        // The line is onset-tense (the mob has moved by read time; the
        // hostile_mobs render carries its current state) and outranks
        // conversation without outranking hits already landing.
        let raw = vec![
            GameEvent::Chat { sender: "bob".into(), content: "Emil help".into(), id: 0 },
            GameEvent::Threat { what: "Zombie".into(), dir: "NE".into(), dist: 12 },
            GameEvent::Damaged { health: 15.0 },
        ];
        let out = summarize_events(&raw, "Emil");
        let idx = |needle: &str| out.iter().position(|l| l.contains(needle)).unwrap();
        assert_eq!(
            out[idx("Zombie")],
            "the Zombie NE12 started closing in on you"
        );
        assert!(idx("took damage") < idx("Zombie"), "landed hits outrank the onset");
        assert!(idx("Zombie") < idx("Emil help"), "the onset outranks conversation");
    }

    #[test]
    fn directed_chat_detects_name_and_question() {
        assert!(chat_is_directed("hey EMIL come here", "Emil"));
        assert!(chat_is_directed("where are you?", "Emil"));
        assert!(!chat_is_directed("nice weather today", "Emil"));
    }

    #[test]
    fn own_chat_never_ranks_directed() {
        // Self-chat loop: Emil's own broadcast questions must
        // not outrank ambient noise, or he answers himself forever.
        let raw = vec![
            GameEvent::Chat { sender: "Emil".into(), content: "got any seeds, Emil?".into(), id: 0 },
            GameEvent::Chat { sender: "bob".into(), content: "Emil help".into(), id: 0 },
        ];
        let out = summarize_events(&raw, "Emil");
        assert_eq!(out[0], "[c0] <bob> Emil help", "real directed chat ranks first: {out:?}");
    }

    /// Server broadcasts: they ride `events` now that
    /// `recent_chat` stopped rendering — verbatim (already labeled at the
    /// source), ranked as world news above small talk, below directed speech.
    #[test]
    fn a_server_line_rides_events_between_directed_and_ambient() {
        let raw = vec![
            GameEvent::Chat { sender: "bob".into(), content: "nice weather".into(), id: 0 },
            GameEvent::Server { line: "[server] ExamplePlayer was slain by a Zombie".into() },
            GameEvent::Chat { sender: "bob".into(), content: "Emil help".into(), id: 0 },
        ];
        let out = summarize_events(&raw, "Emil");
        let idx = |needle: &str| out.iter().position(|l| l.contains(needle)).unwrap();
        assert_eq!(
            out[idx("slain")],
            "[server] ExamplePlayer was slain by a Zombie",
            "the labeled line reaches the model verbatim"
        );
        assert!(idx("Emil help") < idx("slain"), "directed speech first: {out:?}");
        assert!(idx("slain") < idx("nice weather"), "news above small talk: {out:?}");
    }

    #[test]
    fn lost_sight_outranks_ambient_but_not_directed_or_damage() {
        let raw = vec![
            GameEvent::Chat { sender: "bob".into(), content: "nice weather".into(), id: 0 },
            GameEvent::LostSight { what: "Creeper".into(), dir: "NE".into(), dist: 7 },
            GameEvent::Chat { sender: "bob".into(), content: "Emil help".into(), id: 0 },
            GameEvent::Damaged { health: 12.0 },
        ];
        let out = summarize_events(&raw, "Emil");
        let idx = |needle: &str| out.iter().position(|l| l.contains(needle)).unwrap();
        assert_eq!(
            out[idx("lost sight of Creeper")],
            "lost sight of Creeper — slipped behind cover NE7"
        );
        assert!(idx("took damage") < idx("lost sight"));
        assert!(idx("Emil help") < idx("lost sight"));
        assert!(idx("lost sight") < idx("nice weather"));
    }

    #[test]
    fn damage_burst_coalesces_to_one_line() {
        let raw = vec![
            GameEvent::Damaged { health: 18.0 },
            GameEvent::Damaged { health: 15.0 },
            GameEvent::Damaged { health: 12.5 },
        ];
        let out = summarize_events(&raw, "Emil");
        assert_eq!(out, vec!["took 3 hits, health now 12.5".to_string()]);
    }

    #[test]
    fn directed_speech_survives_the_cap() {
        // Flood ambient chat well past MAX_EVENTS, plus one directed line.
        let mut raw: Vec<GameEvent> = (0..MAX_EVENTS + 5)
            .map(|i| GameEvent::Chat { sender: "bob".into(), content: format!("line {i}"), id: 0 })
            .collect();
        raw.push(GameEvent::Chat { sender: "bob".into(), content: "Emil help".into(), id: 0 });
        let out = summarize_events(&raw, "Emil");
        assert!(out.iter().any(|l| l.contains("Emil help")), "directed line kept");
        assert!(out.iter().any(|l| l.starts_with("(+")), "overflow summary emitted");
    }

    #[test]
    fn death_tops_the_burst() {
        let raw = vec![
            GameEvent::Chat { sender: "bob".into(), content: "hi".into(), id: 0 },
            GameEvent::Died { cause: Some("fell from a high place".into()), pos: None, doing: None },
        ];
        let out = summarize_events(&raw, "Emil");
        assert!(out[0].contains("died"), "death sorts first, got {:?}", out[0]);
    }

    #[test]
    fn context_hash_is_sha256_over_the_request_messages_bytes() {
        // docs/INTERFACES.md §2: hash = sha256 over the compact serialization
        // of the request body's "messages" value — system prompt at [0], then
        // the history. The expected value is built from an independently
        // constructed canonical messages array, so a drift in either the
        // serializer framing or the hash derivation fails this test.
        use sha2::{Digest, Sha256};
        let ctx = lc_core::Context {
            system: "you are Emil".into(),
            messages: vec![lc_core::Message::user("obs")],
            tools: vec![],
        };
        let canonical = serde_json::json!([
            {"role": "system", "content": "you are Emil"},
            {"role": "user", "content": "obs"},
        ]);
        let bytes = serde_json::to_string(&canonical).unwrap();
        let expected: String =
            Sha256::digest(bytes.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(context_hash(&ctx), expected);
        assert_eq!(context_hash(&ctx).len(), 64, "full digest, never shortened");
        // any served difference — even one byte of the system prompt — moves it
        let mut other = ctx.clone();
        other.system.push('!');
        assert_ne!(context_hash(&other), expected);
    }

    #[test]
    fn transport_failures_recognized() {
        assert!(is_transport_failure(&AgentError::Provider(
            "500 Internal Server Error: oops".into()
        )));
        assert!(is_transport_failure(&AgentError::Provider("503 Service Unavailable: ".into())));
        assert!(is_transport_failure(&AgentError::Provider(
            "error sending request for url (http://127.0.0.1:8000/v1/chat/completions): \
             error trying to connect: tcp connect error: Connection refused (os error 111)"
                .into()
        )));
        assert!(is_transport_failure(&AgentError::Provider(
            "error sending request for url (...): operation timed out".into()
        )));
    }

    #[test]
    fn midstream_body_failures_count_as_transport() {
        // reqwest 0.12's decode Display carries NO source chain — this exact
        // string is everything the brain sees when the server dies (or the
        // provider's read timeout fires) mid-generation. It must count, or a
        // flapping vLLM resets the outage counter every other turn and the
        // exit-42 watchdog never fires.
        assert!(is_transport_failure(&AgentError::Provider(
            "error decoding response body".into()
        )));
        assert!(is_transport_failure(&AgentError::Provider(
            "error decoding response body for url (http://127.0.0.1:8000/v1/chat/completions)"
                .into()
        )));
        assert!(is_transport_failure(&AgentError::Provider(
            "request or response body error: connection closed before message completed".into()
        )));
    }

    #[test]
    fn content_errors_never_count_as_transport() {
        // 4xx: a bad/oversized request, not a dead server.
        assert!(!is_transport_failure(&AgentError::Provider(
            "400 Bad Request: context length exceeded".into()
        )));
        assert!(!is_transport_failure(&AgentError::Provider(
            "404 Not Found: model not found".into()
        )));
        // Local/content errors never funnel through the transport counter.
        assert!(!is_transport_failure(&AgentError::Cancelled));
        assert!(!is_transport_failure(&AgentError::Serde(
            serde_json::from_str::<()>("not json").unwrap_err()
        )));
    }
}
