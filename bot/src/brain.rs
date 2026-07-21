use std::time::Duration;

use async_trait::async_trait;
use azalea::Client;
use lc_agent::Agent;
use lc_core::{
    Action, Compressor, Context, Decision, EventSink, PermissionChoice, Policy, ToolResult,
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

/// Layer 3: the deliberation loop. Event-driven and perpetual; each wake is
/// one lc-agent turn in which the model may chain several tool calls.
pub struct Brain {
    pub bot: Client,
    pub shared: Shared,
    pub agent: Agent,
    pub log: std::sync::Arc<EpisodeLog>,
    /// Reasoning-mention speculation telemetry (EMIL_SPECULATE).
    pub speculate: bool,
    /// Write side of the NPC's diary — the sink drops a first-person entry when
    /// the window backstop hard-resets the conversation, so future recalls know
    /// a gap exists instead of confabulating continuity.
    pub diary: lc_rag::DiaryStore,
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
                log_life_events(&log, &raw);
                let lines = summarize_events(&raw, &me);
                let mut s = String::new();
                for l in &lines {
                    s.push_str("\n[meanwhile] ");
                    s.push_str(l);
                }
                Some(s)
            }));
        }
        loop {
            let mut idle = false;
            match tokio::time::timeout(IDLE_WAKE, rx.recv()).await {
                Ok(Some(())) => {}
                Ok(None) => break, // channel closed
                Err(_) => idle = true,
            }
            // Collapse queued wakes; the buffer holds the actual events.
            while rx.try_recv().is_ok() {}
            let raw = self.shared.drain_events();
            log_life_events(&self.log, &raw);
            self.shared.event_pending.store(false, std::sync::atomic::Ordering::Relaxed);
            // A new turn starts with a clean interrupt flag and a fresh turn
            // sequence — body actions enqueued this turn carry the new seq, so
            // the first enqueue supersedes any older plan (Phase 6 re-plan rule).
            self.shared.interrupt.store(false, std::sync::atomic::Ordering::Relaxed);
            self.shared.bump_turn_seq();

            // Coalesce/rank/cap the drained burst into a compact, importance-ordered
            // event list — repeated damage/reflex lines are the dominant token cost,
            // and directed player speech must survive to the top ("players first").
            let mut events = summarize_events(&raw, &self.bot.username());
            if idle && events.is_empty() {
                events.push(
                    "nothing has happened for a while (idle wake) — check on your goals".into(),
                );
            }
            let obs = observation(&self.shared, &events, &self.log).to_string();
            self.log.turn(&obs);
            let mut sink = NpcSink {
                log: &self.log,
                diary: &self.diary,
                recog: crate::speculate::Recognizer::new(),
                pending_specs: Vec::new(),
                speculate: self.speculate,
            };
            let turn_result = self.agent.turn(&obs, &mut sink).await;
            sink.flush_speculations();
            match turn_result {
                Ok(outcome) => {
                    let text = outcome.text.trim();
                    if !text.is_empty() {
                        // Final turn text is the NPC talking — send it to chat
                        // so nothing the model says is lost.
                        let msg: String = text.chars().take(CHAT_LIMIT).collect();
                        self.bot.chat(&msg);
                        self.log.text(text);
                    }
                }
                Err(e) => {
                    tracing::warn!("model error: {e}");
                    self.log.event("model_error", &e.to_string());
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
            }
        }
        tracing::info!("brain stopped (event channel closed)");
    }

}

/// Life-and-death events get a standalone row in the episode log (deaths are
/// the most important thing that happens to the NPC — worth an explicit
/// record, not just a line buried in an observation or tool result). Runs on
/// both drain paths: turn start and mid-turn injection.
fn log_life_events(log: &EpisodeLog, raw: &[GameEvent]) {
    for ev in raw {
        match ev {
            GameEvent::Died { .. } => log.event("died", &describe(ev)),
            GameEvent::Respawned { .. } => log.event("respawned", &describe(ev)),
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
        GameEvent::Chat { sender, content } => format!("<{sender}> {content}"),
        GameEvent::Reflex { name, detail } => format!("reflex fired: {name} ({detail})"),
        GameEvent::Damaged { health } => format!("you took damage, health now {health:.1}"),
        GameEvent::Died { cause, pos } => match cause {
            Some(c) => format!("you died: {c}{}", fmt_pos(pos)),
            None => format!("you died{}", fmt_pos(pos)),
        },
        GameEvent::Respawned { pos } => format!("you respawned{}", fmt_pos(pos)),
        GameEvent::LostSight { what, dir, dist } => {
            format!("lost sight of {what} — slipped behind cover {dir}{dist}")
        }
        GameEvent::BodyDone { tool, msg, is_error } => {
            if *is_error {
                format!("{tool} failed: {msg}")
            } else {
                format!("{tool} done: {msg}")
            }
        }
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
            GameEvent::Chat { sender, content } => {
                // Own messages never rank as directed (belt-and-braces: the
                // event source already drops them — self-chat loop, 2026-07-21).
                let rank = if sender != me && chat_is_directed(content, me) {
                    Rank::DirectedChat
                } else {
                    Rank::Ambient
                };
                rows.push((rank, describe(ev)));
            }
            // Plan progress (Phase 6): completion of a queued body action. A
            // failure ranks with directed chat — the plan is dead and the model
            // must re-decide; successes are informative but not urgent.
            GameEvent::BodyDone { is_error, .. } => {
                let rank = if *is_error { Rank::DirectedChat } else { Rank::World };
                rows.push((rank, describe(ev)));
            }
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
    rows.sort_by(|a, b| b.0.cmp(&a.0));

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
/// horizon's worth of fat messages still exceeds the window (live, 2026-07-21).
pub struct HorizonCompressor;

impl Compressor for HorizonCompressor {
    fn compress(&self, ctx: Context) -> Context {
        ctx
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

/// Routes agent progress to tracing and the episode log. Permission prompts
/// are unreachable (AllowAll) but answered permissively for safety.
struct NpcSink<'a> {
    log: &'a EpisodeLog,
    diary: &'a lc_rag::DiaryStore,
    /// Live recognizer over the reasoning stream (speculation telemetry).
    recog: crate::speculate::Recognizer,
    /// Mentions from completed reasoning rounds, awaiting a matching tool call.
    pending_specs: Vec<crate::speculate::Mention>,
    speculate: bool,
}

impl NpcSink<'_> {
    /// Match a starting tool call against pending reasoning mentions: same tool
    /// and, when the mention resolved, the same canonical name as the call's
    /// item/block argument. The headstart is mention→dispatch-start latency.
    fn match_speculation(&mut self, name: &str, input: &Value) {
        // With stream-dispatch a call can start while its round's reasoning is
        // still only in the recognizer — pull current mentions in first.
        self.pending_specs.extend(self.recog.drain_mentions());
        let arg = input["kind"].as_str().or_else(|| input["item"].as_str());
        let hit = self.pending_specs.iter().position(|m| {
            m.tool == name
                && match (&m.resolved, arg) {
                    (Some(res), Some(arg)) => {
                        crate::skills::canon(res) == crate::skills::canon(arg)
                    }
                    _ => true, // unresolved mention or nameless call: tool match suffices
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

#[async_trait]
impl EventSink for NpcSink<'_> {
    fn text(&mut self, delta: &str) {
        tracing::debug!("model text: {delta}");
    }

    fn reasoning_delta(&mut self, delta: &str) {
        if self.speculate {
            self.recog.push_delta(delta);
        }
    }

    fn reasoning(&mut self, text: &str) {
        tracing::debug!("model reasoning: {text}");
        self.log.reasoning(text);
        // Round complete: mentions become matchable against this round's calls.
        self.pending_specs.extend(self.recog.take_round());
    }

    fn tool_started(&mut self, name: &str, input: &Value) {
        tracing::info!("action: {name} {input}");
        if self.speculate {
            self.match_speculation(name, input);
        }
        self.log.action(name, input);
    }

    fn tool_finished(&mut self, name: &str, result: &ToolResult) {
        tracing::info!(
            "result ({}): {}",
            if result.is_error { "err" } else { "ok" },
            result.content
        );
        self.log.result(name, &result.content, result.is_error);
    }

    fn notice(&mut self, msg: &str) {
        tracing::info!("agent: {msg}");
        self.log.event("notice", msg);
        if msg.starts_with("context hard reset") {
            let _ = self.diary.append(
                "My conversation history overflowed and was reset mid-session — the \
                 recent chat context is gone. Anything important from before lives in \
                 my other diary entries; I should re-check the world before acting on \
                 stale assumptions.",
                vec!["context-reset".into()],
            );
        }
    }

    async fn ask_permission(&mut self, _action: &Action) -> PermissionChoice {
        PermissionChoice::AllowOnce
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_chat_detects_name_and_question() {
        assert!(chat_is_directed("hey EMIL come here", "Emil"));
        assert!(chat_is_directed("where are you?", "Emil"));
        assert!(!chat_is_directed("nice weather today", "Emil"));
    }

    #[test]
    fn own_chat_never_ranks_directed() {
        // Self-chat loop (live, 2026-07-21): Emil's own broadcast questions must
        // not outrank ambient noise, or he answers himself forever.
        let raw = vec![
            GameEvent::Chat { sender: "Emil".into(), content: "got any seeds, Emil?".into() },
            GameEvent::Chat { sender: "bob".into(), content: "Emil help".into() },
        ];
        let out = summarize_events(&raw, "Emil");
        assert_eq!(out[0], "<bob> Emil help", "real directed chat ranks first: {out:?}");
    }

    #[test]
    fn lost_sight_outranks_ambient_but_not_directed_or_damage() {
        let raw = vec![
            GameEvent::Chat { sender: "bob".into(), content: "nice weather".into() },
            GameEvent::LostSight { what: "Creeper".into(), dir: "NE".into(), dist: 7 },
            GameEvent::Chat { sender: "bob".into(), content: "Emil help".into() },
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
            .map(|i| GameEvent::Chat { sender: "bob".into(), content: format!("line {i}") })
            .collect();
        raw.push(GameEvent::Chat { sender: "bob".into(), content: "Emil help".into() });
        let out = summarize_events(&raw, "Emil");
        assert!(out.iter().any(|l| l.contains("Emil help")), "directed line kept");
        assert!(out.iter().any(|l| l.starts_with("(+")), "overflow summary emitted");
    }

    #[test]
    fn death_tops_the_burst() {
        let raw = vec![
            GameEvent::Chat { sender: "bob".into(), content: "hi".into() },
            GameEvent::Died { cause: Some("fell from a high place".into()), pos: None },
        ];
        let out = summarize_events(&raw, "Emil");
        assert!(out[0].contains("died"), "death sorts first, got {:?}", out[0]);
    }
}
