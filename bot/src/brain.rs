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

/// Layer 3: the deliberation loop. Event-driven and perpetual; each wake is
/// one lc-agent turn in which the model may chain several tool calls.
pub struct Brain {
    pub bot: Client,
    pub shared: Shared,
    pub agent: Agent,
    pub log: EpisodeLog,
}

impl Brain {
    pub async fn run(mut self, mut rx: mpsc::UnboundedReceiver<GameEvent>) {
        tracing::info!("brain started (lc-agent loop)");
        loop {
            let mut events = Vec::new();
            match tokio::time::timeout(IDLE_WAKE, rx.recv()).await {
                Ok(Some(ev)) => self.collect(&ev, &mut events),
                Ok(None) => break, // channel closed
                Err(_) => events.push(
                    "nothing has happened for a while (idle wake) — check on your goals".into(),
                ),
            }
            while let Ok(ev) = rx.try_recv() {
                self.collect(&ev, &mut events);
            }
            self.shared.event_pending.store(false, std::sync::atomic::Ordering::Relaxed);
            // A new turn starts with a clean interrupt flag and a full movement
            // budget — walking time is metered per turn so chat replies don't
            // wait behind minutes of pathfinding.
            self.shared.interrupt.store(false, std::sync::atomic::Ordering::Relaxed);
            self.shared.reset_move_budget();

            let obs = observation(&self.shared, &events).to_string();
            self.log.turn(&obs);
            let mut sink = NpcSink { log: &self.log };
            match self.agent.turn(&obs, &mut sink).await {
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

    /// Turn an event into its observation string and, for life-and-death events,
    /// also drop a standalone row in the episode log (deaths are the most
    /// important thing that happens to the NPC — worth an explicit record, not
    /// just a line buried in the turn's observation).
    fn collect(&self, ev: &GameEvent, events: &mut Vec<String>) {
        match ev {
            GameEvent::Died { .. } => self.log.event("died", &describe(ev)),
            GameEvent::Respawned { .. } => self.log.event("respawned", &describe(ev)),
            _ => {}
        }
        events.push(describe(ev));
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
    }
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
}

#[async_trait]
impl EventSink for NpcSink<'_> {
    fn text(&mut self, delta: &str) {
        tracing::debug!("model text: {delta}");
    }

    fn tool_started(&mut self, name: &str, input: &Value) {
        tracing::info!("action: {name} {input}");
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
    }

    async fn ask_permission(&mut self, _action: &Action) -> PermissionChoice {
        PermissionChoice::AllowOnce
    }
}
