use std::time::Duration;

use azalea::Client;
use futures::StreamExt;
use lc_core::{
    Call, Context, Event as ModelEvent, Message, Model, Request, SamplingParams,
};
use tokio::sync::mpsc;

use crate::config::Config;
use crate::episode::{EpisodeLog, StepLine, now_ts};
use crate::observe::observation;
use crate::skills::Skills;
use crate::types::{GameEvent, Shared};

const MAX_HISTORY_MESSAGES: usize = 48;

/// Layer 3: the deliberation loop. Event-driven, perpetual, one action per
/// decision. `model: None` = scripted mode (no-LLM smoke test).
pub struct Brain {
    pub bot: Client,
    pub shared: Shared,
    pub cfg: Config,
    pub model: Option<Box<dyn Model>>,
    pub skills: Skills,
    pub log: EpisodeLog,
    pub system: String,
    history: Vec<Message>,
    /// Auto-hunt bookkeeping: targets confirmed dead this session.
    killed: std::collections::HashSet<String>,
}

impl Brain {
    pub fn new(
        bot: Client,
        shared: Shared,
        cfg: Config,
        model: Option<Box<dyn Model>>,
        skills: Skills,
        log: EpisodeLog,
        system: String,
    ) -> Self {
        Self { bot, shared, cfg, model, skills, log, system, history: vec![], killed: Default::default() }
    }

    pub async fn run(mut self, mut rx: mpsc::UnboundedReceiver<GameEvent>) {
        tracing::info!("brain started ({})", if self.model.is_some() { "llm" } else { "scripted" });
        loop {
            // Reactive NPCs block until an event. An objective-driven hunter
            // also self-wakes every 2s to re-evaluate (targets don't announce
            // themselves), and to recover from an empty snapshot right at spawn.
            let mut events = Vec::new();
            if self.cfg.auto_hunt {
                match tokio::time::timeout(Duration::from_secs(2), rx.recv()).await {
                    Ok(Some(ev)) => events.push(describe(&ev)),
                    Ok(None) => break, // channel closed
                    Err(_) => {}       // timeout → self-wake with no external event
                }
            } else {
                match rx.recv().await {
                    Some(ev) => events.push(describe(&ev)),
                    None => break,
                }
            }
            while let Ok(ev) = rx.try_recv() {
                events.push(describe(&ev));
            }
            self.shared.event_pending.store(false, std::sync::atomic::Ordering::Relaxed);
            // A new decision starts with a clean interrupt flag.
            self.shared.interrupt.store(false, std::sync::atomic::Ordering::Relaxed);

            // Smoke-test hook: announce once after spawning.
            if events.iter().any(|e| e.contains("you spawned"))
                && let Some(msg) = self.cfg.smoke_say.take()
            {
                self.bot.chat(&msg);
            }

            let obs = observation(&self.shared, &events).to_string();
            self.decide_and_act(&obs, &events).await;
        }
        tracing::info!("brain stopped (event channel closed)");
    }

    async fn decide_and_act(&mut self, obs: &str, events: &[String]) {
        let decision = match &self.model {
            Some(model) => match self.llm_decide(model.as_ref(), obs).await {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!("model error: {e}");
                    self.log.event("model_error", &e);
                    tokio::time::sleep(Duration::from_secs(3)).await;
                    return;
                }
            },
            None if self.cfg.auto_hunt => self.auto_hunt_decide(),
            None => scripted_decide(events),
        };

        let Decision { text, call } = decision;

        if !text.is_empty() && call.is_none() {
            // Bare text from the model — treat it as chat so nothing is lost.
            self.bot.chat(&text);
        }

        let (action_json, result) = match &call {
            Some(c) => {
                tracing::info!("action: {} {}", c.name, c.arguments);
                let result = self.skills.run(&c.name, &c.arguments).await;
                tracing::info!("result ({}): {}", if result.is_error { "err" } else { "ok" }, result.content);
                // Auto-hunt: record a confirmed kill so we advance to the next target.
                if c.name == "hunt_player" && !result.is_error && result.content.starts_with("killed ")
                    && let Some(name) = c.arguments["name"].as_str()
                {
                    self.killed.insert(name.to_string());
                    tracing::info!("targets down: {}/{}", self.killed.len(), self.roster_size());
                }
                (
                    Some(serde_json::json!({"name": c.name, "arguments": c.arguments})),
                    Some(result),
                )
            }
            None => (None, None),
        };

        // History bookkeeping (LLM mode only — scripted runs leave no context).
        if self.model.is_some() {
            self.history.push(Message::user(obs.to_string()));
            let mut assistant = Message::assistant(text.clone());
            if let Some(c) = &call {
                assistant.tool_calls = vec![c.clone()];
            }
            self.history.push(assistant);
            if let (Some(c), Some(r)) = (&call, &result) {
                self.history.push(Message::tool_result(c.id.clone(), r.content.clone()));
            }
            self.trim_history();
        }

        self.log.step(&StepLine {
            kind: "step",
            ts: now_ts(),
            obs: obs.to_string(),
            text,
            action: action_json,
            result: result.as_ref().map(|r| r.content.clone()),
            is_error: result.as_ref().map(|r| r.is_error).unwrap_or(false),
        });
    }

    fn roster_size(&self) -> usize {
        self.cfg.hunt_targets.len()
    }

    /// Scripted autonomous objective: hunt the nearest living target, advance
    /// on each confirmed kill, stop when the roster is cleared. Reads the
    /// tick-thread snapshot; needs no LLM.
    fn auto_hunt_decide(&self) -> Decision {
        let snap = self.shared.snapshot.lock().clone();
        let me = &self.cfg.mc_username;

        // Candidate = a visible, living player who is a target and not yet killed.
        let is_target = |name: &str| {
            name != me
                && !self.killed.contains(name)
                && (self.cfg.hunt_targets.is_empty() || self.cfg.hunt_targets.iter().any(|t| t == name))
        };

        let next = snap
            .players
            .iter()
            .filter(|p| p.alive && is_target(&p.name))
            .min_by(|a, b| a.dist.total_cmp(&b.dist));

        if let Some(target) = next {
            return Decision {
                text: String::new(),
                call: Some(Call {
                    id: format!("auto-{}", now_ts()),
                    name: "hunt_player".into(),
                    arguments: serde_json::json!({"name": target.name}),
                }),
            };
        }

        // No target in sight. If the whole roster is down, we're done.
        let roster_cleared = !self.cfg.hunt_targets.is_empty()
            && self.cfg.hunt_targets.iter().all(|t| self.killed.contains(t));
        if roster_cleared {
            return Decision {
                text: "all targets down".into(),
                call: Some(Call {
                    id: format!("auto-{}", now_ts()),
                    name: "wait".into(),
                    arguments: serde_json::json!({"seconds": 60}),
                }),
            };
        }

        // No target visible but the roster isn't cleared. On a big world the
        // targets are likely far away — travel toward the seek waypoint to
        // close distance until they enter view. `goto` returns on arrival or
        // timeout, then we re-evaluate (and pick up the hunt once in range).
        if let Some((x, z)) = self.cfg.hunt_seek {
            let y = self.shared.snapshot.lock().pos.map(|p| p.y.round()).unwrap_or(64.0);
            return Decision {
                text: String::new(),
                call: Some(Call {
                    id: format!("auto-{}", now_ts()),
                    name: "goto".into(),
                    arguments: serde_json::json!({"x": x, "y": y, "z": z}),
                }),
            };
        }

        // No waypoint — wait for a target to wander into range.
        Decision {
            text: String::new(),
            call: Some(Call {
                id: format!("auto-{}", now_ts()),
                name: "wait".into(),
                arguments: serde_json::json!({"seconds": 10}),
            }),
        }
    }

    async fn llm_decide(&self, model: &dyn Model, obs: &str) -> Result<Decision, String> {
        let mut messages = self.history.clone();
        messages.push(Message::user(obs.to_string()));
        let req = Request {
            context: Context {
                system: self.system.clone(),
                messages,
                tools: self.skills.specs(),
            },
            params: SamplingParams { temperature: 0.7, max_tokens: 512, stop: None, seed: None },
            cache_key: Some(format!("craftnpc-{}", self.cfg.mc_username)),
        };
        let mut stream = model.complete(req).await.map_err(|e| e.to_string())?;
        let mut text = String::new();
        let mut call: Option<Call> = None;
        while let Some(ev) = stream.next().await {
            match ev.map_err(|e| e.to_string())? {
                ModelEvent::TextDelta(d) => text.push_str(&d),
                ModelEvent::ToolCall(c) => {
                    if call.is_none() {
                        call = Some(c);
                    }
                }
                ModelEvent::ToolCallError { reason, .. } => {
                    return Err(format!("bad tool call from model: {reason}"));
                }
                ModelEvent::Done { .. } => {}
            }
        }
        Ok(Decision { text: text.trim().to_string(), call })
    }

    /// Drop oldest messages past the cap, never splitting an assistant
    /// tool-call from its tool result.
    fn trim_history(&mut self) {
        if self.history.len() <= MAX_HISTORY_MESSAGES {
            return;
        }
        let mut cut = self.history.len() - MAX_HISTORY_MESSAGES;
        while cut < self.history.len() && self.history[cut].role == lc_core::Role::Tool {
            cut += 1;
        }
        self.history.drain(..cut);
    }
}

struct Decision {
    text: String,
    call: Option<Call>,
}

fn describe(ev: &GameEvent) -> String {
    match ev {
        GameEvent::Spawned => "you spawned into the world".into(),
        GameEvent::Chat { sender, content } => format!("<{sender}> {content}"),
        GameEvent::Reflex { name, detail } => format!("reflex fired: {name} ({detail})"),
        GameEvent::Damaged { health } => format!("you took damage, health now {health:.1}"),
    }
}

/// No-LLM smoke-test policy: `hunt <name>` / `come <name>` / otherwise wait.
fn scripted_decide(events: &[String]) -> Decision {
    for ev in events {
        let Some((sender, content)) = ev
            .strip_prefix('<')
            .and_then(|r| r.split_once("> "))
        else {
            continue;
        };
        let words: Vec<&str> = content.split_whitespace().collect();
        match words.as_slice() {
            ["hunt", name] => {
                return Decision {
                    text: format!("hunting {name}"),
                    call: Some(Call {
                        id: format!("scripted-{}", now_ts()),
                        name: "hunt_player".into(),
                        arguments: serde_json::json!({"name": name}),
                    }),
                };
            }
            ["come"] => {
                return Decision {
                    text: "coming".into(),
                    call: Some(Call {
                        id: format!("scripted-{}", now_ts()),
                        name: "follow_player".into(),
                        arguments: serde_json::json!({"name": sender}),
                    }),
                };
            }
            _ => {}
        }
    }
    Decision {
        text: String::new(),
        call: Some(Call {
            id: format!("scripted-{}", now_ts()),
            name: "wait".into(),
            arguments: serde_json::json!({"seconds": 30}),
        }),
    }
}
