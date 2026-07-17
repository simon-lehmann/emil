use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use azalea::{Client, Vec3};
use lc_core::{ToolResult, ToolSpec};
use serde_json::{Value, json};

use crate::activity;
use crate::types::{Activity, Shared};

/// The NPC's action vocabulary. Instant skills (chat, wait) run here; anything
/// that touches the world installs a tick-driven Activity and awaits its
/// outcome — the brain task never touches the ECS (cross-task ECS locking
/// deadlocks the client).
pub struct Skills {
    pub bot: Client,
    pub shared: Shared,
}

fn spec(name: &str, description: &str, parameters: Value) -> ToolSpec {
    ToolSpec { name: name.into(), description: description.into(), parameters }
}

impl Skills {
    pub fn specs(&self) -> Vec<ToolSpec> {
        vec![
            spec(
                "chat",
                "Say something in game chat. Short, casual player-style messages.",
                json!({"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}),
            ),
            spec(
                "hunt_player",
                "Hunt a player: chase them and attack until they die, they escape, or you are in danger. Reports the outcome.",
                json!({"type":"object","properties":{"name":{"type":"string","description":"exact player username"}},"required":["name"]}),
            ),
            spec(
                "goto",
                "Walk to block coordinates (pathfinds around obstacles and cliffs).",
                json!({"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"}},"required":["x","y","z"]}),
            ),
            spec(
                "follow_player",
                "Walk to a player and stand near them (one-shot approach; call again to keep following).",
                json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}),
            ),
            spec(
                "wait",
                "Do nothing for up to N seconds (you wake early on any event). Use when there is nothing to do.",
                json!({"type":"object","properties":{"seconds":{"type":"integer","minimum":1,"maximum":60}},"required":["seconds"]}),
            ),
        ]
    }

    pub async fn run(&self, name: &str, args: &Value) -> ToolResult {
        match name {
            "chat" => {
                let msg = args["message"].as_str().unwrap_or_default();
                if msg.is_empty() {
                    return ToolResult::err("empty message");
                }
                self.bot.chat(msg);
                ToolResult::ok("said it")
            }
            "hunt_player" => {
                let target = args["name"].as_str().unwrap_or_default().to_string();
                if target.is_empty() {
                    return ToolResult::err("missing player name");
                }
                self.run_activity(Activity::Hunt {
                    target,
                    last_seen: Instant::now(),
                    last_goto: None,
                    swings: 0,
                })
                .await
            }
            "goto" => {
                let (x, y, z) = (
                    args["x"].as_i64().unwrap_or(0) as f64,
                    args["y"].as_i64().unwrap_or(64) as f64,
                    args["z"].as_i64().unwrap_or(0) as f64,
                );
                self.run_activity(Activity::Goto {
                    pos: Vec3::new(x + 0.5, y, z + 0.5),
                    radius: 2.0,
                    started_nav: false,
                    timeout_s: 120, // long treks across a real world need headroom
                })
                .await
            }
            "follow_player" => {
                let name = args["name"].as_str().unwrap_or_default();
                let target = {
                    let snap = self.shared.snapshot.lock();
                    snap.players.iter().find(|p| p.name == name).map(|p| p.pos)
                };
                let Some(pos) = target else {
                    return ToolResult::err(format!("can't see any player named {name}"));
                };
                self.run_activity(Activity::Goto {
                    pos,
                    radius: 2.5,
                    started_nav: false,
                    timeout_s: 30,
                })
                .await
            }
            "wait" => {
                let secs = args["seconds"].as_u64().unwrap_or(10).min(60);
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(secs) {
                    if self.shared.interrupt.load(Ordering::Relaxed)
                        || self.shared.event_pending.load(Ordering::Relaxed)
                    {
                        return ToolResult::ok("wait cut short by an event");
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                ToolResult::ok("waited")
            }
            other => ToolResult::err(format!("unknown action: {other}")),
        }
    }

    async fn run_activity(&self, kind: Activity) -> ToolResult {
        let rx = activity::install(&self.shared, kind);
        match rx.await {
            Ok((msg, false)) => ToolResult::ok(msg),
            Ok((msg, true)) => ToolResult::err(msg),
            Err(_) => ToolResult::err("activity was dropped"),
        }
    }
}
