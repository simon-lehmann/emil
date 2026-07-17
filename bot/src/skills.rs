use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use azalea::{Client, Vec3};
use lc_core::{Tool, ToolCx, ToolResult, ToolSpec};
use serde_json::{Value, json};

use crate::activity;
use crate::types::{Activity, Shared};

/// Everything a skill needs to act on the world. Instant skills (chat, wait)
/// run inline; anything that touches the world installs a tick-driven Activity
/// and awaits its outcome — the brain task never touches the ECS (cross-task
/// ECS locking deadlocks the client).
#[derive(Clone)]
pub struct SkillCx {
    pub bot: Client,
    pub shared: Shared,
}

/// Shown to the model when a movement tool is called after the turn's walking
/// budget is spent. Actionable: it tells the model to wrap up rather than retry.
const BUDGET_SPENT: &str = "movement budget for this turn is spent — wrap up this turn (answer chat, take stock); movement is available again next wake";

impl SkillCx {
    async fn run_activity(&self, kind: Activity) -> ToolResult {
        // Every movement activity flows through here, so the per-turn budget is
        // enforced in one place: fail fast instead of starting another walk.
        if self.shared.move_budget_exhausted() {
            return ToolResult::err(BUDGET_SPENT);
        }
        let rx = activity::install(&self.shared, kind);
        match rx.await {
            Ok((msg, false)) => ToolResult::ok(msg),
            Ok((msg, true)) => ToolResult::err(msg),
            Err(_) => ToolResult::err("activity was dropped"),
        }
    }
}

/// Distance-scaled `goto` timeout: ~1.5 s/block plus 15 s slack, floored at
/// 10 s and capped at `cap_s`. Unknown distance (no snapshot position yet)
/// falls back to the cap so we never under-budget a blind walk.
fn goto_timeout_s(dist: Option<f64>, cap_s: u64) -> u64 {
    match dist {
        Some(d) => (((d * 1.5 + 15.0).max(10.0)).ceil() as u64).min(cap_s),
        None => cap_s,
    }
}

/// The NPC's full action vocabulary, as lc-core tools for the agent loop.
pub fn all(cx: &SkillCx) -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(Chat(cx.clone())),
        Box::new(HuntPlayer(cx.clone())),
        Box::new(Goto(cx.clone())),
        Box::new(FollowPlayer(cx.clone())),
        Box::new(Wait(cx.clone())),
    ]
}

fn spec(name: &str, description: &str, parameters: Value) -> ToolSpec {
    ToolSpec { name: name.into(), description: description.into(), parameters }
}

struct Chat(SkillCx);

#[async_trait]
impl Tool for Chat {
    fn spec(&self) -> ToolSpec {
        spec(
            "chat",
            "Say something in game chat. Short, casual player-style messages.",
            json!({"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let msg = input["message"].as_str().unwrap_or_default();
        if msg.is_empty() {
            return ToolResult::err("empty message");
        }
        self.0.bot.chat(msg);
        ToolResult::ok("said it")
    }
}

struct HuntPlayer(SkillCx);

#[async_trait]
impl Tool for HuntPlayer {
    fn spec(&self) -> ToolSpec {
        spec(
            "hunt_player",
            "Hunt a player: chase them and attack until they die, they escape, or you are in danger. Reports the outcome.",
            json!({"type":"object","properties":{"name":{"type":"string","description":"exact player username"}},"required":["name"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let target = input["name"].as_str().unwrap_or_default().to_string();
        if target.is_empty() {
            return ToolResult::err("missing player name");
        }
        self.0
            .run_activity(Activity::Hunt {
                target,
                last_seen: Instant::now(),
                last_goto: None,
                swings: 0,
            })
            .await
    }
}

struct Goto(SkillCx);

#[async_trait]
impl Tool for Goto {
    fn spec(&self) -> ToolSpec {
        spec(
            "goto",
            "Walk to block coordinates (pathfinds around obstacles and cliffs).",
            json!({"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"},"z":{"type":"integer"}},"required":["x","y","z"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let (x, y, z) = (
            input["x"].as_i64().unwrap_or(0) as f64,
            input["y"].as_i64().unwrap_or(64) as f64,
            input["z"].as_i64().unwrap_or(0) as f64,
        );
        let pos = Vec3::new(x + 0.5, y, z + 0.5);
        // Scale the timeout to the straight-line distance so short hops fail
        // fast and only long treks get the full headroom.
        let dist = self.0.shared.snapshot.lock().pos.map(|p| p.distance_to(pos));
        let timeout_s = goto_timeout_s(dist, self.0.shared.goto_cap_s());
        self.0
            .run_activity(Activity::Goto {
                pos,
                radius: 2.0,
                started_nav: false,
                timeout_s,
            })
            .await
    }
}

struct FollowPlayer(SkillCx);

#[async_trait]
impl Tool for FollowPlayer {
    fn spec(&self) -> ToolSpec {
        spec(
            "follow_player",
            "Walk to a player and stand near them (one-shot approach; call again to keep following).",
            json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let name = input["name"].as_str().unwrap_or_default();
        let target = {
            let snap = self.0.shared.snapshot.lock();
            snap.players.iter().find(|p| p.name == name).map(|p| p.pos)
        };
        let Some(pos) = target else {
            return ToolResult::err(format!("can't see any player named {name}"));
        };
        self.0
            .run_activity(Activity::Goto {
                pos,
                radius: 2.5,
                started_nav: false,
                timeout_s: 30,
            })
            .await
    }
}

struct Wait(SkillCx);

#[async_trait]
impl Tool for Wait {
    fn spec(&self) -> ToolSpec {
        spec(
            "wait",
            "Do nothing for up to N seconds (you wake early on any event). Use when there is nothing to do.",
            json!({"type":"object","properties":{"seconds":{"type":"integer","minimum":1,"maximum":60}},"required":["seconds"]}),
        )
    }

    async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
        let secs = input["seconds"].as_u64().unwrap_or(10).min(60);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(secs) {
            if self.0.shared.interrupt.load(Ordering::Relaxed)
                || self.0.shared.event_pending.load(Ordering::Relaxed)
            {
                return ToolResult::ok("wait cut short by an event");
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        ToolResult::ok("waited")
    }
}

#[cfg(test)]
mod tests {
    use super::goto_timeout_s;

    #[test]
    fn timeout_scales_with_distance_and_caps() {
        // 15 s slack dominates a zero-distance hop (floored above 10 s).
        assert_eq!(goto_timeout_s(Some(0.0), 120), 15);
        // 10 blocks → 10*1.5 + 15 = 30 s.
        assert_eq!(goto_timeout_s(Some(10.0), 120), 30);
        // Long trek is clamped to the cap (100*1.5 + 15 = 165 → 120).
        assert_eq!(goto_timeout_s(Some(100.0), 120), 120);
        // A lower cap wins.
        assert_eq!(goto_timeout_s(Some(100.0), 60), 60);
        // Unknown distance falls back to the cap.
        assert_eq!(goto_timeout_s(None, 120), 120);
    }
}
