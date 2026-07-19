use parking_lot::Mutex;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Append-only JSONL episode log — the training-data flywheel.
/// One file per bot session: a `session` line first, then per agent turn a
/// `turn` line (the observation), `action`/`result` lines for every tool call
/// the model chained, and a `text` line for the turn's final text. The
/// authoritative message-shaped history lives in the agent's session file;
/// this log is the immutable record (the session file gets trimmed/compacted).
pub struct EpisodeLog {
    file: Mutex<File>,
    pub path: PathBuf,
}

pub fn now_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl EpisodeLog {
    pub fn create(dir: &str, npc: &str, model: &str, system_prompt: &str) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = PathBuf::from(dir).join(format!("ep-{}-{}.jsonl", now_ts(), npc));
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let log = Self { file: Mutex::new(file), path };
        log.line(json!({
            "kind": "session", "ts": now_ts(),
            "npc": npc, "model": model, "system_prompt": system_prompt,
        }));
        Ok(log)
    }

    fn line(&self, v: Value) {
        if let Ok(json) = serde_json::to_string(&v) {
            let mut f = self.file.lock();
            let _ = writeln!(f, "{json}");
        }
    }

    /// A new agent turn: the observation sent as the user message.
    pub fn turn(&self, obs: &str) {
        self.line(json!({"kind": "turn", "ts": now_ts(), "obs": obs}));
    }

    /// A tool call the model made within the current turn.
    pub fn action(&self, name: &str, args: &Value) {
        self.line(json!({"kind": "action", "ts": now_ts(), "name": name, "arguments": args}));
    }

    /// The result fed back for the most recent action.
    pub fn result(&self, name: &str, content: &str, is_error: bool) {
        self.line(json!({
            "kind": "result", "ts": now_ts(),
            "name": name, "content": content, "is_error": is_error,
        }));
    }

    /// The model's reasoning text for one completion round (vLLM's separated
    /// thinking channel). Recorded for curation/audit; build_dataset decides
    /// per-cycle whether reasoning becomes training signal.
    pub fn reasoning(&self, text: &str) {
        self.line(json!({"kind": "reasoning", "ts": now_ts(), "text": text}));
    }

    /// Final assistant text that ended the turn (also sent to game chat).
    pub fn text(&self, text: &str) {
        self.line(json!({"kind": "text", "ts": now_ts(), "text": text}));
    }

    /// Free-form world event (reflex fired, model error, agent notice…) —
    /// context rows that let the teacher reconstruct what happened between
    /// decisions.
    pub fn event(&self, event: &str, detail: &str) {
        self.line(json!({"kind": "event", "ts": now_ts(), "event": event, "detail": detail}));
    }
}
