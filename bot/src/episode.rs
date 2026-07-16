use parking_lot::Mutex;
use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Append-only JSONL episode log — the training-data flywheel.
/// One file per bot session; a `session` line first, then one `step` line per
/// brain decision, in the same message shape the model is served with, so SFT
/// conversion is a filter, not a reformat.
pub struct EpisodeLog {
    file: Mutex<File>,
    pub path: PathBuf,
}

#[derive(Serialize)]
struct SessionLine<'a> {
    kind: &'static str,
    ts: u64,
    npc: &'a str,
    model: &'a str,
    system_prompt: &'a str,
}

#[derive(Serialize)]
pub struct StepLine {
    pub kind: &'static str, // "step"
    pub ts: u64,
    /// The observation/user message sent to the model this step.
    pub obs: String,
    /// Assistant text content (usually empty; chat goes through the chat tool).
    pub text: String,
    /// Tool call chosen by the model: name + arguments JSON.
    pub action: Option<serde_json::Value>,
    /// Result string fed back (tool result), with error flag.
    pub result: Option<String>,
    pub is_error: bool,
}

pub fn now_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl EpisodeLog {
    pub fn create(dir: &str, npc: &str, model: &str, system_prompt: &str) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = PathBuf::from(dir).join(format!("ep-{}-{}.jsonl", now_ts(), npc));
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        let header = SessionLine { kind: "session", ts: now_ts(), npc, model, system_prompt };
        writeln!(file, "{}", serde_json::to_string(&header)?)?;
        Ok(Self { file: Mutex::new(file), path })
    }

    pub fn step(&self, line: &StepLine) {
        if let Ok(json) = serde_json::to_string(line) {
            let mut f = self.file.lock();
            let _ = writeln!(f, "{json}");
        }
    }

    /// Free-form world event (reflex fired, damage, player joined…) — context
    /// rows that let the teacher reconstruct what happened between decisions.
    pub fn event(&self, event: &str, detail: &str) {
        let json = serde_json::json!({
            "kind": "event", "ts": now_ts(), "event": event, "detail": detail,
        });
        let mut f = self.file.lock();
        let _ = writeln!(f, "{json}");
    }
}
