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

/// Millisecond timestamp for latency telemetry (`ts` stays seconds for
/// backward compatibility; rows that feed latency metrics carry both).
pub fn now_ts_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

impl EpisodeLog {
    pub fn create(
        dir: &str,
        npc: &str,
        model: &str,
        system_prompt: &str,
        sandboxed: bool,
        mc_port: u16,
        config: Value,
    ) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = PathBuf::from(dir).join(format!("ep-{}-{}.jsonl", now_ts(), npc));
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let log = Self { file: Mutex::new(file), path };
        // sandboxed episodes (eval/smoke/training runs) must never train:
        // their facts belong to throwaway worlds. build_dataset.py drops them.
        // `config` carries the behavior-shaping knobs + a binary fingerprint —
        // header-only provenance (a model name alone couldn't identify the
        // degenerate-v6.0 or stale-binary episodes; see quarantine MANIFEST).
        log.line(json!({
            "kind": "session", "ts": now_ts(),
            "npc": npc, "model": model, "system_prompt": system_prompt,
            "sandboxed": sandboxed, "mc_port": mc_port,
            "config": config,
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
        self.line(json!({"kind": "turn", "ts": now_ts(), "ts_ms": now_ts_ms(), "obs": obs}));
    }

    /// A tool call the model made within the current turn.
    pub fn action(&self, name: &str, args: &Value) {
        self.line(json!({
            "kind": "action", "ts": now_ts(), "ts_ms": now_ts_ms(),
            "name": name, "arguments": args,
        }));
    }

    /// The result fed back for the most recent action.
    pub fn result(&self, name: &str, content: &str, is_error: bool) {
        self.line(json!({
            "kind": "result", "ts": now_ts(), "ts_ms": now_ts_ms(),
            "name": name, "content": content, "is_error": is_error,
        }));
    }

    /// A call the round abort cancelled: the model saw an error result, but
    /// nothing ran. Flagged so error accounting (bench blockers, attribution)
    /// can separate the one real failure from the calls it took down with it —
    /// they are consequences, not independent errors.
    pub fn result_cancelled(&self, name: &str, content: &str) {
        self.line(json!({
            "kind": "result", "ts": now_ts(), "ts_ms": now_ts_ms(),
            "name": name, "content": content, "is_error": true, "cancelled": true,
        }));
    }

    /// A static name repair: what the model typed (`raw`), what it resolved to
    /// (`canonical` — the best suggestion when not applied, null on a miss),
    /// which repair layer fired, and whether the repaired form was auto-applied.
    /// build_dataset.py rewrites applied raws to canonical in SFT targets so the
    /// next model generation emits correct names natively.
    pub fn repair(&self, tool: &str, raw: &str, canonical: Option<&str>, kind: &str, applied: bool) {
        self.line(json!({
            "kind": "repair", "ts": now_ts(), "ts_ms": now_ts_ms(),
            "tool": tool, "raw": raw, "canonical": canonical,
            "repair": kind, "applied": applied,
        }));
    }

    /// A speculative tool/name mention recognized in the reasoning stream:
    /// whether static validation resolved it, whether a matching real call
    /// followed this turn, and how much earlier the mention was (the latency
    /// acting-from-reasoning could have saved). Telemetry only — nothing
    /// executes from reasoning.
    ///
    /// Caveat when reading `headstart_ms`: mentions survive discarded
    /// (reasoning-only) rounds and can match a call issued minutes later, so
    /// values spanning retries measure mention→dispatch across the whole turn,
    /// retry delays included (387s/679s observed live 2026-07-22) — not the
    /// single-response saving.
    pub fn speculation(
        &self,
        tool: &str,
        raw_mention: &str,
        resolved: Option<&str>,
        matched: bool,
        headstart_ms: Option<u64>,
    ) {
        self.line(json!({
            "kind": "speculation", "ts": now_ts(), "ts_ms": now_ts_ms(),
            "tool": tool, "raw_mention": raw_mention,
            "resolved": resolved, "resolve_ok": resolved.is_some(),
            "matched": matched, "headstart_ms": headstart_ms,
        }));
    }

    /// A memory recall that fed snippets into the current turn's context.
    /// Recorded so build_dataset can tell which turns were influenced by
    /// per-world memory (diary) — those turns are excluded from SFT: the
    /// retrieval block is not part of the rebuilt example, so training on
    /// them would teach the model to state world facts ungrounded in obs.
    pub fn recall(&self, snippets: &[(String, String)]) {
        let snips: Vec<Value> = snippets
            .iter()
            .map(|(source, text)| json!({"source": source, "text": text}))
            .collect();
        self.line(json!({"kind": "recall", "ts": now_ts(), "snippets": snips}));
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
