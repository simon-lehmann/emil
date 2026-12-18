use parking_lot::Mutex;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Append-only JSONL episode log — the training-data flywheel.
/// One file per bot session: a `session` line first, then per agent turn a
/// `turn` line (the observation), `action`/`result` lines for every tool call
/// the model chained, and a `text` line for the turn's final text. This log is
/// the authoritative rebuild source (docs/INTERFACES.md §2): `window` rows
/// record every history mutation the agent's backstop performs and each turn's
/// `context` row hashes the exact served request bytes — the agent's session
/// file is only a live working copy, rewritten in place by evict/trim/reset.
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
    /// Stage-less convenience used by tests across the crate; runtime always
    /// goes through `create_with_stage` (main.rs passes Config::stage_meta,
    /// which is None on every non-drill session).
    #[cfg(test)]
    pub fn create(
        dir: &str,
        npc: &str,
        model: &str,
        system_prompt: &str,
        sandboxed: bool,
        mc_port: u16,
        config: Value,
    ) -> std::io::Result<Self> {
        Self::create_with_stage(dir, npc, model, system_prompt, sandboxed, mc_port, config, None, None)
    }

    /// `create` plus the drill-provenance stamp: `stage` is
    /// the stage runner's `{id, registry_version, spec_hash, rollout}` object
    /// (Config::stage_meta), written VERBATIM as a top-level `stage` field
    /// beside `sandboxed`. Header-only by design (P1): episode_gate.py's
    /// narrow drill admission keys on it, and it must never render into a
    /// training row. `None` writes no field at all — absent, not null — so
    /// presence alone separates a drill from a bench/smoke episode.
    ///
    /// `episode_tag` (Config::episode_tag, `EMIL_EPISODE_TAG`) disambiguates
    /// the FILENAME only: `ep-<ts>-<npc>_<tag>.jsonl`. Episode ids have 1s
    /// resolution, so parallel drill lanes starting in the same second would
    /// otherwise mint the same id — a hard error in build_dataset's drill
    /// join. The header `npc` stays the plain username.
    #[allow(clippy::too_many_arguments)]
    pub fn create_with_stage(
        dir: &str,
        npc: &str,
        model: &str,
        system_prompt: &str,
        sandboxed: bool,
        mc_port: u16,
        config: Value,
        stage: Option<Value>,
        episode_tag: Option<&str>,
    ) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let file_name = match episode_tag {
            Some(tag) => format!("ep-{}-{}_{}.jsonl", now_ts(), npc, tag),
            None => format!("ep-{}-{}.jsonl", now_ts(), npc),
        };
        let path = PathBuf::from(dir).join(file_name);
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let log = Self { file: Mutex::new(file), path };
        // sandboxed episodes (eval/smoke/training runs) must never train:
        // their facts belong to throwaway worlds. build_dataset.py drops them.
        // `config` carries the behavior-shaping knobs + a binary fingerprint —
        // header-only provenance (a model name alone couldn't identify the
        // degenerate-v6.0 or stale-binary episodes; see quarantine MANIFEST).
        let mut header = json!({
            "kind": "session", "ts": now_ts(),
            "npc": npc, "model": model, "system_prompt": system_prompt,
            "sandboxed": sandboxed, "mc_port": mc_port,
            "config": config,
        });
        if let Some(stage) = stage {
            header.as_object_mut().expect("session header is an object").insert("stage".into(), stage);
        }
        log.line(header);
        Ok(log)
    }

    fn line(&self, v: Value) {
        if let Ok(mut json) = serde_json::to_string(&v) {
            json.push('\n');
            let mut f = self.file.lock();
            // One write_all per row (A14): writeln! issues separate writes for
            // the row and its newline, widening the window in which a dying
            // process tears the file mid-line.
            let _ = f.write_all(json.as_bytes());
        }
    }

    /// SIGTERM support (A14): take the writer lock — waiting out any in-flight
    /// `line()` — and flush, returning the guard. The exit handler holds it
    /// until `exit(143)`, so no row can be half-written when the process dies
    /// and the file's last JSONL line is always whole.
    pub fn flush_and_lock(&self) -> parking_lot::MutexGuard<'_, File> {
        let mut f = self.file.lock();
        let _ = f.flush();
        f
    }

















    /// A row of any kind with `ts`/`ts_ms` stamped (the Clef driver's `clef`,
    /// `clef_type` and `thought` rows).
    pub fn row(&self, kind: &str, fields: Value) {
        let mut v = json!({"kind": kind, "ts": now_ts(), "ts_ms": now_ts_ms()});
        if let (Some(o), Value::Object(f)) = (v.as_object_mut(), fields) {
            o.extend(f);
        }
        self.line(v);
    }

    /// Free-form world event (reflex fired, model error, agent notice…) —
    /// context rows that let the teacher reconstruct what happened between
    /// decisions.
    pub fn event(&self, event: &str, detail: &str) {
        self.line(json!({"kind": "event", "ts": now_ts(), "event": event, "detail": detail}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> String {
        // Unique dir per call: the log file name is second-granular, and
        // `create` opens in append mode — a shared dir would interleave tests.
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "emil-episode-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        dir.to_str().unwrap().to_string()
    }

    fn temp_log() -> EpisodeLog {
        EpisodeLog::create(&temp_dir(), "Test", "m", "sys", true, 0, json!({})).unwrap()
    }

    fn rows(log: &EpisodeLog) -> Vec<Value> {
        std::fs::read_to_string(&log.path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }



    /// Parallel-lane filename tag (A9): the tag lands in the FILENAME's name
    /// component only — `ep-<ts>-<npc>_<tag>.jsonl` — while the header `npc`
    /// stays the plain username. No tag → the classic name, unchanged.
    #[test]
    fn episode_tag_disambiguates_the_filename_but_never_the_header() {
        let tagged = EpisodeLog::create_with_stage(
            &temp_dir(), "Emil", "m", "sys", true, 25567, json!({}), None, Some("l2"),
        )
        .unwrap();
        let name = tagged.path.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("ep-"), "unexpected filename {name}");
        assert!(name.ends_with("-Emil_l2.jsonl"), "tag must suffix the name component: {name}");
        assert_eq!(rows(&tagged)[0]["npc"], "Emil", "the header npc must stay untagged");

        let plain = EpisodeLog::create_with_stage(
            &temp_dir(), "Emil", "m", "sys", true, 25567, json!({}), None, None,
        )
        .unwrap();
        let name = plain.path.file_name().unwrap().to_str().unwrap();
        assert!(name.ends_with("-Emil.jsonl"), "no tag must mean the classic name: {name}");
    }


    /// A14: what the SIGTERM handler does before `exit(143)` — take the
    /// writer lock (waiting out any in-flight row) and flush. Under the
    /// guard, the file must contain only whole rows: that is the state the
    /// process dies in.
    #[test]
    fn flush_and_lock_waits_out_inflight_writes_leaving_only_whole_rows() {
        let log = std::sync::Arc::new(temp_log());
        let writer = log.clone();
        let hammer = std::thread::spawn(move || {
            for i in 0..300 {
                writer.event("spam", &format!("row {i} {}", "x".repeat(256)));
            }
        });
        for _ in 0..10 {
            {
                let _guard = log.flush_and_lock();
                let content = std::fs::read_to_string(&log.path).unwrap();
                assert!(
                    content.is_empty() || content.ends_with('\n'),
                    "torn trailing row under the exit guard"
                );
                for line in content.lines() {
                    serde_json::from_str::<Value>(line).expect("torn row under the exit guard");
                }
            }
            std::thread::yield_now();
        }
        hammer.join().unwrap();
    }
}
