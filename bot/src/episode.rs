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

    /// `create` plus the drill-provenance stamp (STAGE_PLAN.md §6): `stage` is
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

    /// A new agent turn: the observation sent as the user message.
    pub fn turn(&self, obs: &str) {
        self.line(json!({"kind": "turn", "ts": now_ts(), "ts_ms": now_ts_ms(), "obs": obs}));
    }

    /// The empty-retry nudge (D-nudge, A2): a real user message the agent
    /// appended to history, recorded as a `turn` row variant so a rebuild
    /// carries it exactly where it was served. `nudge:true` separates it from
    /// an observation turn.
    pub fn turn_nudge(&self, text: &str) {
        self.line(json!({
            "kind": "turn", "ts": now_ts(), "ts_ms": now_ts_ms(),
            "obs": text, "nudge": true,
        }));
    }

    /// A model round is starting (docs/INTERFACES.md §2, `round` rows): the
    /// structural boundary consumers use instead of substring heuristics.
    /// `n` is 1-based and resets each turn.
    pub fn round(&self, n: usize) {
        self.line(json!({"kind": "round", "ts": now_ts(), "n": n}));
    }

    /// One history mutation the agent's window backstop performed
    /// (docs/INTERFACES.md §2, `window` rows). The builder replays these ops
    /// against its rebuilt history and verifies the turn's context hash; a
    /// turn whose replay cannot reproduce the hash is dropped with a counted
    /// reason — never patched.
    pub fn window(&self, op: &lc_core::WindowOp) {
        let row = match op {
            lc_core::WindowOp::Evict { targets } => json!({
                "kind": "window", "ts": now_ts(), "op": "evict",
                "targets": targets
                    .iter()
                    .map(|(i, stub)| json!({"i": i, "stub": stub}))
                    .collect::<Vec<_>>(),
            }),
            lc_core::WindowOp::Trim { n } => json!({
                "kind": "window", "ts": now_ts(), "op": "trim",
                "targets": (0..*n).collect::<Vec<_>>(),
            }),
            lc_core::WindowOp::Reset { removed, note } => json!({
                "kind": "window", "ts": now_ts(), "op": "reset",
                "targets": removed, "note": note,
            }),
        };
        self.line(row);
    }

    /// The per-turn recorded=served anchor (docs/INTERFACES.md §2, `context`
    /// rows): sha256 (64 hex chars) over the request body's `"messages"`
    /// bytes for the turn's first request, plus the assembled context's token
    /// estimate.
    pub fn context(&self, hash: &str, est_tokens: usize) {
        self.line(json!({
            "kind": "context", "ts": now_ts(), "hash": hash, "est_tokens": est_tokens,
        }));
    }

    /// Mid-turn context appended to the round's last tool-result message
    /// (docs/INTERFACES.md §2, `injection` rows): written after that round's
    /// result rows; rebuild concatenates `text` byte-for-byte onto the round's
    /// LAST tool-result message in rebuilt-history order (the same message the
    /// agent appended to — truncated-call error results precede executed
    /// results there, so "last" is the last executed call's result whenever
    /// the round had one).
    pub fn injection(&self, text: &str) {
        self.line(json!({"kind": "injection", "ts": now_ts(), "ts_ms": now_ts_ms(), "text": text}));
    }

    /// A tool call whose argument JSON arrived truncated/invalid (A10): the
    /// raw partial fragment, kept verbatim. History records the call with `{}`
    /// args for API validity; this row preserves what was actually emitted so
    /// a rebuild can drop the pair instead of training on fabricated args.
    pub fn truncated_call(&self, id: &str, name: &str, raw: &str) {
        self.line(json!({
            "kind": "event", "ts": now_ts(), "event": "truncated_call",
            "id": id, "name": name, "raw": raw,
        }));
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
    /// Recorded so build_dataset can rebuild the turn exactly as it was
    /// served (D-recall, HARNESS_FIXPLAN T9): the retrieval block goes INTO
    /// the rebuilt example verbatim — same framing bytes as lc-agent's
    /// injection — and completion-only masking keeps it out of the loss.
    /// Recall turns are not dropped from SFT.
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

    /// Assistant text spoken to game chat when its round completed (D-text,
    /// A16): one row per round that produced text, in stream order — the
    /// turn's final text is the last such row of its turn. Recorded speech is
    /// actual speech; suppressed near-repeats still get their row plus a
    /// `chat_suppressed` event.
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

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::WindowOp;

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

    /// Pins the new journal rows to the exact field names and value shapes
    /// docs/INTERFACES.md §2 defines — the builder replays these; a renamed
    /// field is a silently-broken rebuild.
    #[test]
    fn journal_rows_match_interfaces_md_shapes() {
        let log = temp_log();
        log.round(1);
        log.window(&WindowOp::Evict {
            targets: vec![(3, "[evicted: 2 KB tool output dropped to fit context]".into())],
        });
        log.window(&WindowOp::Trim { n: 3 });
        log.window(&WindowOp::Reset { removed: vec![0, 1], note: "[context reset: gone]".into() });
        log.context(&"ab".repeat(32), 1234);
        log.injection("\n[meanwhile] creeper NE7");
        log.turn_nudge("[the last response contained no tool call and no text — it was discarded]");
        log.truncated_call("bad1", "craft", "{\"item\":\"Stic");
        let rows = rows(&log);
        assert_eq!(rows[0]["kind"], "session");

        assert_eq!(rows[1]["kind"], "round");
        assert_eq!(rows[1]["n"], 1);
        assert!(rows[1]["ts"].is_u64());

        assert_eq!(rows[2]["kind"], "window");
        assert_eq!(rows[2]["op"], "evict");
        assert_eq!(rows[2]["targets"][0]["i"], 3);
        assert_eq!(
            rows[2]["targets"][0]["stub"],
            "[evicted: 2 KB tool output dropped to fit context]"
        );

        assert_eq!(rows[3]["op"], "trim");
        assert_eq!(rows[3]["targets"], json!([0, 1, 2]), "trim targets are [0..n-1] explicit");

        assert_eq!(rows[4]["op"], "reset");
        assert_eq!(rows[4]["targets"], json!([0, 1]));
        assert_eq!(rows[4]["note"], "[context reset: gone]");

        assert_eq!(rows[5]["kind"], "context");
        assert_eq!(rows[5]["hash"].as_str().unwrap().len(), 64);
        assert_eq!(rows[5]["est_tokens"], 1234);

        assert_eq!(rows[6]["kind"], "injection");
        assert_eq!(rows[6]["text"], "\n[meanwhile] creeper NE7");
        assert!(rows[6]["ts_ms"].is_u64());

        assert_eq!(rows[7]["kind"], "turn", "the nudge is a turn-row variant");
        assert_eq!(rows[7]["nudge"], true);
        assert_eq!(
            rows[7]["obs"],
            "[the last response contained no tool call and no text — it was discarded]"
        );

        assert_eq!(rows[8]["kind"], "event");
        assert_eq!(rows[8]["event"], "truncated_call");
        assert_eq!(rows[8]["id"], "bad1");
        assert_eq!(rows[8]["name"], "craft");
        assert_eq!(rows[8]["raw"], "{\"item\":\"Stic", "the raw fragment survives verbatim");
    }

    /// STAGE_PLAN.md §6: the drill-provenance stamp is a top-level `stage`
    /// field in the SESSION HEADER ONLY, written verbatim; a session without
    /// one has no `stage` key at all (absent, not null) — episode_gate.py's
    /// drill admission keys on presence.
    #[test]
    fn stage_stamp_is_verbatim_in_the_session_header_and_absent_without_one() {
        let stage = json!({
            "id": "combat_zombie_1v1", "registry_version": 1,
            "spec_hash": "ab12cd", "rollout": 3,
        });
        let log = EpisodeLog::create_with_stage(
            &temp_dir(), "Test", "m", "sys", true, 25567, json!({}), Some(stage.clone()), None,
        )
        .unwrap();
        log.turn("obs");
        let staged = rows(&log);
        assert_eq!(staged[0]["kind"], "session");
        assert_eq!(staged[0]["stage"], stage, "the stamp must survive verbatim");
        assert_eq!(staged[0]["sandboxed"], true);
        // header-only: the stamp never rides on any later row (P1)
        assert!(staged[1].get("stage").is_none());

        // no stage → no key (create delegates with None)
        let plain = temp_log();
        assert!(rows(&plain)[0].get("stage").is_none(), "absent, not null");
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

    /// A10 round-trip: the raw fragment written is the raw fragment read back,
    /// including characters JSON must escape.
    #[test]
    fn truncated_call_raw_fragment_round_trips() {
        let log = temp_log();
        let raw = "{\"msg\":\"say \\\"hi\\\", then";
        log.truncated_call("x1", "chat", raw);
        let rows = rows(&log);
        assert_eq!(rows[1]["raw"].as_str().unwrap(), raw);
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
