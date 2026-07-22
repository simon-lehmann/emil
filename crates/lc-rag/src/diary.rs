//! The NPC's own memories: an append-only diary of dated entries.
//!
//! Entries are stored one-per-line as JSON (`{ "ts", "text", "tags" }`) in a
//! single `.jsonl` file, loaded into a BM25 index on open and appended to live.
//! Recall is lexical relevance with a recency bias — among entries that actually
//! match the query, more recent memories are nudged ahead — behind the same
//! zero-match floor as the knowledge store, so an unrelated query recalls
//! nothing rather than dredging up the newest unrelated entry.
//!
//! The index only ever holds a bounded *live window* (default ~1000 entries,
//! see [`DiaryStore::open_with_cap`] / `EMIL_DIARY_LIVE_WINDOW`): once the
//! diary grows past the cap, the oldest entries are moved out to a
//! `<path>.archive.jsonl` sidecar and dropped from the on-disk main file and
//! the in-memory index (in slack batches — see [`compact_slack`] — so a full
//! diary doesn't rewrite the whole file on every single append). That keeps
//! both the per-query BM25 scan (run up to 6x/turn via lc-agent) and the main
//! file bounded no matter how long a session runs.
//!
//! Nothing is deleted, and that is enforced, not just intended: compaction
//! only drops entries from the live window AFTER the archive append verifiably
//! succeeded (a failed archive write postpones compaction instead of losing
//! the rows), and archived memories remain reachable — [`DiaryStore::recall`]
//! falls back to a lazily-built index over the archive whenever the live
//! window has no match for a query, so an old base location or promise is
//! still findable months later (snippets from there are labeled
//! `diary-archive:`).
//!
//! [`DiaryStore`] implements both [`lc_core::Memory`] (recall) and
//! [`lc_core::MemoryWriter`] (the permission-gated `remember` tool), so it can
//! drop into emil in place of `NoopMemory` on both the read and write sides.

use crate::bm25::{self, Bm25};
use lc_core::{Memory, MemoryWriter, NewMemory, Snippet, TokenBudget};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// How hard recency tilts the ranking. The combined score is
/// `bm25 + RECENCY_WEIGHT * recency`, with recency in `[0, 1]` (newest = 1).
/// Small enough that a much stronger lexical match still wins, large enough to
/// break ties and near-ties toward the fresher memory.
const RECENCY_WEIGHT: f32 = 0.5;

/// Half-life, in hours, of the recency term. Wall-clock based rather than
/// position-based: at thousands of entries the old `i/(n-1)` scheme washes
/// out, because two neighboring entries barely move that ratio, but "how many
/// hours old is this" keeps discriminating no matter how big the corpus gets.
/// Three days: long enough that yesterday's memories still carry real weight,
/// short enough that a stale entry stops crowding out a fresh one.
const RECENCY_HALF_LIFE_HOURS: f64 = 72.0;

/// Default live-window cap: how many of the newest entries stay loaded and
/// indexed. Overridable per-call via [`DiaryStore::open_with_cap`], or for the
/// default [`DiaryStore::open`] path via `EMIL_DIARY_LIVE_WINDOW`.
const DEFAULT_LIVE_WINDOW: usize = 1000;

/// Env var overriding [`DEFAULT_LIVE_WINDOW`] for [`DiaryStore::open`].
const LIVE_WINDOW_ENV: &str = "EMIL_DIARY_LIVE_WINDOW";

fn live_window_cap() -> usize {
    std::env::var(LIVE_WINDOW_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_LIVE_WINDOW)
}

/// One diary entry as persisted to the JSONL file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiaryEntry {
    /// Milliseconds since the Unix epoch, recorded at write time. Defaults to
    /// `0` for legacy rows written before this field existed, which the
    /// recency term treats as "no signal" (see [`recency`]) rather than
    /// crashing or getting dropped as malformed.
    #[serde(default)]
    pub ts: u64,
    /// The memory itself (places, people, promises, deaths…).
    pub text: String,
    /// Free-form tags for lexical filtering; may be empty.
    #[serde(default)]
    pub tags: Vec<String>,
}

struct State {
    entries: Vec<DiaryEntry>,
    index: Bm25,
}

/// Lazily-built BM25 index over the archive sidecar, cached between recalls
/// and invalidated by file length (the archive is append-only, so length is a
/// sufficient fingerprint). Built only when a live-window recall comes up
/// empty — the common case never touches it.
struct ArchiveIndex {
    entries: Vec<DiaryEntry>,
    index: Bm25,
    file_len: u64,
}

struct Inner {
    path: PathBuf,
    archive_path: PathBuf,
    state: Mutex<State>,
    archive_cache: Mutex<Option<ArchiveIndex>>,
    top_k: usize,
    recall_budget: usize,
    cap: usize,
}

/// Cheap, cloneable handle to the diary (one `Arc<Inner>`).
#[derive(Clone)]
pub struct DiaryStore(Arc<Inner>);

/// The tokens we index for an entry: its text plus any tags.
fn entry_tokens(e: &DiaryEntry) -> Vec<String> {
    let mut tokens = bm25::tokenize(&e.text);
    for tag in &e.tags {
        tokens.extend(bm25::tokenize(tag));
    }
    tokens
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Wall-clock recency in `[0, 1]`, decaying with [`RECENCY_HALF_LIFE_HOURS`].
/// A `ts` of `0` (legacy rows with no timestamp) scores `0.0`: no recency
/// signal either way, rather than reading as infinitely old or freshly new —
/// ranking among those rows falls back to BM25 plus the index-position tie
/// break in [`DiaryStore::recall`].
fn recency(ts: u64, now: u64) -> f32 {
    if ts == 0 {
        return 0.0;
    }
    let age_hours = now.saturating_sub(ts) as f64 / 3_600_000.0;
    2f64.powf(-age_hours / RECENCY_HALF_LIFE_HOURS) as f32
}

/// `<path>` with `.archive.jsonl` appended — the sidecar that entries evicted
/// from the live window land in, e.g. `diary/steve.jsonl` archives to
/// `diary/steve.jsonl.archive.jsonl`.
fn archive_path_for(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(".archive.jsonl");
    PathBuf::from(s)
}

/// `<path>` with `.tmp` appended — scratch file for the atomic (write + rename)
/// rewrite of the main file after compaction.
fn tmp_path_for(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(".tmp");
    PathBuf::from(s)
}

fn write_jsonl(path: &Path, entries: &[DiaryEntry]) -> std::io::Result<()> {
    let mut body = String::new();
    for e in entries {
        if let Ok(line) = serde_json::to_string(e) {
            body.push_str(&line);
            body.push('\n');
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, body)
}

fn rebuild_index(entries: &[DiaryEntry]) -> Bm25 {
    let mut index = Bm25::new();
    for e in entries {
        index.add(&entry_tokens(e));
    }
    index
}

/// Compaction hysteresis: when the live window overflows `cap`, trim down to
/// `cap - compact_slack(cap)` instead of exactly `cap`, so the next
/// `slack`-many appends compact nothing. Without it, a full diary — the
/// steady state of a forever run — rewrote the entire main file and rebuilt
/// the whole BM25 index on EVERY append (each `remember` call, each
/// context-reset note), all under the state mutex recall also takes. `cap/10`
/// keeps the window within 10% of the configured cap and degrades to exact
/// trimming (slack 0) for tiny caps, so bounded-window semantics are
/// unchanged where they're tightest.
fn compact_slack(cap: usize) -> usize {
    cap / 10
}

/// Does the file at `path` already end with exactly `block`? Reads only the
/// last `block.len()` bytes. Used to make re-compaction after a crash
/// idempotent (see `compact_if_needed`).
fn file_ends_with(path: &Path, block: &[u8]) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    if block.is_empty() {
        return true;
    }
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    let Ok(meta) = f.metadata() else { return false };
    if (meta.len() as usize) < block.len() {
        return false;
    }
    if f.seek(SeekFrom::End(-(block.len() as i64))).is_err() {
        return false;
    }
    let mut tail = vec![0u8; block.len()];
    if f.read_exact(&mut tail).is_err() {
        return false;
    }
    tail == block
}

/// If `entries` (oldest first) holds more than `cap`, move the oldest excess
/// (down to `cap - compact_slack(cap)`, see above) out to the archive sidecar
/// (append-only, durable) and rewrite the main file to hold only the retained
/// live window (write-to-temp + rename, so a crash mid-rewrite never leaves a
/// half-written main file). Returns `true` if it trimmed anything, in which
/// case the caller must rebuild its BM25 index — [`Bm25`] has no removal, so
/// a trim always needs a fresh index over what's left. A no-op (and `false`)
/// when already within the cap.
///
/// Durability ordering ("nothing is deleted"): the overflow is dropped from
/// the live window ONLY after the archive append succeeded and was flushed to
/// the device. If the archive open/write/sync fails (disk full, permissions —
/// exactly the long-horizon conditions compaction exists to survive), the
/// rows stay in memory and in the main file and compaction is retried on a
/// later append, rather than the rows silently ceasing to exist anywhere.
///
/// Crash idempotence: a crash after the archive append but before the main
/// rewrite would re-archive the same rows on reopen forever (the archive is
/// append-only and never deduplicated after the fact) — so if the archive
/// already ends with exactly this block, the append is skipped and only the
/// main rewrite is redone.
fn compact_if_needed(path: &Path, archive_path: &Path, cap: usize, entries: &mut Vec<DiaryEntry>) -> bool {
    if entries.len() <= cap {
        return false;
    }
    let keep = cap - compact_slack(cap);
    let overflow = entries.len() - keep;

    let mut archive_block = String::new();
    for e in &entries[..overflow] {
        if let Ok(line) = serde_json::to_string(e) {
            archive_block.push_str(&line);
            archive_block.push('\n');
        }
    }
    if let Some(parent) = archive_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if !file_ends_with(archive_path, archive_block.as_bytes()) {
        let appended = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(archive_path)
            .and_then(|mut f| {
                f.write_all(archive_block.as_bytes())?;
                f.sync_data()
            });
        if let Err(e) = appended {
            eprintln!(
                "[diary: archive append to {} failed ({e}) — postponing compaction so no \
                 memory is lost]",
                archive_path.display()
            );
            return false;
        }
    }

    entries.drain(0..overflow);
    let tmp = tmp_path_for(path);
    if write_jsonl(&tmp, entries).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
    true
}

impl DiaryStore {
    /// Open (or start) a diary at `path` with the default live-window cap
    /// (see [`DEFAULT_LIVE_WINDOW`] / `EMIL_DIARY_LIVE_WINDOW`).
    pub fn open(path: impl Into<PathBuf>, top_k: usize, recall_budget: usize) -> DiaryStore {
        Self::open_with_cap(path, top_k, recall_budget, live_window_cap())
    }

    /// Open (or start) a diary at `path`, capping the loaded/indexed live
    /// window at `cap` entries. Existing entries are loaded from the JSONL
    /// file in file order (oldest first); malformed lines are skipped, never
    /// fatal. If the file already holds more than `cap` entries (a lower cap
    /// than a previous run, or a crash before a prior compaction finished),
    /// the oldest excess is archived and the main file rewritten immediately,
    /// same as an in-session overflow. A missing file yields an empty diary
    /// that the first [`DiaryStore::append`] / `remember` creates on disk.
    pub fn open_with_cap(path: impl Into<PathBuf>, top_k: usize, recall_budget: usize, cap: usize) -> DiaryStore {
        let path = path.into();
        let archive_path = archive_path_for(&path);
        let mut entries = Vec::new();

        if let Ok(content) = std::fs::read_to_string(&path) {
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(entry) = serde_json::from_str::<DiaryEntry>(line) else {
                    eprintln!("[diary: skipping malformed line in {}]", path.display());
                    continue;
                };
                entries.push(entry);
            }
        }

        compact_if_needed(&path, &archive_path, cap, &mut entries);
        let index = rebuild_index(&entries);

        DiaryStore(Arc::new(Inner {
            path,
            archive_path,
            state: Mutex::new(State { entries, index }),
            archive_cache: Mutex::new(None),
            top_k,
            recall_budget,
            cap,
        }))
    }

    /// Append a memory. Persists one JSON line (append-only) and updates the
    /// in-memory index so it is immediately recallable — no reopen. If this
    /// push carries the diary past its live-window cap, the oldest entries
    /// are moved out to the archive sidecar and the index rebuilt over what's
    /// left. Returns the entry's timestamp on success, or `None` if `text` is
    /// blank or the write fails (degrades, never panics).
    pub fn append(&self, text: &str, tags: Vec<String>) -> Option<u64> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        // Near-duplicate guard: a model in a loop will re-remember the same
        // fact each turn (six "stone_coal_torch_stage" twins in one evening,
        // 2026-07-21). A new entry whose token set ≥80%-overlaps a recent one
        // silently resolves to that entry instead of appending.
        {
            let st = self.0.state.lock().unwrap();
            let new_toks: std::collections::HashSet<&str> =
                text.split_whitespace().collect();
            for prev in st.entries.iter().rev().take(20) {
                let prev_toks: std::collections::HashSet<&str> =
                    prev.text.split_whitespace().collect();
                let shared = new_toks.intersection(&prev_toks).count();
                let union = new_toks.len() + prev_toks.len() - shared;
                if union > 0 && shared * 10 >= union * 8 {
                    return Some(prev.ts);
                }
            }
        }
        // The ts doubles as the entry's id (recall cites "diary:<ts>") — two
        // appends in the same millisecond must not collide, so bump past the
        // newest existing entry when the clock hasn't advanced.
        let ts = {
            let st = self.0.state.lock().unwrap();
            let last = st.entries.last().map(|e| e.ts).unwrap_or(0);
            now_millis().max(last + 1)
        };
        let entry = DiaryEntry { ts, text: text.to_string(), tags };
        let mut line = serde_json::to_string(&entry).ok()?;
        // Include the trailing newline in the same buffer and issue a single
        // write_all: writeln! would split this into multiple write_all
        // syscalls, and a crash between them corrupts the next line's
        // boundary (a half-written line with no newline, followed by the
        // next append's bytes running straight into it).
        line.push('\n');

        if let Some(parent) = self.0.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.0.path)
            .ok()?;
        f.write_all(line.as_bytes()).ok()?;

        let mut st = self.0.state.lock().unwrap();
        st.index.add(&entry_tokens(&entry));
        let ts = entry.ts;
        st.entries.push(entry);
        if compact_if_needed(&self.0.path, &self.0.archive_path, self.0.cap, &mut st.entries) {
            st.index = rebuild_index(&st.entries);
        }
        Some(ts)
    }

    /// Number of entries in the live window (test/introspection helper) —
    /// archived entries no longer count once evicted.
    pub fn len(&self) -> usize {
        self.0.state.lock().unwrap().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Path to the sidecar archive file entries are evicted into on overflow
    /// (test/introspection helper; the file may not exist yet).
    pub fn archive_path(&self) -> PathBuf {
        self.0.archive_path.clone()
    }

    /// Recall over the archive sidecar — the fallback when the live window has
    /// no match, so memories evicted by the FIFO window (a base location or
    /// promise from months back) stay reachable instead of silently vanishing
    /// from recall. The archive index is built lazily on first miss and cached
    /// by file length (append-only, so length is a sufficient fingerprint);
    /// the common all-hits-live path never pays for it. Same zero-match floor
    /// as the live path — an unrelated query still recalls nothing.
    fn archive_recall(&self, qt: &[String], budget: TokenBudget) -> Vec<Snippet> {
        let file_len = match std::fs::metadata(&self.0.archive_path) {
            Ok(m) if m.len() > 0 => m.len(),
            _ => return vec![],
        };
        let mut cache = self.0.archive_cache.lock().unwrap();
        let stale = cache.as_ref().map(|c| c.file_len != file_len).unwrap_or(true);
        if stale {
            let mut entries = Vec::new();
            if let Ok(content) = std::fs::read_to_string(&self.0.archive_path) {
                for line in content.lines() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    // Malformed lines (e.g. a torn write at a crash boundary)
                    // are skipped, never fatal — same policy as the main file.
                    if let Ok(entry) = serde_json::from_str::<DiaryEntry>(line) {
                        entries.push(entry);
                    }
                }
            }
            let index = rebuild_index(&entries);
            *cache = Some(ArchiveIndex { entries, index, file_len });
        }
        let Some(arch) = cache.as_ref() else { return vec![] };

        let scores = arch.index.scores(qt);
        let now = now_millis();
        let mut ranked: Vec<(f32, usize)> = scores
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.0)
            .map(|(i, s)| (s + RECENCY_WEIGHT * recency(arch.entries[i].ts, now), i))
            .collect();
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(b.1.cmp(&a.1))
        });

        let cap = budget.0.min(self.0.recall_budget);
        let mut used = 0usize;
        let mut out = Vec::new();
        for (_score, i) in ranked.into_iter().take(self.0.top_k) {
            let e = &arch.entries[i];
            let est = e.text.chars().count() / 4;
            if used + est > cap && !out.is_empty() {
                break;
            }
            used += est;
            out.push(Snippet {
                // Distinct label so the model (and the rag_recall log line)
                // can tell an old archived memory from a live-window one.
                source: format!("diary-archive:{}", e.ts),
                text: e.text.clone(),
            });
        }
        out
    }
}

impl Memory for DiaryStore {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        let qt = bm25::tokenize(query);
        if qt.is_empty() {
            return vec![];
        }
        let st = self.0.state.lock().unwrap();
        let scores = st.index.scores(&qt);
        let now = now_millis();

        // Lexical floor first: an entry that matches no query term is never a
        // candidate, so an unrelated query recalls nothing. Among the
        // matches, add a wall-clock recency nudge, then break ties (and
        // near-ties among undated legacy rows) toward the later position.
        let mut ranked: Vec<(f32, usize)> = scores
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.0)
            .map(|(i, s)| (s + RECENCY_WEIGHT * recency(st.entries[i].ts, now), i))
            .collect();
        // Nothing in the live window matches — fall back to the archived
        // (FIFO-evicted) memories before giving up (see `archive_recall`).
        if ranked.is_empty() {
            drop(st);
            return self.archive_recall(&qt, budget);
        }
        // Higher combined score first; ties broken toward the more recent entry.
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(b.1.cmp(&a.1))
        });

        let cap = budget.0.min(self.0.recall_budget);
        let mut used = 0usize;
        let mut out = Vec::new();
        for (_score, i) in ranked.into_iter().take(self.0.top_k) {
            let e = &st.entries[i];
            let est = e.text.chars().count() / 4;
            if used + est > cap && !out.is_empty() {
                break;
            }
            used += est;
            out.push(Snippet { source: format!("diary:{}", e.ts), text: e.text.clone() });
        }
        out
    }
}

impl MemoryWriter for DiaryStore {
    /// Persist a model-proposed memory as a diary entry. The one-line
    /// `description` and the `body` become the entry text; `kind` and the slug
    /// `name` become tags. Returns the new entry's timestamp as its id, or
    /// `None` if the body is blank or the write fails.
    fn remember(&self, m: NewMemory) -> Option<String> {
        if m.body.trim().is_empty() {
            return None;
        }
        let mut text = String::new();
        if !m.description.trim().is_empty() {
            text.push_str(m.description.trim());
            text.push('\n');
        }
        text.push_str(m.body.trim());

        let mut tags = Vec::new();
        if !m.kind.trim().is_empty() {
            tags.push(m.kind.trim().to_string());
        }
        if !m.name.trim().is_empty() {
            tags.push(m.name.trim().to_string());
        }
        self.append(&text, tags).map(|ts| ts.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn newmem(name: &str, description: &str, body: &str) -> NewMemory {
        NewMemory {
            name: name.into(),
            description: description.into(),
            kind: "reference".into(),
            body: body.into(),
        }
    }

    #[test]
    fn append_makes_an_entry_immediately_recallable() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        diary.append("Built a base by the birch forest with Steve", vec!["place".into()]);
        let snips = diary.recall("where is the base", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert!(snips[0].text.contains("birch forest"));
    }

    #[test]
    fn nonsense_query_recalls_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        diary.append("Traded emeralds with a villager", vec![]);
        assert!(
            diary.recall("photosynthesis quarterly earnings", TokenBudget(2000)).is_empty(),
            "recency bias must not resurrect an unrelated entry"
        );
    }

    #[test]
    fn recency_bias_prefers_the_newer_of_two_equal_matches() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        // Two rows with identical wording → identical BM25 score; recency must
        // break the tie toward the newer ts. Written straight to disk: the
        // append path now dedupes near-identical entries, but historical twins
        // on disk still load and must rank sensibly.
        std::fs::write(
            &path,
            "{\"ts\":1000,\"text\":\"I found diamonds in a deep cave\",\"tags\":[]}\n\
             {\"ts\":2000,\"text\":\"I found diamonds in a deep cave\",\"tags\":[]}\n",
        )
        .unwrap();
        let diary = DiaryStore::open(&path, 5, 2000);
        let snips = diary.recall("diamonds cave", TokenBudget(2000));
        assert_eq!(snips.len(), 2);
        assert_eq!(snips[0].source, "diary:2000", "newest match ranks first");
        assert_eq!(snips[1].source, "diary:1000");
    }

    #[test]
    fn append_dedupes_a_near_identical_recent_entry() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        let first = diary
            .append("Step 1: mine 8 cobblestone for furnace and extra for stone tools", vec![])
            .unwrap();
        // Shuffled near-twin resolves to the existing entry, no new row.
        let dup = diary
            .append("Step 1: mine 8 cobblestone for furnace + extra for stone tools", vec![])
            .unwrap();
        assert_eq!(dup, first, "near-duplicate resolves to the existing entry");
        assert_eq!(diary.len(), 1);
        // Genuinely different content still appends.
        let other = diary.append("met a wandering trader at the birch forest edge", vec![]).unwrap();
        assert_ne!(other, first);
        assert_eq!(diary.len(), 2);
    }

    #[test]
    fn strong_lexical_match_still_beats_a_newer_weak_one() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        diary.append("The stronghold portal is under the swamp near spawn", vec![]).unwrap();
        // A newer but only tangentially-related entry.
        diary.append("Chopped some wood today", vec![]).unwrap();
        let snips = diary.recall("where is the stronghold portal", TokenBudget(2000));
        assert!(snips[0].text.contains("stronghold portal"), "relevance outweighs recency");
    }

    #[test]
    fn entries_survive_a_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        {
            let diary = DiaryStore::open(&path, 5, 2000);
            diary.append("Promised to build Alex a house", vec!["promise".into()]).unwrap();
        }
        // Fresh handle over the same file — memory must survive context/process loss.
        let reopened = DiaryStore::open(&path, 5, 2000);
        assert_eq!(reopened.len(), 1);
        let snips = reopened.recall("what did I promise Alex", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert!(snips[0].text.contains("house"));
    }

    #[test]
    fn remember_appends_and_maps_new_memory_to_an_entry() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        let id = diary
            .remember(newmem("creeper-death", "died to a creeper", "A creeper blew me up at the mineshaft entrance"))
            .expect("remember should persist");
        assert!(!id.is_empty());
        let snips = diary.recall("how did I die creeper", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert!(snips[0].text.contains("creeper"));
    }

    #[test]
    fn remember_rejects_a_blank_body() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        assert!(diary.remember(newmem("x", "d", "   ")).is_none());
        assert!(diary.is_empty());
    }

    #[test]
    fn malformed_line_is_skipped_on_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        std::fs::write(
            &path,
            "not json at all\n{\"ts\":1,\"text\":\"met a wandering trader\",\"tags\":[]}\n",
        )
        .unwrap();
        let diary = DiaryStore::open(&path, 5, 2000);
        assert_eq!(diary.len(), 1, "the good line loads, the junk line is skipped");
        assert_eq!(diary.recall("wandering trader", TokenBudget(2000)).len(), 1);
    }

    #[test]
    fn legacy_row_without_a_timestamp_loads_and_recalls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        std::fs::write(&path, "{\"text\":\"met a wandering trader\",\"tags\":[]}\n").unwrap();
        let diary = DiaryStore::open(&path, 5, 2000);
        assert_eq!(diary.len(), 1, "a row with no ts field still loads, not skipped as malformed");
        let snips = diary.recall("wandering trader", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert_eq!(snips[0].source, "diary:0", "missing ts defaults to 0");
    }

    #[test]
    fn legacy_undated_row_loses_a_bm25_tie_to_a_dated_match_via_recency() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        // A legacy row (no ts) and a dated row with identical wording, so
        // BM25 scores them exactly the same — recency must be what decides.
        // Both written straight to disk: the append path dedupes twins now.
        std::fs::write(
            &path,
            "{\"text\":\"chopped wood by the river\",\"tags\":[]}\n\
             {\"ts\":5000,\"text\":\"chopped wood by the river\",\"tags\":[]}\n",
        )
        .unwrap();
        let diary = DiaryStore::open(&path, 5, 2000);
        let snips = diary.recall("chopped wood river", TokenBudget(2000));
        assert_eq!(snips.len(), 2);
        assert_eq!(
            snips[0].source,
            "diary:5000",
            "recency=0 for the undated legacy row loses to the dated row's real recency"
        );
    }

    #[test]
    fn overflow_archives_the_oldest_entries_and_caps_the_live_window() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        let diary = DiaryStore::open_with_cap(&path, 5, 2000, 3);
        diary.append("entry one about a creeper", vec![]).unwrap();
        diary.append("entry two about a creeper", vec![]).unwrap();
        diary.append("entry three about a creeper", vec![]).unwrap();
        assert_eq!(diary.len(), 3);
        diary.append("entry four about a creeper", vec![]).unwrap();
        assert_eq!(diary.len(), 3, "live window stays capped after overflow");

        let archived = std::fs::read_to_string(diary.archive_path()).unwrap();
        assert_eq!(archived.lines().count(), 1, "exactly the oldest entry moved to the archive");
        assert!(archived.contains("entry one"));

        let main = std::fs::read_to_string(&path).unwrap();
        assert_eq!(main.lines().count(), 3, "on-disk main file matches the retained window");
        assert!(!main.contains("entry one"), "evicted entry is gone from the main file");

        let snips = diary.recall("creeper", TokenBudget(2000));
        assert_eq!(snips.len(), 3, "recall only ever sees the live window");
        assert!(!snips.iter().any(|s| s.text.contains("entry one")));
    }

    #[test]
    fn compaction_survives_a_reopen_at_the_cap_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        {
            let diary = DiaryStore::open_with_cap(&path, 5, 2000, 2);
            diary.append("first memory of the village", vec![]).unwrap();
            diary.append("second memory of the village", vec![]).unwrap();
            diary.append("third memory of the village", vec![]).unwrap();
        }
        // Reopening with a smaller cap than what's on disk must immediately
        // re-compact rather than loading (and indexing) the overflow.
        let reopened = DiaryStore::open_with_cap(&path, 5, 2000, 1);
        assert_eq!(reopened.len(), 1);
        let main = std::fs::read_to_string(&path).unwrap();
        assert_eq!(main.lines().count(), 1);
        assert!(main.contains("third memory"));
        let archived = std::fs::read_to_string(reopened.archive_path()).unwrap();
        assert_eq!(archived.lines().count(), 2, "both the original overflow-free file and the stricter reopen contribute");
    }

    #[test]
    fn recall_still_returns_sane_results_after_heavy_archival() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        let diary = DiaryStore::open_with_cap(&path, 5, 2000, 10);
        for i in 0..50 {
            diary.append(&format!("routine day {i} chopping wood near spawn"), vec![]).unwrap();
        }
        diary.append("found a stronghold portal under the swamp", vec![]).unwrap();
        // Compaction hysteresis: the window may sit up to `compact_slack(cap)`
        // below the cap right after a trim, but never above it.
        assert!(
            diary.len() <= 10 && diary.len() >= 10 - compact_slack(10),
            "window stays capped (within slack) after many overflows, got {}",
            diary.len()
        );

        let snips = diary.recall("stronghold portal swamp", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert!(snips[0].text.contains("stronghold portal"));

        let generic = diary.recall("chopping wood spawn", TokenBudget(2000));
        assert!(!generic.is_empty(), "the retained window still answers a generic query");
        assert!(generic.len() <= 5, "top_k is still respected");
    }

    #[test]
    fn slack_amortizes_compaction_instead_of_trimming_every_append() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        // cap 100 → slack 10: one overflow trims to 90, and the next 10
        // appends must not rewrite the main file again.
        let diary = DiaryStore::open_with_cap(&path, 5, 2000, 100);
        for i in 0..101 {
            diary.append(&format!("memory number {i} of the village"), vec![]).unwrap();
        }
        assert_eq!(diary.len(), 90, "overflow trims to cap - slack");
        let archived = std::fs::read_to_string(diary.archive_path()).unwrap();
        assert_eq!(archived.lines().count(), 11, "the whole overflow batch archived at once");
        for i in 0..9 {
            diary.append(&format!("later memory {i}"), vec![]).unwrap();
        }
        assert_eq!(diary.len(), 99, "slack absorbs appends without re-compacting");
        assert_eq!(
            std::fs::read_to_string(diary.archive_path()).unwrap().lines().count(),
            11,
            "no further archival until the cap is crossed again"
        );
    }

    #[test]
    fn evicted_memories_stay_recallable_via_the_archive_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        let diary = DiaryStore::open_with_cap(&path, 5, 2000, 3);
        diary.append("buried the ruby amulet under the ancient obelisk", vec![]).unwrap();
        diary.append("entry two about a creeper", vec![]).unwrap();
        diary.append("entry three about a creeper", vec![]).unwrap();
        diary.append("entry four about a creeper", vec![]).unwrap();
        // The amulet memory is out of the live window now…
        assert!(diary
            .recall("creeper", TokenBudget(2000))
            .iter()
            .all(|s| !s.text.contains("ruby amulet")));
        // …but a query only IT answers falls through to the archive.
        let snips = diary.recall("where is the ruby amulet obelisk", TokenBudget(2000));
        assert_eq!(snips.len(), 1, "archive fallback finds the evicted memory");
        assert!(snips[0].text.contains("ruby amulet"));
        assert!(
            snips[0].source.starts_with("diary-archive:"),
            "archived recalls are labeled as such, got {}",
            snips[0].source
        );
        // The zero-match floor still holds across both stores.
        assert!(diary.recall("photosynthesis quarterly earnings", TokenBudget(2000)).is_empty());
    }

    #[test]
    fn archive_failure_postpones_compaction_instead_of_losing_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        let diary = DiaryStore::open_with_cap(&path, 5, 2000, 3);
        // Make the archive path unwritable by parking a DIRECTORY on it.
        std::fs::create_dir_all(diary.archive_path()).unwrap();
        for i in 1..=4 {
            diary.append(&format!("precious memory {i} of the village"), vec![]).unwrap();
        }
        // Overflowed, but the archive append failed — nothing may be dropped.
        assert_eq!(diary.len(), 4, "live window keeps the overflow when archival fails");
        let main = std::fs::read_to_string(&path).unwrap();
        assert_eq!(main.lines().count(), 4, "main file keeps every entry");
        let snips = diary.recall("precious memory village", TokenBudget(2000));
        assert!(
            snips.iter().any(|s| s.text.contains("memory 1")),
            "the oldest entry is still recallable"
        );
    }

    #[test]
    fn recompaction_after_a_crash_does_not_duplicate_archive_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        // Simulate a crash BETWEEN the archive append and the main rewrite:
        // the main file still holds all four rows, while the archive already
        // ends with the row compaction is about to evict again.
        let rows: Vec<String> = (1..=4)
            .map(|i| {
                serde_json::to_string(&DiaryEntry {
                    ts: i,
                    text: format!("entry {i} about a creeper"),
                    tags: vec![],
                })
                .unwrap()
            })
            .collect();
        std::fs::write(&path, format!("{}\n", rows.join("\n"))).unwrap();
        std::fs::write(archive_path_for(&path), format!("{}\n", rows[0])).unwrap();

        let diary = DiaryStore::open_with_cap(&path, 5, 2000, 3);
        assert_eq!(diary.len(), 3, "reopen re-compacts the still-full main file");
        let archived = std::fs::read_to_string(diary.archive_path()).unwrap();
        assert_eq!(
            archived.lines().count(),
            1,
            "the already-archived row is not appended a second time"
        );
    }
}
