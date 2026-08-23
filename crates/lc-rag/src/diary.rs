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
//! see [`DiaryStore::open_with_cap`]): once the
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
//! `memory-archive:`).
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
/// indexed. Overridable per-call via [`DiaryStore::open_with_cap`].
const DEFAULT_LIVE_WINDOW: usize = 1000;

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

/// The block coordinates a memory names, as `(x,y,z)` triples.
///
/// Subject identity for supersession (see `recall`). A place has ONE current
/// state, so two memories naming the same coordinate are claims about the same
/// thing and the older one is history, not evidence. Coordinates are the only
/// subject key that is mechanical enough to trust: tags are free-form slugs the
/// model writes fresh each time ("base location", "base location and supplies",
/// "base chest status" were three names for one chest, live 2026-08-12), so
/// tag equality alone would have caught none of them.
///
/// Deliberately strict — a bare `(x,y,z)` with integer parts. Anything looser
/// starts merging memories that are not about the same place.
fn coords_in(text: &str) -> Vec<(i64, i64, i64)> {
    let mut out = Vec::new();
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'(' {
            i += 1;
            continue;
        }
        let Some(close) = text[i..].find(')').map(|o| i + o) else { break };
        let inner = &text[i + 1..close];
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 3
            && let (Ok(x), Ok(y), Ok(z)) =
                (parts[0].parse::<i64>(), parts[1].parse::<i64>(), parts[2].parse::<i64>())
        {
            out.push((x, y, z));
        }
        i = close + 1;
    }
    out
}

/// Age suffix for a recalled memory's source label, e.g. `" (3d ago)"`.
/// The bare `memory:<millis>` label gave the model no way to tell a
/// three-day-old "Just died to a Zombie" from the death it was just handed in
/// the observation — five stale present-tense death entries recalled together
/// read as "I just died" (live 2026-08-10). The timestamp stays in the label
/// (tooling greps `memory:`-prefixed sources); the age is world-truth
/// presentation, not a rewrite of the entry text, which remains his own.
/// Legacy `ts == 0` rows and clock skew (`now < ts`) get no suffix: no claim
/// beats a wrong claim.
fn age_label(ts: u64, now: u64) -> String {
    if ts == 0 || now < ts {
        return String::new();
    }
    let mins = (now - ts) / 60_000;
    let label = if mins < 1 {
        "just now".to_string()
    } else if mins < 60 {
        format!("{mins}m ago")
    } else if mins < 48 * 60 {
        format!("{}h ago", mins / 60)
    } else {
        format!("{}d ago", mins / (60 * 24))
    };
    format!(" ({label})")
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

/// Truncate on a CHARACTER boundary (not a byte one — item names and player
/// chat carry non-ASCII), appending an ellipsis when anything was cut.
fn truncate_chars(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if s.chars().count() <= max {
        return s.to_string();
    }
    let kept: String = s.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", kept.trim_end())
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
    /// (see [`DEFAULT_LIVE_WINDOW`]).
    pub fn open(path: impl Into<PathBuf>, top_k: usize, recall_budget: usize) -> DiaryStore {
        Self::open_with_cap(path, top_k, recall_budget, DEFAULT_LIVE_WINDOW)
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
        self.append_reporting(text, tags).map(|(ts, _)| ts)
    }

    /// `append`, plus whether the write was absorbed by the near-duplicate
    /// guard (`true` = nothing new was stored).
    ///
    /// The caller needs to know: `remember` used to answer a duplicate write
    /// with the same cheerful "remembered X" as a real one, so a model writing
    /// the same memory twice in a minute got no signal that the second call did
    /// nothing (live, 2026-07-26: two byte-identical writes 55s apart, both
    /// answered `ok`). Reporting it is a fact about his call, not advice.
    pub fn append_reporting(&self, text: &str, tags: Vec<String>) -> Option<(u64, bool)> {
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
                    return Some((prev.ts, true));
                }
            }
        }
        // The ts doubles as the entry's id (recall cites "memory:<ts>") — two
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
        Some((ts, false))
    }

    /// Rewrite the whole store from `entries`, rebuilding the index. Shared by
    /// replace and forget: both edit history, which an append-only file cannot
    /// express, so the file is rewritten atomically (tmp + rename) exactly as
    /// compaction does.
    fn rewrite(&self, st: &mut State) -> bool {
        let tmp = tmp_path_for(&self.0.path);
        if write_jsonl(&tmp, &st.entries).is_err() {
            return false;
        }
        if std::fs::rename(&tmp, &self.0.path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        st.index = rebuild_index(&st.entries);
        true
    }

    /// Entries whose title (first line) matches `title`, case-insensitively.
    fn title_matches(e: &DiaryEntry, title: &str) -> bool {
        e.text
            .split('\n')
            .next()
            .map(|t| t.trim().eq_ignore_ascii_case(title.trim()))
            .unwrap_or(false)
    }

    /// A table of contents for the diary: one `title — hook` line per DISTINCT
    /// title, newest first, capped.
    ///
    /// Why this exists: recall hands the model 5 snippets chosen by a query, so
    /// it never sees what it has already written down. Writing blind, it
    /// re-remembers the same thing endlessly — the live diary reached 263
    /// entries under 100 titles, one of them written 60 times, because nothing
    /// ever told him it was already there. The near-duplicate guard in
    /// [`append`] cannot close that gap: it compares token sets, and a
    /// paraphrase of the same claim overlaps only ~0.3.
    ///
    /// Deduping by title (not by body) is deliberate — titles are the stable
    /// part. He reworded `FirstNightShelter`'s body every time while keeping
    /// the name identical, so the title is what identifies a memory, and the
    /// index showing one line per title is exactly the signal that it exists.
    ///
    /// Bounded on purpose: this rides in EVERY observation, and context is the
    /// scarcest resource in this loop. `max_entries` lines of at most
    /// `line_chars` each. Older memories are not lost — they stay recallable —
    /// so the caller can report the remainder as a count.
    pub fn index(&self, max_entries: usize, line_chars: usize) -> (Vec<String>, usize) {
        if max_entries == 0 {
            return (Vec::new(), 0);
        }
        let st = self.0.state.lock().unwrap();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut lines = Vec::new();
        // Newest first: the most recently written memory is the most likely to
        // be about what he is doing now.
        for e in st.entries.iter().rev() {
            let mut parts = e.text.splitn(2, '\n');
            let title = parts.next().unwrap_or("").trim();
            if title.is_empty() {
                continue;
            }
            let key = title.to_lowercase();
            if !seen.insert(key) {
                continue; // an older write of the same memory
            }
            let hook = parts.next().unwrap_or("").trim().replace('\n', " ");
            let line = if hook.is_empty() {
                title.to_string()
            } else {
                format!("{title} — {hook}")
            };
            lines.push(truncate_chars(&line, line_chars));
        }
        let distinct = lines.len();
        lines.truncate(max_entries);
        (lines, distinct.saturating_sub(max_entries))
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
                source: format!("memory-archive:{}{}", e.ts, age_label(e.ts, now)),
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
        let ranked: Vec<(f32, usize)> = scores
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
        // SUPERSESSION. A recency *nudge* only reorders; it still hands back
        // every stale claim alongside the fresh one, and contradictory
        // memories recalled together are decided by weight of numbers rather
        // than by date. Live 2026-08-12: two entries said the base chest held
        // iron gear, a third and newer one said it was empty, all three came
        // back on every recall, and the plan kept being re-derived from the
        // majority.
        //
        // So among the entries THIS query matched, an older claim about a
        // place a newer one also names is dropped. Scoped to the matched
        // candidates on purpose: a newer memory can only supersede an older
        // one when both are answering the same question. Undated legacy rows
        // (ts 0) neither supersede nor are superseded — unknown age is not
        // evidence of being current.
        let superseded: Vec<bool> = ranked
            .iter()
            .map(|&(_, i)| {
                let e = &st.entries[i];
                if e.ts == 0 {
                    return false;
                }
                let mine = coords_in(&e.text);
                if mine.is_empty() {
                    return false;
                }
                ranked.iter().any(|&(_, j)| {
                    let o = &st.entries[j];
                    o.ts > e.ts && coords_in(&o.text).iter().any(|c| mine.contains(c))
                })
            })
            .collect();
        let mut ranked: Vec<(f32, usize)> = ranked
            .into_iter()
            .zip(superseded)
            .filter(|(_, dead)| !dead)
            .map(|(r, _)| r)
            .collect();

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
            out.push(Snippet {
                source: format!("memory:{}{}", e.ts, age_label(e.ts, now)),
                text: e.text.clone(),
            });
        }
        out
    }
}

impl DiaryStore {
    /// `<path>.forgotten.jsonl` — where forgotten entries go. Deliberately NOT
    /// the archive sidecar: the archive is a recall fallback, so archiving a
    /// forgotten memory would hand it straight back the next time the live
    /// window missed. This file is never indexed and never recalled; it exists
    /// so "forget" is undoable by a human, not by the model.
    fn forgotten_path(&self) -> PathBuf {
        let mut s = self.0.path.as_os_str().to_os_string();
        s.push(".forgotten.jsonl");
        PathBuf::from(s)
    }

    fn park_forgotten(&self, entries: &[DiaryEntry]) {
        let mut body = String::new();
        for e in entries {
            if let Ok(line) = serde_json::to_string(e) {
                body.push_str(&line);
                body.push('\n');
            }
        }
        if body.is_empty() {
            return;
        }
        let path = self.forgotten_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = f.write_all(body.as_bytes());
        }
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
        // `dup:` marks a write the near-duplicate guard absorbed, so the tool
        // can tell him nothing new was stored instead of reporting a fresh
        // memory. The id after the prefix is still the existing entry's ts.
        self.append_reporting(&text, tags)
            .map(|(ts, deduped)| if deduped { format!("dup:{ts}") } else { ts.to_string() })
    }

    /// Replace by title: drop every entry under `title` and store `body` in
    /// their place, as one new entry. Returns how many were replaced — 0 means
    /// no memory by that title, and nothing is written, so a `replace` can
    /// never silently become a `remember` of something he thought he was
    /// correcting.
    fn replace_memory(&self, title: &str, body: &str) -> usize {
        let title = title.trim();
        let body = body.trim();
        if title.is_empty() || body.is_empty() {
            return 0;
        }
        let removed = {
            let mut st = self.0.state.lock().unwrap();
            let hits: Vec<DiaryEntry> = st
                .entries
                .iter()
                .filter(|e| Self::title_matches(e, title))
                .cloned()
                .collect();
            if hits.is_empty() {
                return 0;
            }
            st.entries.retain(|e| !Self::title_matches(e, title));
            if !self.rewrite(&mut st) {
                return 0;
            }
            hits
        };
        self.park_forgotten(&removed);
        // Appended after the rewrite so the replacement is the newest entry —
        // recall's recency tilt should favour the correction, not the thing it
        // corrected.
        let text = format!("{title}\n{body}");
        if self.append(&text, vec!["memory".to_string(), title.to_string()]).is_none() {
            return 0;
        }
        removed.len()
    }

    /// Forget by title: drop every entry under `title` from the live window and
    /// the index, parking them in the never-recalled `.forgotten.jsonl`.
    fn forget_memory(&self, title: &str) -> usize {
        let title = title.trim();
        if title.is_empty() {
            return 0;
        }
        let removed = {
            let mut st = self.0.state.lock().unwrap();
            let hits: Vec<DiaryEntry> = st
                .entries
                .iter()
                .filter(|e| Self::title_matches(e, title))
                .cloned()
                .collect();
            if hits.is_empty() {
                return 0;
            }
            st.entries.retain(|e| !Self::title_matches(e, title));
            if !self.rewrite(&mut st) {
                return 0;
            }
            hits
        };
        self.park_forgotten(&removed);
        removed.len()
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
        assert!(snips[0].source.starts_with("memory:2000"), "newest match ranks first: {}", snips[0].source);
        assert!(snips[1].source.starts_with("memory:1000"), "{}", snips[1].source);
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
    fn index_collapses_rewordings_of_one_title_to_a_single_line() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        // The live failure shape: same title, reworded body each time, so the
        // token-overlap dedupe in `append` lets every one through.
        diary.append("FirstNightShelter\nBuild a small dirt hole at (-16,53,22) to survive the night", vec![]).unwrap();
        diary.append("FirstNightShelter\ndig a 1x2 hole at (-16,53,22) and seal it with Dirt blocks", vec![]).unwrap();
        diary.append("FirstNightShelter\nroof the hole at (-16,53,22) then place a torch inside", vec![]).unwrap();
        diary.append("TraderMet\na wandering trader stood at the birch forest edge", vec![]).unwrap();
        assert_eq!(diary.len(), 4, "all four are distinct enough to be stored");

        let (lines, more) = diary.index(10, 80);
        assert_eq!(more, 0);
        assert_eq!(lines.len(), 2, "one line per distinct title, not per entry");
        assert!(lines[0].starts_with("TraderMet"), "newest title first: {lines:?}");
        assert!(lines[1].starts_with("FirstNightShelter"));
        // The surviving line carries the NEWEST body for that title.
        assert!(lines[1].contains("roof the hole"), "kept the latest wording: {}", lines[1]);
    }

    #[test]
    fn index_is_bounded_and_reports_the_remainder() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        for i in 0..8 {
            diary.append(&format!("Memory{i}\nbody number {i} with enough words to be distinct"), vec![]).unwrap();
        }
        let (lines, more) = diary.index(3, 24);
        assert_eq!(lines.len(), 3, "capped at max_entries");
        assert_eq!(more, 5, "the rest are reported as a count, not dropped silently");
        for l in &lines {
            assert!(l.chars().count() <= 24, "line over budget: {l:?}");
        }
        assert!(lines[0].starts_with("Memory7"), "newest first: {lines:?}");
    }

    #[test]
    fn append_reports_when_a_duplicate_was_absorbed() {
        let dir = tempfile::tempdir().unwrap();
        let d = DiaryStore::open(dir.path().join("d.jsonl"), 5, 2000);
        let (_, dup1) = d.append_reporting("mined 8 cobblestone at the ridge east of camp", vec![]).unwrap();
        assert!(!dup1, "first write is new");
        let (_, dup2) = d.append_reporting("mined 8 cobblestone at the ridge east of camp", vec![]).unwrap();
        assert!(dup2, "the identical second write is reported as a duplicate");
        assert_eq!(d.len(), 1);
    }

    #[test]
    fn remember_marks_an_absorbed_duplicate_so_the_tool_can_say_so() {
        let dir = tempfile::tempdir().unwrap();
        let d = DiaryStore::open(dir.path().join("d.jsonl"), 5, 2000);
        let first = d.remember(newmem("spot", "spot", "mined 8 cobblestone at the ridge east of camp")).unwrap();
        assert!(!first.starts_with("dup:"), "a real write is not marked: {first}");
        let again = d.remember(newmem("spot", "spot", "mined 8 cobblestone at the ridge east of camp")).unwrap();
        assert!(again.starts_with("dup:"), "the duplicate is marked: {again}");
        assert_eq!(d.len(), 1);
    }

    #[test]
    fn replace_swaps_the_body_and_keeps_one_entry() {
        let dir = tempfile::tempdir().unwrap();
        let d = DiaryStore::open(dir.path().join("d.jsonl"), 5, 2000);
        d.append("StoneSpot\nstone is at (30,68,0)", vec![]).unwrap();
        d.append("TraderMet\na wandering trader camped by the birches", vec![]).unwrap();

        let n = d.replace_memory("StoneSpot", "no stone at (30,68,0) — it was air; found stone at (30,67,0)");
        assert_eq!(n, 1, "replaced exactly the one entry under that title");
        assert_eq!(d.len(), 2, "still two memories, not three");

        let snips = d.recall("stone", TokenBudget(2000));
        let text = snips.iter().map(|s| s.text.clone()).collect::<Vec<_>>().join(" ");
        assert!(text.contains("(30,67,0)"), "the correction is recallable: {text}");
        assert!(!text.contains("stone is at (30,68,0)"), "the wrong version is gone: {text}");
    }

    #[test]
    fn replace_of_an_unknown_title_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let d = DiaryStore::open(dir.path().join("d.jsonl"), 5, 2000);
        d.append("TraderMet\na wandering trader camped by the birches", vec![]).unwrap();
        // Must not silently become a fresh remember of something he believed
        // he was correcting.
        assert_eq!(d.replace_memory("NoSuchMemory", "some corrected text"), 0);
        assert_eq!(d.len(), 1);
    }

    #[test]
    fn forget_removes_from_recall_but_parks_the_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.jsonl");
        let d = DiaryStore::open(path.clone(), 5, 2000);
        d.append("BadSpot\nstone is at (30,68,0)", vec![]).unwrap();
        d.append("TraderMet\na wandering trader camped by the birches", vec![]).unwrap();

        assert_eq!(d.forget_memory("BadSpot"), 1);
        assert_eq!(d.len(), 1);
        let snips = d.recall("stone", TokenBudget(2000));
        assert!(
            !snips.iter().any(|s| s.text.contains("(30,68,0)")),
            "a forgotten memory must not come back through recall"
        );
        // Parked, not destroyed — and NOT in the archive, which recall falls
        // back to.
        let parked = std::fs::read_to_string(format!("{}.forgotten.jsonl", path.display())).unwrap();
        assert!(parked.contains("(30,68,0)"));
        assert_eq!(d.forget_memory("BadSpot"), 0, "forgetting twice is a no-op");
    }

    #[test]
    fn index_of_an_empty_diary_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        let (lines, more) = diary.index(10, 80);
        assert!(lines.is_empty());
        assert_eq!(more, 0);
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

    /// The live 2026-08-12 chest loop, replayed: two older memories claim the
    /// base chest holds iron gear, a newer one says it is empty. All three
    /// match the query and all three used to come back — so the majority said
    /// "full" and the plan kept being re-derived from it.
    #[test]
    fn a_newer_claim_about_a_place_supersedes_older_ones() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        let now = now_millis();
        let h = 3_600_000u64;
        std::fs::write(
            &path,
            format!(
                "{{\"ts\":{},\"text\":\"Chest at (-30,64,226) has iron armor and tools\",\"tags\":[]}}\n\
                 {{\"ts\":{},\"text\":\"Chest at (-30,64,226) with iron gear and tools\",\"tags\":[]}}\n\
                 {{\"ts\":{},\"text\":\"Base chest at (-30,64,226) is empty\",\"tags\":[]}}\n",
                now - 8 * h,
                now - 3 * h,
                now - h,
            ),
        )
        .unwrap();
        let diary = DiaryStore::open(&path, 5, 2000);
        let got = diary.recall("chest iron gear", TokenBudget(2000));
        assert_eq!(got.len(), 1, "only the newest claim about that chest survives: {got:?}");
        assert!(got[0].text.contains("is empty"), "and it is the current one: {got:?}");
    }

    /// Supersession is keyed on the place, not on the query: two memories about
    /// DIFFERENT chests must both survive, or recall starts hiding the world.
    #[test]
    fn claims_about_different_places_do_not_supersede_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("diary.jsonl");
        let now = now_millis();
        let h = 3_600_000u64;
        std::fs::write(
            &path,
            format!(
                "{{\"ts\":{},\"text\":\"Chest at (-30,64,226) has iron tools\",\"tags\":[]}}\n\
                 {{\"ts\":{},\"text\":\"Chest at (10,70,-5) has iron tools\",\"tags\":[]}}\n",
                now - 5 * h,
                now - h,
            ),
        )
        .unwrap();
        let diary = DiaryStore::open(&path, 5, 2000);
        assert_eq!(diary.recall("chest iron tools", TokenBudget(2000)).len(), 2);
    }

    #[test]
    fn coords_are_parsed_strictly() {
        assert_eq!(coords_in("base at (-34,64,223) now"), vec![(-34, 64, 223)]);
        assert_eq!(coords_in("spaced ( 1, 2, 3 )"), vec![(1, 2, 3)]);
        assert_eq!(coords_in("two (1,2,3) and (4,5,6)"), vec![(1, 2, 3), (4, 5, 6)]);
        assert!(coords_in("no coords here (just words)").is_empty());
        assert!(coords_in("partial (1,2)").is_empty());
        assert!(coords_in("floats (1.5,2,3)").is_empty());
    }

    #[test]
    fn recalled_sources_carry_a_human_age_label() {
        let dir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        let ts = diary.append("met a wandering trader at the river", vec![]).unwrap();
        let snips = diary.recall("wandering trader", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        // Written moments ago → "(just now)"; the timestamp prefix survives
        // for the tooling that greps `memory:` sources.
        assert_eq!(snips[0].source, format!("memory:{ts} (just now)"), "{}", snips[0].source);
    }

    #[test]
    fn age_label_buckets_and_legacy_guards() {
        let h = 3_600_000u64;
        assert_eq!(age_label(0, h), "", "legacy ts=0 rows make no age claim");
        assert_eq!(age_label(h + 1, h), "", "clock skew makes no age claim");
        assert_eq!(age_label(h, h + 30_000), " (just now)");
        assert_eq!(age_label(h, h + 5 * 60_000), " (5m ago)");
        assert_eq!(age_label(h, h + 3 * h), " (3h ago)");
        assert_eq!(age_label(h, h + 72 * h), " (3d ago)");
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
        assert_eq!(snips[0].source, "memory:0", "missing ts defaults to 0");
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
        assert!(
            snips[0].source.starts_with("memory:5000"),
            "recency=0 for the undated legacy row loses to the dated row's real recency: {}",
            snips[0].source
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
            snips[0].source.starts_with("memory-archive:"),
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
