//! The NPC's own memories: an append-only diary of dated entries.
//!
//! Entries are stored one-per-line as JSON (`{ "ts", "text", "tags" }`) in a
//! single `.jsonl` file, loaded into a BM25 index on open and appended to live.
//! Recall is lexical relevance with a recency bias — among entries that actually
//! match the query, more recent memories are nudged ahead — behind the same
//! zero-match floor as the knowledge store, so an unrelated query recalls
//! nothing rather than dredging up the newest unrelated entry.
//!
//! [`DiaryStore`] implements both [`lc_core::Memory`] (recall) and
//! [`lc_core::MemoryWriter`] (the permission-gated `remember` tool), so it can
//! drop into emil in place of `NoopMemory` on both the read and write sides.

use crate::bm25::{self, Bm25};
use lc_core::{Memory, MemoryWriter, NewMemory, Snippet, TokenBudget};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// How hard recency tilts the ranking. The combined score is
/// `bm25 + RECENCY_WEIGHT * recency`, with recency in `[0, 1]` (newest = 1).
/// Small enough that a much stronger lexical match still wins, large enough to
/// break ties and near-ties toward the fresher memory.
const RECENCY_WEIGHT: f32 = 0.5;

/// One diary entry as persisted to the JSONL file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiaryEntry {
    /// Milliseconds since the Unix epoch, recorded at write time.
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

struct Inner {
    path: PathBuf,
    state: Mutex<State>,
    top_k: usize,
    recall_budget: usize,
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

impl DiaryStore {
    /// Open (or start) a diary at `path`. Existing entries are loaded from the
    /// JSONL file in file order (oldest first) and indexed; malformed lines are
    /// skipped, never fatal. A missing file yields an empty diary that the first
    /// [`DiaryStore::append`] / `remember` creates on disk.
    pub fn open(path: impl Into<PathBuf>, top_k: usize, recall_budget: usize) -> DiaryStore {
        let path = path.into();
        let mut entries = Vec::new();
        let mut index = Bm25::new();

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
                index.add(&entry_tokens(&entry));
                entries.push(entry);
            }
        }

        DiaryStore(Arc::new(Inner {
            path,
            state: Mutex::new(State { entries, index }),
            top_k,
            recall_budget,
        }))
    }

    /// Append a memory. Persists one JSON line (append-only) and updates the
    /// in-memory index so it is immediately recallable — no reopen. Returns the
    /// entry's timestamp on success, or `None` if `text` is blank or the write
    /// fails (degrades, never panics).
    pub fn append(&self, text: &str, tags: Vec<String>) -> Option<u64> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        let entry = DiaryEntry { ts: now_millis(), text: text.to_string(), tags };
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
        Some(ts)
    }

    /// Number of loaded entries (test/introspection helper).
    pub fn len(&self) -> usize {
        self.0.state.lock().unwrap().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Memory for DiaryStore {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        let qt = bm25::tokenize(query);
        if qt.is_empty() {
            return vec![];
        }
        let st = self.0.state.lock().unwrap();
        let n = st.entries.len();
        if n == 0 {
            return vec![];
        }
        let scores = st.index.scores(&qt);
        let last = (n - 1) as f32;

        // Lexical floor first: an entry that matches no query term is never a
        // candidate, so an unrelated query recalls nothing. Among the matches,
        // add a recency nudge (newest entry = index n-1 = recency 1.0).
        let mut ranked: Vec<(f32, usize)> = scores
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.0)
            .map(|(i, s)| {
                let recency = if last > 0.0 { i as f32 / last } else { 1.0 };
                (s + RECENCY_WEIGHT * recency, i)
            })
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
        let diary = DiaryStore::open(dir.path().join("diary.jsonl"), 5, 2000);
        // Two entries with identical wording → identical BM25 score; recency
        // must break the tie toward whichever was appended last.
        let older = diary.append("I found diamonds in a deep cave", vec![]).unwrap();
        let newer = diary.append("I found diamonds in a deep cave", vec![]).unwrap();
        let snips = diary.recall("diamonds cave", TokenBudget(2000));
        assert_eq!(snips.len(), 2);
        assert_eq!(snips[0].source, format!("diary:{newer}"), "newest match ranks first");
        assert_eq!(snips[1].source, format!("diary:{older}"));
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
}
