use crate::embed::EmbedModel;
use crate::md;
use lc_core::{Memory, Snippet, TokenBudget};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

struct Entry {
    name: String,
    body: String,
    embedding: Vec<f32>,
}

struct Inner {
    dir: PathBuf,
    cache_path: PathBuf,
    embedder: Arc<dyn EmbedModel>,
    index: Mutex<Vec<Entry>>,
    cache: Mutex<HashMap<String, Vec<f32>>>,
    top_k: usize,
    recall_budget: usize,
}

/// Cheap, cloneable handle to the local memory store (one `Arc<Inner>`).
#[derive(Clone)]
pub struct RagMemory(Arc<Inner>);

/// The text we embed for a memory: name + description + body.
pub(crate) fn embed_text(name: &str, description: &str, body: &str) -> String {
    format!("{name}\n{description}\n{body}")
}

pub(crate) fn hash(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn load_cache(path: &Path) -> HashMap<String, Vec<f32>> {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub(crate) fn save_cache(path: &Path, cache: &HashMap<String, Vec<f32>>) {
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    if let Ok(json) = serde_json::to_vec(cache) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, &json).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

impl RagMemory {
    pub fn open(
        dir: impl Into<PathBuf>,
        cache_path: impl Into<PathBuf>,
        embedder: Arc<dyn EmbedModel>,
        top_k: usize,
        recall_budget: usize,
    ) -> RagMemory {
        let dir = dir.into();
        let cache_path = cache_path.into();
        let _ = std::fs::create_dir_all(&dir);
        let mut cache = load_cache(&cache_path);
        let mut index = Vec::new();
        let mut dirty = false;

        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            paths.sort(); // deterministic order
            for path in paths {
                if path.extension().and_then(|e| e.to_str()) != Some("md") {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&path) else { continue };
                let Some(p) = md::parse(&String::from_utf8_lossy(&bytes)) else {
                    eprintln!("[memory: skipping malformed file {}]", path.display());
                    continue;
                };
                let h = hash(&bytes);
                let embedding = match cache.get(&h) {
                    Some(v) => v.clone(),
                    None => {
                        let v = embedder.embed(&embed_text(&p.name, &p.description, &p.body));
                        cache.insert(h, v.clone());
                        dirty = true;
                        v
                    }
                };
                index.push(Entry { name: p.name, body: p.body, embedding });
            }
        }
        if dirty {
            save_cache(&cache_path, &cache);
        }
        RagMemory(Arc::new(Inner {
            dir,
            cache_path,
            embedder,
            index: Mutex::new(index),
            cache: Mutex::new(cache),
            top_k,
            recall_budget,
        }))
    }
}

fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    let s = out.trim_matches('-').to_string();
    if s.is_empty() { "memory".to_string() } else { s }
}

impl RagMemory {
    fn unique_path(&self, slug: &str) -> Option<PathBuf> {
        let base = self.0.dir.join(format!("{slug}.md"));
        if !base.exists() {
            return Some(base);
        }
        for i in 2..1000 {
            let p = self.0.dir.join(format!("{slug}-{i}.md"));
            if !p.exists() {
                return Some(p);
            }
        }
        None
    }
}

impl lc_core::MemoryWriter for RagMemory {
    fn remember(&self, m: lc_core::NewMemory) -> Option<String> {
        if m.name.trim().is_empty() || m.body.trim().is_empty() {
            return None;
        }
        let slug = slugify(&m.name);
        let file = self.unique_path(&slug)?;
        let text = md::render(&m.name, &m.description, &m.kind, &m.body);

        // atomic write: temp + rename
        let tmp = file.with_extension("md.tmp");
        std::fs::write(&tmp, text.as_bytes()).ok()?;
        std::fs::rename(&tmp, &file).ok()?;

        let embedding = self.0.embedder.embed(&embed_text(&m.name, &m.description, &m.body));
        let h = hash(text.as_bytes());
        {
            let mut cache = self.0.cache.lock().unwrap();
            cache.insert(h, embedding.clone());
            save_cache(&self.0.cache_path, &cache);
        }
        self.0.index.lock().unwrap().push(Entry {
            name: m.name,
            body: m.body,
            embedding,
        });
        file.file_name().and_then(|s| s.to_str()).map(|s| s.to_string())
    }
}

impl Memory for RagMemory {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        let q = self.0.embedder.embed(query);
        if q.is_empty() {
            return vec![];
        }
        let index = self.0.index.lock().unwrap();
        let mut scored: Vec<(f32, &Entry)> =
            index.iter().map(|e| (cosine(&q, &e.embedding), e)).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let cap = budget.0.min(self.0.recall_budget);
        let mut used = 0usize;
        let mut out = Vec::new();
        for (_score, e) in scored.into_iter().take(self.0.top_k) {
            let est = e.body.chars().count() / 4;
            if used + est > cap {
                // An oversized top hit must not blow the caller's context budget:
                // truncate it to the remaining budget instead of injecting it whole
                // (an 11KB chunk against a 2000-token cap was reaching the prompt
                // intact every round).
                if out.is_empty() {
                    let max_chars = cap.saturating_sub(used).saturating_mul(4);
                    let text: String = e.body.chars().take(max_chars).collect();
                    out.push(Snippet { source: e.name.clone(), text });
                }
                break;
            }
            used += est;
            out.push(Snippet { source: e.name.clone(), text: e.body.clone() });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::md;
    use lc_core::{Memory, MemoryWriter, NewMemory, TokenBudget};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn newmem(name: &str, body: &str) -> NewMemory {
        NewMemory { name: name.into(), description: "d".into(), kind: "reference".into(), body: body.into() }
    }

    #[test]
    fn remember_writes_a_file_and_makes_it_recallable() {
        let dir = tempfile::tempdir().unwrap();
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(FakeEmbed::new()), 5, 2000);
        let file = rag.remember(newmem("rust-tip", "rust cargo borrow checker")).unwrap();
        assert_eq!(file, "rust-tip.md");
        assert!(dir.path().join("rust-tip.md").exists());
        // immediately recallable, no reopen
        let snips = rag.recall("rust cargo", TokenBudget(2000));
        assert_eq!(snips[0].source, "rust-tip");
    }

    #[test]
    fn remember_does_not_overwrite_on_name_collision() {
        let dir = tempfile::tempdir().unwrap();
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(FakeEmbed::new()), 5, 2000);
        assert_eq!(rag.remember(newmem("dup", "rust")).unwrap(), "dup.md");
        assert_eq!(rag.remember(newmem("dup", "cook")).unwrap(), "dup-2.md");
        assert!(dir.path().join("dup.md").exists());
        assert!(dir.path().join("dup-2.md").exists());
    }

    #[test]
    fn remember_sanitizes_the_slug() {
        let dir = tempfile::tempdir().unwrap();
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(FakeEmbed::new()), 5, 2000);
        let file = rag.remember(newmem("My Cool Memory!", "rust")).unwrap();
        assert_eq!(file, "my-cool-memory.md");
    }

    /// Deterministic fake embedder over a tiny fixed vocab; counts embed calls.
    struct FakeEmbed {
        calls: AtomicUsize,
    }
    impl FakeEmbed {
        fn new() -> Self { Self { calls: AtomicUsize::new(0) } }
    }
    impl EmbedModel for FakeEmbed {
        fn embed(&self, text: &str) -> Vec<f32> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let t = text.to_lowercase();
            let vocab = ["rust", "cargo", "cook", "recipe"];
            vocab.iter().map(|w| t.matches(w).count() as f32).collect()
        }
    }

    fn write_mem(dir: &std::path::Path, name: &str, desc: &str, kind: &str, body: &str) {
        std::fs::write(dir.join(format!("{name}.md")), md::render(name, desc, kind, body)).unwrap();
    }

    #[test]
    fn recalls_the_semantically_closest_memory_first() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cache.json");
        write_mem(dir.path(), "rust-mem", "rust stuff", "reference", "rust cargo build and borrow checker");
        write_mem(dir.path(), "cook-mem", "cooking stuff", "reference", "cook a recipe with onions");

        let rag = RagMemory::open(dir.path(), &cache, Arc::new(FakeEmbed::new()), 5, 2000);
        let snips = rag.recall("how does rust cargo work", TokenBudget(2000));
        assert!(!snips.is_empty());
        assert_eq!(snips[0].source, "rust-mem");
    }

    #[test]
    fn empty_query_embedding_yields_no_snippets() {
        // The embedder returns a real vector for files (so the index is populated)
        // but an empty vector for this specific query — exercising the
        // `if q.is_empty() { return vec![] }` early-return guard in recall()
        // *with* a non-empty index behind it.
        struct QueryDeadEmbed;
        impl EmbedModel for QueryDeadEmbed {
            fn embed(&self, t: &str) -> Vec<f32> {
                if t.contains("__deadquery__") { vec![] } else { vec![1.0, 0.0] }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        write_mem(dir.path(), "m", "d", "reference", "rust");
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(QueryDeadEmbed), 5, 2000);
        // sanity: with a normal query the populated index returns a snippet...
        assert_eq!(rag.recall("rust", TokenBudget(2000)).len(), 1);
        // ...but an empty query embedding short-circuits to no snippets.
        assert!(rag.recall("__deadquery__", TokenBudget(2000)).is_empty());
    }

    #[test]
    fn budget_caps_the_number_of_snippets() {
        let dir = tempfile::tempdir().unwrap();
        write_mem(dir.path(), "a", "da", "reference", &"rust ".repeat(50));   // ~250 chars
        write_mem(dir.path(), "b", "db", "reference", &"rust ".repeat(50));
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(FakeEmbed::new()), 5, 10);
        // recall_budget 10 tokens (~40 chars) → only the first snippet fits.
        let snips = rag.recall("rust", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
    }

    #[test]
    fn oversized_first_snippet_is_truncated_to_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        write_mem(dir.path(), "big", "db", "reference", &"rust ".repeat(600)); // ~3000 chars
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(FakeEmbed::new()), 5, 100);
        // recall_budget 100 tokens (~400 chars): the snippet still comes back,
        // but cut to the budget instead of injected whole.
        let snips = rag.recall("rust", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert!(snips[0].text.chars().count() <= 400, "got {} chars", snips[0].text.chars().count());
    }

    #[test]
    fn second_open_reuses_cached_embeddings() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cache.json");
        write_mem(dir.path(), "a", "da", "reference", "rust cargo");
        write_mem(dir.path(), "b", "db", "reference", "cook recipe");

        let fake1 = Arc::new(FakeEmbed::new());
        let _r1 = RagMemory::open(dir.path(), &cache, fake1.clone(), 5, 2000);
        assert_eq!(fake1.calls.load(Ordering::Relaxed), 2, "first open embeds both files");

        let fake2 = Arc::new(FakeEmbed::new());
        let _r2 = RagMemory::open(dir.path(), &cache, fake2.clone(), 5, 2000);
        assert_eq!(fake2.calls.load(Ordering::Relaxed), 0, "second open hits the cache for both files");
    }

    #[test]
    fn malformed_file_is_skipped_not_fatal() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("bad.md"), "not a memory file").unwrap();
        write_mem(dir.path(), "good", "d", "reference", "rust");
        let rag = RagMemory::open(dir.path(), dir.path().join("c.json"), Arc::new(FakeEmbed::new()), 5, 2000);
        let snips = rag.recall("rust", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert_eq!(snips[0].source, "good");
    }
}
