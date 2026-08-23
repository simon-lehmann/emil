//! Observability wrapper around any [`lc_core::Memory`].
//!
//! [`LoggingMemory`] is a transparent newtype: it forwards every `recall` to the
//! wrapped store and returns exactly what the inner memory returns — zero
//! behaviour change to what the agent sees. Its only job is to emit one
//! `tracing::info!` line per recall so a live test can *prove* the knowledge
//! corpus and diary actually reach the model. The line carries a stable
//! `rag_recall:` prefix so it greps cleanly out of bot.log.
//!
//! Logged like `brain.rs` (plain `tracing::info!`, no explicit target): the
//! subscriber runs at `info` for every module except `azalea`, so an
//! `emil_bot::memory_log` line is not filtered out.

use crate::episode::EpisodeLog;
use lc_core::{Memory, Snippet, TokenBudget};
use std::sync::Arc;

/// Rewrites the raw observation-JSON recall query into a focused one before it
/// hits BM25. The agent passes the whole observation as the query; scored as a
/// bag of words that is dominated by JSON keys and inventory nouns, which is
/// why recall surfaced the same checklist snippets every turn regardless of
/// what the NPC was actually doing. The focused query keeps
/// only the signal fields: death site, the plan's [next] step, events,
/// hostiles, biome/time, held item and inventory names. A query that isn't
/// observation JSON (tests, future callers) passes through untouched.
pub struct FocusedQuery<M: Memory>(pub M);

impl<M: Memory> Memory for FocusedQuery<M> {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        match focus_query(query) {
            Some(q) => self.0.recall(&q, budget),
            None => self.0.recall(query, budget),
        }
    }
}

fn focus_query(obs: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(obs.trim()).ok()?;
    let you = v.get("you")?; // not an observation — pass through
    let mut parts: Vec<String> = Vec::new();
    // Never the full plan. The plan is the model's own output: recalling by
    // it is a self-reinforcing loop (plan mentions torches → recall surfaces
    // the torch checklist → next plan doubles down on torches), which is how
    // later-stage docs drowned out the mineable tree 2 m away. Of the plan,
    // only the [next] step — the one he should be executing — contributes.
    // The world-truth stage anchor is the held item and inventory names below:
    // the tokenizer splits their compounds (WoodenPickaxe → wooden pickaxe),
    // so they meet the sheets on equal tokens. (The retired `progression`
    // channel used to be that anchor; it died with the 2026-08-09 cull.)
    if let Some(s) = v["death"].as_str() {
        parts.push(s.to_string());
    }
    if let Some(plan) = v["plan"].as_str()
        && let Some(next) = plan.lines().find(|l| l.contains("[next]")) {
            parts.push(next.to_string());
        }
    for key in ["events", "hostile_mobs"] {
        if let Some(a) = v[key].as_array() {
            parts.extend(a.iter().filter_map(|e| e.as_str().map(str::to_string)));
        }
    }
    for key in ["biome", "time", "holding"] {
        if let Some(s) = you[key].as_str() {
            parts.push(s.to_string());
        }
    }
    if let Some(inv) = you["inventory"].as_array() {
        let names: Vec<&str> =
            inv.iter().filter_map(|e| e.as_str()).collect();
        if !names.is_empty() {
            parts.push(names.join(" "));
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("\n"))
}

/// Wraps a [`Memory`] and logs each recall (query preview, hit count, sources,
/// total recalled size) before handing the snippets back untouched. When given
/// an [`EpisodeLog`], each non-empty recall is also recorded there so
/// build_dataset can exclude memory-influenced turns from SFT.
pub struct LoggingMemory<M: Memory> {
    inner: M,
    episode: Option<Arc<EpisodeLog>>,
}

impl<M: Memory> LoggingMemory<M> {
    pub fn new(inner: M) -> Self {
        Self { inner, episode: None }
    }

    pub fn with_episode_log(mut self, log: Arc<EpisodeLog>) -> Self {
        self.episode = Some(log);
        self
    }
}

impl<M: Memory> Memory for LoggingMemory<M> {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        let snippets = self.inner.recall(query, budget);

        // First ~80 chars of the query, newlines flattened to spaces so the log
        // line stays on one greppable row.
        let query_preview: String = query
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .take(80)
            .collect();
        let sources: Vec<&str> = snippets.iter().map(|s| s.source.as_str()).collect();
        let total_chars: usize = snippets.iter().map(|s| s.text.chars().count()).sum();

        tracing::info!(
            "rag_recall: query=\"{}\" budget={} snippets={} chars={} sources={:?}",
            query_preview,
            budget.0,
            snippets.len(),
            total_chars,
            sources,
        );

        if let Some(log) = &self.episode
            && !snippets.is_empty() {
                let snips: Vec<(String, String)> = snippets
                    .iter()
                    .map(|s| (s.source.clone(), s.text.clone()))
                    .collect();
                log.recall(&snips);
            }

        snippets
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A stub memory that records how many times it was called and returns a
    /// fixed set of snippets, so we can assert the wrapper is a pass-through.
    struct StubMemory {
        calls: AtomicUsize,
        out: Vec<Snippet>,
    }

    impl Memory for StubMemory {
        fn recall(&self, _query: &str, _budget: TokenBudget) -> Vec<Snippet> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.out.clone()
        }
    }

    #[test]
    fn returns_inner_snippets_unchanged_and_calls_inner_once() {
        let out = vec![
            Snippet { source: "knowledge:a.md".into(), text: "hello".into() },
            Snippet { source: "diary".into(), text: "world!".into() },
        ];
        let mem = LoggingMemory::new(StubMemory { calls: AtomicUsize::new(0), out: out.clone() });

        let got = mem.recall("some\nquery", TokenBudget(256));

        assert_eq!(got, out, "wrapper must return the inner snippets unchanged");
        assert_eq!(mem.inner.calls.load(Ordering::SeqCst), 1, "inner recall called exactly once");
    }

    #[test]
    fn empty_recall_is_passed_through() {
        let mem = LoggingMemory::new(StubMemory { calls: AtomicUsize::new(0), out: vec![] });
        assert!(mem.recall("q", TokenBudget(0)).is_empty());
    }
}
