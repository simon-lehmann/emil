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

use lc_core::{Memory, Snippet, TokenBudget};

/// Wraps a [`Memory`] and logs each recall (query preview, hit count, sources,
/// total recalled size) before handing the snippets back untouched.
pub struct LoggingMemory<M: Memory>(pub M);

impl<M: Memory> LoggingMemory<M> {
    pub fn new(inner: M) -> Self {
        Self(inner)
    }
}

impl<M: Memory> Memory for LoggingMemory<M> {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        let snippets = self.0.recall(query, budget);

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
        assert_eq!(mem.0.calls.load(Ordering::SeqCst), 1, "inner recall called exactly once");
    }

    #[test]
    fn empty_recall_is_passed_through() {
        let mem = LoggingMemory::new(StubMemory { calls: AtomicUsize::new(0), out: vec![] });
        assert!(mem.recall("q", TokenBudget(0)).is_empty());
    }
}
