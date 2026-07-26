use lc_core::{Memory, Snippet, TokenBudget};

mod bm25;
pub mod diary;
pub mod embed;
pub mod knowledge;
pub mod md;
pub mod store;
#[cfg(feature = "onnx")]
pub mod model;

pub use diary::{DiaryEntry, DiaryStore};
pub use embed::EmbedModel;
pub use knowledge::KnowledgeStore;
pub use store::RagMemory;
#[cfg(feature = "onnx")]
pub use embed::OnnxEmbedder;
#[cfg(feature = "onnx")]
pub use model::ensure_model;

/// Reads over both lexical stores under a single [`Memory`], so emil can hand
/// the agent one `Box<dyn Memory>`. The recall budget is split between them —
/// the knowledge corpus answers "how do I…" and the diary answers "what
/// happened" — and their snippets are concatenated (knowledge first). The
/// diary's write side is used directly via [`DiaryStore`] for the `remember`
/// tool; this combinator is read-only.
#[derive(Clone)]
pub struct CombinedMemory {
    pub knowledge: KnowledgeStore,
    pub diary: DiaryStore,
}

impl CombinedMemory {
    pub fn new(knowledge: KnowledgeStore, diary: DiaryStore) -> Self {
        CombinedMemory { knowledge, diary }
    }
}

impl Memory for CombinedMemory {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        let half = TokenBudget((budget.0 / 2).max(1));
        let mut out = self.knowledge.recall(query, half);
        out.extend(self.diary.recall(query, half));
        out
    }
}

/// SP1 no-op. Real local RAG engine lands in SP3.
#[derive(Debug, Default, Clone)]
pub struct NoopMemory;

impl Memory for NoopMemory {
    fn recall(&self, _query: &str, _budget: TokenBudget) -> Vec<Snippet> { vec![] }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn noop_recalls_nothing() {
        assert!(NoopMemory.recall("anything", TokenBudget(1000)).is_empty());
    }

    #[test]
    fn combined_memory_recalls_from_both_stores() {
        let kdir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/knowledge");
        let knowledge = KnowledgeStore::open(kdir, 5, 2000);
        let ddir = tempfile::tempdir().unwrap();
        let diary = DiaryStore::open(ddir.path().join("diary.jsonl"), 5, 2000);
        diary.append("I already built a furnace back at my first base", vec![]);

        let combined = CombinedMemory::new(knowledge, diary);
        let snips = combined.recall("how do I make a furnace", TokenBudget(2000));
        // A knowledge chunk (file#heading source) and the diary entry (diary:ts).
        assert!(snips.iter().any(|s| s.source.contains(".md#")), "want a knowledge hit");
        assert!(snips.iter().any(|s| s.source.starts_with("memory:")), "want a memory hit");
    }
}
