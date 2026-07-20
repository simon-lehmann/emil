#![cfg(feature = "onnx")]
//! End-to-end recall against the REAL all-MiniLM-L6-v2 model (no fake embedder).
//! Run: cargo test -p lc-rag --features onnx -- --ignored

use lc_core::{Memory, TokenBudget};
use lc_rag::{md, OnnxEmbedder, RagMemory};
use std::sync::Arc;

#[test]
#[ignore]
fn real_embeddings_rank_the_relevant_memory_first() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("rust.md"),
        md::render("rust-ownership", "rust memory model",
                   "reference", "Rust's borrow checker enforces ownership and prevents data races at compile time."),
    ).unwrap();
    std::fs::write(
        dir.path().join("cooking.md"),
        md::render("risotto", "a cooking recipe",
                   "reference", "Toast arborio rice, deglaze with wine, then ladle warm stock while stirring."),
    ).unwrap();

    let model_dir = std::env::temp_dir().join("lc-rag-contract-model");
    std::fs::create_dir_all(&model_dir).unwrap();
    let embedder = Arc::new(OnnxEmbedder::load(&model_dir).expect("model loads on the Pi"));

    let rag = RagMemory::open(dir.path(), dir.path().join("cache.json"), embedder, 5, 2000);

    let hits = rag.recall("how does the rust borrow checker prevent data races", TokenBudget(2000));
    assert!(!hits.is_empty(), "expected at least one recalled memory");
    assert_eq!(hits[0].source, "rust-ownership", "the rust memory must rank above the recipe");

    std::mem::forget(rag); // avoid ort Session drop SIGSEGV on exit
}
