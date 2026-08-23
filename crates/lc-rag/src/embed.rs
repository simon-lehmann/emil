//! The embedding seam. Emil's stores are BM25-only; the ONNX embedder that
//! once implemented this (lehmann-code's `onnx` feature) never compiled here —
//! its deps were dropped in the vendor copy — so only the trait remains, with
//! fakes in the store tests.

pub trait EmbedModel: Send + Sync {
    /// L2-normalized embedding of `text`; empty vec on any failure (degrade).
    fn embed(&self, text: &str) -> Vec<f32>;
}
