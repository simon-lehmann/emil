#![cfg(feature = "onnx")]
use std::path::{Path, PathBuf};

const REPO: &str = "sentence-transformers/all-MiniLM-L6-v2";
const FILE_INT8: &str = "onnx/model_qint8_arm64.onnx";
const FILE_FP32: &str = "onnx/model.onnx";
const TOKENIZER: &str = "tokenizer.json";

/// Runtime location + one-time process-wide init live in lc-ort (shared with
/// lc-kompress): env override → exe-adjacent → cache (auto-download) → system.
pub use lc_ort::init_ort;

/// Pinned upstream revision (immutable commit) — see spec §4.6.
const REV: &str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";
/// sha256 of every artifact in the fallback chain. fetch is fail-closed: an
/// unpinned path or a mismatch is refused before the bytes ever reach ort.
const DIGESTS: &[(&str, &str)] = &[
    ("onnx/model_qint8_arm64.onnx", "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"),
    ("onnx/model.onnx",             "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    ("tokenizer.json",              "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
];

fn pinned_digest(repo_path: &str) -> Option<&'static str> {
    DIGESTS.iter().find(|(p, _)| *p == repo_path).map(|(_, d)| *d)
}

/// Hugging Face host — `HF_ENDPOINT` (the standard hf-hub override, useful for
/// mirrors and test servers) or the public hub.
fn hf_base() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

/// Resolve a repo file into `cache_dir`, downloading from a pinned revision on
/// miss. The shared downloader streams to disk with a stderr progress meter,
/// resumes/retries transient failures, sha256-verifies against the pinned
/// manifest, and renames into place atomically. A present cache file was
/// verified when written, so it is trusted as-is (re-hashing the model on every
/// startup is too costly — see the kompress `fetch` note). The network is the
/// integrity boundary we verify.
pub fn fetch(cache_dir: &Path, repo_path: &str) -> Result<PathBuf, String> {
    let digest = pinned_digest(repo_path)
        .ok_or_else(|| format!("refusing unpinned artifact: {repo_path}"))?;
    let local = cache_dir.join(repo_path.replace('/', "_"));
    let url = format!("{}/{REPO}/resolve/{REV}/{repo_path}", hf_base());
    let label = format!("memory embedder ({})", repo_path.rsplit('/').next().unwrap_or(repo_path));
    lc_ort::download::fetch_verified(&url, &local, digest, &label)?;
    Ok(local)
}

/// Download what `load_session`'s preferred path needs, with visible progress.
/// Call this BEFORE any stderr-silenced load so a first start shows what it is
/// doing. (The rare int8→fp32 session fallback may still fetch fp32 later.)
pub fn ensure_model(cache_dir: &Path) -> Result<(), String> {
    fetch(cache_dir, FILE_INT8)?;
    fetch(cache_dir, TOKENIZER)?;
    Ok(())
}

/// Load the embedder session, preferring arm64 int8, falling back to fp32.
pub fn load_session(cache_dir: &Path) -> Result<ort::session::Session, String> {
    init_ort()?;
    let try_one = |repo_path: &str| -> Result<ort::session::Session, String> {
        let path = fetch(cache_dir, repo_path)?;
        ort::session::Session::builder()
            .map_err(|e| e.to_string())?
            .commit_from_file(&path)
            .map_err(|e| e.to_string())
    };
    try_one(FILE_INT8).or_else(|int8_err| {
        eprintln!("[memory] int8 embedder failed ({int8_err}), falling back to fp32");
        try_one(FILE_FP32).map_err(|fp_err| format!("int8: {int8_err}; fp32: {fp_err}"))
    })
}

pub fn tokenizer_path(cache_dir: &Path) -> Result<PathBuf, String> {
    fetch(cache_dir, TOKENIZER)
}

#[cfg(test)]
mod integrity_tests {
    use super::*;

    #[test]
    fn fetch_refuses_unpinned_before_any_io() {
        let err = fetch(&std::env::temp_dir(), "onnx/not-pinned.onnx").unwrap_err();
        assert!(err.contains("unpinned"), "got: {err}");
    }

    #[test]
    fn all_fallback_artifacts_are_pinned() {
        assert!(pinned_digest(FILE_INT8).is_some());
        assert!(pinned_digest(FILE_FP32).is_some());
        assert!(pinned_digest(TOKENIZER).is_some());
    }
}
