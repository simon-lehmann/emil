//! The embedding seam. The ONNX model is one impl (added under the `onnx`
//! feature in a later task); tests use a fake. Returns an empty vec on failure.

pub trait EmbedModel: Send + Sync {
    /// L2-normalized embedding of `text`; empty vec on any failure (degrade).
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Wraps the ort all-MiniLM-L6-v2 session to produce sentence embeddings.
///
/// WARNING (SP2-known): the ort `Session` SIGSEGVs if dropped at process exit on
/// aarch64. The CLI owner must `mem::forget` a handle rather than let it drop.
#[cfg(feature = "onnx")]
pub struct OnnxEmbedder {
    session: std::sync::Mutex<ort::session::Session>,
    tokenizer: tokenizers::Tokenizer,
    output_name: String,
}

#[cfg(feature = "onnx")]
impl OnnxEmbedder {
    pub fn load(cache_dir: &std::path::Path) -> Result<Self, String> {
        let session = crate::model::load_session(cache_dir)?;
        let tok_path = crate::model::tokenizer_path(cache_dir)?;
        let mut tokenizer = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| e.to_string())?;
        let trunc = tokenizers::TruncationParams { max_length: 256, ..Default::default() };
        tokenizer.with_truncation(Some(trunc)).map_err(|e| e.to_string())?;
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| "model has no outputs".to_string())?;
        Ok(Self { session: std::sync::Mutex::new(session), tokenizer, output_name })
    }
}

#[cfg(feature = "onnx")]
impl EmbedModel for OnnxEmbedder {
    fn embed(&self, text: &str) -> Vec<f32> {
        let enc = match self.tokenizer.encode(text, true) {
            Ok(e) => e,
            Err(_) => return vec![],
        };
        let ids: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
        let mask: Vec<i64> = enc.get_attention_mask().iter().map(|&i| i as i64).collect();
        let n = ids.len();
        if n == 0 {
            return vec![];
        }
        let types: Vec<i64> = vec![0; n];

        let ids_t = match ort::value::Tensor::<i64>::from_array((vec![1i64, n as i64], ids)) {
            Ok(t) => t,
            Err(_) => return vec![],
        };
        let mask_t = match ort::value::Tensor::<i64>::from_array((vec![1i64, n as i64], mask.clone())) {
            Ok(t) => t,
            Err(_) => return vec![],
        };
        let types_t = match ort::value::Tensor::<i64>::from_array((vec![1i64, n as i64], types)) {
            Ok(t) => t,
            Err(_) => return vec![],
        };

        let mut sess = self.session.lock().unwrap();
        let inputs = ort::inputs![
            "input_ids" => ids_t,
            "attention_mask" => mask_t,
            "token_type_ids" => types_t
        ];
        let outputs = match sess.run(inputs) {
            Ok(o) => o,
            Err(_) => return vec![],
        };
        let (shape, data) = match outputs[self.output_name.as_str()].try_extract_tensor::<f32>() {
            Ok(t) => t,
            Err(_) => return vec![],
        };
        // last_hidden_state: [1, n, h]
        if shape.len() != 3 {
            return vec![];
        }
        let h = shape[2] as usize;

        // mean-pool over tokens weighted by attention mask
        let mut sum = vec![0f32; h];
        let mut count = 0f32;
        for i in 0..n {
            if mask[i] == 0 {
                continue;
            }
            count += 1.0;
            for j in 0..h {
                sum[j] += data[i * h + j];
            }
        }
        if count == 0.0 {
            return vec![];
        }
        for x in sum.iter_mut() {
            *x /= count;
        }
        // L2 normalize
        let norm: f32 = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in sum.iter_mut() {
                *x /= norm;
            }
        }
        sum
    }
}

#[cfg(all(test, feature = "onnx"))]
mod spike {
    use super::*;
    #[test]
    #[ignore] // run: cargo test -p lc-rag --features onnx -- --ignored spike
    fn embeds_384d_normalized_on_pi() {
        let dir = std::env::temp_dir().join("lc-rag-spike");
        std::fs::create_dir_all(&dir).unwrap();
        let emb = OnnxEmbedder::load(&dir).expect("embedder should load on the Pi");
        let v = emb.embed("the rust borrow checker prevents data races");
        assert_eq!(v.len(), 384, "all-MiniLM-L6-v2 is 384-dim");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "embedding must be L2-normalized, got norm {norm}");
        std::mem::forget(emb); // avoid ort Session drop SIGSEGV on exit
    }
}
