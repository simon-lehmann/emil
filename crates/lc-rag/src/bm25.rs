//! A small, dependency-free BM25 ranker over an in-memory corpus.
//!
//! Hand-rolled (no search-engine crate) to keep lc-rag's footprint tiny and
//! serve a 9B's lexical needs — recipes, mob facts, progression. Documents are
//! added once at store-open (and, for the diary, appended live); scoring walks
//! the whole corpus per query, which is plenty fast for the low-thousands of
//! short chunks these stores hold. Scores are never negative, so a score of `0`
//! means "no query term occurs here" — the relevance floor callers rely on.

use std::collections::{HashMap, HashSet};

/// Split text into lowercase alphanumeric tokens (Unicode-aware).
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect()
}

struct Doc {
    len: usize,
    tf: HashMap<String, u32>,
}

/// An append-only BM25 index. Documents are identified by insertion order:
/// [`Bm25::scores`] returns one score per document in that same order.
pub struct Bm25 {
    k1: f32,
    b: f32,
    docs: Vec<Doc>,
    df: HashMap<String, usize>,
    total_len: usize,
}

impl Bm25 {
    /// A fresh index with standard BM25 parameters (`k1 = 1.5`, `b = 0.75`).
    pub fn new() -> Self {
        Bm25 { k1: 1.5, b: 0.75, docs: Vec::new(), df: HashMap::new(), total_len: 0 }
    }

    /// Index one document from its already-tokenized terms.
    pub fn add(&mut self, tokens: &[String]) {
        let mut tf: HashMap<String, u32> = HashMap::new();
        for t in tokens {
            *tf.entry(t.clone()).or_insert(0) += 1;
        }
        for term in tf.keys() {
            *self.df.entry(term.clone()).or_insert(0) += 1;
        }
        self.total_len += tokens.len();
        self.docs.push(Doc { len: tokens.len(), tf });
    }

    /// BM25 inverse-document-frequency. The `+ 1.0` (BM25+ smoothing) keeps the
    /// term positive even for words common across the corpus, so a matched term
    /// always lifts a document's score above the zero floor.
    fn idf(&self, term: &str) -> f32 {
        let n = self.docs.len() as f32;
        let df = *self.df.get(term).unwrap_or(&0) as f32;
        (((n - df + 0.5) / (df + 0.5)) + 1.0).ln()
    }

    /// Score every document against `query_tokens`, in document (insertion)
    /// order. A `0.0` score means no query term occurs in that document.
    pub fn scores(&self, query_tokens: &[String]) -> Vec<f32> {
        if self.docs.is_empty() {
            return vec![];
        }
        let avgdl = if self.total_len == 0 {
            1.0
        } else {
            self.total_len as f32 / self.docs.len() as f32
        };
        // Distinct query terms with their idf; repeats add no lexical signal.
        let mut seen = HashSet::new();
        let terms: Vec<(&String, f32)> = query_tokens
            .iter()
            .filter(|t| seen.insert((*t).clone()))
            .map(|t| (t, self.idf(t)))
            .collect();

        self.docs
            .iter()
            .map(|doc| {
                let mut score = 0.0f32;
                for (term, idf) in &terms {
                    if let Some(&raw) = doc.tf.get(*term) {
                        let f = raw as f32;
                        let denom =
                            f + self.k1 * (1.0 - self.b + self.b * doc.len as f32 / avgdl);
                        score += idf * (f * (self.k1 + 1.0)) / denom;
                    }
                }
                score
            })
            .collect()
    }
}

impl Default for Bm25 {
    fn default() -> Self {
        Bm25::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(text: &str) -> Vec<String> {
        tokenize(text)
    }

    #[test]
    fn tokenize_lowercases_and_splits_on_punctuation() {
        assert_eq!(tokenize("Furnace: 8 Cobblestone!"), vec!["furnace", "8", "cobblestone"]);
    }

    #[test]
    fn empty_index_scores_nothing() {
        let bm = Bm25::new();
        assert!(bm.scores(&doc("furnace")).is_empty());
    }

    #[test]
    fn a_matching_term_scores_above_zero_a_miss_scores_zero() {
        let mut bm = Bm25::new();
        bm.add(&doc("craft a furnace from cobblestone"));
        bm.add(&doc("brew a potion with blaze powder"));
        let s = bm.scores(&doc("furnace"));
        assert!(s[0] > 0.0, "document containing the term scores positive");
        assert_eq!(s[1], 0.0, "document missing every query term scores exactly zero");
    }

    #[test]
    fn rarer_terms_outrank_common_ones() {
        let mut bm = Bm25::new();
        // "the" appears everywhere; "netherite" appears once.
        bm.add(&doc("the the the netherite ingot"));
        bm.add(&doc("the the the the the the the the"));
        let s = bm.scores(&doc("the netherite"));
        assert!(s[0] > s[1], "the doc with the rare matched term wins");
    }
}
