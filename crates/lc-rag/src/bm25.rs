//! A small, dependency-free BM25 ranker over an in-memory corpus.
//!
//! Hand-rolled (no search-engine crate) to keep lc-rag's footprint tiny and
//! serve a 9B's lexical needs — recipes, mob facts, progression. Documents are
//! added once at store-open (and, for the diary, appended live); scoring walks
//! the whole corpus per query, which is plenty fast for the low-thousands of
//! short chunks these stores hold. Scores are never negative, so a score of `0`
//! means "no query term occurs here" — the relevance floor callers rely on.

use std::collections::{HashMap, HashSet};

/// Split text into lowercase alphanumeric tokens (Unicode-aware), breaking
/// CamelCase compounds into their words. The observation renders item names
/// as single compounds (`WoodenPickaxe`, `CraftingTable`) while the knowledge
/// sheets write prose ("wooden pickaxe", "crafting table") — without the
/// split, the highest-signal identity tokens in a recall query matched
/// nothing, and ranking fell to the generic vocabulary every chunk shares.
/// Both indexing and querying go through this one function, so the two sides
/// can never disagree about token shape.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        // A word boundary inside a compound: an uppercase letter directly
        // after a lowercase letter or digit ("BirchPlanks" → birch, planks;
        // "SE1" stays whole).
        let mut start = 0;
        let mut prev: Option<char> = None;
        for (i, c) in word.char_indices() {
            if c.is_uppercase()
                && prev.is_some_and(|p| p.is_lowercase() || p.is_numeric())
            {
                out.push(word[start..i].to_lowercase());
                start = i;
            }
            prev = Some(c);
        }
        out.push(word[start..].to_lowercase());
    }
    out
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
    /// always lifts a document's score above the zero floor. Callers that need
    /// a harder floor cut such terms from the *query* via
    /// [`Bm25::is_majority_term`] instead of bending the scoring: the diary
    /// depends on theme-common terms staying positive (fifty "chopping wood"
    /// days must still answer a wood query), the knowledge store does not.
    fn idf(&self, term: &str) -> f32 {
        let n = self.docs.len() as f32;
        let df = *self.df.get(term).unwrap_or(&0) as f32;
        (((n - df + 0.5) / (df + 0.5)) + 1.0).ln()
    }

    /// Corpus-adaptive stopword test: does `term` occur in more than half the
    /// indexed documents? Such a term separates nothing in THIS corpus —
    /// whatever it would separate in general English — so a caller wanting
    /// "recall nothing rather than noise" drops it from the query before
    /// scoring. The `df >= 2` guard keeps single-document corpora recallable:
    /// there `df == n` is the only value a matched term can take, not
    /// evidence the term is filler.
    pub fn is_majority_term(&self, term: &str) -> bool {
        let df = *self.df.get(term).unwrap_or(&0);
        df >= 2 && df * 2 > self.docs.len()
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
    fn tokenize_splits_camelcase_item_names_into_words() {
        // Obs item compounds must meet sheet prose on equal tokens.
        assert_eq!(tokenize("WoodenPickaxe"), vec!["wooden", "pickaxe"]);
        assert_eq!(tokenize("CraftingTable at (-42,70,-33)"),
                   vec!["crafting", "table", "at", "42", "70", "33"]);
        // No boundary inside an all-caps run or a plain word.
        assert_eq!(tokenize("BirchBoat SE1"), vec!["birch", "boat", "se1"]);
        assert_eq!(tokenize("cobblestone"), vec!["cobblestone"]);
    }

    #[test]
    fn majority_terms_are_flagged_but_still_score() {
        let mut bm = Bm25::new();
        bm.add(&doc("craft a wooden pickaxe"));
        bm.add(&doc("craft a stone axe"));
        bm.add(&doc("craft a furnace"));
        bm.add(&doc("brew a potion"));
        // "craft" (3/4 docs) and "a" (4/4) are majority terms; "furnace" is not.
        assert!(bm.is_majority_term("craft"));
        assert!(bm.is_majority_term("a"));
        assert!(!bm.is_majority_term("furnace"));
        assert!(!bm.is_majority_term("absent"), "an unseen term is not majority");
        // Scoring itself stays smoothed-positive — the flag is advisory, for
        // callers that cut such terms from the query (the knowledge store).
        let s = bm.scores(&doc("craft"));
        assert!(s[0] > 0.0 && s[2] > 0.0);
    }

    #[test]
    fn a_single_document_corpus_has_no_majority_terms() {
        // df == n is unavoidable at n == 1; the stopword test must not fire.
        let mut bm = Bm25::new();
        bm.add(&doc("campfires slow-cook food"));
        assert!(!bm.is_majority_term("food"));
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
