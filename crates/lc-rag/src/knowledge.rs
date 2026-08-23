//! Read-only knowledge retrieval over a directory of markdown fact sheets.
//!
//! Each `.md` file is a fact sheet split into chunks on its section headings
//! (a chunk's id is `file.md#Heading`), and recall is lexical BM25 over those
//! chunks with a hard relevance floor: a query that matches nothing returns
//! nothing, because feeding a 9B unrelated chunks is worse than feeding it none.
//! Sheets in the corpus are not consistent about heading depth — most use
//! `### ` sub-headings under a single `# Title`, some use `## ` for every
//! section — so each file is scanned for the heading level it actually uses;
//! see [`heading_marker`]. Unlike [`crate::RagMemory`] this needs no
//! embeddings, no cache and no GPU — it is pure `std` and cheap to open.

use crate::bm25::{self, Bm25};
use lc_core::{Memory, Snippet, TokenBudget};
use std::cmp::Ordering;
use std::path::PathBuf;
use std::sync::Arc;

/// One retrievable section of a fact sheet.
struct Chunk {
    /// Stable id, `file.md#Heading`, surfaced as the snippet's `source`.
    source: String,
    /// The section verbatim (heading line + body) — what we hand back to recall.
    text: String,
}

struct Inner {
    chunks: Vec<Chunk>,
    index: Bm25,
    top_k: usize,
    recall_budget: usize,
}

/// Cheap, cloneable handle to the knowledge corpus (one `Arc<Inner>`).
#[derive(Clone)]
pub struct KnowledgeStore(Arc<Inner>);

/// Detect the section-heading marker a fact sheet actually uses: the
/// shallowest of `## ` / `### ` that appears anywhere in the file. Most
/// sheets use `### ` sub-headings under a single `# Title`; some use `## `
/// for every section instead — guessing wrong (always splitting on `### `)
/// silently indexes such a sheet to zero chunks. Returns `None` if neither
/// marker appears at all.
fn heading_marker(content: &str) -> Option<&'static str> {
    let mut saw_h3 = false;
    for line in content.lines() {
        if line.starts_with("## ") {
            // "### " does not also start with "## " (its third byte is '#',
            // not ' '), so this only matches true level-2 headings — and
            // level 2 is shallower than any "### " elsewhere, so it wins
            // outright regardless of scan order.
            return Some("## ");
        }
        if line.starts_with("### ") {
            saw_h3 = true;
        }
    }
    saw_h3.then_some("### ")
}

/// Split a fact sheet into `(heading, section-text)` pairs on the heading
/// marker [`heading_marker`] detects for this file. Content before the first
/// section heading (the `# Title` and any intro prose) is not a chunk on its
/// own — the file name already carries the topic into the index — so it is
/// skipped. Sections whose body is empty are dropped.
///
/// A sheet with neither `## ` nor `### ` anywhere still must not silently
/// disappear from the index: the whole trimmed file becomes a single chunk
/// with an empty heading in that case. Zero silent drops is the invariant —
/// one oversized chunk beats a sheet recall can never reach.
fn split_sections(content: &str) -> Vec<(String, String)> {
    let Some(marker) = heading_marker(content) else {
        let text = content.trim().to_string();
        return if text.is_empty() { Vec::new() } else { vec![(String::new(), text)] };
    };

    let mut out = Vec::new();
    let mut heading = String::new();
    let mut buf: Vec<&str> = Vec::new();
    let mut started = false;

    let flush = |out: &mut Vec<(String, String)>, heading: &str, buf: &[&str]| {
        let text = buf.join("\n").trim().to_string();
        if !text.is_empty() {
            out.push((heading.to_string(), text));
        }
    };

    for line in content.lines() {
        if let Some(h) = line.strip_prefix(marker) {
            if started {
                flush(&mut out, &heading, &buf);
            }
            heading = h.trim().to_string();
            buf.clear();
            buf.push(line);
            started = true;
        } else if started {
            buf.push(line);
        }
    }
    if started {
        flush(&mut out, &heading, &buf);
    }
    out
}

impl KnowledgeStore {
    /// Scan `dir` for `*.md` fact sheets, chunk each on its detected section
    /// headings (see [`heading_marker`]), and build the BM25 index once. Files
    /// are read in sorted order for determinism; unreadable files are skipped.
    /// A missing directory yields an empty (always-recalls-nothing) store
    /// rather than an error.
    pub fn open(dir: impl Into<PathBuf>, top_k: usize, recall_budget: usize) -> KnowledgeStore {
        let dir = dir.into();
        let mut chunks = Vec::new();
        let mut index = Bm25::new();

        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            paths.sort();
            for path in paths {
                if path.extension().and_then(|e| e.to_str()) != Some("md") {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&path) else { continue };
                let content = String::from_utf8_lossy(&bytes);
                let file_name =
                    path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                for (heading, text) in split_sections(&content) {
                    // Index the file-name words alongside the section so a query
                    // like "furnace" hits the "stone-coal-smelting" sheet even
                    // where the section body omits the word; the file name is
                    // *not* returned, only the section text.
                    let mut tokens = bm25::tokenize(stem);
                    tokens.extend(bm25::tokenize(&heading));
                    tokens.extend(bm25::tokenize(&text));
                    index.add(&tokens);
                    chunks.push(Chunk { source: format!("{file_name}#{heading}"), text });
                }
            }
        }

        KnowledgeStore(Arc::new(Inner { chunks, index, top_k, recall_budget }))
    }

    /// Number of indexed chunks (test/introspection helper).
    pub fn len(&self) -> usize {
        self.0.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.chunks.is_empty()
    }
}

impl Memory for KnowledgeStore {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet> {
        // Cut corpus-majority terms from the query before scoring. BM25+
        // smoothing keeps every matched term positive, so glue tokens ("a",
        // "and", "craft") carried off-stage chunks over the zero floor on
        // every turn — the floor filtered nothing, and top_k came back full
        // regardless of relevance (live 2026-08-10: the Eye of Ender sheet in
        // 22% of recalls during a wooden-tools run). A term in more than half
        // the chunks of THIS corpus separates nothing here; with only the
        // discriminating tokens scoring, a query about nothing in the corpus
        // is once again a query that recalls nothing.
        let qt: Vec<String> = bm25::tokenize(query)
            .into_iter()
            .filter(|t| !self.0.index.is_majority_term(t))
            .collect();
        if qt.is_empty() {
            return vec![];
        }
        let scores = self.0.index.scores(&qt);
        // Relevance floor: drop every chunk that matched no query term. Returning
        // nothing beats returning noise into the model's context.
        let mut ranked: Vec<(f32, usize)> = scores
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.0)
            .map(|(i, s)| (s, i))
            .collect();
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1))
        });

        // Greedy take up to top_k while a chars/4 token estimate stays under the
        // budget; mirrors RagMemory so at least one snippet always comes back —
        // but never whole if it alone busts the budget (an 11KB sheet section
        // was reaching the prompt intact every turn round).
        let cap = budget.0.min(self.0.recall_budget);
        let mut used = 0usize;
        let mut out = Vec::new();
        for (_score, i) in ranked.into_iter().take(self.0.top_k) {
            let c = &self.0.chunks[i];
            let est = c.text.chars().count() / 4;
            if used + est > cap {
                if out.is_empty() {
                    let max_chars = cap.saturating_sub(used).saturating_mul(4);
                    let text: String = c.text.chars().take(max_chars).collect();
                    out.push(Snippet { source: c.source.clone(), text });
                }
                break;
            }
            used += est;
            out.push(Snippet { source: c.source.clone(), text: c.text.clone() });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The read-only fact-sheet fixtures (real files copied from emil's corpus).
    fn fixtures() -> KnowledgeStore {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/knowledge");
        KnowledgeStore::open(dir, 5, 2000)
    }

    #[test]
    fn splits_a_fact_sheet_on_sub_headings() {
        let content = "# Title\n\nintro prose\n\n### Alpha\n- fact a\n\n### Beta\n- fact b\n";
        let secs = split_sections(content);
        assert_eq!(secs.len(), 2, "the # Title / intro preamble is not a chunk");
        assert_eq!(secs[0].0, "Alpha");
        assert!(secs[0].1.starts_with("### Alpha"));
        assert_eq!(secs[1].0, "Beta");
    }

    #[test]
    fn splits_a_fact_sheet_that_uses_h2_sections_instead_of_h3() {
        // Some real sheets (e.g. the ender-pearls fixture below) use `## ` for
        // every section instead of `### `. Splitting on a hardcoded `### `
        // would find zero headings and silently drop the whole sheet.
        let content = "# Title\n\nintro prose\n\n## Alpha\n- fact a\n\n## Beta\n- fact b\n";
        let secs = split_sections(content);
        assert_eq!(secs.len(), 2, "the # Title / intro preamble is not a chunk");
        assert_eq!(secs[0].0, "Alpha");
        assert!(secs[0].1.starts_with("## Alpha"));
        assert_eq!(secs[1].0, "Beta");
    }

    #[test]
    fn heading_marker_prefers_h2_over_h3_when_both_appear() {
        // "### " does not itself match a "## " prefix check, so a file mixing
        // both levels must split on the shallower "## " (a "### " line then
        // just becomes body text inside its enclosing "## " section).
        let content = "# Title\n\n## Alpha\nintro\n\n### nested\nmore\n\n## Beta\nbody\n";
        assert_eq!(heading_marker(content), Some("## "));
        let secs = split_sections(content);
        assert_eq!(secs.len(), 2);
        assert_eq!(secs[0].0, "Alpha");
        assert!(secs[0].1.contains("### nested"), "the h3 line is body text, not a new chunk");
    }

    #[test]
    fn a_sheet_with_no_section_headings_indexes_as_one_whole_file_chunk() {
        // Guard against the silent-zero-chunks failure mode: a sheet using
        // neither `## ` nor `### ` must still surface as a chunk, not vanish.
        let content = "# Title\n\nJust prose, no sub-headings anywhere in this file.\n";
        let secs = split_sections(content);
        assert_eq!(secs.len(), 1, "zero silent drops: a headingless file is one chunk, not none");
        assert_eq!(secs[0].0, "", "no heading text available for a headingless whole-file chunk");
        assert!(secs[0].1.contains("Just prose"));
    }

    #[test]
    fn an_empty_file_yields_no_chunks() {
        assert!(split_sections("").is_empty());
        assert!(split_sections("   \n\n  ").is_empty());
    }

    #[test]
    fn how_do_i_make_a_furnace_surfaces_the_furnace_chunk() {
        let ks = fixtures();
        let snips = ks.recall("how do I make a furnace", TokenBudget(2000));
        assert!(!snips.is_empty(), "a real query must recall something");
        assert!(
            snips[0].source.contains("stone-coal-smelting-torches.md"),
            "top hit came from the wrong sheet: {}",
            snips[0].source
        );
        // The section carrying the actual furnace recipe must be among the hits,
        // and it must carry the cobblestone crafting layout.
        let recipe = snips
            .iter()
            .find(|s| s.source.contains("Furnace Crafting"))
            .expect("the furnace-crafting section should be recalled");
        assert!(
            recipe.text.to_lowercase().contains("cobblestone"),
            "furnace section should carry the crafting recipe"
        );
    }

    #[test]
    fn a_query_of_only_corpus_glue_words_recalls_nothing() {
        // Four sheets that all share "craft a" but each carry one rare term.
        let dir = tempfile::tempdir().unwrap();
        for (name, rare) in [
            ("wood.md", "pickaxe"),
            ("stone.md", "furnace"),
            ("ender.md", "blaze"),
            ("brew.md", "potion"),
        ] {
            std::fs::write(
                dir.path().join(name),
                format!("# T\n\n### S\nhow to craft a {rare} today\n"),
            )
            .unwrap();
        }
        let ks = KnowledgeStore::open(dir.path(), 5, 2000);
        assert_eq!(ks.len(), 4);
        // Majority-only query: every chunk matches "craft a", none may return.
        assert!(
            ks.recall("craft a", TokenBudget(2000)).is_empty(),
            "glue-word query must stay under the floor"
        );
        // A discriminating term still recalls its chunk.
        let snips = ks.recall("craft a furnace", TokenBudget(2000));
        assert_eq!(snips.len(), 1, "only the discriminating match returns");
        assert!(snips[0].source.starts_with("stone.md"));
    }

    #[test]
    fn nonsense_query_surfaces_nothing() {
        let ks = fixtures();
        assert!(!ks.is_empty(), "fixtures must actually load");
        let snips = ks.recall("quantum blockchain helicopter jazz", TokenBudget(2000));
        assert!(snips.is_empty(), "off-corpus query must return no chunks, not noise");
    }

    #[test]
    fn empty_query_recalls_nothing() {
        assert!(fixtures().recall("   ", TokenBudget(2000)).is_empty());
    }

    #[test]
    fn missing_directory_is_empty_not_fatal() {
        let ks = KnowledgeStore::open("/no/such/knowledge/dir", 5, 2000);
        assert!(ks.is_empty());
        assert!(ks.recall("furnace", TokenBudget(2000)).is_empty());
    }

    #[test]
    fn budget_caps_the_number_of_snippets() {
        let ks = fixtures();
        // A tiny budget (~40 chars) can only fit the single best section.
        let snips = ks.recall("furnace smelting iron pickaxe torch", TokenBudget(10));
        assert_eq!(snips.len(), 1, "budget must clamp recall to one section");
    }

    #[test]
    fn h2_sectioned_sheet_is_indexed_and_retrievable() {
        // ender-pearls-endermen-piglin-barter.md uses `## ` for every section
        // (mirroring the real emil corpus sheet); before this fix that meant
        // zero chunks and the whole sheet silently vanished from recall.
        let ks = fixtures();
        let snips = ks.recall(
            "how do piglins barter for ender pearls with gold ingots",
            TokenBudget(2000),
        );
        assert!(!snips.is_empty(), "the h2-sectioned sheet must be indexed, not dropped");
        assert!(
            snips[0].source.contains("ender-pearls-endermen-piglin-barter.md"),
            "top hit came from the wrong sheet: {}",
            snips[0].source
        );
        let barter = snips
            .iter()
            .find(|s| s.source.contains("Piglin bartering mechanics"))
            .expect("the piglin-bartering section should be recalled");
        assert!(barter.text.to_lowercase().contains("gold ingot"));

        // A second section from the same sheet must also be independently
        // retrievable — confirming it split into multiple chunks, not one.
        let drops = ks.recall("enderman looting pearl drop chance", TokenBudget(2000));
        let rates = drops
            .iter()
            .find(|s| s.source.contains("Enderman ender pearl drop rates"))
            .expect("the drop-rates section should be recalled");
        assert!(rates.text.contains("Looting"));
    }

    #[test]
    fn a_headingless_sheet_on_disk_still_indexes_as_one_chunk() {
        // Same guard as `a_sheet_with_no_section_headings_indexes_as_one_whole_file_chunk`
        // but exercised through the real open()/recall() path, so a future
        // regression that reintroduces a hardcoded "### " split would fail
        // here even if the unit-level split_sections test were missed.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("no-headings.md"),
            "# Campfire Cooking\n\nCampfires slow-cook food without consuming a furnace slot, \
             and never burn the food to nothing the way a furnace can.\n",
        )
        .unwrap();
        let ks = KnowledgeStore::open(dir.path(), 5, 2000);
        assert_eq!(ks.len(), 1, "a headingless file must index as one chunk, not zero");
        let snips = ks.recall("campfire cooking food", TokenBudget(2000));
        assert_eq!(snips.len(), 1);
        assert!(snips[0].source.starts_with("no-headings.md#"));
        assert!(snips[0].text.contains("Campfires slow-cook"));
    }
}
