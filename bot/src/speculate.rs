//! Speculative pre-validation of tool-call mentions in the reasoning stream.
//!
//! While the model is still thinking, its reasoning usually names the action it
//! is about to take ("I should craft a WoodenPickaxe"). This module recognizes
//! those mentions, statically validates the item/block names through the same
//! resolver the tools use, and hands them to the sink so it can measure how
//! much earlier the intent was visible than the actual tool call (the headroom
//! acting-from-reasoning would buy) and how often reasoning mentions match the
//! committed call. Telemetry only — nothing executes from reasoning; the one
//! side effect is warming the registry name caches.
//!
//! Conservative by construction: tool names match only on exact word-boundary
//! occurrences; nearby name tokens are fuzzy-resolved only when they look like
//! identifiers (quoted, PascalCase, or snake_case) and exact-resolved otherwise.

use std::collections::HashSet;
use std::time::Instant;

use azalea::registry::builtin::{BlockKind, ItemKind};

use crate::skills::{canon, resolve_name, NameHit, Named};

/// Tools whose primary argument is an item/block name, with `true` marking the
/// one that resolves against the block registry. Mirrors `skills::all` — a tool
/// rename must be reflected here (cheap: the recognizer just goes quiet).
const NAME_TOOLS: &[(&str, bool)] = &[
    // `hit` takes a REFERENCE, not a kind, so there is no name to resolve for
    // it any more — that is the point of the controls surface. What remains is
    // the tools that genuinely name an item.
    ("use", false),
    ("craft", false),
    ("smelt", false),
    ("drop", false),
    ("equip", false),
    ("transfer", false),
];

/// Chars of context inspected on each side of a tool-name mention.
const CONTEXT: usize = 80;
/// Cap on recorded mentions per round — bounds episode-log noise.
const MAX_MENTIONS: usize = 16;

/// English words that survive the length filter and sit near tool mentions all
/// the time; without this list they'd fuzzy-resolve into junk mentions
/// ("Mine" → Vine). Lowercase forms; matched case-insensitively.
const STOPWORDS: &[&str] = &[
    "mine", "block", "blocks", "item", "items", "craft", "place", "drop", "equip",
    "some", "with", "then", "first", "next", "need", "needs", "should", "could",
    "would", "will", "have", "that", "this", "them", "from", "into", "more",
    "another", "nearby", "there", "here", "before", "after", "make", "take",
];

/// One recognized mention: the tool it sits next to, the raw name token, what
/// the resolver made of it, and when it appeared in the stream.
pub struct Mention {
    pub tool: &'static str,
    pub raw: String,
    pub resolved: Option<String>,
    pub at: Instant,
}

#[derive(Default)]
pub struct Recognizer {
    buf: String,
    seen: HashSet<(String, String)>,
    mentions: Vec<Mention>,
}

impl Recognizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one reasoning fragment; rescans the accumulated round buffer
    /// (a few KB at most — the whole-buffer rescan is simpler than offset
    /// bookkeeping and `seen` dedups repeats).
    pub fn push_delta(&mut self, d: &str) {
        self.buf.push_str(d);
        self.scan();
    }

    /// Drain recognized mentions WITHOUT resetting the round (buffer and dedup
    /// state stay) — used when a tool call starts mid-stream and current-round
    /// mentions must become matchable immediately.
    pub fn drain_mentions(&mut self) -> Vec<Mention> {
        std::mem::take(&mut self.mentions)
    }

    /// End of a reasoning round: drain the mentions and reset the text buffer.
    /// `seen` deliberately persists — the recognizer lives for one turn, and a
    /// mention repeated across rounds is the same intent, not a new signal
    /// (per-round dedup produced 5x duplicate rows in the first live smoke).
    pub fn take_round(&mut self) -> Vec<Mention> {
        self.buf.clear();
        std::mem::take(&mut self.mentions)
    }

    fn scan(&mut self) {
        if self.seen.len() >= MAX_MENTIONS {
            return;
        }
        let mut found: Vec<(&'static str, bool, String)> = Vec::new();
        for &(tool, is_block) in NAME_TOOLS {
            for (pos, _) in self.buf.match_indices(tool) {
                if !word_bounded(&self.buf, pos, tool.len()) {
                    continue;
                }
                let window = context_window(&self.buf, pos, tool.len());
                for (token, ident_like) in candidate_tokens(window) {
                    found.push((tool, is_block, token.to_string()));
                    let _ = ident_like; // classification applied at resolve time below
                }
            }
        }
        for (tool, is_block, token) in found {
            if self.seen.len() >= MAX_MENTIONS {
                break;
            }
            // A tool name is never an item/block candidate (reasoning that
            // mentions two tools otherwise cross-records them as arguments).
            if NAME_TOOLS.iter().any(|&(t, _)| t == token) {
                continue;
            }
            let key = (tool.to_string(), canon(&token));
            if self.seen.contains(&key) {
                continue;
            }
            let ident_like = looks_like_identifier(&token);
            let resolved = if is_block {
                resolve_token::<BlockKind>(&token, ident_like)
            } else {
                resolve_token::<ItemKind>(&token, ident_like)
            };
            let Some(resolved) = resolved else { continue };
            self.seen.insert(key);
            self.mentions.push(Mention { tool, raw: token, resolved: Some(resolved), at: Instant::now() });
        }
    }
}

/// `Some(canonical)` records a mention; `None` skips the token. Only tokens
/// that actually RESOLVE are recorded — the first live smoke showed that
/// keeping failed identifier-looking tokens buries the signal in sentence-case
/// English ("Actually", player names). Identifier-looking tokens get the full
/// repair pipeline; bare lowercase words are only accepted on an exact parse,
/// so common English never fuzzy-matches.
fn resolve_token<K: Named>(token: &str, ident_like: bool) -> Option<String> {
    if ident_like {
        match resolve_name::<K>(token) {
            NameHit::Kind(k, _) => Some(format!("{k:?}")),
            NameHit::DidYouMean(_) | NameHit::Miss => None,
        }
    } else {
        K::parse(&canon(token)).map(|k| format!("{k:?}"))
    }
}

fn looks_like_identifier(token: &str) -> bool {
    token.contains('_') || token.chars().skip(1).any(|c| c.is_ascii_uppercase())
        || (token.starts_with(|c: char| c.is_ascii_uppercase()) && token.len() >= 4)
}

fn word_bounded(buf: &str, pos: usize, len: usize) -> bool {
    let before = buf[..pos].chars().next_back();
    let after = buf[pos + len..].chars().next();
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    !before.is_some_and(is_word) && !after.is_some_and(is_word)
}

/// ±CONTEXT chars around the mention, clamped to char boundaries.
fn context_window(buf: &str, pos: usize, len: usize) -> &str {
    let mut start = pos.saturating_sub(CONTEXT);
    while !buf.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (pos + len + CONTEXT).min(buf.len());
    while !buf.is_char_boundary(end) {
        end += 1;
    }
    &buf[start..end]
}

/// Name-candidate tokens in a window: quoted spans first (highest signal),
/// then bare words of ≥4 chars that aren't stopwords. The bool is the
/// quoted/identifier hint (quoted always counts as identifier-like).
fn candidate_tokens(window: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let bytes = window.as_bytes();
    let mut i = 0;
    // Quoted spans: '…' "…" `…` — a quote char OPENS a span only at a word
    // boundary. Word-internal apostrophes are English contractions ("I'll",
    // "Let's"), and treating them as openers paired across sentences into
    // junk spans like "ll craft a Stick. Let" (A19).
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'`' {
            // Only slice once we know byte `i` holds a quote. The quotes are
            // ASCII and no UTF-8 continuation byte is < 0x80, so a quote byte
            // can never sit inside a multibyte char — `i` is a char boundary
            // here, and `window[..i]` cannot panic. Computing this one line
            // earlier, before the check, panicked on any window containing a
            // multibyte char: an em dash killed the brain task and froze the
            // real-server run for eight hours (2026-07-27).
            let word_internal =
                window[..i].chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric());
            if !word_internal {
                if let Some(rel) = window[i + 1..].find(b as char) {
                    let inner = &window[i + 1..i + 1 + rel];
                    if (1..=48).contains(&inner.len()) && !inner.contains('\n') {
                        out.push((inner.to_string(), true));
                    }
                    i += rel + 2;
                    continue;
                }
            }
        }
        i += 1;
    }
    // Bare words.
    for word in window.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if word.len() < 4 || word.len() > 40 {
            continue;
        }
        if STOPWORDS.contains(&word.to_ascii_lowercase().as_str()) {
            continue;
        }
        out.push((word.to_string(), looks_like_identifier(word)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mentions_of(text: &str) -> Vec<(String, String, Option<String>)> {
        let mut r = Recognizer::new();
        r.push_delta(text);
        r.take_round()
            .into_iter()
            .map(|m| (m.tool.to_string(), m.raw, m.resolved))
            .collect()
    }

    #[test]
    fn multibyte_chars_do_not_panic() {
        // The em dash is 3 bytes, and the scanner walks bytes. Slicing at a
        // byte offset inside it panicked the brain task and froze the real-server run
        // (2026-07-27). Emil writes em dashes constantly; so does the harness.
        for text in [
            "I'm trapped — no pickaxe — and I should craft a WoodenPickaxe",
            "—",
            "'—'",
            "craft a Stick — then equip 'OakLog' — ok",
            "naïve café… 東 — equip the 'Torch'",
        ] {
            let _ = candidate_tokens(text);
            let _ = mentions_of(text);
        }
    }

    #[test]
    fn recognizes_craft_and_use_mentions_with_names() {
        let ms = mentions_of(
            "I should craft a WoodenPickaxe, but first equip the 'OakLog' I picked up.",
        );
        assert!(
            ms.iter().any(|(t, _, r)| t == "craft" && r.as_deref() == Some("WoodenPickaxe")),
            "craft mention missing: {ms:?}"
        );
        assert!(
            ms.iter().any(|(t, _, r)| t == "equip" && r.as_deref() == Some("OakLog")),
            "equip mention missing: {ms:?}"
        );
    }

    /// `hit` is deliberately absent from NAME_TOOLS: it takes a reference
    /// (`#3` or coordinates), never an item name, so there is no
    /// name near it to resolve. A recognizer that guessed one would be
    /// inventing the kind argument the controls surface removed.
    #[test]
    fn hit_mentions_carry_no_name_to_resolve() {
        let ms = mentions_of("next I'll hit the Cobblstone vein for a furnace");
        assert!(!ms.iter().any(|(t, _, _)| t == "hit"), "hit should not be recognized: {ms:?}");
    }

    #[test]
    fn typo_near_tool_mention_resolves_via_repair() {
        let ms = mentions_of("next I'll craft a few Cobblstone walls for the base");
        assert!(
            ms.iter().any(|(t, _, r)| t == "craft" && r.as_deref() == Some("Cobblestone")),
            "typo'd mention should resolve via Edit1: {ms:?}"
        );
    }

    #[test]
    fn apostrophes_inside_words_never_open_quoted_spans() {
        // A19: "I'll … Let's" — two word-internal apostrophes — paired into a
        // junk quoted span ("ll craft a Stick. Let"). Quoted spans are the
        // only multi-word candidates, so no candidate may contain a space.
        let toks = candidate_tokens("I'll craft a Stick. Let's go");
        assert!(
            toks.iter().all(|(t, _)| !t.contains(' ')),
            "quoted-span junk from apostrophes: {toks:?}"
        );
        // real quotes at word boundaries still work
        let toks = candidate_tokens("equip the 'OakLog' now");
        assert!(toks.iter().any(|(t, quoted)| t == "OakLog" && *quoted), "{toks:?}");
    }

    #[test]
    fn tool_name_inside_longer_word_is_ignored() {
        let ms = mentions_of("the witchcraft_blocked area has Stone");
        assert!(ms.is_empty(), "no word-bounded tool name here: {ms:?}");
    }

    #[test]
    fn bare_english_words_do_not_fuzzy_resolve() {
        let ms = mentions_of("I could craft something useful maybe later");
        // "something"/"useful"/"maybe"/"later" must not fuzzy into item names;
        // failed identifier-looking tokens may appear with resolved=None, but
        // no bare word may carry a resolution it doesn't exactly parse to.
        assert!(
            ms.iter().all(|(_, raw, r)| r.is_none() || looks_like_identifier(raw)
                || ItemKind::parse(&canon(raw)).is_some()),
            "bare word fuzzy-resolved: {ms:?}"
        );
    }

    #[test]
    fn dedups_repeated_mentions_within_a_round() {
        let mut r = Recognizer::new();
        r.push_delta("craft a Stick. ");
        r.push_delta("yes, craft a Stick now.");
        let sticks = r
            .take_round()
            .into_iter()
            .filter(|m| m.tool == "craft" && m.resolved.as_deref() == Some("Stick"))
            .count();
        assert_eq!(sticks, 1);
    }

    #[test]
    fn dedup_persists_across_rounds_within_a_turn() {
        let mut r = Recognizer::new();
        r.push_delta("craft a Stick");
        assert!(!r.take_round().is_empty());
        assert!(r.take_round().is_empty());
        r.push_delta("craft a Stick");
        assert!(
            r.take_round().is_empty(),
            "a repeated mention across rounds is the same intent, not a new row"
        );
        r.push_delta("craft a Torch");
        assert!(!r.take_round().is_empty(), "new names still recognized");
    }

    #[test]
    fn tool_names_are_not_item_candidates() {
        let ms = mentions_of("I'll craft first, then drop_item the result");
        assert!(
            ms.iter().all(|(_, raw, _)| raw != "drop_item" && raw != "craft"),
            "tool name recorded as an item candidate: {ms:?}"
        );
    }

    #[test]
    fn unresolvable_tokens_are_not_recorded() {
        let ms = mentions_of("Actually, Tester wants me to craft something for Emil");
        assert!(
            ms.iter().all(|(_, _, r)| r.is_some()),
            "failed-resolution mention recorded: {ms:?}"
        );
    }
}
