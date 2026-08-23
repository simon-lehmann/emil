use async_trait::async_trait;
use futures::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::pin::Pin;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role { System, User, Assistant, Tool }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<Call>,
    /// Set on Role::Tool messages — the id of the Call this answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(s: impl Into<String>) -> Self { Self::new(Role::System, s) }
    pub fn user(s: impl Into<String>) -> Self { Self::new(Role::User, s) }
    pub fn assistant(s: impl Into<String>) -> Self { Self::new(Role::Assistant, s) }
    fn new(role: Role, s: impl Into<String>) -> Self {
        Self { role, content: s.into(), tool_calls: vec![], tool_call_id: None }
    }
    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: Role::Tool, content: content.into(), tool_calls: vec![], tool_call_id: Some(call_id.into()) }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the tool's input object.
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Prompt tokens served from the provider's prefix cache (Fireworks reports this
    /// in `usage.prompt_tokens_details.cached_tokens`). 0 when the provider omits it.
    #[serde(default)]
    pub cached_tokens: u32,
}

/// Cumulative harness savings telemetry. All `u64` so all-time totals never overflow.
/// Compression figures are in *estimated* tokens (chars/4); `cached_tokens` are *real*
/// provider tokens — keep them on separate lines, never summed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatsSnapshot {
    pub turns: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub compress_before_est: u64,
    pub compress_after_est: u64,
}

impl StatsSnapshot {
    /// Field-wise sum — used to derive all-time = persisted_base + session.
    pub fn add(&self, o: &StatsSnapshot) -> StatsSnapshot {
        StatsSnapshot {
            turns: self.turns + o.turns,
            prompt_tokens: self.prompt_tokens + o.prompt_tokens,
            completion_tokens: self.completion_tokens + o.completion_tokens,
            cached_tokens: self.cached_tokens + o.cached_tokens,
            compress_before_est: self.compress_before_est + o.compress_before_est,
            compress_after_est: self.compress_after_est + o.compress_after_est,
        }
    }
    /// Estimated tokens removed by compression; saturates (never underflows).
    pub fn compress_saved_est(&self) -> u64 {
        self.compress_before_est.saturating_sub(self.compress_after_est)
    }
}

/// The assembled prompt. This is the unit a Compressor operates on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Context {
    pub system: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
}

impl Context {
    /// Char count of everything the provider is billed for: `system`, each
    /// message's `content`, the assistant `tool_calls` argument JSON (+ tool
    /// name), and the `tools` spec vector (name + description + JSON-Schema).
    /// Tool specs can dominate a prompt, so omitting them under-counts;
    /// counting them keeps the compaction trigger and the window backstop
    /// honest. Chars everywhere, never bytes — mixing the units (the pre-A20
    /// state) silently inflated the estimate per byte of UTF-8 overhead in
    /// tool names/args/specs while message content counted chars.
    pub fn char_estimate(&self) -> usize {
        let mut chars = self.system.chars().count();
        for m in &self.messages {
            chars += m.content.chars().count();
            for c in &m.tool_calls {
                chars += c.name.chars().count();
                chars += serde_json::to_string(&c.arguments).map(|s| s.chars().count()).unwrap_or(0);
            }
        }
        for t in &self.tools {
            chars += t.name.chars().count() + t.description.chars().count();
            chars += serde_json::to_string(&t.parameters).map(|s| s.chars().count()).unwrap_or(0);
        }
        chars
    }

    /// Cheap ~4-chars-per-token heuristic over [`Self::char_estimate`]. Empty
    /// `tool_calls`/`tools` add nothing, so a plain text-only context is
    /// unchanged.
    pub fn token_estimate(&self) -> usize {
        self.char_estimate() / 4
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f64,
    /// Nucleus / top-k truncation. `None` omits the field, which does NOT mean
    /// "unset" at the server: vLLM then falls back to the checkpoint's own
    /// `generation_config.json`, so the sampling profile silently changes when
    /// the base model changes. Qwen3.6 ships top_p 0.95 / top_k 20 that way.
    /// Send them explicitly so the profile is the harness's decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-request reasoning toggle for models with a switchable think block
    /// (vLLM `chat_template_kwargs.enable_thinking`). `None` leaves the
    /// serve-side default in place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    /// Reasoning-depth request ("low" | "medium" | "xhigh" on Qwen3.8). Pure
    /// chat-template mechanics: vLLM folds it into the template, which injects
    /// an effort instruction into the system block — so support is a property
    /// of the served checkpoint's template. Qwen3.8 defaults to xhigh, which
    /// is calibrated for ~262k-token reasoning budgets and never concludes
    /// inside a small act cap; templates without the variable (Qwen3.6 line)
    /// ignore it silently. `None` omits the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// OpenAI `tool_choice` ("auto" | "required"). On vLLM, "required" turns on
    /// grammar-constrained decoding over the tool schemas (xgrammar): a call
    /// that violates a schema — wrong field set, missing required arg — becomes
    /// unsamplable instead of a runtime tool error. `None` omits the field
    /// (provider default, i.e. "auto"). Ignored when the request has no tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<String>,
}
impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.2, top_p: None, top_k: None, max_tokens: 4096,
               stop: None, seed: None, thinking: None, reasoning_effort: None,
               tool_choice: None }
    }
}

#[derive(Debug, Clone)]
pub struct Request { pub context: Context, pub params: SamplingParams, pub cache_key: Option<String> }

/// A streamed model output event.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    TextDelta(String),
    /// A chunk of the model's reasoning/thinking stream (e.g. vLLM's
    /// `reasoning_content` when a reasoning parser is configured). Never part of
    /// the conversation history — surfaced to the sink for logging only.
    ReasoningDelta(String),
    ToolCall(Call),
    /// A tool call whose argument JSON could not be parsed (truncation / mid-stream
    /// close). Carries the raw fragment and a human reason; the agent surfaces it
    /// instead of dispatching a fabricated `{}`.
    ToolCallError { id: String, name: String, raw_args: String, reason: String },
    Done { usage: Usage },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult { pub content: String, pub is_error: bool }
impl ToolResult {
    pub fn ok(content: impl Into<String>) -> Self { Self { content: content.into(), is_error: false } }
    pub fn err(content: impl Into<String>) -> Self { Self { content: content.into(), is_error: true } }
}

/// The outcome of a permission prompt. `AllowAndRemember` is produced only for
/// bash actions (the `[a]` choice) and carries the allowlist prefix to persist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermissionChoice {
    Deny,
    AllowOnce,
    AllowAndRemember { allow_bash_entry: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncateHint { Head, Tail, HeadTail }

fn floor_boundary(s: &str, mut i: usize) -> usize {
    if i >= s.len() { return s.len(); }
    while i > 0 && !s.is_char_boundary(i) { i -= 1; }
    i
}
fn ceil_boundary(s: &str, mut i: usize) -> usize {
    while i < s.len() && !s.is_char_boundary(i) { i += 1; }
    i
}

/// Truncate `text` to ~`max_bytes`, keeping the region named by `hint`, and
/// append a `…[truncated N bytes]…` marker. Returns (text, was_truncated).
/// Char-boundary safe; the marker may push the result slightly over `max_bytes`.
pub fn truncate(text: &str, max_bytes: usize, hint: TruncateHint) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    let omitted = text.len() - max_bytes;
    let marker = format!("\n…[truncated {omitted} bytes]…\n");
    let out = match hint {
        TruncateHint::Head => {
            let end = floor_boundary(text, max_bytes);
            format!("{}{marker}", &text[..end])
        }
        TruncateHint::Tail => {
            let start = ceil_boundary(text, text.len().saturating_sub(max_bytes));
            format!("{marker}{}", &text[start..])
        }
        TruncateHint::HeadTail => {
            let half = max_bytes / 2;
            let head_end = floor_boundary(text, half);
            let tail_start = ceil_boundary(text, text.len().saturating_sub(half));
            format!("{}{marker}{}", &text[..head_end], &text[tail_start..])
        }
    };
    (out, true)
}

#[derive(Debug, Clone, Deserialize)]
pub struct Limits {
    #[serde(default = "d_read_cap")] pub read_cap_bytes: usize,
    #[serde(default = "d_read_lines")] pub read_limit_lines: usize,
    #[serde(default = "d_bash_cap")] pub bash_cap_bytes: usize,
    #[serde(default = "d_win_pct")] pub window_guard_pct: u8,
    /// Stop the turn once this many tool calls are rejected (permission-denied) in
    /// a row, instead of feeding the denial back and letting the model retry up to
    /// MAX_ROUNDS — which silently burns budget. The counter resets on any allowed
    /// tool call. `0` disables the early stop (falls back to the MAX_ROUNDS cap).
    #[serde(default = "d_max_rejections")] pub max_consecutive_rejections: usize,
}
fn d_read_cap() -> usize { 32768 }
fn d_read_lines() -> usize { 1500 }
fn d_bash_cap() -> usize { 32768 }
fn d_win_pct() -> u8 { 90 }
fn d_max_rejections() -> usize { 1 }
impl Default for Limits {
    fn default() -> Self {
        Self {
            read_cap_bytes: 32768,
            read_limit_lines: 1500,
            bash_cap_bytes: 32768,
            window_guard_pct: 90,
            max_consecutive_rejections: 1,
        }
    }
}

/// Runtime context handed to a tool's run().
#[derive(Debug, Clone)]
pub struct ToolCx { pub cwd: PathBuf }

/// What a tool is about to do — lets the agent permission-check generically.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    ReadOnly,
    WriteFile(PathBuf),
    Bash(String),
    SaveMemory(String),
    /// Run a workflow script; carries a short preview for the permission prompt.
    Workflow(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision { Allow, Deny, Ask }

/// One history mutation the agent's window backstop performed, reported through
/// [`EventSink::window_op`] so an episode journal can replay the exact
/// operation (docs/INTERFACES.md §2, `window` rows). Indices are 0-based
/// positions in the agent's in-memory history at the moment the operation ran;
/// the system prompt is not part of that vec.
#[derive(Debug, Clone, PartialEq)]
pub enum WindowOp {
    /// Tool messages whose content was replaced in place. Each target carries
    /// the exact replacement string so replay never depends on a stub-format
    /// constant shared across languages.
    Evict { targets: Vec<(usize, String)> },
    /// The first `n` messages were dropped from the front (always a contiguous
    /// front run, whole tool-call groups).
    Trim { n: usize },
    /// Hard reset: `removed` are the dropped indices; `note` is the exact
    /// marker user-message text inserted in front of what was kept.
    Reset { removed: Vec<usize>, note: String },
}

#[derive(Debug, Clone, Copy)]
pub struct TokenBudget(pub usize);

#[derive(Debug, Clone, PartialEq)]
pub struct Snippet { pub source: String, pub text: String }

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("provider error: {0}")]
    Provider(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("cancelled")]
    Cancelled,
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<Event, Error>> + Send>>;

// ---- The five traits (the entire cross-crate contract) ----

#[async_trait]
pub trait Model: Send + Sync {
    async fn complete(&self, req: Request) -> Result<EventStream, Error>;
}

pub trait Compressor: Send + Sync {
    fn compress(&self, ctx: Context) -> Context; // never errors
    /// Tier 2 — heavier full-context compaction. Defaults to `compress`.
    fn compact(&self, ctx: Context) -> Context { self.compress(ctx) }
    /// Called with the live history right after a turn's observation is
    /// appended, BEFORE the window guard prices it. This is where a
    /// compressor drops what the newest observation makes obsolete.
    ///
    /// Why a separate hook and not `compress`: `compress` runs on the
    /// assembled request and its result is discarded after the send, so
    /// anything it removes is still in `history` when the guard measures.
    /// A guard pricing 3× what it guards trims real history every turn
    /// (live 2026-08-10 → 08-12: 7906 of 8167 turns dropped exactly one
    /// turn's worth while the wire carried 31% of the window). Shrinking
    /// `history` itself keeps guarded == served.
    fn on_append(&self, _history: &mut Vec<Message>) {}
}

pub trait Memory: Send + Sync {
    fn recall(&self, query: &str, budget: TokenBudget) -> Vec<Snippet>; // never errors
}

/// A memory the model proposes to persist (the write side's input).
#[derive(Debug, Clone, PartialEq)]
pub struct NewMemory {
    pub name: String,        // kebab-case slug → <name>.md
    pub description: String, // one-line; used for recall relevance
    pub kind: String,        // "user" | "feedback" | "project" | "reference"
    pub body: String,        // the fact (markdown)
}

/// Write side of memory. The rag engine implements this alongside `Memory`.
/// Separate from `Memory` so the recall path and the tools crate stay narrow.
/// Degrades: returns the stored file name on success, None on failure — never errors.
pub trait MemoryWriter: Send + Sync {
    fn remember(&self, m: NewMemory) -> Option<String>;

    /// Replace every memory stored under `title` with `body`, returning how
    /// many were replaced (0 = nothing by that title, so nothing was written).
    /// Correcting a memory in place is the alternative to the failure mode this
    /// exists for: with only `remember`, a model that learns its memory was
    /// wrong can do nothing but append a contradiction, and ends up with both
    /// versions recallable (13 near-identical "correction-location" entries in
    /// the live diary, all disagreeing with an entry that stayed put).
    /// Default: unsupported, reported as 0.
    fn replace_memory(&self, _title: &str, _body: &str) -> usize { 0 }

    /// Drop every memory stored under `title`, returning how many were dropped.
    /// Default: unsupported, reported as 0.
    fn forget_memory(&self, _title: &str) -> usize { 0 }
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    fn action(&self, _input: &Value) -> Action { Action::ReadOnly }
    async fn run(&self, input: Value, cx: &ToolCx) -> ToolResult;
}

pub trait Policy: Send + Sync {
    fn check(&self, action: &Action) -> Decision;
    /// Add a bash allowlist prefix at runtime (in-memory + any persistence the
    /// implementation wires). Default: no-op for policies that don't support it.
    fn add_allow_bash(&self, _entry: &str) {}
}

/// How the agent reports progress and asks for permission. Implemented by the CLI.
#[async_trait]
pub trait EventSink: Send {
    fn text(&mut self, delta: &str);
    /// The model's full reasoning text for one completion round, delivered once
    /// after the stream ends. Reasoning never enters history; sinks that don't
    /// care simply ignore it.
    fn reasoning(&mut self, _text: &str) {}
    /// A single reasoning fragment, delivered live as it streams — before the
    /// whole-round `reasoning` call. Lets sinks react while the model is still
    /// thinking (e.g. emil's speculative name pre-validation).
    fn reasoning_delta(&mut self, _delta: &str) {}
    fn tool_started(&mut self, name: &str, input: &Value);
    fn tool_finished(&mut self, name: &str, result: &ToolResult);
    /// A call that never ran because an earlier call in the same round failed
    /// (lc-agent's round abort). Reported so logs and displays stay complete —
    /// but sinks that count failures must NOT count these: nothing executed, and
    /// the identical text repeats once per cancelled call, which reads exactly
    /// like fixation to a streak counter. Default forwards to `tool_finished`.
    fn tool_cancelled(&mut self, name: &str, result: &ToolResult) {
        self.tool_finished(name, result);
    }
    fn notice(&mut self, msg: &str);
    /// Emit a multi-line block verbatim (e.g. the `/stats` panel). Default routes
    /// each line through `notice`; rich sinks override for clean, unbracketed output.
    fn block(&mut self, text: &str) {
        for line in text.lines() { self.notice(line); }
    }
    /// A model round is starting: `n` is 1-based and resets each turn, reported
    /// before the round's request is assembled. Episode journals write these as
    /// the structural round boundaries (docs/INTERFACES.md §2, `round` rows).
    fn round_started(&mut self, _n: usize) {}
    /// The window backstop mutated history; the op carries everything a replay
    /// needs (docs/INTERFACES.md §2, `window` rows).
    fn window_op(&mut self, _op: &WindowOp) {}
    /// The turn's FIRST request is being sent; `ctx` is the exact assembled
    /// context it carries (post-recall, post-window-enforcement, post-compress).
    /// The recorded=served anchor: journals hash its request-body bytes
    /// (docs/INTERFACES.md §2, `context` rows).
    fn context_sent(&mut self, _ctx: &Context) {}
    /// Mid-turn context was appended to the round's last tool-result message
    /// (the agent's midturn injector). `text` is the exact appended bytes, so a
    /// rebuild concatenates it onto that result byte-for-byte
    /// (docs/INTERFACES.md §2, `injection` rows).
    fn injected(&mut self, _text: &str) {}
    /// The empty-retry nudge was appended to history as a real user message
    /// (D-nudge): recorded=served by construction, so journals log it like any
    /// other user turn content.
    fn nudge(&mut self, _text: &str) {}
    /// A tool call arrived with truncated/unparsable argument JSON. History
    /// records the call with `{}` args for API validity; `raw_args` is the
    /// actual partial fragment, preserved for the episode record (A10).
    fn truncated_call(&mut self, _id: &str, _name: &str, _raw_args: &str, _reason: &str) {}
    /// Decide whether to allow the action. Called only when Policy returns Ask.
    async fn ask_permission(&mut self, action: &Action) -> PermissionChoice;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_roundtrips_json() {
        let m = Message::user("hello");
        let json = serde_json::to_string(&m).unwrap();
        let back: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(back.role, Role::User);
        assert_eq!(back.content, "hello");
        assert!(back.tool_calls.is_empty());
    }

    #[test]
    fn context_estimate_counts_all_text() {
        let ctx = Context {
            system: "abcd".into(), // 4 chars
            messages: vec![Message::user("efgh")], // 4 chars
            tools: vec![],
        };
        // ~4 chars/token heuristic => (4+4)/4 = 2
        assert_eq!(ctx.token_estimate(), 2);
    }

    #[test]
    fn estimate_grows_with_tool_calls_and_tools() {
        // Baseline: plain text only, no tool_calls, no tool specs.
        let base = Context {
            system: "abcd".into(),
            messages: vec![Message::user("efgh")],
            tools: vec![],
        };
        let base_est = base.token_estimate();

        // Same visible text, but now an assistant message carries a tool call with
        // argument JSON, and the context advertises a tool spec. Neither adds any
        // `content` chars, so any growth must come from tool_calls + tool specs.
        let with_tools = Context {
            system: "abcd".into(),
            messages: vec![
                Message::user("efgh"),
                Message {
                    role: Role::Assistant,
                    content: String::new(),
                    tool_calls: vec![Call {
                        id: "c1".into(),
                        name: "bash".into(),
                        arguments: serde_json::json!({
                            "command": "echo a reasonably long shell command here"
                        }),
                    }],
                    tool_call_id: None,
                },
            ],
            tools: vec![ToolSpec {
                name: "bash".into(),
                description: "Run a shell command in the working dir.".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                    "required": ["command"]
                }),
            }],
        };

        assert!(
            with_tools.token_estimate() > base_est,
            "tool_calls + tool specs must raise the estimate (base={base_est}, with={})",
            with_tools.token_estimate()
        );
    }

    #[test]
    fn decision_is_three_valued() {
        // All three variants are distinct — none equal each other.
        assert_ne!(Decision::Allow, Decision::Deny);
        assert_ne!(Decision::Allow, Decision::Ask);
        assert_ne!(Decision::Deny, Decision::Ask);
        // And each matches only its own variant.
        assert!(matches!(Decision::Allow, Decision::Allow));
        assert!(matches!(Decision::Deny, Decision::Deny));
        assert!(matches!(Decision::Ask, Decision::Ask));
    }

    #[test]
    fn token_estimate_is_char_based_for_tool_calls_and_specs() {
        // Two contexts identical in every char count; one uses a 2-byte char
        // in the tool-call args and the spec description. A byte-based count
        // (the pre-A20 unit mix) reports the multibyte one larger.
        let mk = |s: &str| Context {
            system: "sys".into(),
            messages: vec![Message {
                role: Role::Assistant,
                content: String::new(),
                tool_calls: vec![Call {
                    id: "c".into(),
                    name: "t".into(),
                    arguments: serde_json::json!({ "a": s }),
                }],
                tool_call_id: None,
            }],
            tools: vec![ToolSpec {
                name: "t".into(),
                description: s.into(),
                parameters: serde_json::json!({}),
            }],
        };
        let ascii = mk(&"a".repeat(40));
        let greek = mk(&"λ".repeat(40)); // same chars, twice the bytes
        assert_eq!(
            ascii.token_estimate(),
            greek.token_estimate(),
            "estimate must count chars, not bytes"
        );
    }

    #[test]
    fn compact_defaults_to_compress() {
        // NoopCompressor lives in lc-kompress; here verify the default via a local stub.
        struct Halver;
        impl Compressor for Halver {
            fn compress(&self, mut c: Context) -> Context { c.system.push('!'); c }
        }
        let c = Context { system: "x".into(), messages: vec![], tools: vec![] };
        assert_eq!(Halver.compact(c).system, "x!"); // compact() delegates to compress()
    }

    #[test]
    fn truncate_leaves_short_text_untouched() {
        let (out, cut) = truncate("hello", 32768, TruncateHint::HeadTail);
        assert_eq!(out, "hello");
        assert!(!cut);
    }

    #[test]
    fn truncate_head_keeps_start_and_marks() {
        let text = "a".repeat(1000);
        let (out, cut) = truncate(&text, 100, TruncateHint::Head);
        assert!(cut);
        assert!(out.starts_with("aaaa"));
        assert!(out.contains("[truncated"));
        assert!(out.len() < text.len());
    }

    #[test]
    fn truncate_tail_keeps_end() {
        let text = format!("{}END", "a".repeat(1000));
        let (out, _) = truncate(&text, 100, TruncateHint::Tail);
        assert!(out.contains("[truncated"));
        assert!(out.ends_with("END"));
    }

    #[test]
    fn truncate_is_char_boundary_safe() {
        // multibyte chars; cap lands mid-char if naive
        let text = "λ".repeat(1000); // 2 bytes each
        let (out, cut) = truncate(&text, 101, TruncateHint::Head);
        assert!(cut);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
    }

    #[test]
    fn limits_default_matches_spec() {
        let l = Limits::default();
        assert_eq!(l.read_cap_bytes, 32768);
        assert_eq!(l.read_limit_lines, 1500);
        assert_eq!(l.bash_cap_bytes, 32768);
        assert_eq!(l.window_guard_pct, 90);
    }

    #[test]
    fn limits_deserialize_fills_missing_fields() {
        let l: Limits = serde_json::from_str(r#"{"read_cap_bytes": 100}"#).unwrap();
        assert_eq!(l.read_cap_bytes, 100);
        assert_eq!(l.window_guard_pct, 90); // default kept
    }

    #[test]
    fn memory_writer_trait_is_object_safe_and_callable() {
        struct Stub;
        impl MemoryWriter for Stub {
            fn remember(&self, m: NewMemory) -> Option<String> { Some(format!("{}.md", m.name)) }
        }
        let w: Box<dyn MemoryWriter> = Box::new(Stub);
        let m = NewMemory {
            name: "spark-only".into(),
            description: "d".into(),
            kind: "feedback".into(),
            body: "b".into(),
        };
        assert_eq!(w.remember(m.clone()), Some("spark-only.md".to_string()));
        assert_eq!(m.kind, "feedback"); // clone left original intact
    }

    #[test]
    fn usage_roundtrips_with_cached_tokens() {
        let u = Usage { prompt_tokens: 10, completion_tokens: 4, cached_tokens: 7 };
        let json = serde_json::to_string(&u).unwrap();
        let back: Usage = serde_json::from_str(&json).unwrap();
        assert_eq!(back, u);
        assert_eq!(Usage::default().cached_tokens, 0);
    }

    #[test]
    fn stats_snapshot_add_sums_fieldwise() {
        let a = StatsSnapshot { turns: 1, prompt_tokens: 100, completion_tokens: 20,
            cached_tokens: 60, compress_before_est: 50, compress_after_est: 40 };
        let b = StatsSnapshot { turns: 2, prompt_tokens: 200, completion_tokens: 30,
            cached_tokens: 90, compress_before_est: 80, compress_after_est: 70 };
        let s = a.add(&b);
        assert_eq!(s.turns, 3);
        assert_eq!(s.prompt_tokens, 300);
        assert_eq!(s.completion_tokens, 50);
        assert_eq!(s.cached_tokens, 150);
        assert_eq!(s.compress_before_est, 130);
        assert_eq!(s.compress_after_est, 110);
        assert_eq!(s.compress_saved_est(), 20);
    }

    #[test]
    fn compress_saved_est_saturates_when_after_exceeds_before() {
        let s = StatsSnapshot { compress_before_est: 10, compress_after_est: 25, ..Default::default() };
        assert_eq!(s.compress_saved_est(), 0); // saturating_sub, never underflows
    }

    #[tokio::test]
    async fn ask_permission_is_async_and_returns_choice() {
        struct YesSink;
        #[async_trait]
        impl EventSink for YesSink {
            fn text(&mut self, _d: &str) {}
            fn tool_started(&mut self, _n: &str, _i: &Value) {}
            fn tool_finished(&mut self, _n: &str, _r: &ToolResult) {}
            fn notice(&mut self, _m: &str) {}
            async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice {
                PermissionChoice::AllowOnce
            }
        }
        let mut s = YesSink;
        assert_eq!(s.ask_permission(&Action::ReadOnly).await, PermissionChoice::AllowOnce);
    }

    #[test]
    fn policy_add_allow_bash_defaults_to_noop() {
        struct P;
        impl Policy for P { fn check(&self, _a: &Action) -> Decision { Decision::Ask } }
        let p = P;
        p.add_allow_bash("npm "); // default no-op: callable and changes nothing
        assert_eq!(p.check(&Action::Bash("npm test".into())), Decision::Ask);
    }

    #[test]
    fn event_sink_block_default_routes_each_line_to_notice() {
        #[derive(Default)]
        struct NoticeSink { lines: Vec<String> }
        #[async_trait]
        impl EventSink for NoticeSink {
            fn text(&mut self, _d: &str) {}
            fn tool_started(&mut self, _n: &str, _i: &Value) {}
            fn tool_finished(&mut self, _n: &str, _r: &ToolResult) {}
            fn notice(&mut self, m: &str) { self.lines.push(m.to_string()); }
            async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice {
                PermissionChoice::AllowOnce
            }
        }
        let mut s = NoticeSink::default();
        s.block("alpha\nbeta");
        assert_eq!(s.lines, vec!["alpha".to_string(), "beta".to_string()]);
    }

    #[test]
    fn workflow_action_carries_preview() {
        let a = Action::Workflow("let x = agent(\"hi\");".into());
        assert!(matches!(a, Action::Workflow(ref p) if p.contains("agent")));
    }
}
