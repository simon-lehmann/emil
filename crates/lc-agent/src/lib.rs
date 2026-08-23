pub mod assemble;
pub mod instructions;
pub mod policy;
pub mod session;

use futures::StreamExt;
use lc_core::{
    Call, Compressor, Decision, Error, Event, EventSink, Limits, Memory, Message, Model,
    PermissionChoice, Policy, Request, Role, SamplingParams, Snippet, StatsSnapshot, Tool,
    ToolCx, ToolResult, TokenBudget, TruncateHint, Usage, WindowOp, truncate,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

const MAX_ROUNDS: usize = 50;
/// Consecutive completely-empty model responses tolerated (dropped + re-requested)
/// before the turn ends with the empty answer. Some providers occasionally emit an
/// empty message; accepting the first one silently ends the turn with no output.
const MAX_EMPTY_RESPONSES: usize = 2;
/// The paired result of a policy/user-denied call: the fact of the denial and
/// its permanence, nothing more (A20 — the old string coached the model on
/// what to do next).
pub const DENY_MSG: &str = "permission denied — the call did not run and will not be allowed if retried";
/// Default recall token budget when the embedder never calls
/// [`Agent::set_recall_budget`].
const DEFAULT_RECALL_BUDGET: usize = 2000;
const EVICTED_PREFIX: &str = "[evicted:";
/// Smallest tool output worth evicting. The replacement stub is itself ~48
/// chars, so stubbing a short result frees almost nothing — and stubbing one
/// shorter than the stub GROWS the context. Live 2026-07-28: a session pinned
/// at the guard limit evicted `0 KB` outputs (the one-line breaker refusals)
/// two at a time, every single round, 80 window ops in one episode — each pass
/// destroying real tool history for a few dozen tokens while never getting
/// under the limit. Below this floor, eviction is not the right tool and the
/// ladder should fall through to compaction and trimming, which actually
/// converge.
const MIN_EVICTABLE_CHARS: usize = 512;
/// Window-backstop trim (stage 3) keeps at least this many recent messages so
/// the current exchange survives; the hard reset (stage 5) may go below it.
const TRIM_FLOOR_MESSAGES: usize = 8;
/// Sole surviving context marker after a hard reset (stage 5): the fact of
/// the loss, nothing more (A-O1 — the old note went on to instruct "rely on
/// memory recall … re-check the world").
const RESET_NOTE: &str =
    "[your conversation history overflowed and was reset; older context is gone]";
/// Recorded empty-retry nudge (D-nudge): a real user message in history stating
/// the fact of the discarded response — never a phantom on a cloned message
/// list that only the wire saw. Fact-worded, no instruction.
const EMPTY_RETRY_NOTE: &str =
    "[the last response contained no tool call and no text — it was discarded]";

fn estimate(system: &str, snippets: &[Snippet], history: &[Message], specs: &[lc_core::ToolSpec]) -> usize {
    assemble::assemble(system, snippets, history, specs).token_estimate()
}

/// THE repeated-failure key (HARNESS_FIXPLAN A8): digits stripped, then capped
/// at 120 chars, so per-attempt numbers ("within 7m" / "within 12m") count as
/// one signature. The turn fuse counts through it, and embedders derive their
/// own repeated-failure keys (escalation streaks, breakers) from this same
/// function — two layers keying the same loop differently is how a fixation
/// one layer counts stays invisible to the next.
pub fn failure_signature_key(content: &str) -> String {
    content.chars().filter(|c| !c.is_ascii_digit()).take(120).collect()
}

pub struct Outcome {
    pub text: String,
    pub usage: Usage,
    /// Model rounds consumed by the turn (1 = answered without tools).
    pub rounds: usize,
}

pub struct Agent {
    model: Box<dyn Model>,
    compressor: Box<dyn Compressor>,
    memory: Box<dyn Memory>,
    tools: BTreeMap<String, Box<dyn Tool>>,
    policy: Box<dyn Policy>,
    system: String,
    history: Vec<Message>,
    session_path: Option<PathBuf>,
    cwd: PathBuf,
    params: SamplingParams,
    context_window: Option<u32>,
    limits: Limits,
    /// Token budget handed to `memory.recall` each round (A11 — plumbed from
    /// the embedder's config; a const here silently beat the env knob).
    recall_budget: usize,
    session: StatsSnapshot,
    cache_key: Option<String>,
    max_rounds: usize,
    /// Called once per tool round, after every tool result of the round is in
    /// history: fresh context that arrived while the tools ran (events, world
    /// changes). A `Some` return is appended to the round's last tool-result
    /// message — inside the tool_result so call/result pairing stays valid —
    /// and the model sees it on the very next round instead of next turn.
    midturn_injector: Option<Box<dyn Fn() -> Option<String> + Send + Sync>>,
    /// Name of a tool whose successful dispatch ends the turn after its round
    /// completes. Needed under `tool_choice: "required"`, where the model can
    /// never produce the no-tool-call response that normally ends a turn — an
    /// explicit `end_turn` tool takes that role.
    terminal_tool: Option<String>,
    /// Turn fuse: when any single (digit-stripped) tool-result text repeats
    /// this many times within one turn, the turn ends after the round. A
    /// fixated model otherwise re-emits the same failing call all turn, every
    /// turn — refusing each call is not enough, the fixation must cost the
    /// turn (176× drop_item against a circuit breaker, bench 2026-07-23).
    ///
    /// This counts FAILURES. Repeating a call that keeps failing the same way
    /// is fixation; repeating a call that keeps succeeding is a job that takes
    /// more than one swing, and the two must not share a budget. Breaking a
    /// block by hand returns an identical, honest `broke:[] got:0` on every
    /// swing until the last one — under a single fuse, the harness ended his
    /// turn four swings into a fifteen-second rock and he could never finish
    /// anything he had no tool for (live 2026-07-27).
    turn_fuse: Option<u32>,
    /// The same fuse for results that SUCCEEDED, deliberately far looser (see
    /// `turn_fuse`). Not unlimited: an action that keeps reporting success
    /// while changing nothing is still a loop, just a much rarer one than a
    /// failing model re-issuing a refused call, and `turn_round_cap` bounds the
    /// turn regardless.
    turn_fuse_ok: Option<u32>,
    /// Stop executing a round's remaining tool calls once one of them fails.
    ///
    /// A batch of calls in one response is a *plan*: every call after the first
    /// is predicated on the ones before it having worked. None of them was
    /// written with knowledge of any result — the model cannot know, mid
    /// generation, that step 1 failed. Executing the rest anyway acts on a
    /// world state that never happened, so the failures cascade and what the
    /// model finally sees is a wall of errors about a state it never chose to be
    /// in (live 2026-07-26: one response queued a mine for logs, then crafted
    /// planks/sticks/pickaxe/furnace, smelted charcoal, placed torches and a bed
    /// out of an empty inventory — 13 errors from one bad step, with the body
    /// walking back and forth serving the doomed calls).
    ///
    /// With this on, the failing result ends the round: every later call gets a
    /// paired "not executed" result, the response stream is dropped (whatever it
    /// is still writing is predicated on the same dead state), and the next
    /// round starts with the real error in view. Off by default — batched reads
    /// in a coding agent are independent and should all run.
    abort_round_on_error: bool,
    /// One executed tool call per turn (off by default). The first call that
    /// actually RUNS ends the turn: every later call in the same response —
    /// streamed, queued, or deferred — is cancelled with a paired "not
    /// executed" result, the stream is dropped, and the turn completes after
    /// the round's results are recorded (same exit as the terminal tool).
    /// Rounds whose calls all failed to parse, or were deduped/denied without
    /// executing, do NOT consume the turn's call — the model gets another
    /// round until one call runs or `max_rounds` ends the turn. A dispatched
    /// terminal tool counts as the one call, exactly as any other.
    single_call: bool,
}

impl Agent {
    pub fn new(
        model: Box<dyn Model>,
        compressor: Box<dyn Compressor>,
        memory: Box<dyn Memory>,
        tools: Vec<Box<dyn Tool>>,
        policy: Box<dyn Policy>,
        system: String,
        session_path: Option<PathBuf>,
    ) -> Self {
        let history = session_path.as_deref().map(session::load).unwrap_or_default();
        let tools = tools.into_iter().map(|t| (t.spec().name, t)).collect();
        Self {
            model,
            compressor,
            memory,
            tools,
            policy,
            system,
            history,
            session_path,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            params: SamplingParams::default(),
            context_window: None,
            limits: Limits::default(),
            recall_budget: DEFAULT_RECALL_BUDGET,
            session: StatsSnapshot::default(),
            cache_key: None,
            max_rounds: MAX_ROUNDS,
            midturn_injector: None,
            terminal_tool: None,
            turn_fuse: None,
            turn_fuse_ok: None,
            abort_round_on_error: false,
            single_call: false,
        }
    }

    /// Designate a tool as turn-ending (see the field doc). `None` disables.
    pub fn set_terminal_tool(&mut self, name: Option<String>) { self.terminal_tool = name; }

    /// Arm the turn fuse (see the field doc). `None` disables.
    pub fn set_turn_fuse(&mut self, n: Option<u32>) { self.turn_fuse = n; }

    /// Arm the success-repeat fuse (see the field doc). `None` disables it
    /// entirely, leaving repeated successes bounded only by `max_rounds`.
    pub fn set_turn_fuse_ok(&mut self, n: Option<u32>) { self.turn_fuse_ok = n; }

    /// Cancel the rest of a round's calls after one fails (see the field doc).
    pub fn set_abort_round_on_error(&mut self, on: bool) { self.abort_round_on_error = on; }

    /// One executed tool call per turn (see the field doc). Off by default.
    pub fn set_single_call(&mut self, on: bool) { self.single_call = on; }

    /// Install the mid-turn context injector (see the field doc). Embedders
    /// use this to stream fresh events into a running turn at tool-round
    /// granularity — the only injection point a chat-shaped API allows.
    pub fn set_midturn_injector(
        &mut self,
        f: Box<dyn Fn() -> Option<String> + Send + Sync>,
    ) {
        self.midturn_injector = Some(f);
    }

    pub async fn turn(&mut self, input: &str, sink: &mut dyn EventSink) -> Result<Outcome, Error> {
        self.history.push(Message::user(input));
        // The newest observation can make earlier ones partly obsolete (the
        // bot's stale panoramas). Shed that HERE, in the history itself, so
        // `enforce_window` below prices exactly what `assemble` will send.
        // The just-pushed input is never touched, so the `m.content == input`
        // match in discard_provisional_input still finds it.
        self.compressor.on_append(&mut self.history);
        // A7: the observation is provisional until a request carrying it was
        // actually delivered AND the turn recorded a response after it. A
        // failed send otherwise banks one dead observation per failed turn
        // (an LLM outage stacked ≤10 of them), and the recovery turn then
        // serves the model a pile of stale worlds. Counts the input plus any
        // empty-retry nudges pushed before the first real response lands.
        let mut provisional_users = 1usize;
        let mut total = Usage::default();
        let mut final_text = String::new();

        let mut completed = false;
        let mut rejected_stop = false;
        // Round-1 window refusal — its own stop reason (A13), never labeled
        // as a max-rounds exhaustion.
        let mut window_stop = false;
        let mut rounds = 0usize;
        let mut empty_streak = 0usize;
        // Turn-fuse bookkeeping: digit-stripped tool-result text → repeats this
        // turn. Digits stripped so per-attempt numbers ("failed 4 times",
        // "failed 5 times") count as one signature.
        // Keyed by (was-an-error, digit-stripped result text): a failing result
        // and a succeeding one never share a repeat budget.
        let mut fuse_counts: std::collections::HashMap<(bool, String), u32> = Default::default();
        let mut fuse_blown = false;
        let mut fuse_was_error = true;
        // Consecutive permission-denied tool calls. Reset on any allowed call; when
        // it reaches the configured cap, stop the turn so a denied action can't loop
        // up to max_rounds and silently burn budget.
        let mut consecutive_rejections = 0usize;
        for _ in 0..self.max_rounds {
            // Round marker first (docs/INTERFACES.md §2, `round` rows):
            // everything the episode records for this round — recall, window
            // ops, the context row, calls and results — lands after its
            // boundary. 1-based; resets each turn.
            sink.round_started(rounds + 1);
            // Recall BEFORE the window guard: assemble() will inject these
            // snippets into the request, so the guard must count them —
            // an uncounted recall block can push an otherwise-fitting
            // context over the model window (a guaranteed 400).
            let mut snippets = self.memory.recall(input, TokenBudget(self.recall_budget));
            if !self.enforce_window(&mut snippets, sink) {
                window_stop = true;
                break;
            }
            rounds += 1;
            let specs: Vec<_> = self.tools.values().map(|t| t.spec()).collect();
            let ctx = assemble::assemble(&self.system, &snippets, &self.history, &specs);
            let before = ctx.token_estimate();
            let ctx = self.compressor.compress(ctx);
            self.session.compress_before_est += before as u64;
            self.session.compress_after_est += ctx.token_estimate() as u64;
            // The recorded=served anchor (docs/INTERFACES.md §2, `context`
            // rows): the turn's first request, exactly as it goes to the wire.
            // Later rounds only append to history in ways the episode rows
            // already record piece by piece.
            if rounds == 1 {
                sink.context_sent(&ctx);
            }

            // Reasoning-only retry (see the empty-response arm below): the model
            // spent the whole completion budget thinking and never reached its
            // answer. The retry's one job is to produce the action, bounded and
            // fast — so it runs with the think block DISABLED. A boosted
            // re-think was tried first (2026-07-22) and doubled down on the
            // failure mode instead: benches showed 40–90 s retry spirals eating
            // 2 of every 3 turns (bench-20260723-110027, 2–4 turns per 6-min
            // stage) because the re-roll usually overran the same way. The
            // token boost is kept for the no-think completion (some models
            // need the headroom for long tool args) and stays clamped to the
            // operator's total budget: a blind ×2 with a full prompt overflowed
            // the serve context and turned retries into 400s (live 2026-07-22).
            let mut params = self.params.clone();
            // One think per turn — UNCONDITIONAL contract: reasoning is for the
            // turn's first round; later rounds are follow-through on tool
            // results, and re-thinking from scratch each round made a 6-round
            // plan turn pay the full think-block latency six times
            // (~40 s/round, bench-20260723-144338: 3 turns in a 6-minute stage
            // even with the no-think retry). The old Some(true) exemption is
            // gone: the bot now always requests thinking explicitly (thinking
            // is never disabled at the mode level — 2026-07-24 directive), so
            // the exemption would have re-priced every follow-through round.
            if rounds > 1 {
                params.thinking = Some(false);
            }
            if empty_streak > 0 {
                params.thinking = Some(false);
                let boosted = params.max_tokens.saturating_mul(2);
                params.max_tokens = match self.context_window {
                    Some(w) => {
                        let total = w.saturating_add(self.params.max_tokens);
                        let room = total.saturating_sub(ctx.token_estimate() as u32);
                        boosted.min(room).max(self.params.max_tokens)
                    }
                    None => boosted,
                };
            }
            let mut stream = match self
                .model
                .complete(Request { context: ctx, params, cache_key: self.cache_key.clone() })
                .await
            {
                Ok(s) => s,
                Err(e) => {
                    // Failed send (A7): the request never went out, so the
                    // provisional user messages must not stay banked — the
                    // embedder's retry builds a FRESH observation instead.
                    self.discard_provisional_input(&mut provisional_users, input, sink);
                    // On round ≥2 earlier rounds already executed tools and
                    // wrote history, and discard_provisional_input saves only
                    // when it popped something (round ≥2 pops nothing) — so
                    // persist here too, symmetric with the mid-stream error
                    // path below: the process may die next.
                    if let Some(p) = &self.session_path {
                        let _ = session::save(p, &self.history);
                    }
                    return Err(e);
                }
            };

            let mut text = String::new();
            let mut reasoning = String::new();
            let mut calls: Vec<Call> = vec![];
            // (id, name, raw_args, reason) — raw_args kept for the episode
            // record (A10): history stores `{}` for API validity, but the
            // fragment the model actually emitted is evidence, not noise.
            let mut bad_calls: Vec<(String, String, String, String)> = vec![];

            // Stream-dispatch: with the flag on, a tool call starts executing the
            // moment the decoder emits it — while the model is still generating.
            // Execution stays strictly sequential (one in-flight call; the bot
            // body has a single activity slot), and results are buffered so
            // history is written post-stream in the legacy order and shape.
            let mut pending: std::collections::VecDeque<usize> = Default::default();
            let mut deferred: Vec<usize> = vec![]; // policy said Ask
            let mut results: Vec<Option<Dispatch>> = vec![];
            let mut in_flight: Option<(usize, futures::future::BoxFuture<'_, ToolResult>)> = None;
            let mut stream_open = true;
            let mut stream_err: Option<Error> = None;
            // Duplicate calls refused so far in this round — the trigger for
            // cutting the stream short (see the dedupe branch below).
            let mut dup_calls = 0u32;
            let mut dup_tripped = false;
            // Name of the tool whose failure aborted the round, once one has
            // (see `abort_round_on_error`). Set at most once per round.
            let mut aborted_by: Option<String> = None;
            // Name of the call that consumed this turn's execution budget in
            // single-call mode (see `single_call`). Set at most once; only a
            // call that RAN counts (A6, same rule as the terminal tool).
            let mut single_done: Option<String> = None;
            // Index of the call whose result landed in the previous iteration.
            // Both dispatch paths (immediate `Ready` and awaited `Run`) record it
            // and the abort gate below runs once, at the top — so a failure is
            // seen before anything else is started.
            let mut landed: Option<usize> = None;

            while stream_open || in_flight.is_some() || !pending.is_empty() {
                // Round abort (see `abort_round_on_error`): one call failed, so
                // every call the model wrote after it — in the same breath,
                // without knowing this — is cancelled rather than executed
                // against a state that never happened.
                if let Some(idx) = landed.take() {
                    // Single-call mode: a call RAN, so the turn's one execution
                    // is spent — success or failure alike, the world was acted
                    // on. Cancel everything the model wrote after it and stop
                    // reading; the remainder of the response was written
                    // without knowing the turn ends here. Checked before the
                    // round abort: when the one call also failed, the calls
                    // after it die for BOTH reasons and the single-call
                    // cancellation is the one that names the standing rule.
                    if self.single_call
                        && results[idx].as_ref().is_some_and(|d| matches!(d, Dispatch::Ran(_)))
                    {
                        let ran = calls[idx].name.clone();
                        let rest: Vec<usize> =
                            pending.drain(..).chain(deferred.drain(..)).collect();
                        if !rest.is_empty() {
                            cancel_remaining(
                                &single_call_cancelled_result(&ran),
                                &calls,
                                rest,
                                &mut results,
                                sink,
                            );
                        }
                        stream_open = false;
                        single_done = Some(ran);
                        continue;
                    }
                    if self.abort_round_on_error
                        && aborted_by.is_none()
                        && results[idx].as_ref().is_some_and(|d| d.result().is_error)
                    {
                        let failed = calls[idx].name.clone();
                        // Queued calls and Ask-policy calls held for post-stream
                        // dispatch alike: nothing undispatched runs.
                        let rest: Vec<usize> =
                            pending.drain(..).chain(deferred.drain(..)).collect();
                        cancel_remaining(&cancelled_result(&failed), &calls, rest, &mut results, sink);
                        // Stop reading: the rest of the response was written
                        // under the same dead assumption, and finishing it only
                        // buys more calls to cancel.
                        stream_open = false;
                        aborted_by = Some(failed);
                        // Re-check the loop condition: with the stream closed and
                        // the queue drained there is nothing left to poll, and
                        // falling through would hit a `select!` with every arm
                        // disabled.
                        continue;
                    }
                }
                if in_flight.is_none()
                    && let Some(idx) = pending.pop_front() {
                        // Round dedupe: an identical (name, args) call earlier in
                        // this same round already ran (or is queued to) — don't
                        // execute the copy. Under tool_choice:"required" a fixated
                        // model emits the same call a dozen times per round;
                        // executing each copy restarts body work and floods the
                        // breaker (bench 2026-07-23).
                        if calls[..idx].iter().any(|c| c.name == calls[idx].name && c.arguments == calls[idx].arguments) {
                            // This error result deliberately never sets `landed`,
                            // so it can't trip the round abort: a refused
                            // duplicate is bookkeeping about this round, not a
                            // world failure, and aborting on it would discard the
                            // distinct calls that follow. Duplicates have their
                            // own fuse, just below.
                            let r = ToolResult::err(
                                "duplicate call — you already made this exact call this round; \
                                 not executed (the first result stands)",
                            );
                            sink.tool_finished(&calls[idx].name, &r);
                            results[idx] = Some(Dispatch::Ran(r));
                            // Stop READING once the model is clearly stuck. The
                            // turn fuse already catches fixation, but only after
                            // the round's stream has fully drained — and a
                            // fixated model under tool_choice:"required" fills
                            // the whole output budget with copies. One bench s3
                            // round emitted 130 duplicate calls over 64s and
                            // reached zero milestones in 600s (npc-v10,
                            // 2026-07-26); duplicates were the top error in all
                            // five stages, 359 of 657. Dropping the stream ends
                            // the round in seconds with the useful calls kept,
                            // and `fuse_blown` ends the turn so the next one
                            // starts from a fresh observation instead of
                            // looping harder. Already-queued calls still run:
                            // they are legitimate, and every call must end up
                            // with a result.
                            dup_calls += 1;
                            if !dup_tripped && self.turn_fuse.is_some_and(|f| dup_calls >= f) {
                                dup_tripped = true;
                                stream_open = false;
                                fuse_blown = true;
                                sink.notice(&format!(
                                    "{dup_calls} duplicate tool calls this round — cutting the \
                                     response short and ending the turn so the next one can \
                                     rethink"
                                ));
                            }
                            continue;
                        }
                        match self.start_dispatch(&calls[idx], sink) {
                            Start::Run(fut) => in_flight = Some((idx, fut)),
                            Start::Ready(d) => {
                                sink.tool_finished(&calls[idx].name, d.result());
                                results[idx] = Some(d);
                                landed = Some(idx);
                            }
                            Start::NeedsAsk => deferred.push(idx),
                        }
                        continue;
                    }
                tokio::select! {
                    biased; // drain the stream first: cheap, keeps the decoder hot
                    ev = stream.next(), if stream_open => match ev {
                        None => stream_open = false,
                        Some(Err(e)) => {
                            // Don't propagate yet: dropping an in-flight tool future
                            // would orphan its result (the bot activity keeps running).
                            // Stop reading, don't start anything new, drain, then fail.
                            stream_err = Some(e);
                            stream_open = false;
                            pending.clear();
                        }
                        Some(Ok(ev)) => match ev {
                            Event::TextDelta(d) => {
                                sink.text(&d);
                                text.push_str(&d);
                            }
                            Event::ReasoningDelta(d) => {
                                sink.reasoning_delta(&d);
                                reasoning.push_str(&d);
                            }
                            Event::ToolCall(c) => {
                                calls.push(c);
                                results.push(None);
                                let idx = calls.len() - 1;
                                pending.push_back(idx);
                            }
                            Event::ToolCallError { id, name, raw_args, reason } => {
                                bad_calls.push((id, name, raw_args, reason));
                            }
                            Event::Done { usage } => {
                                total.prompt_tokens += usage.prompt_tokens;
                                total.completion_tokens += usage.completion_tokens;
                                total.cached_tokens += usage.cached_tokens;
                            }
                        }
                    },
                    // Lazy block so the disabled arm never touches the None.
                    res = async { in_flight.as_mut().unwrap().1.as_mut().await },
                            if in_flight.is_some() => {
                        let (idx, _) = in_flight.take().unwrap();
                        sink.tool_finished(&calls[idx].name, &res);
                        results[idx] = Some(Dispatch::Ran(res));
                        landed = Some(idx);
                    }
                }
            }
            drop(in_flight); // release the &self borrow before history writes
            if let Some(e) = stream_err {
                // The executed prefix of an errored round is real: the world
                // changed and the episode already carries its action/result
                // rows. Dropping it from history would make the next turn's
                // context disagree with both (A4) — record what ran, persist
                // the session, then fail the turn.
                // A salvaged prefix anchors the observation in history; only
                // an unanchored obs is discarded (A7).
                if !self.record_partial_round(&text, &calls, &mut results) {
                    self.discard_provisional_input(&mut provisional_users, input, sink);
                }
                if let Some(p) = &self.session_path {
                    let _ = session::save(p, &self.history);
                }
                return Err(e);
            }

            // The round's LAST call failing never reaches the in-loop gate (the
            // loop had nothing left to do and exited). Nothing is queued to
            // cancel, but Ask-deferred calls are still ahead — mark the abort
            // (and, in single-call mode, the spent execution) so the deferred
            // loop below cancels instead of dispatching them.
            if let Some(idx) = landed.take() {
                if self.single_call
                    && single_done.is_none()
                    && results[idx].as_ref().is_some_and(|d| matches!(d, Dispatch::Ran(_)))
                {
                    single_done = Some(calls[idx].name.clone());
                }
                if self.abort_round_on_error
                    && aborted_by.is_none()
                    && results[idx].as_ref().is_some_and(|d| d.result().is_error)
                {
                    aborted_by = Some(calls[idx].name.clone());
                }
            }

            // Reasoning goes to the sink only (log/display) — never into history:
            // resending thinking as context would diverge from how the model was
            // served and trained. Delivered whole, once per completion round.
            if !reasoning.is_empty() {
                sink.reasoning(&reasoning);
            }

            // Record every emitted call (good + truncated) so each tool_call id pairs
            // with a tool result and the conversation stays valid.
            let mut assistant = Message::assistant(&text);
            assistant.tool_calls = calls.clone();
            for (id, name, _, _) in &bad_calls {
                // Empty-object args (not Value::Null): on the retry round this assistant
                // message is re-serialized, and the provider expects a JSON-encoded
                // *object* string ("{}"), matching how no-arg calls are represented.
                assistant.tool_calls.push(Call {
                    id: id.clone(), name: name.clone(), arguments: serde_json::json!({}),
                });
            }
            self.history.push(assistant);

            if calls.is_empty() && bad_calls.is_empty() {
                // Empty message, no calls: a provider flake, not an answer. Drop it
                // from history (it has no tool_calls to pair) and re-request, bounded
                // so a persistently silent model still ends the turn — loudly.
                if text.trim().is_empty() {
                    if empty_streak < MAX_EMPTY_RESPONSES {
                        empty_streak += 1;
                        self.history.pop();
                        // D-nudge, recorded=served by construction: the retry
                        // context is real history — a user message the session
                        // file, the episode log, and any rebuild all carry —
                        // never a phantom pushed onto a cloned message list.
                        // The retry itself still runs no-think with a boosted
                        // budget (the params block above keys on empty_streak).
                        self.history.push(Message::user(EMPTY_RETRY_NOTE));
                        provisional_users += 1;
                        sink.nudge(EMPTY_RETRY_NOTE);
                        let kind = if reasoning.is_empty() { "empty" } else { "reasoning-only" };
                        sink.notice(&format!(
                            "{kind} model response; retrying ({empty_streak}/{MAX_EMPTY_RESPONSES})"
                        ));
                        continue;
                    }
                    sink.notice("model kept returning empty responses; ending turn");
                }
                final_text = text;
                completed = true;
                break;
            }
            empty_streak = 0;
            // A real response is recorded after the observation: it is no
            // longer provisional (A7).
            provisional_users = 0;

            // Truncated calls: feed back an error, never execute. The reason
            // stays in the result as a fact — the episode's truncated_call row
            // keeps only the raw fragment (A10), so this is its sole record —
            // but what to do about the failed call is the model's (A-O2).
            for (id, name, raw, reason) in &bad_calls {
                sink.truncated_call(id, name, raw, reason);
                let msg = format!("the response ended mid-call; the call did not run ({reason})");
                sink.tool_finished(name, &ToolResult::err(msg.clone()));
                self.history.push(Message::tool_result(id, msg));
            }

            // Post-stream dispatch for calls that couldn't run mid-stream:
            // Ask-policy calls (the permission prompt holds the sink across an
            // await). Everything else dispatches while the stream is open.
            for idx in deferred {
                // Single-call mode, legacy/Ask path: the turn's one call
                // already ran — nothing deferred executes (same rule as the
                // streaming gate above).
                if let Some(ran) = single_done.clone() {
                    cancel_remaining(
                        &single_call_cancelled_result(&ran),
                        &calls,
                        vec![idx],
                        &mut results,
                        sink,
                    );
                    continue;
                }
                // Round abort, legacy/Ask path: an earlier call already failed,
                // so this one is cancelled unexecuted (same rule as the
                // streaming gate above — see `abort_round_on_error`).
                if let Some(failed) = aborted_by.clone() {
                    cancel_remaining(&cancelled_result(&failed), &calls, vec![idx], &mut results, sink);
                    continue;
                }
                // Same round-dedupe as the streaming path (legacy/Ask calls).
                if calls[..idx].iter().any(|c| c.name == calls[idx].name && c.arguments == calls[idx].arguments) {
                    let r = ToolResult::err(
                        "duplicate call — you already made this exact call this round; \
                         not executed (the first result stands)",
                    );
                    sink.tool_finished(&calls[idx].name, &r);
                    results[idx] = Some(Dispatch::Ran(r));
                    continue;
                }
                // prologue already ran (tool_started fired); continue from Ask
                let d = self.finish_ask_dispatch(&calls[idx], sink).await;
                sink.tool_finished(&calls[idx].name, d.result());
                if self.abort_round_on_error && d.result().is_error {
                    aborted_by = Some(calls[idx].name.clone());
                }
                if self.single_call && matches!(d, Dispatch::Ran(_)) {
                    single_done = Some(calls[idx].name.clone());
                }
                results[idx] = Some(d);
            }
            let dropped = results
                .iter()
                .filter(|r| matches!(r, Some(Dispatch::Cancelled(_))))
                .count();
            if let (Some(ran), 1..) = (&single_done, dropped) {
                sink.notice(&format!(
                    "single-call: '{ran}' was this turn's one call — the {dropped} call(s) after \
                     it were cancelled"
                ));
            } else if let (Some(failed), 1..) = (&aborted_by, dropped) {
                sink.notice(&format!(
                    "'{failed}' failed — cancelled the {dropped} call(s) that followed it in this \
                     response and cut the response short; the next round starts from the real error"
                ));
            }
            // Replay buffered results into history in call order — identical
            // rows and bookkeeping to the historical dispatch-then-record loop.
            // `ran_ok` remembers which calls actually EXECUTED (Dispatch::Ran):
            // the terminal check below must not honor a call that never ran.
            let mut ran_ok = vec![false; calls.len()];
            for (idx, (call, slot)) in calls.iter().zip(results.iter_mut()).enumerate() {
                // Failures and successes burn DIFFERENT budgets (see the
                // `turn_fuse` field doc): the same error coming back is
                // fixation, the same success coming back is a job mid-swing.
                if let Some(Dispatch::Ran(r) | Dispatch::Denied(r)) = slot.as_ref() {
                    let fuse = if r.is_error { self.turn_fuse } else { self.turn_fuse_ok };
                    if let Some(fuse) = fuse {
                        let key = (r.is_error, failure_signature_key(&r.content));
                        let n = fuse_counts.entry(key).or_insert(0);
                        *n += 1;
                        if *n >= fuse {
                            fuse_blown = true;
                            fuse_was_error = r.is_error;
                        }
                    }
                }
                match slot.take().expect("every call has a result") {
                    // Cancelled by the round abort: pair the tool_call id so the
                    // conversation stays valid, and nothing else — no rejection
                    // count (no policy said no), no read budget (nothing ran).
                    Dispatch::Cancelled(result) => {
                        self.history.push(Message::tool_result(&call.id, result.content));
                    }
                    Dispatch::Denied(result) => {
                        // Surface the denial and pair the tool_call id, but don't grow
                        // read-budget bookkeeping — nothing was read.
                        consecutive_rejections += 1;
                        self.history.push(Message::tool_result(&call.id, result.content));
                    }
                    Dispatch::Ran(result) => {
                        ran_ok[idx] = true;
                        consecutive_rejections = 0;
                        let stored = self.stored_tool_content(&result.content);
                        self.history.push(Message::tool_result(&call.id, stored));
                    }
                }
            }
            // A dispatched terminal tool (end_turn) closes the turn as soon as
            // its round's results are recorded — the model's explicit way to
            // stop under tool_choice:"required", where a no-tool-call response
            // can never be sampled. Breaking before the mid-turn injection lets
            // whatever happened meanwhile arrive in the next observation instead.
            // Only a call that RAN counts (A6): a cancelled or denied end_turn
            // never executed, and honoring it would let a failing chain swallow
            // the round that should react to the failure.
            if let Some(term) = &self.terminal_tool
                && calls.iter().zip(&ran_ok).any(|(c, ran)| *ran && &c.name == term) {
                    final_text = text;
                    completed = true;
                    break;
                }
            // Single-call mode: the turn's one call has run and its result is
            // in history — the turn is over, same exit as the terminal tool.
            // Rounds where nothing executed (all truncated/deduped/denied)
            // fall through: the turn hasn't spent its call yet.
            if self.single_call && single_done.is_some() {
                final_text = text;
                completed = true;
                break;
            }
            // Turn fuse (see the field doc): the same result text keeps coming
            // back — the model is looping, and more rounds of the same turn
            // will loop harder. End the turn; the embedder's failure counters
            // (fed via the sink) escalate the NEXT turn into a re-plan.
            if fuse_blown {
                let n = if fuse_was_error { self.turn_fuse } else { self.turn_fuse_ok };
                sink.notice(&format!(
                    "turn fused: the same tool result repeated {}× this turn — ending the turn \
                     so the next one can rethink instead of looping",
                    n.unwrap_or(0)
                ));
                final_text = text;
                completed = true;
                break;
            }
            // Mid-turn injection: everything that happened while the tools ran,
            // appended to the round's last tool result so the model reacts one
            // round later instead of one turn later.
            if let Some(inj) = &self.midturn_injector
                && let Some(extra) = inj()
                    && let Some(last) = self
                        .history
                        .iter_mut()
                        .rev()
                        .find(|m| m.role == lc_core::Role::Tool)
                    {
                        last.content.push_str(&extra);
                        // Reported only after the append landed (A1): the
                        // injection row must exist iff the served bytes do.
                        sink.injected(&extra);
                    }
            // Trip the breaker only between rounds, so every tool_call in the round
            // above already has a paired tool_result (history stays valid to resend).
            let cap = self.limits.max_consecutive_rejections;
            if cap > 0 && consecutive_rejections >= cap {
                rejected_stop = true;
                sink.notice(&format!(
                    "stopped: {consecutive_rejections} tool call(s) rejected in a row — halting so a denied action can't loop and burn budget (raise [limits].max_consecutive_rejections to allow more)"
                ));
                break;
            }
        }
        if !completed && !rejected_stop {
            if window_stop {
                // A13: a window-backstop refusal is its own stop reason —
                // labeling it "after N tool rounds" pointed every debugging
                // session at max_rounds, including round-1 refusals.
                sink.notice("stopped: the context window backstop refused the round");
            } else {
                sink.notice(&format!("stopped after {} tool rounds", self.max_rounds));
            }
        }

        self.session.turns += 1;
        self.session.prompt_tokens += total.prompt_tokens as u64;
        self.session.completion_tokens += total.completion_tokens as u64;
        self.session.cached_tokens += total.cached_tokens as u64;

        if let Some(p) = &self.session_path {
            let _ = session::save(p, &self.history);
        }
        Ok(Outcome { text: final_text, usage: total, rounds })
    }

    pub fn set_context_window(&mut self, w: Option<u32>) { self.context_window = w; }

    /// Override the working directory tools resolve relative paths against
    /// (defaults to the process cwd). Lets embedders like lc-eval run agents
    /// against isolated workspaces without touching the process-global cwd.
    pub fn set_cwd(&mut self, cwd: PathBuf) { self.cwd = cwd; }

    pub fn set_limits(&mut self, l: Limits) { self.limits = l; }

    /// Token budget for each round's memory recall (A11). Replaces the old
    /// crate-local const, which silently beat the embedder's env knob.
    pub fn set_recall_budget(&mut self, budget: usize) { self.recall_budget = budget; }

    /// Per-turn tool-round cap. `None` restores the default (50).
    pub fn set_max_rounds(&mut self, n: Option<usize>) {
        self.max_rounds = n.unwrap_or(MAX_ROUNDS).max(1);
    }

    pub fn set_cache_key(&mut self, key: Option<String>) { self.cache_key = key; }

    pub fn debug_cache_key(&self) -> Option<&str> { self.cache_key.as_deref() }

    pub fn set_params(&mut self, params: SamplingParams) { self.params = params; }

    /// Returns the current sampling params. Exposed for testing; not part of the stable API.
    pub fn debug_params(&self) -> &SamplingParams { &self.params }

    /// Cumulative savings telemetry for this process (session scope).
    pub fn session_stats(&self) -> StatsSnapshot { self.session.clone() }

    /// Tier-2: re-assemble the history as a Context, compact it, write it back.
    pub fn compact_now(&mut self, sink: &mut dyn EventSink) {
        let specs: Vec<_> = self.tools.values().map(|t| t.spec()).collect();
        let ctx = assemble::assemble(&self.system, &[], &self.history, &specs);
        let before = ctx.token_estimate();
        let compacted = self.compressor.compact(ctx);
        let after = compacted.token_estimate();
        self.session.compress_before_est += before as u64;
        self.session.compress_after_est += after as u64;
        self.system = compacted.system;
        // A compaction that is a pure front-trim (the bot's HorizonCompressor)
        // is recorded as a `trim` window op. Anything else is unrepresentable
        // in the op vocabulary (docs/INTERFACES.md §2): no row is written, the
        // per-turn context hash stops replaying, and the builder drops the
        // affected turns with a counted reason instead of rebuilding wrong
        // bytes — a compressor like that cannot ship against the journal.
        let dropped = self.history.len().saturating_sub(compacted.messages.len());
        let front_trim = dropped > 0 && self.history[dropped..] == compacted.messages[..];
        self.history = compacted.messages;
        if front_trim {
            sink.window_op(&WindowOp::Trim { n: dropped });
        }
        sink.notice(&format!("compacted context ~{before}→~{after} tokens"));
        if let Some(p) = &self.session_path { let _ = session::save(p, &self.history); }
    }

    #[cfg(test)]
    pub fn debug_system_after_compact(&self) -> &str { &self.system }

    #[cfg(test)]
    pub fn debug_history(&self) -> &[Message] { &self.history }

    #[cfg(test)]
    pub fn seed_history_for_test(&mut self, msgs: Vec<Message>) { self.history = msgs; }

    #[cfg(test)]
    pub fn debug_tool_spec_names(&self) -> Vec<String> {
        self.tools.values().map(|t| t.spec().name).collect()
    }

    /// Window backstop: keep the assembled context under `window_guard_pct`% of the
    /// model window. Escalating ladder — evict tool outputs, compact, trim oldest
    /// messages, shed recall snippets, hard-reset the history — so a perpetual
    /// session always converges below the window instead of wedging (live, 2026-07-21:
    /// a count-capped history of fat messages refused every turn for 2+ hours).
    /// Returns false only when the fixed overhead (system prompt + tool specs +
    /// current input) alone cannot fit; the caller must stop the turn.
    fn enforce_window(&mut self, snippets: &mut Vec<Snippet>, sink: &mut dyn EventSink) -> bool {
        let Some(window) = self.context_window else { return true };
        let limit = (self.limits.window_guard_pct as f32 / 100.0) * window as f32;
        let specs: Vec<_> = self.tools.values().map(|t| t.spec()).collect();
        let over = |system: &str, snips: &[Snippet], history: &[Message], specs: &[lc_core::ToolSpec]| {
            estimate(system, snips, history, specs) as f32 > limit
        };

        // 1. mechanical eviction of oldest non-stub tool outputs. The context
        // is assembled ONCE and the char total then updated by exact
        // per-eviction deltas (only the stubbed message's content changes) —
        // re-assembling per candidate made this loop quadratic in history
        // size, and each iteration also re-scanned from the front (A20).
        let mut chars =
            assemble::assemble(&self.system, snippets, &self.history, &specs).char_estimate();
        let over_chars = |chars: usize| (chars / 4) as f32 > limit;
        let mut evicted: Vec<(usize, String)> = vec![];
        if over_chars(chars) {
            for (i, m) in self.history.iter_mut().enumerate() {
                if m.role != Role::Tool || m.content.starts_with(EVICTED_PREFIX) {
                    continue;
                }
                // Only outputs big enough for the stub to be a real saving (see
                // MIN_EVICTABLE_CHARS) — otherwise this shreds the history a
                // few tokens at a time and still ends up over the limit.
                if m.content.len() < MIN_EVICTABLE_CHARS {
                    continue;
                }
                let before = m.content.chars().count();
                let kb = m.content.len() / 1024;
                m.content = format!("{EVICTED_PREFIX} {kb} KB tool output dropped to fit context]");
                // The op carries the exact replacement bytes: replay must
                // never depend on a stub-format constant shared across
                // languages (docs/INTERFACES.md §2).
                evicted.push((i, m.content.clone()));
                chars = chars - before + m.content.chars().count();
                if !over_chars(chars) {
                    break;
                }
            }
        }
        if !evicted.is_empty() {
            sink.notice(&format!("evicted {} tool output(s) to fit context window", evicted.len()));
            sink.window_op(&WindowOp::Evict { targets: evicted });
        }
        if !over(&self.system, snippets, &self.history, &specs) { return true; }

        // 2. heavier compaction (kompress summarization when enabled; no-op otherwise)
        self.compact_now(sink);
        if !over(&self.system, snippets, &self.history, &specs) { return true; }

        // 3. size-driven trim: drop the oldest messages — whole tool-call groups,
        // never splitting a call from its results — until the estimate fits. A
        // count horizon (the compressor) bounds message COUNT; only a size target
        // guarantees convergence, since a horizon's worth of fat messages can
        // exceed any window with zero evictable tool outputs left.
        let mut trimmed = 0usize;
        while over(&self.system, snippets, &self.history, &specs)
            && self.history.len() > TRIM_FLOOR_MESSAGES
        {
            let mut cut = 1;
            while cut < self.history.len() && self.history[cut].role == Role::Tool {
                cut += 1;
            }
            if self.history.len() - cut < TRIM_FLOOR_MESSAGES { break; }
            self.history.drain(..cut);
            trimmed += cut;
        }
        if trimmed > 0 {
            sink.notice(&format!("trimmed {trimmed} oldest message(s) to fit context window"));
            // Consecutive front-drains collapse to one contiguous front run.
            sink.window_op(&WindowOp::Trim { n: trimmed });
            if let Some(p) = &self.session_path { let _ = session::save(p, &self.history); }
        }
        if !over(&self.system, snippets, &self.history, &specs) { return true; }

        // 4. shed the recall snippets — they are re-derived fresh next turn, and
        // a turn without memory beats a dead turn.
        if !snippets.is_empty() {
            snippets.clear();
            sink.notice("dropped recall snippets to fit context window");
            if !over(&self.system, snippets, &self.history, &specs) { return true; }
        }

        // 5. hard reset. In a perpetual session "cannot fit" must be a state to
        // recover from, not an error to report — durable memory lives outside
        // the context (diary, episode log), so OLD history is disposable. The
        // newest user message and everything after it survive (A5): those are
        // the current turn's observation and its already-executed rounds —
        // real actions whose results the model must still see. A marker in
        // front tells the model why its earlier past is gone. The empty-retry
        // nudge doesn't count as that anchor: on a retry round it IS the
        // newest user message, and keeping from it would serve
        // [RESET_NOTE][nudge] with no world state — anchor on the newest user
        // message that is not the nudge (the current observation) instead.
        let keep_from = self
            .history
            .iter()
            .rposition(|m| m.role == Role::User && m.content != EMPTY_RETRY_NOTE)
            .unwrap_or(self.history.len());
        let removed: Vec<usize> = (0..keep_from).collect();
        let kept = self.history.split_off(keep_from);
        self.history.clear();
        self.history.push(Message::user(RESET_NOTE));
        self.history.extend(kept);
        sink.window_op(&WindowOp::Reset { removed, note: RESET_NOTE.to_string() });
        sink.notice("context hard reset: conversation history dropped to fit the model window");
        if let Some(p) = &self.session_path { let _ = session::save(p, &self.history); }
        if !over(&self.system, snippets, &self.history, &specs) { return true; }

        // 6. thrashing guard — fixed overhead alone exceeds the window; never
        // send a request that would 400.
        sink.notice("context exceeds window even after eviction + compaction; stopping turn");
        false
    }

    /// The exact history entry a Ran result gets (the read cap) — one
    /// implementation, so the stream-error salvage path stores rows
    /// byte-identical to the normal replay loop's.
    fn stored_tool_content(&mut self, content: &str) -> String {
        let (capped, _) = truncate(content, self.limits.read_cap_bytes, TruncateHint::HeadTail);
        capped
    }

    /// Stream-error salvage (A4): push the round's partial assistant message —
    /// its dispatched calls only — and their real results into history. Calls
    /// the error left undispatched are dropped: nothing ran, so there is no
    /// result to pair and no world effect to remember. Truncated-call stubs
    /// are dropped for the same reason (their paired error results are only
    /// fed on the normal path). Returns whether anything was recorded.
    fn record_partial_round(
        &mut self,
        text: &str,
        calls: &[Call],
        results: &mut [Option<Dispatch>],
    ) -> bool {
        let executed: Vec<usize> = (0..calls.len()).filter(|&i| results[i].is_some()).collect();
        if executed.is_empty() && text.is_empty() {
            return false;
        }
        let mut assistant = Message::assistant(text);
        assistant.tool_calls = executed.iter().map(|&i| calls[i].clone()).collect();
        self.history.push(assistant);
        for &i in &executed {
            match results[i].take().expect("filtered on is_some") {
                Dispatch::Cancelled(r) | Dispatch::Denied(r) => {
                    self.history.push(Message::tool_result(&calls[i].id, r.content));
                }
                Dispatch::Ran(r) => {
                    let stored = self.stored_tool_content(&r.content);
                    self.history.push(Message::tool_result(&calls[i].id, stored));
                }
            }
        }
        true
    }

    /// A7: drop this turn's still-provisional trailing user messages (the
    /// observation, plus any empty-retry nudges) after a send that failed
    /// before anything was recorded. Content-checked so a reset marker or any
    /// older user message can never be popped by mistake.
    fn discard_provisional_input(
        &mut self,
        provisional_users: &mut usize,
        input: &str,
        sink: &mut dyn EventSink,
    ) {
        let mut popped = 0usize;
        while *provisional_users > 0 {
            let ours = self.history.last().is_some_and(|m| {
                m.role == Role::User && (m.content == input || m.content == EMPTY_RETRY_NOTE)
            });
            if !ours {
                break;
            }
            self.history.pop();
            *provisional_users -= 1;
            popped += 1;
        }
        if popped > 0 {
            sink.notice(&format!(
                "discarded {popped} undelivered user message(s) after the failed send"
            ));
            if let Some(p) = &self.session_path {
                let _ = session::save(p, &self.history);
            }
        }
    }

    /// Current limits. Exposed for testing; not part of the stable API.
    pub fn debug_limits(&self) -> &Limits { &self.limits }

    /// Returns the current system prompt. Exposed for testing; not part of the stable API.
    pub fn debug_system(&self) -> &str { &self.system }

    /// Returns sorted tool names. Exposed for testing; not part of the stable API.
    pub fn tool_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tools.keys().cloned().collect();
        names.sort();
        names
    }

    /// Error for a call to a tool that doesn't exist. Lists the real surface —
    /// a bare "unknown tool" leaves a hallucinating model free to guess again
    /// (live 2026-07-22: `exit`, `resource_gatherer`).
    fn unknown_tool_err(&self, name: &str) -> ToolResult {
        ToolResult::err(format!(
            "unknown tool '{name}' — the only tools are: {}",
            self.tool_names().join(", ")
        ))
    }

    /// Synchronous dispatch prologue for the stream-dispatch path: tool lookup,
    /// `tool_started`, policy check. Returns the run future without awaiting it
    /// so the turn loop can poll it alongside the response stream. `Ask` is
    /// deferred (`NeedsAsk`) because the permission prompt needs the sink held
    /// across an await, which the stream loop cannot do.
    fn start_dispatch<'a>(&'a self, call: &Call, sink: &mut dyn EventSink) -> Start<'a> {
        let Some(tool) = self.tools.get(&call.name) else {
            return Start::Ready(Dispatch::Ran(self.unknown_tool_err(&call.name)));
        };
        sink.tool_started(&call.name, &call.arguments);
        let action = tool.action(&call.arguments);
        match self.policy.check(&action) {
            Decision::Allow => {}
            Decision::Deny => return Start::Ready(Dispatch::Denied(ToolResult::err(DENY_MSG))),
            Decision::Ask => return Start::NeedsAsk,
        }
        let cx = ToolCx { cwd: self.cwd.clone() };
        let args = call.arguments.clone();
        Start::Run(Box::pin(async move { tool.run(args, &cx).await }))
    }

    /// Continuation for a call whose prologue answered `NeedsAsk` — `tool_started`
    /// has already fired, so this only asks and runs.
    async fn finish_ask_dispatch(&self, call: &Call, sink: &mut dyn EventSink) -> Dispatch {
        let Some(tool) = self.tools.get(&call.name) else {
            return Dispatch::Ran(self.unknown_tool_err(&call.name));
        };
        let action = tool.action(&call.arguments);
        match sink.ask_permission(&action).await {
            PermissionChoice::Deny => return Dispatch::Denied(ToolResult::err(DENY_MSG)),
            PermissionChoice::AllowOnce => {}
            PermissionChoice::AllowAndRemember { allow_bash_entry } => {
                self.policy.add_allow_bash(&allow_bash_entry);
                sink.notice(&format!("added to allow_bash: {allow_bash_entry}"));
            }
        }
        let cx = ToolCx { cwd: self.cwd.clone() };
        Dispatch::Ran(tool.run(call.arguments.clone(), &cx).await)
    }
}

/// Outcome of dispatching one tool call. `Denied` means a permission check (policy
/// or the user) blocked it; the turn loop counts these to break a rejection loop
/// early instead of retrying up to MAX_ROUNDS. `Cancelled` means an earlier call in
/// the same round failed and `abort_round_on_error` dropped this one unexecuted —
/// it is bookkeeping, not evidence, so it feeds neither the rejection breaker nor
/// the turn fuse. Every variant carries a `ToolResult` that still flows to the sink
/// and into history so every tool_call id stays paired.
enum Dispatch {
    Ran(ToolResult),
    Denied(ToolResult),
    Cancelled(ToolResult),
}

impl Dispatch {
    fn result(&self) -> &ToolResult {
        let (Self::Ran(r) | Self::Denied(r) | Self::Cancelled(r)) = self;
        r
    }
}

/// Fill in `Cancelled` results for calls the round abort dropped, reporting each
/// to the sink exactly like a real result so logs and displays stay complete.
/// A free function (not a method) so it can take the sink and the round's buffers
/// mutably without fighting the in-flight `&self` borrow.
fn cancel_remaining(
    cancel: &ToolResult,
    calls: &[Call],
    idxs: Vec<usize>,
    results: &mut [Option<Dispatch>],
    sink: &mut dyn EventSink,
) {
    for i in idxs {
        sink.tool_cancelled(&calls[i].name, cancel);
        results[i] = Some(Dispatch::Cancelled(cancel.clone()));
    }
}

/// The paired result a cancelled call gets: short (it repeats once per dropped
/// call), and it names the tool that actually failed so the model looks at that
/// error instead of at the cancellation. It asks for a re-plan, NOT for smaller
/// responses — chaining calls is wanted; what the model must not do is carry on
/// with a chain whose premise just died, or re-send it unchanged.
fn cancelled_result(failed_tool: &str) -> ToolResult {
    ToolResult::err(format!(
        "not executed — '{failed_tool}' failed earlier in this same response, so every call \
         after it was cancelled: they assumed a state that never happened."
    ))
}

/// The paired result a call dropped by single-call mode gets: the contract
/// fact ("a turn runs one call") plus which call this turn's was — facts about
/// what happened to the calls, never what to do about it. Mirrors the
/// duplicate-call refusal's register.
fn single_call_cancelled_result(ran_tool: &str) -> ToolResult {
    ToolResult::err(format!(
        "not executed — a turn runs one call, and '{ran_tool}' was this turn's; the calls \
         after it were cancelled."
    ))
}

/// Outcome of the stream-dispatch prologue. `Run` carries the not-yet-awaited
/// tool future (borrows the agent's tool table); `Ready` is an immediately
/// available result (unknown tool, policy deny); `NeedsAsk` defers the call to
/// post-stream dispatch so the permission prompt can await on the sink.
enum Start<'a> {
    Run(futures::future::BoxFuture<'a, ToolResult>),
    Ready(Dispatch),
    NeedsAsk,
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use lc_core::*;
    use serde_json::{json, Value};
    use std::sync::Mutex;

    // Fake model: yields a scripted sequence of events per call.
    struct ScriptModel {
        scripts: Mutex<std::collections::VecDeque<Vec<Event>>>,
    }
    #[async_trait]
    impl Model for ScriptModel {
        async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
            let evs = self
                .scripts
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| vec![Event::Done { usage: Usage::default() }]);
            Ok(Box::pin(futures::stream::iter(evs.into_iter().map(Ok))))
        }
    }

    struct EchoTool;
    #[async_trait]
    impl Tool for EchoTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "echo".into(),
                description: "echo".into(),
                parameters: json!({"type":"object"}),
            }
        }
        async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
            ToolResult::ok(input["msg"].as_str().unwrap_or("").to_string())
        }
    }

    struct AllowAll;
    impl Policy for AllowAll {
        fn check(&self, _a: &Action) -> Decision {
            Decision::Allow
        }
    }

    struct DenyAll;
    impl Policy for DenyAll {
        fn check(&self, _a: &Action) -> Decision {
            Decision::Deny
        }
    }

    struct AskAll;
    impl Policy for AskAll {
        fn check(&self, _a: &Action) -> Decision {
            Decision::Ask
        }
    }

    #[derive(Default)]
    struct CollectSink {
        text: String,
        tools: Vec<String>,
        asked: usize,
        finished: Vec<(String, bool, String)>,
        notices: Vec<String>,
        rounds: Vec<usize>,
        window_ops: Vec<WindowOp>,
        injected: Vec<String>,
        nudges: Vec<String>,
        truncated: Vec<(String, String, String, String)>,
        contexts: Vec<Context>,
    }
    #[async_trait]
    impl EventSink for CollectSink {
        fn text(&mut self, d: &str) { self.text.push_str(d); }
        fn tool_started(&mut self, name: &str, _i: &Value) { self.tools.push(name.into()); }
        fn tool_finished(&mut self, n: &str, r: &ToolResult) {
            self.finished.push((n.into(), r.is_error, r.content.clone()));
        }
        fn notice(&mut self, m: &str) { self.notices.push(m.to_string()); }
        fn round_started(&mut self, n: usize) { self.rounds.push(n); }
        fn window_op(&mut self, op: &WindowOp) { self.window_ops.push(op.clone()); }
        fn context_sent(&mut self, ctx: &Context) { self.contexts.push(ctx.clone()); }
        fn injected(&mut self, text: &str) { self.injected.push(text.to_string()); }
        fn nudge(&mut self, text: &str) { self.nudges.push(text.to_string()); }
        fn truncated_call(&mut self, id: &str, name: &str, raw: &str, reason: &str) {
            self.truncated.push((id.into(), name.into(), raw.into(), reason.into()));
        }
        async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice {
            self.asked += 1;
            PermissionChoice::AllowOnce
        }
    }

    // A model that always returns a tool call — never stops on its own.
    struct LoopModel;
    #[async_trait]
    impl Model for LoopModel {
        async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
            let call = Call { id: "loop-id".into(), name: "echo".into(), arguments: json!({"msg": "x"}) };
            let evs = vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }];
            Ok(Box::pin(futures::stream::iter(evs.into_iter().map(Ok))))
        }
    }

    #[derive(Default)]
    struct DenySink {
        text: String,
        tools: Vec<String>,
        finished: Vec<(String, bool, String)>,
    }
    #[async_trait]
    impl EventSink for DenySink {
        fn text(&mut self, d: &str) {
            self.text.push_str(d);
        }
        fn tool_started(&mut self, name: &str, _i: &Value) {
            self.tools.push(name.into());
        }
        fn tool_finished(&mut self, n: &str, r: &ToolResult) {
            self.finished.push((n.into(), r.is_error, r.content.clone()));
        }
        fn notice(&mut self, _m: &str) {}
        async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice {
            PermissionChoice::Deny
        }
    }

    use lc_rag::NoopMemory;

    // Identity compressor (was lc_kompress::NoopCompressor before vendoring).
    struct NoopCompressor;
    impl lc_core::Compressor for NoopCompressor {
        fn compress(&self, c: lc_core::Context) -> lc_core::Context { c }
        fn compact(&self, c: lc_core::Context) -> lc_core::Context { c }
    }

    struct NamedTool(&'static str);
    #[async_trait]
    impl Tool for NamedTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec { name: self.0.into(), description: "x".into(), parameters: json!({"type":"object"}) }
        }
        async fn run(&self, _i: Value, _cx: &ToolCx) -> ToolResult { ToolResult::ok("") }
    }

    struct FloodTool;
    #[async_trait]
    impl Tool for FloodTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec { name: "flood".into(), description: "flood".into(), parameters: json!({"type":"object"}) }
        }
        async fn run(&self, _i: Value, _cx: &ToolCx) -> ToolResult {
            ToolResult::ok("X".repeat(50_000))
        }
    }

    #[test]
    fn tool_specs_are_name_ordered_regardless_of_insertion() {
        let a = Agent::new(
            Box::new(ScriptModel { scripts: Mutex::new(std::collections::VecDeque::new()) }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(NamedTool("zebra")), Box::new(NamedTool("alpha")), Box::new(NamedTool("mango"))],
            Box::new(AllowAll), "sys".into(), None,
        );
        assert_eq!(a.debug_tool_spec_names(), vec!["alpha", "mango", "zebra"]);
    }

    // Records each request's SamplingParams so retry-path adjustments are
    // assertable, then plays the scripted events like ScriptModel.
    struct RecordingModel {
        scripts: Mutex<std::collections::VecDeque<Vec<Event>>>,
        params: std::sync::Arc<Mutex<Vec<SamplingParams>>>,
    }
    #[async_trait]
    impl Model for RecordingModel {
        async fn complete(&self, req: Request) -> Result<EventStream, Error> {
            self.params.lock().unwrap().push(req.params.clone());
            let evs = self
                .scripts
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| vec![Event::Done { usage: Usage::default() }]);
            Ok(Box::pin(futures::stream::iter(evs.into_iter().map(Ok))))
        }
    }

    #[tokio::test]
    async fn rounds_after_the_first_run_no_think() {
        // Round 1 may think (params untouched); every later round of the same
        // turn is follow-through and must request thinking=false — re-thinking
        // per round cost ~40 s/round on the bench. Unconditional: even an
        // explicit Some(true) turn thinks only on round 1.
        let call = Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"hi"}) };
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let model = RecordingModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
                vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
            ])),
            params: seen.clone(),
        };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None);
        a.set_params(SamplingParams { thinking: None, ..Default::default() });
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].thinking, None, "round 1 keeps the turn's params");
        assert_eq!(seen[1].thinking, Some(false), "round 2 is follow-through: no-think");
    }

    #[tokio::test]
    async fn explicit_think_true_still_one_think_per_turn() {
        // The bot always sends thinking=Some(true) (2026-07-24 directive) —
        // the one-think-per-turn downgrade must still apply to rounds 2+ or
        // every follow-through round pays full think latency.
        let call = Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"hi"}) };
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let model = RecordingModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
                vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
            ])),
            params: seen.clone(),
        };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None);
        a.set_params(SamplingParams { thinking: Some(true), ..Default::default() });
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen[0].thinking, Some(true), "round 1 thinks");
        assert_eq!(seen[1].thinking, Some(false), "round 2 is follow-through: no-think");
    }

    #[tokio::test]
    async fn reasoning_only_retry_disables_thinking() {
        // First response: all reasoning, no call, no text — the overrun case.
        // The retry request must carry thinking=false (produce the action NOW),
        // regardless of what the turn's params say. bench-20260723-110027:
        // boosted re-thinks spiraled 40–90 s and ate 2 of every 3 turns.
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let model = RecordingModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::ReasoningDelta("hmm, let me think forever".into()),
                     Event::Done { usage: Usage::default() }],
                vec![Event::TextDelta("acting".into()), Event::Done { usage: Usage::default() }],
            ])),
            params: seen.clone(),
        };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None);
        a.set_params(SamplingParams { thinking: None, max_tokens: 100, ..Default::default() });
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2, "one overrun + one retry");
        assert_eq!(seen[0].thinking, None, "first attempt uses the turn's params");
        assert_eq!(seen[1].thinking, Some(false), "retry must run no-think");
        assert!(seen[1].max_tokens >= 100, "boost never shrinks the budget");
    }

    #[tokio::test]
    async fn tool_result_is_capped_before_entering_history() {
        let call = Call { id: "f1".into(), name: "flood".into(), arguments: json!({}) };
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(FloodTool)], Box::new(AllowAll), "sys".into(), None);
        a.set_limits(lc_core::Limits { read_cap_bytes: 1000, ..Default::default() });
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        // the tool message stored in history must be capped (1000 + marker), not 50k
        let tool_msg = a.debug_history().iter().find(|m| m.role == lc_core::Role::Tool).unwrap();
        assert!(tool_msg.content.len() < 1500, "len={}", tool_msg.content.len());
        assert!(tool_msg.content.contains("truncated"));
    }

    #[tokio::test]
    async fn midturn_injector_appends_to_last_tool_result() {
        let call = Call { id: "f1".into(), name: "flood".into(), arguments: json!({}) };
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(FloodTool)], Box::new(AllowAll), "sys".into(), None);
        a.set_midturn_injector(Box::new(|| Some("\n[meanwhile] creeper NE7".into())));
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let tool_msg = a.debug_history().iter().find(|m| m.role == lc_core::Role::Tool).unwrap();
        assert!(tool_msg.content.ends_with("\n[meanwhile] creeper NE7"),
            "tool result should carry the injected context, got: ...{}",
            &tool_msg.content[tool_msg.content.len().saturating_sub(60)..]);
    }

    // A compressor that tags system to prove compact ran.
    struct MarkCompactor;
    impl lc_core::Compressor for MarkCompactor {
        fn compress(&self, c: lc_core::Context) -> lc_core::Context { c }
        fn compact(&self, mut c: lc_core::Context) -> lc_core::Context { c.system.push_str("[compacted]"); c }
    }

    #[tokio::test]
    async fn compact_now_runs_compact_on_history() {
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(MarkCompactor), Box::new(lc_rag::NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        let mut sink = CollectSink::default();
        a.turn("hi", &mut sink).await.unwrap();        // seed some history
        a.compact_now(&mut sink);
        assert!(a.debug_system_after_compact().contains("[compacted]"));
    }

    #[tokio::test]
    async fn over_window_triggers_compaction_notice() {
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(MarkCompactor),
            Box::new(lc_rag::NoopMemory), vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(50));
        a.seed_history_for_test(vec![Message::tool_result("c", "Z".repeat(800))]);
        let mut sink = CollectSink::default();
        a.turn("hi", &mut sink).await.unwrap();
        assert!(sink.notices.iter().any(|n| n.contains("evicted") || n.contains("compact") || n.contains("context")),
            "expected a backstop notice, got {:?}", sink.notices);
    }

    #[tokio::test]
    async fn backstop_evicts_oldest_tool_output_when_over_window() {
        // No model rounds needed beyond one text reply; we pre-load oversized history.
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(100));         // tiny window
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(vec![
            Message::tool_result("c1", "A".repeat(2000)),   // ~500 tok — way over 90 of 100
            Message::user("now answer"),
        ]);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let tool_msg = a.debug_history().iter().find(|m| m.role == lc_core::Role::Tool).unwrap();
        assert!(tool_msg.content.contains("evicted"), "oldest tool output stubbed: {}", tool_msg.content);
    }

    #[tokio::test]
    async fn window_guard_counts_and_sheds_recall_snippets() {
        // Regression (emil live, 2026-07-19): system+history fit the window, but
        // assemble() then injected the memory-recall block, pushing the real
        // request over the model window — a guaranteed 400 the guard never saw.
        // The guard must count the snippets it is about to send — and since the
        // forever-session fix, shed them (they are re-derived next turn) rather
        // than refuse the round.
        struct FatMem;
        impl lc_core::Memory for FatMem {
            fn recall(&self, _q: &str, _b: lc_core::TokenBudget) -> Vec<lc_core::Snippet> {
                vec![lc_core::Snippet { source: "mem/fat.md".into(), text: "Z".repeat(2000) }]
            }
        }
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(FatMem),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(200)); // sys + small history fit; +~500 tok snippet does not
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(vec![Message::tool_result("c1", "A".repeat(200))]);
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();
        assert!(sink.notices.iter().any(|n| n.contains("dropped recall snippets")),
            "guard must count and shed recall snippets: {:?}", sink.notices);
        assert!(!sink.notices.iter().any(|n| n.contains("context exceeds window")),
            "shedding snippets must let the round proceed: {:?}", sink.notices);
        assert_eq!(out.text, "ok", "the model round must run after shedding");
    }

    #[tokio::test]
    async fn backstop_trims_oldest_messages_when_eviction_is_not_enough() {
        // Live wedge (2026-07-21): a count-capped horizon of fat user/assistant
        // messages (event bursts, reasoning) held ~24k estimated tokens against a
        // 10k guard with zero evictable tool outputs — every turn refused, forever.
        // The backstop must trim by SIZE until the estimate fits.
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(1200));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(
            (0..20).map(|i| Message::user(format!("m{i}: {}", "E".repeat(300)))).collect(),
        );
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();
        assert!(sink.notices.iter().any(|n| n.contains("trimmed")),
            "expected a trim notice: {:?}", sink.notices);
        assert!(!a.debug_history().iter().any(|m| m.content.starts_with("m0:")),
            "oldest message must be gone");
        assert!(a.debug_history().iter().any(|m| m.content == "go"),
            "current input must survive the trim");
        assert_eq!(out.text, "ok", "the round must proceed after trimming");
    }

    #[tokio::test]
    async fn backstop_hard_resets_rather_than_wedging_forever() {
        // Even the trim floor's worth of messages can exceed a small window. A
        // forever session must reset to the current input and continue — never
        // enter a state that only a human restart exits.
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(200));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(
            (0..8).map(|i| Message::user(format!("m{i}: {}", "E".repeat(2000)))).collect(),
        );
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();
        assert!(sink.notices.iter().any(|n| n.contains("context hard reset")),
            "expected a hard-reset notice: {:?}", sink.notices);
        assert_eq!(a.debug_history()[0].content, RESET_NOTE,
            "reset marker must lead the history");
        assert!(a.debug_history().iter().any(|m| m.content == "go"),
            "current input must survive the reset");
        assert_eq!(out.text, "ok", "the round must proceed after the reset");
    }

    #[tokio::test]
    async fn backstop_thrashing_guard_stops_turn_with_notice() {
        let model = ScriptModel { scripts: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("never reached".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "S".repeat(4000), None);  // system prompt alone blows tiny window
        a.set_context_window(Some(10));
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert!(sink.notices.iter().any(|n| n.contains("context")), "thrashing notice: {:?}", sink.notices);
    }

    fn agent_with(model: ScriptModel) -> Agent {
        Agent::new(
            Box::new(model),
            Box::new(NoopCompressor),
            Box::new(NoopMemory),
            vec![Box::new(EchoTool)],
            Box::new(AllowAll),
            "sys".into(),
            None,
        )
    }

    fn agent_with_policy(model: ScriptModel, policy: Box<dyn Policy>) -> Agent {
        Agent::new(
            Box::new(model),
            Box::new(NoopCompressor),
            Box::new(NoopMemory),
            vec![Box::new(EchoTool)],
            policy,
            "sys".into(),
            None,
        )
    }

    fn two_round_model() -> ScriptModel {
        let call = Call { id: "c2".into(), name: "echo".into(), arguments: json!({"msg": "hi"}) };
        ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
                vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
            ])),
        }
    }

    #[tokio::test]
    async fn empty_response_is_retried_then_real_answer_lands() {
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::Done { usage: Usage::default() }], // flake: no text, no calls
                vec![Event::TextDelta("real answer".into()), Event::Done { usage: Usage::default() }],
            ])),
        };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        let out = a.turn("hi", &mut sink).await.unwrap();
        assert_eq!(out.text, "real answer");
        assert!(sink.notices.iter().any(|n| n.contains("empty model response")),
            "retry must be visible: {:?}", sink.notices);
        // the flake round was dropped: exactly user + one assistant message remain
        assert!(!a.debug_history().iter().any(
            |m| m.role == Role::Assistant && m.content.is_empty() && m.tool_calls.is_empty()
        ), "empty assistant message must not persist in history");
    }

    #[tokio::test]
    async fn persistently_empty_responses_end_turn_loudly() {
        let scripts: Vec<Vec<Event>> =
            (0..MAX_EMPTY_RESPONSES + 1).map(|_| vec![Event::Done { usage: Usage::default() }]).collect();
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(scripts)) };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        let out = a.turn("hi", &mut sink).await.unwrap();
        assert_eq!(out.text, "");
        assert_eq!(out.rounds, MAX_EMPTY_RESPONSES + 1, "retries consume rounds");
        assert!(sink.notices.iter().any(|n| n.contains("kept returning empty")),
            "giving up must be loud: {:?}", sink.notices);
    }

    #[tokio::test]
    async fn text_only_turn_streams_and_returns() {
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![vec![
                Event::TextDelta("hel".into()),
                Event::TextDelta("lo".into()),
                Event::Done { usage: Usage { prompt_tokens: 3, completion_tokens: 2, cached_tokens: 0 } },
            ]])),
        };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        let out = a.turn("hi", &mut sink).await.unwrap();
        assert_eq!(out.text, "hello");
        assert_eq!(sink.text, "hello");
        assert_eq!(out.usage.completion_tokens, 2);
    }

    #[tokio::test]
    async fn tool_call_round_then_final_text() {
        let call = Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"pong"}) };
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }], // round 1: ask for tool
                vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }], // round 2: final
            ])),
        };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        let out = a.turn("use the tool", &mut sink).await.unwrap();
        assert_eq!(sink.tools, vec!["echo"]);
        assert_eq!(out.text, "done");
    }

    #[tokio::test]
    async fn denied_tool_is_not_run_and_error_fed_back() {
        let mut a = agent_with_policy(two_round_model(), Box::new(DenyAll));
        let mut sink = CollectSink::default();
        let out = a.turn("use echo", &mut sink).await.unwrap();
        // Tool was started (policy check happens after tool_started)
        assert_eq!(sink.tools, vec!["echo"]);
        // The finished record must show is_error=true and "permission denied"
        assert_eq!(sink.finished.len(), 1);
        let (name, is_error, content) = &sink.finished[0];
        assert_eq!(name, "echo");
        assert!(is_error, "expected is_error=true but got false");
        assert!(
            content.contains("will not be allowed if retried"),
            "expected the terminal denial message, got: {content}"
        );
        // The turn now STOPS on the denial (default cap=1) rather than letting the
        // model retry into round two — so no final text, and a stop notice fires.
        assert_eq!(out.text, "");
        assert!(
            sink.notices.iter().any(|n| n.contains("rejected")),
            "expected a rejection-stop notice, got: {:?}", sink.notices,
        );
    }

    #[tokio::test]
    async fn ask_denied_by_user_blocks_tool() {
        let mut a = agent_with_policy(two_round_model(), Box::new(AskAll));
        let mut sink = DenySink::default();
        let out = a.turn("use echo", &mut sink).await.unwrap();
        // Tool was started
        assert_eq!(sink.tools, vec!["echo"]);
        // The finished record must show is_error=true (user denied the ask)
        assert_eq!(sink.finished.len(), 1);
        let (name, is_error, content) = &sink.finished[0];
        assert_eq!(name, "echo");
        assert!(is_error, "expected is_error=true but got false");
        assert!(
            content.contains("will not be allowed if retried"),
            "expected the terminal DENY_MSG in content, got: {content}"
        );
        // A user "deny" now halts the turn (default cap=1) instead of the model
        // retrying into round two — so there is no final text.
        assert_eq!(out.text, "");
    }

    #[derive(Default)]
    struct RememberSink { added: Vec<String> }
    #[async_trait]
    impl EventSink for RememberSink {
        fn text(&mut self, _d: &str) {}
        fn tool_started(&mut self, _n: &str, _i: &Value) {}
        fn tool_finished(&mut self, _n: &str, _r: &ToolResult) {}
        fn notice(&mut self, m: &str) { self.added.push(m.to_string()); }
        async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice {
            PermissionChoice::AllowAndRemember { allow_bash_entry: "echo ".into() }
        }
    }

    // A policy that always Asks and records the prefixes dispatch grants, so the
    // AllowAndRemember path can be verified end-to-end.
    struct RecordAsk { added: std::sync::Arc<Mutex<Vec<String>>> }
    impl Policy for RecordAsk {
        fn check(&self, _a: &Action) -> Decision { Decision::Ask }
        fn add_allow_bash(&self, e: &str) { self.added.lock().unwrap().push(e.to_string()); }
    }

    #[tokio::test]
    async fn allow_and_remember_grants_then_runs_tool() {
        // EchoTool.action() is ReadOnly; RecordAsk forces the Ask path and records
        // the grant so we can verify dispatch called add_allow_bash, then ran the tool.
        let added = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        let policy = RecordAsk { added: added.clone() };
        let mut a = Agent::new(
            Box::new(two_round_model()),
            Box::new(NoopCompressor),
            Box::new(NoopMemory),
            vec![Box::new(EchoTool)],
            Box::new(policy),
            "sys".into(),
            None,
        );
        let mut sink = RememberSink::default();
        let out = a.turn("use echo", &mut sink).await.unwrap();
        assert_eq!(out.text, "ok");                                    // tool ran (round 2 → "ok")
        assert_eq!(*added.lock().unwrap(), vec!["echo ".to_string()]); // dispatch granted the prefix
        assert!(sink.added.iter().any(|n| n.contains("echo ")), "notice: {:?}", sink.added);
    }

    // A compressor that shrinks the context so before > after (savings are observable).
    struct Shrinker;
    impl Compressor for Shrinker {
        fn compress(&self, mut c: Context) -> Context {
            c.system = String::new();
            for m in &mut c.messages { m.content = String::new(); }
            c
        }
    }

    #[tokio::test]
    async fn session_stats_records_compression_savings() {
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![vec![
                Event::TextDelta("ok".into()),
                Event::Done { usage: Usage::default() },
            ]])),
        };
        // Long system → before estimate is clearly > 0; Shrinker empties it → after 0.
        let mut a = Agent::new(Box::new(model), Box::new(Shrinker), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll),
            "a system prompt long enough to estimate to several tokens".into(), None);
        let mut sink = CollectSink::default();
        a.turn("hello", &mut sink).await.unwrap();
        let s = a.session_stats();
        assert_eq!(s.turns, 1);
        assert!(s.compress_before_est > 0, "before should be non-zero");
        assert!(s.compress_after_est < s.compress_before_est, "compression should shrink");
        assert!(s.compress_saved_est() > 0);
    }

    #[tokio::test]
    async fn session_stats_accumulates_usage_and_cached_tokens() {
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![vec![
                Event::TextDelta("ok".into()),
                Event::Done { usage: Usage { prompt_tokens: 100, completion_tokens: 12, cached_tokens: 70 } },
            ]])),
        };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        a.turn("hi", &mut sink).await.unwrap();
        let s = a.session_stats();
        assert_eq!(s.turns, 1);
        assert_eq!(s.prompt_tokens, 100);
        assert_eq!(s.completion_tokens, 12);
        assert_eq!(s.cached_tokens, 70);
    }

    #[tokio::test]
    async fn tool_call_error_is_surfaced_not_executed_and_turn_continues() {
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![
                Event::ToolCallError {
                    id: "bad1".into(), name: "echo".into(),
                    raw_args: "{\"msg\":\"tru".into(),
                    reason: "response truncated at max_tokens (finish_reason=length)".into(),
                },
                Event::Done { usage: Usage::default() },
            ],
            vec![Event::TextDelta("recovered".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();

        // the tool was never executed (never tool_started)
        assert!(sink.tools.is_empty(), "tool must not start, got {:?}", sink.tools);
        // an error result was fed back into history for the truncated call
        let tool_msg = a.debug_history().iter().find(|m| m.role == lc_core::Role::Tool).unwrap();
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("bad1"));
        assert!(tool_msg.content.contains("truncated") || tool_msg.content.contains("invalid"));
        // the truncated call is recorded as a stub on the assistant turn so its id
        // pairs with the tool_result (an unpaired tool_result is a provider 400), and
        // its args are an empty object so re-serialization yields "{}" not "null".
        let stub_owner = a.debug_history().iter()
            .find(|m| m.tool_calls.iter().any(|c| c.id == "bad1"))
            .expect("an assistant message must record the truncated call's id for pairing");
        let stub = stub_owner.tool_calls.iter().find(|c| c.id == "bad1").unwrap();
        assert_eq!(stub.arguments, json!({}), "stub args must be an empty object, not null");
        // the turn recovered on the next round
        assert_eq!(out.text, "recovered");
    }

    struct CaptureModel { seen: std::sync::Arc<Mutex<Option<Option<String>>>> }
    #[async_trait]
    impl Model for CaptureModel {
        async fn complete(&self, req: Request) -> Result<EventStream, Error> {
            *self.seen.lock().unwrap() = Some(req.cache_key.clone());
            Ok(Box::pin(futures::stream::iter(
                vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }]
                    .into_iter().map(Ok))))
        }
    }

    #[tokio::test]
    async fn agent_attaches_configured_cache_key_to_requests() {
        let seen = std::sync::Arc::new(Mutex::new(None));
        let mut a = Agent::new(
            Box::new(CaptureModel { seen: seen.clone() }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None,
        );
        a.set_cache_key(Some("sess-xyz".into()));
        let mut sink = CollectSink::default();
        a.turn("hi", &mut sink).await.unwrap();
        assert_eq!(seen.lock().unwrap().clone(), Some(Some("sess-xyz".to_string())));
    }

    #[tokio::test]
    async fn max_rounds_exhaustion_emits_notice() {
        let mut a = Agent::new(
            Box::new(LoopModel),
            Box::new(NoopCompressor),
            Box::new(NoopMemory),
            vec![Box::new(EchoTool)],
            Box::new(AllowAll),
            "sys".into(),
            None,
        );
        let mut sink = CollectSink::default();
        let out = a.turn("loop forever", &mut sink).await.unwrap();
        // Loop never terminated normally — notice must have been emitted.
        assert!(
            sink.notices.iter().any(|n| n.contains("tool rounds")),
            "expected a notice containing 'tool rounds', got: {:?}",
            sink.notices
        );
        // No final text because the model never produced a text-only response.
        assert_eq!(out.text, "");
    }

    // A model that loops forever (LoopModel) under a policy that denies every call
    // must NOT grind through all MAX_ROUNDS — the rejection breaker stops it after
    // the first denied round by default.
    #[tokio::test]
    async fn consecutive_rejections_stop_turn_early() {
        let mut a = Agent::new(
            Box::new(LoopModel), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(DenyAll), "sys".into(), None,
        );
        // default Limits => max_consecutive_rejections == 1
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.finished.len(), 1, "should stop after the first rejection, not loop 50×");
        assert!(sink.finished[0].1, "the surfaced tool result is an error (denied)");
        assert!(
            sink.notices.iter().any(|n| n.contains("rejected")),
            "expected a rejection-stop notice, got: {:?}", sink.notices,
        );
        assert!(
            !sink.notices.iter().any(|n| n.contains("tool rounds")),
            "must not claim round exhaustion when it stopped on rejection",
        );
    }

    // The cap is configurable: raising it tolerates that many denied rounds first.
    #[tokio::test]
    async fn rejection_cap_is_configurable() {
        let mut a = Agent::new(
            Box::new(LoopModel), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(DenyAll), "sys".into(), None,
        );
        a.set_limits(lc_core::Limits { max_consecutive_rejections: 3, ..Default::default() });
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.finished.len(), 3, "should tolerate exactly 3 denied rounds then stop");
        assert!(sink.notices.iter().any(|n| n.contains("rejected")));
    }

    // A cap of 0 disables the early stop — falls back to the MAX_ROUNDS backstop.
    #[tokio::test]
    async fn rejection_cap_zero_falls_back_to_max_rounds() {
        let mut a = Agent::new(
            Box::new(LoopModel), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(DenyAll), "sys".into(), None,
        );
        a.set_limits(lc_core::Limits { max_consecutive_rejections: 0, ..Default::default() });
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.finished.len(), MAX_ROUNDS, "cap 0 should not stop early");
        assert!(sink.notices.iter().any(|n| n.contains("tool rounds")));
    }

    #[tokio::test]
    async fn max_rounds_override_caps_the_loop() {
        use futures::stream;
        use lc_core::*;
        use std::sync::{Arc, Mutex as StdMutex};

        // Model that ALWAYS asks for a tool call — would loop to 50 without the cap.
        struct LoopModel { calls: Arc<StdMutex<u32>> }
        #[async_trait::async_trait]
        impl Model for LoopModel {
            async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
                *self.calls.lock().unwrap() += 1;
                let evs = vec![
                    Ok(Event::ToolCall(Call { id: "c".into(), name: "echo".into(), arguments: serde_json::json!({}) })),
                    Ok(Event::Done { usage: Usage::default() }),
                ];
                Ok(Box::pin(stream::iter(evs)))
            }
        }
        struct Echo;
        #[async_trait::async_trait]
        impl Tool for Echo {
            fn spec(&self) -> ToolSpec { ToolSpec { name: "echo".into(), description: "e".into(), parameters: serde_json::json!({"type":"object"}) } }
            async fn run(&self, _i: serde_json::Value, _cx: &ToolCx) -> ToolResult { ToolResult::ok("ok") }
        }
        struct NoComp;
        impl Compressor for NoComp { fn compress(&self, c: Context) -> Context { c } }
        struct NoMem;
        impl Memory for NoMem { fn recall(&self, _q: &str, _b: TokenBudget) -> Vec<Snippet> { vec![] } }
        struct Sink0;
        #[async_trait::async_trait]
        impl EventSink for Sink0 {
            fn text(&mut self, _d: &str) {}
            fn tool_started(&mut self, _n: &str, _i: &serde_json::Value) {}
            fn tool_finished(&mut self, _n: &str, _r: &ToolResult) {}
            fn notice(&mut self, _m: &str) {}
            async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice { PermissionChoice::AllowOnce }
        }

        let calls = Arc::new(StdMutex::new(0u32));
        let mut agent = Agent::new(
            Box::new(LoopModel { calls: calls.clone() }),
            Box::new(NoComp), Box::new(NoMem),
            vec![Box::new(Echo)],
            Box::new(crate::policy::AllowlistPolicy::default()),
            "sys".into(), None,
        );
        agent.set_max_rounds(Some(3));
        let _ = agent.turn("go", &mut Sink0).await.unwrap();
        assert_eq!(*calls.lock().unwrap(), 3, "loop must stop after 3 rounds");
    }

    /// Model whose round-1 stream gates a trailing TextDelta on a Notify that the
    /// tool fires when it RUNS. If dispatch waited for stream end (legacy), the
    /// stream could never finish — the turn only completes if the call executed
    /// mid-stream. Round 2 is a plain final answer.
    struct GatedModel {
        notify: std::sync::Arc<tokio::sync::Notify>,
        round: Mutex<usize>,
    }
    #[async_trait]
    impl Model for GatedModel {
        async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
            let mut round = self.round.lock().unwrap();
            *round += 1;
            if *round == 1 {
                let n = self.notify.clone();
                let call = Call { id: "g1".into(), name: "notify".into(), arguments: json!({}) };
                let s = futures::stream::iter(vec![Ok(Event::ToolCall(call))])
                    .chain(futures::stream::once(async move {
                        n.notified().await;
                        Ok(Event::TextDelta("tail".into()))
                    }))
                    .chain(futures::stream::iter(vec![Ok(Event::Done { usage: Usage::default() })]));
                Ok(Box::pin(s))
            } else {
                Ok(Box::pin(futures::stream::iter(vec![
                    Ok(Event::TextDelta("done".into())),
                    Ok(Event::Done { usage: Usage::default() }),
                ])))
            }
        }
    }

    struct NotifyTool(std::sync::Arc<tokio::sync::Notify>);
    #[async_trait]
    impl Tool for NotifyTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec { name: "notify".into(), description: "n".into(), parameters: json!({"type":"object"}) }
        }
        async fn run(&self, _i: Value, _cx: &ToolCx) -> ToolResult {
            self.0.notify_one();
            ToolResult::ok("ran")
        }
    }

    #[tokio::test]
    async fn stream_dispatch_runs_tool_while_stream_is_still_open() {
        let notify = std::sync::Arc::new(tokio::sync::Notify::new());
        let mut a = Agent::new(
            Box::new(GatedModel { notify: notify.clone(), round: Mutex::new(0) }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(NotifyTool(notify))],
            Box::new(AllowAll), "sys".into(), None,
        );
        let mut sink = CollectSink::default();
        let out = tokio::time::timeout(std::time::Duration::from_secs(5), a.turn("go", &mut sink))
            .await
            .expect("deadlock: tool did not run while the stream was open")
            .unwrap();
        assert_eq!(out.text, "done");
        assert_eq!(sink.finished, vec![("notify".to_string(), false, "ran".to_string())]);
        // round-1 text arrived after the tool ran and still made it into history
        let h = a.debug_history();
        assert!(h.iter().any(|m| m.role == Role::Assistant && m.content == "tail"));
    }

    fn two_call_script() -> ScriptModel {
        ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![
                    Event::ToolCall(Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"a"}) }),
                    Event::ToolCall(Call { id: "c2".into(), name: "echo".into(), arguments: json!({"msg":"b"}) }),
                    Event::Done { usage: Usage::default() },
                ],
                vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
            ])),
        }
    }

    fn three_call_script() -> ScriptModel {
        // Round 2 is poisoned: single-call mode must end the turn after round
        // 1's first executed call, so "ROUND2" appearing anywhere means the
        // turn kept going.
        ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![
                    Event::ToolCall(Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"a"}) }),
                    Event::ToolCall(Call { id: "c2".into(), name: "echo".into(), arguments: json!({"msg":"b"}) }),
                    Event::ToolCall(Call { id: "c3".into(), name: "echo".into(), arguments: json!({"msg":"c"}) }),
                    Event::Done { usage: Usage::default() },
                ],
                vec![Event::TextDelta("ROUND2".into()), Event::Done { usage: Usage::default() }],
            ])),
        }
    }

    /// Single-call mode: the first call that RUNS is the turn. The two calls
    /// the model wrote after it are cancelled with a paired result (history
    /// stays valid — every tool_call id has its tool_result), and the turn
    /// ends without requesting round 2.
    #[tokio::test]
    async fn single_call_runs_one_call_cancels_the_rest_and_ends_the_turn() {
        {
            let mut a = agent_with(three_call_script());
            a.set_single_call(true);
            let mut sink = CollectSink::default();
            let out = a.turn("go", &mut sink).await.unwrap();
            assert!(!out.text.contains("ROUND2"), "turn must end after round 1");
            assert_eq!(sink.rounds, vec![1], "one round only");
            // Exactly one call EXECUTED; the other two surface as cancelled
            // results (tool_cancelled defaults into tool_finished).
            assert_eq!(
                sink.finished.first(),
                Some(&("echo".to_string(), false, "a".to_string())),
                "the first call runs"
            );
            assert_eq!(
                sink.finished.iter().filter(|(_, err, _)| !err).count(),
                1,
                "one execution only: {:?}",
                sink.finished
            );
            assert!(
                sink.notices.iter().any(|n| n.contains("single-call") && n.contains("2 call(s)")),
                "the cancellation is announced: {:?}",
                sink.notices
            );
            // ...and every emitted call still has a paired tool_result row.
            let h = a.debug_history();
            let tool_rows: Vec<&Message> = h.iter().filter(|m| m.role == Role::Tool).collect();
            assert_eq!(tool_rows.len(), 3, "3 calls, 3 paired results");
            assert_eq!(
                tool_rows.iter().filter(|m| m.content.contains("a turn runs one call")).count(),
                2,
                "the two unexecuted calls carry the single-call cancellation"
            );
        }
    }

    /// Rounds that execute nothing don't spend the turn's one call: a response
    /// of only duplicate calls is refused per-copy (bookkeeping, not
    /// execution), and the NEXT round's call still runs.
    #[tokio::test]
    async fn single_call_survives_a_round_that_executes_nothing() {
        let dup = Call { id: "d1".into(), name: "echo".into(), arguments: json!({"msg":"x"}) };
        let mut dup2 = dup.clone();
        dup2.id = "d2".into();
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                // Round 1: one call runs, its dup is refused unexecuted — the
                // dup refusal must not count as a second execution.
                vec![
                    Event::ToolCall(dup),
                    Event::ToolCall(dup2),
                    Event::Done { usage: Usage::default() },
                ],
            ])),
        };
        let mut a = agent_with(model);
        a.set_single_call(true);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        // The dup is refused (an error result), the real call ran — one
        // execution, turn over after round 1.
        assert_eq!(sink.rounds, vec![1]);
        let ran: Vec<_> = sink.finished.iter().filter(|(_, err, _)| !err).collect();
        assert_eq!(ran.len(), 1, "exactly one execution: {:?}", sink.finished);
    }

    #[tokio::test]
    async fn duplicate_flood_cuts_the_stream_and_ends_the_turn() {
        // A fixated model under tool_choice:"required" fills its whole output
        // budget with copies of one call. The dedupe alone refuses each copy but
        // still waits out the generation — bench s3 burned 64s on a single such
        // round (2026-07-26). Tripping the fuse mid-stream stops reading, so a
        // real provider's remaining deltas are never awaited.
        //
        // The saved wall-clock is not observable here: `ScriptModel` yields
        // every event without suspending and the select loop is `biased` toward
        // the stream, so all five calls are already buffered before the first
        // dispatch runs. What IS guaranteed regardless of arrival timing — and
        // is what this pins — is that every emitted call still gets a result,
        // the cut is announced, and the turn ends instead of going another
        // round.
        let dup = |id: &str| Event::ToolCall(Call {
            id: id.into(), name: "echo".into(), arguments: json!({"msg": "same"}),
        });
        let model = ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![dup("c1"), dup("c2"), dup("c3"), dup("c4"), dup("c5"),
                     Event::Done { usage: Usage::default() }],
                vec![Event::TextDelta("second round".into()), Event::Done { usage: Usage::default() }],
            ])),
        };
        let mut a = agent_with(model);
        a.set_turn_fuse(Some(2));
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();

        let finished: Vec<&str> = sink.finished.iter().map(|f| f.2.as_str()).collect();
        // c1 ran for real; every copy was refused, and none was left resultless
        // (the replay loop panics on a missing result).
        assert_eq!(finished[0], "same");
        assert!(finished[1..].iter().all(|r| r.contains("duplicate call")), "{finished:?}");
        assert!(
            sink.notices.iter().any(|n| n.contains("duplicate tool calls this round")),
            "no cut-short notice: {:?}", sink.notices
        );
        // Turn ended on the fuse — the second scripted round was never requested.
        assert!(
            !a.debug_history().iter().any(|m| m.content.contains("second round")),
            "turn continued past the flood"
        );
    }

    #[tokio::test]
    async fn two_streamed_calls_land_results_in_call_order() {
        let mut a = agent_with(two_call_script());
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let tool_results: Vec<&str> = a.debug_history().iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(tool_results, vec!["a", "b"]);
        assert_eq!(sink.finished.iter().map(|f| f.2.as_str()).collect::<Vec<_>>(), vec!["a", "b"]);
    }

    /// Fails when called with `{"fail":true}` and records every step it actually
    /// ran, so a test can prove the cancelled calls never executed.
    #[derive(Clone, Default)]
    struct StepTool { ran: std::sync::Arc<Mutex<Vec<String>>> }
    #[async_trait]
    impl Tool for StepTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec { name: "act".into(), description: "act".into(), parameters: json!({"type":"object"}) }
        }
        async fn run(&self, input: Value, _cx: &ToolCx) -> ToolResult {
            let step = input["step"].as_str().unwrap_or("").to_string();
            self.ran.lock().unwrap().push(step.clone());
            if input["fail"].as_bool().unwrap_or(false) {
                ToolResult::err(format!("{step} failed"))
            } else {
                ToolResult::ok(format!("{step} ok"))
            }
        }
    }

    // Round of three calls where the middle one fails, then a final-text round.
    fn plan_batch_script() -> ScriptModel {
        let call = |id: &str, step: &str, fail: bool| {
            Event::ToolCall(Call {
                id: id.into(),
                name: "act".into(),
                arguments: json!({"step": step, "fail": fail}),
            })
        };
        ScriptModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![
                    call("c1", "a", false),
                    call("c2", "b", true),
                    call("c3", "c", false),
                    Event::Done { usage: Usage::default() },
                ],
                vec![Event::TextDelta("recovered".into()), Event::Done { usage: Usage::default() }],
            ])),
        }
    }

    /// Repeating a call that keeps FAILING is fixation. Repeating a call that
    /// keeps SUCCEEDING is a job that takes more than one swing. Sharing one
    /// budget between them ended the turn four swings into a block that needed
    /// fifteen seconds of bare-handed mining, so nothing he lacked the right
    /// tool for could ever be finished (live 2026-07-27).
    #[tokio::test]
    async fn repeated_successes_and_repeated_failures_burn_different_fuses() {
        let swings = |fail: bool| {
            let round = |id: &str| {
                vec![
                    Event::ToolCall(Call {
                        id: id.into(),
                        name: "act".into(),
                        arguments: json!({"step": "swing", "fail": fail}),
                    }),
                    Event::Done { usage: Usage::default() },
                ]
            };
            ScriptModel {
                scripts: Mutex::new(std::collections::VecDeque::from(vec![
                    round("r1"),
                    round("r2"),
                    round("r3"),
                    vec![
                        Event::TextDelta("broke through".into()),
                        Event::Done { usage: Usage::default() },
                    ],
                ])),
            }
        };

        // Identical failures: the turn ends on the second one.
        let mut a = agent_with_step_tool(swings(true), StepTool::default());
        a.set_turn_fuse(Some(2));
        a.set_turn_fuse_ok(Some(10));
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert!(
            sink.notices.iter().any(|n| n.contains("turn fused")),
            "identical failures must still fuse: {:?}",
            sink.notices
        );
        assert!(
            !a.debug_history().iter().any(|m| m.content.contains("broke through")),
            "the failing turn should have ended before the last round"
        );

        // Identical successes, same count, same fuse setting: he keeps swinging.
        let mut b = agent_with_step_tool(swings(false), StepTool::default());
        b.set_turn_fuse(Some(2));
        b.set_turn_fuse_ok(Some(10));
        let mut sink = CollectSink::default();
        b.turn("go", &mut sink).await.unwrap();
        assert!(
            !sink.notices.iter().any(|n| n.contains("turn fused")),
            "repeated successes are work, not a loop: {:?}",
            sink.notices
        );
        assert!(
            b.debug_history().iter().any(|m| m.content.contains("broke through")),
            "the turn must survive long enough to finish the job"
        );
    }

    fn agent_with_step_tool(model: ScriptModel, tool: StepTool) -> Agent {
        Agent::new(
            Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(tool)], Box::new(AllowAll), "sys".into(), None,
        )
    }

    #[tokio::test]
    async fn round_abort_cancels_every_call_after_the_first_failure() {
        let tool = StepTool::default();
        let mut a = agent_with_step_tool(plan_batch_script(), tool.clone());
        a.set_abort_round_on_error(true);
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();

        // 'c' was written in the same breath as 'b' and predicated on it — never run.
        assert_eq!(*tool.ran.lock().unwrap(), vec!["a", "b"]);
        // Every call still has a paired result, in call order, and the cancelled
        // one points at the failure instead of inventing its own.
        let tool_results: Vec<&str> = a.debug_history().iter()
            .filter(|m| m.role == Role::Tool).map(|m| m.content.as_str()).collect();
        assert_eq!(tool_results.len(), 3, "{tool_results:?}");
        assert_eq!(tool_results[0], "a ok");
        assert_eq!(tool_results[1], "b failed");
        assert!(tool_results[2].contains("not executed"), "{}", tool_results[2]);
        assert!(tool_results[2].contains("'act'"), "{}", tool_results[2]);
        // The cancellation is reported like any other result (logs stay complete).
        assert_eq!(sink.finished.len(), 3);
        assert!(sink.notices.iter().any(|n| n.contains("cancelled")), "{:?}", sink.notices);
        // The TURN continues: the model sees the real error on the next round.
        assert_eq!(out.text, "recovered");
        assert_eq!(out.rounds, 2);
    }

    #[tokio::test]
    async fn round_abort_off_by_default_runs_the_whole_batch() {
        let tool = StepTool::default();
        let mut a = agent_with_step_tool(plan_batch_script(), tool.clone());
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(*tool.ran.lock().unwrap(), vec!["a", "b", "c"]);
    }

    /// Sink that keeps the two report paths apart, the way emil's does: cancelled
    /// calls must NOT reach the failure-streak counter that `tool_finished` feeds.
    #[derive(Default)]
    struct CancelSink { finished: Vec<String>, cancelled: Vec<String> }
    #[async_trait]
    impl EventSink for CancelSink {
        fn text(&mut self, _d: &str) {}
        fn tool_started(&mut self, _n: &str, _i: &Value) {}
        fn tool_finished(&mut self, n: &str, _r: &ToolResult) { self.finished.push(n.into()); }
        fn tool_cancelled(&mut self, n: &str, _r: &ToolResult) { self.cancelled.push(n.into()); }
        fn notice(&mut self, _m: &str) {}
        async fn ask_permission(&mut self, _a: &Action) -> PermissionChoice {
            PermissionChoice::AllowOnce
        }
    }

    #[tokio::test]
    async fn cancelled_calls_report_through_tool_cancelled() {
        let mut a = agent_with_step_tool(plan_batch_script(), StepTool::default());
        a.set_abort_round_on_error(true);
        let mut sink = CancelSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.finished, vec!["act", "act"]); // the two that really ran
        assert_eq!(sink.cancelled, vec!["act"]); // the one taken down with them
    }

    /// A cancelled call is bookkeeping, not evidence: N identical cancellations
    /// in one aborted batch must not read as the model looping and burn the turn.
    #[tokio::test]
    async fn cancellations_do_not_blow_the_turn_fuse() {
        let call = |id: &str, step: &str, fail: bool| {
            Event::ToolCall(Call {
                id: id.into(), name: "act".into(),
                arguments: json!({"step": step, "fail": fail}),
            })
        };
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![
                call("c1", "a", true),
                call("c2", "b", false),
                call("c3", "c", false),
                call("c4", "d", false),
                Event::Done { usage: Usage::default() },
            ],
            vec![Event::TextDelta("recovered".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let tool = StepTool::default();
        let mut a = agent_with_step_tool(model, tool.clone());
        a.set_abort_round_on_error(true);
        a.set_turn_fuse(Some(2));
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();
        assert_eq!(*tool.ran.lock().unwrap(), vec!["a"]);
        assert!(!sink.notices.iter().any(|n| n.contains("turn fused")), "{:?}", sink.notices);
        assert_eq!(out.text, "recovered");
    }

    // ---- recorded = served (HARNESS_FIXPLAN.md §2, lane A chunk 1) ----

    /// Plays scripted events like ScriptModel and records every request's full
    /// Context, so recorded-vs-served comparisons are assertable.
    struct CtxModel {
        scripts: Mutex<std::collections::VecDeque<Vec<Event>>>,
        seen: std::sync::Arc<Mutex<Vec<Context>>>,
    }
    #[async_trait]
    impl Model for CtxModel {
        async fn complete(&self, req: Request) -> Result<EventStream, Error> {
            self.seen.lock().unwrap().push(req.context.clone());
            let evs = self
                .scripts
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| vec![Event::Done { usage: Usage::default() }]);
            Ok(Box::pin(futures::stream::iter(evs.into_iter().map(Ok))))
        }
    }

    #[tokio::test]
    async fn round_markers_are_one_based_per_request_and_reset_each_turn() {
        let call = Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"hi"}) };
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta("second turn".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = agent_with(model);
        let mut s1 = CollectSink::default();
        a.turn("go", &mut s1).await.unwrap();
        assert_eq!(s1.rounds, vec![1, 2], "one marker per model round, 1-based");
        let mut s2 = CollectSink::default();
        a.turn("again", &mut s2).await.unwrap();
        assert_eq!(s2.rounds, vec![1], "numbering resets each turn");
    }

    #[tokio::test]
    async fn empty_retry_nudge_is_a_recorded_user_message() {
        // D-nudge (A2): the retry context is real history. The nudge must
        // appear in the retry REQUEST, in the kept history (→ session file),
        // and through the sink (→ episode row) — identically, byte for byte.
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let model = CtxModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::Done { usage: Usage::default() }], // flake: no text, no calls
                vec![Event::TextDelta("real answer".into()), Event::Done { usage: Usage::default() }],
            ])),
            seen: seen.clone(),
        };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None);
        let mut sink = CollectSink::default();
        let out = a.turn("hi", &mut sink).await.unwrap();
        assert_eq!(out.text, "real answer");
        assert_eq!(sink.nudges, vec![EMPTY_RETRY_NOTE.to_string()], "episode sees the nudge");
        let seen = seen.lock().unwrap();
        let retry_last = seen[1].messages.last().unwrap();
        assert_eq!(retry_last.role, Role::User);
        assert_eq!(retry_last.content, EMPTY_RETRY_NOTE, "the wire sees the same bytes");
        assert!(
            a.debug_history().iter().any(|m| m.role == Role::User && m.content == EMPTY_RETRY_NOTE),
            "the nudge stays in history — not a phantom on a cloned message list"
        );
    }

    #[tokio::test]
    async fn first_request_context_is_reported_exactly_as_served() {
        // The `context` episode row (A3) hashes what context_sent delivers, so
        // context_sent must hand over the very Context the request carried —
        // post-recall, post-window-enforcement, post-compress — exactly once
        // per turn, for the FIRST request.
        let call = Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"hi"}) };
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let model = CtxModel {
            scripts: Mutex::new(std::collections::VecDeque::from(vec![
                vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
                vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
            ])),
            seen: seen.clone(),
        };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2, "two rounds served");
        assert_eq!(sink.contexts.len(), 1, "one context report per turn: the first request");
        assert_eq!(sink.contexts[0], seen[0], "reported context == served context");
    }

    #[tokio::test]
    async fn evict_window_op_carries_index_and_exact_stub_bytes() {
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(100));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(vec![
            Message::tool_result("c1", "A".repeat(2000)),
            Message::user("now answer"),
        ]);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let Some(WindowOp::Evict { targets }) = sink.window_ops.first() else {
            panic!("expected an evict op, got {:?}", sink.window_ops);
        };
        assert_eq!(targets.len(), 1);
        let (i, stub) = &targets[0];
        assert_eq!(*i, 0, "index of the evicted tool message at the moment the op ran");
        assert!(stub.starts_with("[evicted:"));
        // the row carries the exact replacement bytes — replay must never
        // depend on a stub-format constant shared across languages
        assert_eq!(a.debug_history()[*i].content, *stub);
    }

    #[tokio::test]
    async fn trim_window_op_reports_the_dropped_front_run() {
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(1200));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(
            (0..20).map(|i| Message::user(format!("m{i}: {}", "E".repeat(300)))).collect(),
        );
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let n = sink.window_ops.iter().find_map(|op| match op {
            WindowOp::Trim { n } => Some(*n),
            _ => None,
        }).expect("a trim op must be reported");
        assert!(n > 0);
        // the dropped run is exactly the front: m{n-1} gone, m{n} survives
        assert!(!a.debug_history().iter().any(|m| m.content.starts_with(&format!("m{}:", n - 1))));
        assert!(a.debug_history().iter().any(|m| m.content.starts_with(&format!("m{n}:"))));
    }

    /// Front-trims down to the newest 2 messages — the shape of the bot's
    /// HorizonCompressor, minus the tool-group handling it doesn't need here.
    struct FrontTrimCompactor;
    impl Compressor for FrontTrimCompactor {
        fn compress(&self, c: Context) -> Context { c }
        fn compact(&self, mut c: Context) -> Context {
            if c.messages.len() > 2 {
                let cut = c.messages.len() - 2;
                c.messages.drain(..cut);
            }
            c
        }
    }

    #[tokio::test]
    async fn compact_front_trim_is_reported_as_a_window_trim_op() {
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::new()) };
        let mut a = Agent::new(Box::new(model), Box::new(FrontTrimCompactor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.seed_history_for_test((0..5).map(|i| Message::user(format!("m{i}"))).collect());
        let mut sink = CollectSink::default();
        a.compact_now(&mut sink);
        assert_eq!(sink.window_ops, vec![WindowOp::Trim { n: 3 }]);
        assert_eq!(a.debug_history().len(), 2);

        // a compaction that is NOT a front-trim reports no op — the context
        // hash stops replaying and the builder drops the turns, counted
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::new()) };
        let mut b = Agent::new(Box::new(model), Box::new(MarkCompactor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        b.seed_history_for_test(vec![Message::user("x")]);
        let mut sink2 = CollectSink::default();
        b.compact_now(&mut sink2);
        assert!(sink2.window_ops.is_empty(), "{:?}", sink2.window_ops);
    }

    #[tokio::test]
    async fn hard_reset_preserves_current_turn_rounds() {
        // Reset at round 3 keeps rounds 1–2 (A5): the newest user message AND
        // everything after it — the turn's already-executed rounds — survive;
        // only history from BEFORE the current observation is dropped.
        let fat = "A".repeat(600);
        let call = |id: &str| Call { id: id.into(), name: "echo".into(), arguments: json!({"msg": id}) };
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta(format!("r1 {fat}")), Event::ToolCall(call("c1")),
                 Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta(format!("r2 {fat}")), Event::ToolCall(call("c2")),
                 Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = agent_with(model);
        a.set_context_window(Some(300));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(vec![Message::user("old1"), Message::assistant("old2")]);
        let mut sink = CollectSink::default();
        let obs = format!("obs {}", "O".repeat(100));
        a.turn(&obs, &mut sink).await.unwrap();
        let (removed, note) = sink.window_ops.iter().find_map(|op| match op {
            WindowOp::Reset { removed, note } => Some((removed.clone(), note.clone())),
            _ => None,
        }).expect("round 3's enforcement must hard-reset");
        assert_eq!(removed, vec![0, 1], "only history before the newest user message is removed");
        assert_eq!(note, RESET_NOTE);
        let h = a.debug_history();
        assert_eq!(h[0].content, RESET_NOTE, "marker leads: {}", h[0].content);
        assert_eq!(h[1].content, obs, "the observation survives");
        assert!(h.iter().any(|m| m.role == Role::Assistant && m.content.starts_with("r1")),
            "round 1 survives the reset");
        assert!(h.iter().any(|m| m.role == Role::Assistant && m.content.starts_with("r2")),
            "round 2 survives the reset");
        assert_eq!(h.iter().filter(|m| m.role == Role::Tool).count(), 2, "both results kept");
        assert!(!h.iter().any(|m| m.content == "old1" || m.content == "old2"));
    }

    #[tokio::test]
    async fn hard_reset_on_a_retry_round_keeps_the_observation_not_the_nudge() {
        // Sibling of hard_reset_preserves_current_turn_rounds, covering the
        // empty-retry interleaving: after an empty/reasoning-only round the
        // newest user message is EMPTY_RETRY_NOTE, and stage 5 used to anchor
        // its keep-from on it — an overflow landing on a retry round then
        // served [RESET_NOTE][nudge] with no world state. The anchor is the
        // newest NON-nudge user message: the observation survives, and so
        // does everything after it (executed rounds + the nudge itself).
        // History is seeded exactly as a retry round leaves it (the empty
        // assistant already popped, the nudge appended) and the guard driven
        // directly — the retry round's next enforcement point.
        let fat = "A".repeat(600);
        let mut a = agent_with(ScriptModel { scripts: Mutex::new(Default::default()) });
        a.set_context_window(Some(300));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        let obs = format!("obs {}", "O".repeat(100));
        let asst = |text: String, id: &str| {
            let mut m = Message::assistant(text);
            m.tool_calls = vec![Call {
                id: id.into(), name: "echo".into(), arguments: json!({"msg": id}),
            }];
            m
        };
        a.seed_history_for_test(vec![
            Message::user("old1"),
            Message::assistant("old2"),
            Message::user(&obs),
            asst(format!("r1 {fat}"), "c1"),
            Message::tool_result("c1", "c1"),
            asst(format!("r2 {fat}"), "c2"),
            Message::tool_result("c2", "c2"),
            Message::user(EMPTY_RETRY_NOTE),
        ]);
        let mut sink = CollectSink::default();
        let mut snippets = vec![];
        a.enforce_window(&mut snippets, &mut sink);
        let (removed, note) = sink.window_ops.iter().find_map(|op| match op {
            WindowOp::Reset { removed, note } => Some((removed.clone(), note.clone())),
            _ => None,
        }).expect("the overflow must hard-reset");
        assert_eq!(removed, vec![0, 1], "only history before the observation is removed");
        assert_eq!(note, RESET_NOTE);
        let h = a.debug_history();
        assert_eq!(h[0].content, RESET_NOTE, "marker leads: {}", h[0].content);
        assert_eq!(h[1].content, obs, "the OBSERVATION anchors the keep, not the retry nudge");
        assert!(h.iter().any(|m| m.role == Role::Assistant && m.content.starts_with("r1")),
            "round 1 survives the reset");
        assert!(h.iter().any(|m| m.role == Role::Assistant && m.content.starts_with("r2")),
            "round 2 survives the reset");
        assert_eq!(h.last().unwrap().content, EMPTY_RETRY_NOTE,
            "the nudge survives too — after the observation, never instead of it");
        assert!(!h.iter().any(|m| m.content == "old1" || m.content == "old2"));
    }

    /// Round 1: text, one executed call, then a mid-stream transport error.
    /// Round 2 (next turn): a plain answer. Records every request's Context.
    struct ErrMidStreamModel {
        round: Mutex<usize>,
        seen: std::sync::Arc<Mutex<Vec<Context>>>,
    }
    #[async_trait]
    impl Model for ErrMidStreamModel {
        async fn complete(&self, req: Request) -> Result<EventStream, Error> {
            self.seen.lock().unwrap().push(req.context.clone());
            let mut round = self.round.lock().unwrap();
            *round += 1;
            if *round == 1 {
                let call = Call {
                    id: "s1".into(), name: "act".into(),
                    arguments: json!({"step": "a", "fail": false}),
                };
                Ok(Box::pin(futures::stream::iter(vec![
                    Ok(Event::TextDelta("partial say".into())),
                    Ok(Event::ToolCall(call)),
                    Err(Error::Provider("connection reset mid-stream".into())),
                ])))
            } else {
                Ok(Box::pin(futures::stream::iter(vec![
                    Ok(Event::TextDelta("after".into())),
                    Ok(Event::Done { usage: Usage::default() }),
                ])))
            }
        }
    }

    #[tokio::test]
    async fn stream_error_preserves_executed_calls_in_history() {
        // A4: the executed prefix of an errored round is real — it must reach
        // history, the session file, and the next turn's request context.
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let tool = StepTool::default();
        let tmp = tempfile::tempdir().unwrap();
        let session_path = tmp.path().join("session.jsonl");
        let mut a = Agent::new(
            Box::new(ErrMidStreamModel { round: Mutex::new(0), seen: seen.clone() }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(tool.clone())], Box::new(AllowAll), "sys".into(),
            Some(session_path.clone()),
        );
        let mut sink = CollectSink::default();
        assert!(a.turn("go", &mut sink).await.is_err(), "the transport error still fails the turn");
        assert_eq!(*tool.ran.lock().unwrap(), vec!["a"], "the call executed before the error");
        let h = a.debug_history().to_vec();
        let asst = h.iter().find(|m| m.role == Role::Assistant)
            .expect("partial assistant message recorded");
        assert_eq!(asst.content, "partial say");
        assert_eq!(asst.tool_calls.len(), 1);
        assert_eq!(asst.tool_calls[0].id, "s1");
        let tool_msg = h.iter().find(|m| m.role == Role::Tool).expect("executed result recorded");
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("s1"));
        assert_eq!(tool_msg.content, "a ok");
        // the session file already carries the salvage (the process may die next)
        assert_eq!(session::load(&session_path), h);
        // and the NEXT turn's request context contains the action
        let mut sink2 = CollectSink::default();
        let out = a.turn("again", &mut sink2).await.unwrap();
        assert_eq!(out.text, "after");
        let seen = seen.lock().unwrap();
        assert!(
            seen[1].messages.iter().any(|m| m.role == Role::Tool && m.content == "a ok"),
            "next turn's context must contain the executed action's result"
        );
    }

    /// Round 1: a full, successful tool round. Round 2: the send itself fails
    /// (Err from complete — the transport, not the stream).
    struct ErrOnSecondSendModel { round: Mutex<usize> }
    #[async_trait]
    impl Model for ErrOnSecondSendModel {
        async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
            let mut round = self.round.lock().unwrap();
            *round += 1;
            if *round == 1 {
                let call = Call {
                    id: "s1".into(), name: "act".into(),
                    arguments: json!({"step": "a", "fail": false}),
                };
                Ok(Box::pin(futures::stream::iter(vec![
                    Ok(Event::TextDelta("round one".into())),
                    Ok(Event::ToolCall(call)),
                    Ok(Event::Done { usage: Usage::default() }),
                ])))
            } else {
                Err(Error::Provider("connection refused".into()))
            }
        }
    }

    #[tokio::test]
    async fn transport_error_after_executed_rounds_persists_the_session() {
        // Round 1 executed a tool and wrote history; the round-2 SEND fails.
        // discard_provisional_input pops nothing here (the observation stopped
        // being provisional when round 1 recorded a real response), so it also
        // saves nothing — the transport-error path must persist the executed
        // rounds itself, symmetric with the mid-stream error path: the process
        // may die next.
        let tool = StepTool::default();
        let tmp = tempfile::tempdir().unwrap();
        let session_path = tmp.path().join("session.jsonl");
        let mut a = Agent::new(
            Box::new(ErrOnSecondSendModel { round: Mutex::new(0) }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(tool.clone())], Box::new(AllowAll), "sys".into(),
            Some(session_path.clone()),
        );
        let mut sink = CollectSink::default();
        assert!(a.turn("go", &mut sink).await.is_err(), "the transport error still fails the turn");
        assert_eq!(*tool.ran.lock().unwrap(), vec!["a"], "round 1's call executed");
        let saved = session::load(&session_path);
        assert_eq!(saved, a.debug_history().to_vec(), "session file matches in-memory history");
        assert!(
            saved.iter().any(|m| m.role == Role::User && m.content == "go"),
            "the delivered observation is persisted"
        );
        assert!(
            saved.iter().any(|m| m.role == Role::Assistant && m.content == "round one"
                && m.tool_calls.iter().any(|c| c.id == "s1")),
            "round 1's assistant message is persisted"
        );
        assert!(
            saved.iter().any(|m| m.role == Role::Tool
                && m.tool_call_id.as_deref() == Some("s1") && m.content == "a ok"),
            "round 1's executed result is persisted"
        );
    }

    #[tokio::test]
    async fn cancelled_end_turn_does_not_end_the_turn() {
        // A6: [act(fails), end_turn] — the round abort cancels end_turn, and a
        // terminal call that never RAN is not a stop: the turn goes another
        // round so the model reacts to the real failure.
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![
                Event::ToolCall(Call {
                    id: "c1".into(), name: "act".into(),
                    arguments: json!({"step": "a", "fail": true}),
                }),
                Event::ToolCall(Call { id: "c2".into(), name: "end".into(), arguments: json!({}) }),
                Event::Done { usage: Usage::default() },
            ],
            vec![Event::TextDelta("next round".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let tool = StepTool::default();
        let mut a = Agent::new(
            Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(tool.clone()), Box::new(NamedTool("end"))],
            Box::new(AllowAll), "sys".into(), None,
        );
        a.set_terminal_tool(Some("end".into()));
        a.set_abort_round_on_error(true);
        let mut sink = CancelSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.cancelled, vec!["end"], "end_turn was cancelled, not run");
        assert_eq!(out.rounds, 2, "a cancelled end_turn must not stop the turn");
        assert_eq!(out.text, "next round");
    }

    #[tokio::test]
    async fn ran_end_turn_still_ends_the_turn() {
        // A6 control: the Ran gate must not break the normal terminal path.
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::ToolCall(Call { id: "c1".into(), name: "end".into(), arguments: json!({}) }),
                 Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta("must never run".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(
            Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(NamedTool("end"))], Box::new(AllowAll), "sys".into(), None,
        );
        a.set_terminal_tool(Some("end".into()));
        let mut sink = CollectSink::default();
        let out = a.turn("go", &mut sink).await.unwrap();
        assert_eq!(out.rounds, 1, "an executed terminal tool ends the turn after its round");
        assert!(!a.debug_history().iter().any(|m| m.content.contains("must never run")));
    }

    #[tokio::test]
    async fn truncated_call_raw_json_reaches_the_sink_and_history_keeps_empty_object() {
        // A10: the raw partial fragment is preserved for the episode record;
        // history keeps `{}` args so the conversation stays API-valid.
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![
                Event::ToolCallError {
                    id: "bad1".into(), name: "echo".into(),
                    raw_args: "{\"msg\":\"tru".into(),
                    reason: "response truncated at max_tokens (finish_reason=length)".into(),
                },
                Event::Done { usage: Usage::default() },
            ],
            vec![Event::TextDelta("recovered".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.truncated, vec![(
            "bad1".to_string(),
            "echo".to_string(),
            "{\"msg\":\"tru".to_string(),
            "response truncated at max_tokens (finish_reason=length)".to_string(),
        )], "the raw fragment round-trips verbatim");
        let stub_owner = a.debug_history().iter()
            .find(|m| m.tool_calls.iter().any(|c| c.id == "bad1"))
            .expect("the truncated call's id must still pair in history");
        let stub = stub_owner.tool_calls.iter().find(|c| c.id == "bad1").unwrap();
        assert_eq!(stub.arguments, json!({}), "history keeps `{{}}`, never the raw fragment");
    }

    #[tokio::test]
    async fn truncated_call_result_states_the_fact_without_a_resend_instruction() {
        // A-O2: what happened (the response ended mid-call, with the decoder's
        // reason) and what it means (the call did not run) — pinned verbatim.
        // The old string instructed "resend the call with complete JSON
        // arguments".
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![
                Event::ToolCallError {
                    id: "bad1".into(), name: "echo".into(),
                    raw_args: "{\"msg\":\"tru".into(),
                    reason: "response truncated at max_tokens (finish_reason=length)".into(),
                },
                Event::Done { usage: Usage::default() },
            ],
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = agent_with(model);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let tool_msg = a.debug_history().iter().find(|m| m.role == lc_core::Role::Tool).unwrap();
        assert_eq!(
            tool_msg.content,
            "the response ended mid-call; the call did not run \
             (response truncated at max_tokens (finish_reason=length))"
        );
    }

    #[test]
    fn reset_note_states_the_loss_without_instruction() {
        // A-O1: the sole post-reset marker reports what happened to the
        // context — pinned verbatim so instructions ("rely on memory recall",
        // "re-check the world") can't creep back in.
        assert_eq!(
            RESET_NOTE,
            "[your conversation history overflowed and was reset; older context is gone]"
        );
    }

    #[tokio::test]
    async fn injected_text_report_reproduces_the_served_result_bytes() {
        // A1: recorded result content + recorded injection text, concatenated,
        // must equal the history bytes the model is re-served — the row-level
        // form of the rebuild rule (docs/INTERFACES.md §2, `injection` rows).
        let call = Call { id: "c1".into(), name: "echo".into(), arguments: json!({"msg":"hi"}) };
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::ToolCall(call), Event::Done { usage: Usage::default() }],
            vec![Event::TextDelta("done".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = agent_with(model);
        a.set_midturn_injector(Box::new(|| Some("\n[meanwhile] creeper NE7".into())));
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(sink.injected, vec!["\n[meanwhile] creeper NE7".to_string()]);
        let tool_msg = a.debug_history().iter().find(|m| m.role == Role::Tool).unwrap();
        let rebuilt = format!("{}{}", sink.finished[0].2, sink.injected[0]);
        assert_eq!(tool_msg.content, rebuilt, "result row + injection row == served bytes");
    }

    // ---- loop correctness (HARNESS_FIXPLAN.md §2, lane A chunk 2) ----

    /// Errs `fails` sends, then answers "back". The A7 outage shape: the
    /// request never goes out at all.
    struct OutageModel { fails: Mutex<usize> }
    #[async_trait]
    impl Model for OutageModel {
        async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
            let mut f = self.fails.lock().unwrap();
            if *f > 0 {
                *f -= 1;
                return Err(Error::Provider(
                    "error sending request: tcp connect error: Connection refused".into(),
                ));
            }
            Ok(Box::pin(futures::stream::iter(vec![
                Ok(Event::TextDelta("back".into())),
                Ok(Event::Done { usage: Usage::default() }),
            ])))
        }
    }

    #[tokio::test]
    async fn failed_sends_never_bank_stale_observations() {
        // A7: an LLM outage banked one dead observation per failed turn (≤10
        // with the exit-42 watchdog), and the recovery turn served the model a
        // stack of stale worlds. A failed send must leave no trace: each retry
        // is a FRESH observation, and only the delivered one stays.
        let mut a = Agent::new(
            Box::new(OutageModel { fails: Mutex::new(3) }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None,
        );
        let mut sink = CollectSink::default();
        for i in 0..3 {
            assert!(a.turn(&format!("obs{}", i + 1), &mut sink).await.is_err());
        }
        let out = a.turn("obs4", &mut sink).await.unwrap();
        assert_eq!(out.text, "back");
        let users: Vec<&str> = a.debug_history().iter()
            .filter(|m| m.role == Role::User)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(users, vec!["obs4"], "exactly one, fresh observation survives the outage");
    }

    #[tokio::test]
    async fn midstream_error_with_nothing_recorded_discards_the_observation() {
        // A7, body-phase flavor: the send succeeded but the stream died before
        // any text or executed call — nothing anchors the observation, so it
        // must not stay banked. (With an executed prefix the A4 salvage keeps
        // it: stream_error_preserves_executed_calls_in_history.)
        struct DiesImmediately { round: Mutex<usize> }
        #[async_trait]
        impl Model for DiesImmediately {
            async fn complete(&self, _req: Request) -> Result<EventStream, Error> {
                let mut r = self.round.lock().unwrap();
                *r += 1;
                if *r == 1 {
                    Ok(Box::pin(futures::stream::iter(vec![Err(Error::Provider(
                        "error decoding response body".into(),
                    ))])))
                } else {
                    Ok(Box::pin(futures::stream::iter(vec![
                        Ok(Event::TextDelta("back".into())),
                        Ok(Event::Done { usage: Usage::default() }),
                    ])))
                }
            }
        }
        let mut a = Agent::new(
            Box::new(DiesImmediately { round: Mutex::new(0) }),
            Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None,
        );
        let mut sink = CollectSink::default();
        assert!(a.turn("obs1", &mut sink).await.is_err());
        a.turn("obs2", &mut sink).await.unwrap();
        let users: Vec<&str> = a.debug_history().iter()
            .filter(|m| m.role == Role::User)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(users, vec!["obs2"], "the undelivered obs1 must not linger");
    }

    #[tokio::test]
    async fn configured_recall_budget_reaches_memory_not_a_const() {
        // A11: the crate-local RECALL_BUDGET const silently beat the
        // EMIL_MEMORY_RECALL_BUDGET knob — the configured budget must be the
        // one recall actually receives.
        struct BudgetMem { seen: std::sync::Arc<Mutex<Vec<usize>>> }
        impl Memory for BudgetMem {
            fn recall(&self, _q: &str, b: TokenBudget) -> Vec<Snippet> {
                self.seen.lock().unwrap().push(b.0);
                vec![]
            }
        }
        let seen = std::sync::Arc::new(Mutex::new(vec![]));
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor),
            Box::new(BudgetMem { seen: seen.clone() }),
            vec![Box::new(EchoTool)], Box::new(AllowAll), "sys".into(), None);
        a.set_recall_budget(123);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![123], "recall must see the configured budget");
    }

    #[tokio::test]
    async fn round1_window_stop_is_not_labeled_max_rounds() {
        // A13: a round-1 window refusal ended the turn with "stopped after 50
        // tool rounds" — a stop reason about a limit that was never reached.
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::new()) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "S".repeat(4000), None); // fixed overhead alone overflows
        a.set_context_window(Some(10));
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert!(
            sink.notices.iter().any(|n| n.contains("window backstop refused")),
            "distinct window-stop reason missing: {:?}", sink.notices
        );
        assert!(
            !sink.notices.iter().any(|n| n.contains("tool rounds")),
            "must not claim a max-rounds stop: {:?}", sink.notices
        );
    }

    /// The stub is ~48 chars, so stubbing a one-line tool result frees a
    /// rounding error — and stubbing one shorter than the stub makes the
    /// context BIGGER. Live 2026-07-28: a forever-session pinned at the guard
    /// limit ran eviction every round against `0 KB` outputs (one-line breaker
    /// refusals), 80 window ops in a single episode, shredding real tool
    /// history a few tokens at a time and never getting under the limit.
    /// Below the floor, eviction must decline and let the ladder fall through
    /// to the stages that actually converge.
    #[tokio::test]
    async fn eviction_declines_outputs_too_small_to_be_worth_stubbing() {
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        a.set_context_window(Some(700));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        // Well over the guard in aggregate, but every single output is the size
        // of a refusal line — nothing here is worth a stub.
        let short = format!("{{\"ok\":false,\"cause\":\"repeated_call\"}}{}", "x".repeat(80));
        assert!(short.len() < MIN_EVICTABLE_CHARS, "fixture must sit under the floor");
        let mut seed = vec![];
        for i in 0..40 {
            seed.push(Message::tool_result(format!("c{i}"), &short));
        }
        seed.push(Message::user("now answer"));
        a.seed_history_for_test(seed);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        assert!(
            !a.debug_history().iter().any(|m| m.content.starts_with(EVICTED_PREFIX)),
            "short outputs must not be stubbed"
        );
        assert!(
            !sink.notices.iter().any(|n| n.contains("evicted")),
            "no eviction pass should have been announced: {:?}",
            sink.notices
        );
    }

    #[tokio::test]
    async fn eviction_stubs_oldest_outputs_until_the_estimate_fits() {
        // A20 (hoisted eviction loop): the incremental char accounting must
        // stop at the same point the full re-estimate would — oldest outputs
        // stubbed first, newer ones untouched once the estimate fits.
        let model = ScriptModel { scripts: Mutex::new(std::collections::VecDeque::from(vec![
            vec![Event::TextDelta("ok".into()), Event::Done { usage: Usage::default() }],
        ])) };
        let mut a = Agent::new(Box::new(model), Box::new(NoopCompressor), Box::new(NoopMemory),
            vec![], Box::new(AllowAll), "sys".into(), None);
        // ~1128 estimated tokens seeded against a 630-token guard: stubbing
        // c1 alone leaves ~641 (still over), c1+c2 leaves ~153 (fits) — so the
        // loop must stub exactly the two oldest and stop.
        a.set_context_window(Some(700));
        a.set_limits(lc_core::Limits { window_guard_pct: 90, ..Default::default() });
        a.seed_history_for_test(vec![
            Message::tool_result("c1", "A".repeat(2000)),
            Message::tool_result("c2", "B".repeat(2000)),
            Message::tool_result("c3", "C".repeat(500)),
            Message::user("now answer"),
        ]);
        let mut sink = CollectSink::default();
        a.turn("go", &mut sink).await.unwrap();
        let h = a.debug_history();
        assert!(h[0].content.starts_with("[evicted:"), "oldest stubbed: {}", h[0].content);
        assert!(h[1].content.starts_with("[evicted:"), "second stubbed: {}", h[1].content);
        assert!(h[2].content.starts_with("CCC"), "fit reached — newer output kept");
        // the estimate the incremental accounting converged on really fits
        let est = estimate(a.debug_system(), &[], h, &[]);
        assert!((est as f32) <= 0.9 * 700.0, "estimate {est} still over the guard");
    }
}
