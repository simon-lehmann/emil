use lc_core::{Call, Event, Usage};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Default)]
struct PartialCall { id: String, name: String, args: String }

pub(crate) struct StreamDecoder {
    partials: BTreeMap<i64, PartialCall>,
    // Calls already emitted mid-stream (idx -> (id, name)). A fragment arriving for
    // an emitted index is a protocol violation — it goes to `late`, never resurrects
    // a partial (which could double-emit the call).
    emitted: BTreeMap<i64, (String, String)>,
    late: Vec<(String, String, String)>, // (id, name, stray fragment)
    max_index: i64,
    done_seen: bool,
    usage: Option<Usage>,
    finish_reason: Option<String>,
}

impl StreamDecoder {
    pub(crate) fn new() -> Self {
        Self {
            partials: BTreeMap::new(),
            emitted: BTreeMap::new(),
            late: Vec::new(),
            max_index: -1,
            done_seen: false,
            usage: None,
            finish_reason: None,
        }
    }

    /// Feed one raw SSE line. Returns any events that line completed.
    pub(crate) fn push_line(&mut self, line: &str) -> Vec<Event> {
        let line = line.trim_end();
        let Some(payload) = line.strip_prefix("data:") else { return vec![] };
        let payload = payload.trim();
        if payload.is_empty() { return vec![] }
        if payload == "[DONE]" { self.done_seen = true; return self.flush_done(); }

        let Ok(chunk): Result<Value, _> = serde_json::from_str(payload) else { return vec![] };
        let mut out = vec![];

        if let Some(u) = chunk.get("usage").filter(|u| !u.is_null()) {
            self.usage = Some(Usage {
                prompt_tokens: u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
                completion_tokens: u.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
                cached_tokens: u.pointer("/prompt_tokens_details/cached_tokens")
                    .and_then(Value::as_u64).unwrap_or(0) as u32,
            });
        }

        if let Some(fr) = chunk.pointer("/choices/0/finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(fr.to_string());
        }

        let Some(delta) = chunk.pointer("/choices/0/delta") else { return out };

        if let Some(content) = delta.get("content").and_then(Value::as_str) {
            if !content.is_empty() { out.push(Event::TextDelta(content.to_string())); }
        }

        // OpenAI-compat servers with a reasoning parser stream the thinking channel
        // alongside `content` — as `reasoning` on current vLLM (verified on this
        // box's cu130-nightly), `reasoning_content` on older builds and some other
        // servers. Accept both.
        for key in ["reasoning", "reasoning_content"] {
            if let Some(r) = delta.get(key).and_then(Value::as_str) {
                if !r.is_empty() { out.push(Event::ReasoningDelta(r.to_string())); }
            }
        }

        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                let idx = c.get("index").and_then(Value::as_i64).unwrap_or(0);
                self.max_index = self.max_index.max(idx);
                if let Some((id, name)) = self.emitted.get(&idx) {
                    if let Some(a) = c.pointer("/function/arguments").and_then(Value::as_str) {
                        // Whitespace-only continuations are stream formatting, not
                        // content: vLLM's tool_choice:"required" grammar path streams
                        // the JSON array's inter-element whitespace as argument
                        // fragments of the just-finished call (verified on this box's
                        // 0.19-nightly). Only non-whitespace after completion is a
                        // real double-emit worth surfacing.
                        if !a.trim().is_empty() { self.late.push((id.clone(), name.clone(), a.to_string())); }
                    }
                    continue;
                }
                let p = self.partials.entry(idx).or_default();
                if let Some(id) = c.get("id").and_then(Value::as_str) { p.id = id.to_string(); }
                if let Some(name) = c.pointer("/function/name").and_then(Value::as_str) { p.name = name.to_string(); }
                if let Some(a) = c.pointer("/function/arguments").and_then(Value::as_str) { p.args.push_str(a); }
            }
            // Eager emission: a call whose accumulated arguments parse as complete
            // JSON is done — the model has moved on (or will). Emitting now lets the
            // consumer start executing while the rest of the response still streams.
            // serde_json requires the full string consumed, so a prefix like
            // `{"a": 1` can never false-positive; strings with embedded braces are
            // handled by the real parser. A no-argument call (args stay empty) is
            // only known complete once a HIGHER index appears; otherwise it waits
            // for the end-of-stream flush.
            let ready: Vec<i64> = self.partials.iter()
                .filter(|(i, p)| {
                    let a = p.args.trim();
                    (!a.is_empty() && a.starts_with('{')
                        && serde_json::from_str::<Value>(a).is_ok())
                        || (a.is_empty() && !p.name.is_empty() && **i < self.max_index)
                })
                .map(|(i, _)| *i)
                .collect();
            for i in ready {
                let p = self.partials.remove(&i).unwrap();
                self.emitted.insert(i, (p.id.clone(), p.name.clone()));
                let arguments = if p.args.trim().is_empty() {
                    Value::Object(Default::default())
                } else {
                    serde_json::from_str(&p.args).expect("checked above")
                };
                out.push(Event::ToolCall(Call { id: p.id, name: p.name, arguments }));
            }
        }
        out
    }

    /// Call after the stream ends (connection closed). Flushes any buffered tool calls.
    /// `Done` is only emitted by an explicit `[DONE]` line; this handles servers that
    /// close the connection without one.
    pub(crate) fn finish(&mut self) -> Vec<Event> {
        if self.done_seen { return vec![]; }
        self.flush_tool_calls()
    }

    fn flush_done(&mut self) -> Vec<Event> {
        let mut out = self.flush_tool_calls();
        out.push(Event::Done { usage: self.usage.take().unwrap_or_default() });
        out
    }

    fn flush_tool_calls(&mut self) -> Vec<Event> {
        let fr = self.finish_reason.clone();
        // Stray fragments after a call's JSON already completed (shouldn't happen
        // with a well-behaved server): surface loudly rather than double-emit.
        let mut out: Vec<Event> = std::mem::take(&mut self.late)
            .into_iter()
            .map(|(id, name, frag)| Event::ToolCallError {
                id, name, raw_args: frag,
                reason: "arguments continued after JSON completed".to_string(),
            })
            .collect();
        out.extend(std::mem::take(&mut self.partials)
            .into_values()
            .map(|p| {
                if p.args.trim().is_empty() {
                    // a genuine no-argument call
                    return Event::ToolCall(Call { id: p.id, name: p.name, arguments: Value::Object(Default::default()) });
                }
                match serde_json::from_str(&p.args) {
                    Ok(arguments) => Event::ToolCall(Call { id: p.id, name: p.name, arguments }),
                    Err(_) => {
                        let reason = match fr.as_deref() {
                            Some("length") => "response truncated at max_tokens before arguments completed (finish_reason=length)".to_string(),
                            Some(other) => format!("malformed tool-call arguments (finish_reason={other})"),
                            None => "incomplete tool-call arguments (stream closed before completion)".to_string(),
                        };
                        Event::ToolCallError { id: p.id, name: p.name, raw_args: p.args, reason }
                    }
                }
            }));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::{Call, Event, Usage};
    use serde_json::json;

    fn data(v: serde_json::Value) -> String { format!("data: {}", v) }

    #[test]
    fn emits_text_deltas_then_done_with_usage() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"content":"Hel"}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"content":"lo"}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{}}], "usage":{"prompt_tokens":5,"completion_tokens":2}}))));
        events.extend(d.push_line("data: [DONE]"));
        events.extend(d.finish());
        assert_eq!(events, vec![
            Event::TextDelta("Hel".into()),
            Event::TextDelta("lo".into()),
            Event::Done { usage: Usage { prompt_tokens: 5, completion_tokens: 2, cached_tokens: 0 } },
        ]);
    }

    #[test]
    fn emits_reasoning_deltas_separately_from_text() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"reasoning":"hmm, "}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"reasoning_content":"water ahead"}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"content":"ok"}}]}))));
        events.extend(d.push_line("data: [DONE]"));
        events.extend(d.finish());
        assert_eq!(events, vec![
            Event::ReasoningDelta("hmm, ".into()),
            Event::ReasoningDelta("water ahead".into()),
            Event::TextDelta("ok".into()),
            Event::Done { usage: Usage::default() },
        ]);
    }

    #[test]
    fn accumulates_tool_call_fragments() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"arguments":"th\":\"a.txt\"}"}}]}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}))));
        events.extend(d.finish());
        assert_eq!(events, vec![
            Event::ToolCall(Call { id: "call_1".into(), name: "read_file".into(),
                arguments: json!({"path":"a.txt"}) }),
        ]);
    }

    #[test]
    fn truncated_tool_args_emit_tool_call_error_not_empty_object() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"call_9","function":{"name":"write_file","arguments":"{\"path\":\"a.tx"}}]}}]}))));
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{},"finish_reason":"length"}]}))));
        events.extend(d.push_line("data: [DONE]"));
        events.extend(d.finish());
        match events.first().unwrap() {
            Event::ToolCallError { id, name, raw_args, reason } => {
                assert_eq!(id, "call_9");
                assert_eq!(name, "write_file");
                assert!(raw_args.contains("a.tx"));
                assert!(reason.contains("length"));
            }
            other => panic!("expected ToolCallError, got {other:?}"),
        }
    }

    #[test]
    fn empty_tool_args_still_emit_empty_object_call() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c0","function":{"name":"now","arguments":""}}]}}]}))));
        events.extend(d.push_line("data: [DONE]"));
        events.extend(d.finish());
        assert_eq!(events, vec![
            Event::ToolCall(Call { id: "c0".into(), name: "now".into(), arguments: json!({}) }),
            Event::Done { usage: Usage::default() },
        ]);
    }

    #[test]
    fn emits_tool_call_eagerly_when_args_json_completes() {
        let mut d = StreamDecoder::new();
        assert!(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c1","function":{"name":"mine_block","arguments":"{\"kind\""}}]}}]}))).is_empty());
        // args complete on THIS line — call must be emitted now, before [DONE]
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"arguments":": \"oak_log\"}"}}]}}]})));
        assert_eq!(ev, vec![Event::ToolCall(Call {
            id: "c1".into(), name: "mine_block".into(), arguments: json!({"kind":"oak_log"}),
        })]);
        // trailing text still streams; flush emits nothing extra
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"content":"on it"}}]})));
        assert_eq!(ev, vec![Event::TextDelta("on it".into())]);
        let ev = d.push_line("data: [DONE]");
        assert_eq!(ev, vec![Event::Done { usage: Usage::default() }]);
        assert!(d.finish().is_empty());
    }

    #[test]
    fn required_mode_interelement_whitespace_is_not_a_late_fragment() {
        // vLLM tool_choice:"required" (guided-JSON path) streams the array's
        // formatting — " }", "\n", "  " — as argument fragments of the call
        // whose JSON just completed, then moves to the next index. Observed on
        // 0.19-nightly (smoke 2026-07-23: two spurious "arguments continued
        // after JSON completed" errors per multi-call turn). Whitespace-only
        // continuations must be dropped; real content must still error.
        let mut d = StreamDecoder::new();
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c0","function":{"name":"chat","arguments":"{\"message\": \"hi\" }"}}]}}]})));
        assert_eq!(ev.len(), 1, "call 0 emitted eagerly");
        // trailing whitespace fragments for the already-emitted index: ignored
        for frag in ["   ", "\n", "  "] {
            let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"arguments":frag}}]}}]})));
            assert!(ev.is_empty());
        }
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":1,"id":"c1","function":{"name":"end_turn","arguments":"   \n"}}]}}]})));
        assert!(ev.is_empty());
        // flush: end_turn's whitespace-only args are a no-arg call, and no
        // ToolCallError appears for the dropped whitespace.
        let ev = d.push_line("data: [DONE]");
        assert_eq!(ev, vec![
            Event::ToolCall(Call { id: "c1".into(), name: "end_turn".into(), arguments: json!({}) }),
            Event::Done { usage: Usage::default() },
        ]);
        // Non-whitespace after completion still errors loudly.
        let mut d = StreamDecoder::new();
        d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c0","function":{"name":"chat","arguments":"{}"}}]}}]})));
        d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"arguments":"{\"again\":1}"}}]}}]})));
        let ev = d.push_line("data: [DONE]");
        assert!(matches!(&ev[0], Event::ToolCallError { .. }), "real double-emit surfaces");
    }

    #[test]
    fn two_calls_emit_at_their_own_boundaries_no_reemission() {
        let mut d = StreamDecoder::new();
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c0","function":{"name":"mine_block","arguments":"{\"kind\":\"oak_log\"}"}}]}}]})));
        assert_eq!(ev.len(), 1, "call 0 emits when its JSON completes, before index 1 exists");
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":1,"id":"c1","function":{"name":"craft","arguments":"{\"item\":"}}]}}]})));
        assert!(ev.is_empty());
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":1,"function":{"arguments":"\"stick\"}"}}]}}]})));
        assert_eq!(ev, vec![Event::ToolCall(Call {
            id: "c1".into(), name: "craft".into(), arguments: json!({"item":"stick"}),
        })]);
        let ev = d.push_line("data: [DONE]");
        assert_eq!(ev, vec![Event::Done { usage: Usage::default() }]);
    }

    #[test]
    fn no_arg_call_flushes_when_higher_index_appears() {
        let mut d = StreamDecoder::new();
        assert!(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c0","function":{"name":"wait","arguments":""}}]}}]}))).is_empty());
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":1,"id":"c1","function":{"name":"chat","arguments":"{"}}]}}]})));
        assert_eq!(ev, vec![Event::ToolCall(Call {
            id: "c0".into(), name: "wait".into(), arguments: json!({}),
        })]);
    }

    #[test]
    fn late_fragment_after_emission_becomes_error_not_duplicate() {
        let mut d = StreamDecoder::new();
        let ev = d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"id":"c0","function":{"name":"eat","arguments":"{\"item\":\"bread\"}"}}]}}]})));
        assert_eq!(ev.len(), 1);
        assert!(d.push_line(&data(json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"arguments":"garbage"}}]}}]}))).is_empty());
        let ev = d.push_line("data: [DONE]");
        assert_eq!(ev.len(), 2);
        match &ev[0] {
            Event::ToolCallError { id, reason, .. } => {
                assert_eq!(id, "c0");
                assert!(reason.contains("after JSON completed"));
            }
            other => panic!("expected ToolCallError, got {other:?}"),
        }
    }

    #[test]
    fn ignores_blank_and_non_data_lines() {
        let mut d = StreamDecoder::new();
        assert!(d.push_line("").is_empty());
        assert!(d.push_line(": ping").is_empty());
        assert!(d.push_line("event: message").is_empty());
    }

    #[test]
    fn parses_cached_tokens_from_prompt_tokens_details() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{}}],
            "usage":{"prompt_tokens":100,"completion_tokens":10,
                     "prompt_tokens_details":{"cached_tokens":80}}}))));
        events.extend(d.push_line("data: [DONE]"));
        events.extend(d.finish());
        assert_eq!(events, vec![
            Event::Done { usage: Usage { prompt_tokens: 100, completion_tokens: 10, cached_tokens: 80 } },
        ]);
    }

    #[test]
    fn cached_tokens_defaults_to_zero_when_absent() {
        let mut d = StreamDecoder::new();
        let mut events = vec![];
        events.extend(d.push_line(&data(json!({"choices":[{"delta":{}}],
            "usage":{"prompt_tokens":7,"completion_tokens":3}}))));
        events.extend(d.push_line("data: [DONE]"));
        events.extend(d.finish());
        assert_eq!(events, vec![
            Event::Done { usage: Usage { prompt_tokens: 7, completion_tokens: 3, cached_tokens: 0 } },
        ]);
    }
}
