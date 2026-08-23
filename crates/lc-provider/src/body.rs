use lc_core::{Message, Request, Role, ToolSpec};
use serde_json::{json, Map, Value};

fn role_str(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn message_json(m: &Message) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), json!(role_str(m.role)));
    obj.insert("content".into(), json!(m.content));
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".into(), json!(id));
    }
    if !m.tool_calls.is_empty() {
        let calls: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments.to_string() }
                })
            })
            .collect();
        obj.insert("tool_calls".into(), json!(calls));
    }
    Value::Object(obj)
}

/// The exact `body["messages"]` value of an API request: the system prompt as
/// `messages[0]`, then the history. Public because it defines the bytes other
/// layers must agree with the wire about — the per-turn episode `context` row
/// hashes `serde_json::to_string` of this value (docs/INTERFACES.md), and any
/// rebuild that re-serializes messages itself would drift the moment this
/// shape moves.
pub fn messages_json(system: &str, messages: &[Message]) -> Value {
    let mut out = vec![json!({ "role": "system", "content": system })];
    out.extend(messages.iter().map(message_json));
    Value::Array(out)
}

/// The exact `body["tools"]` value of an API request. Public for the same
/// reason as `messages_json`: the tool-surface dump (`data/mc/
/// tools_controls1.json`) and the SFT builder's tool table must be THIS
/// serialization, not a parallel one.
pub fn tools_json(tools: &[ToolSpec]) -> Value {
    let out: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                }
            })
        })
        .collect();
    Value::Array(out)
}

pub(crate) fn build_body(model: &str, req: &Request) -> Value {
    let mut body = json!({
        "model": model,
        "messages": messages_json(&req.context.system, &req.context.messages),
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": req.params.temperature,
        "max_tokens": req.params.max_tokens,
    });

    if let Some(key) = &req.cache_key {
        body["prompt_cache_key"] = json!(key);
    }

    if let Some(top_p) = req.params.top_p {
        body["top_p"] = json!(top_p);
    }
    // top_k is not in the OpenAI schema; vLLM accepts it as an extra sampling
    // field, and other providers ignore unknown keys.
    if let Some(top_k) = req.params.top_k {
        body["top_k"] = json!(top_k);
    }
    if let Some(stop) = &req.params.stop {
        body["stop"] = json!(stop);
    }
    if let Some(seed) = req.params.seed {
        body["seed"] = json!(seed);
    }
    if let Some(thinking) = req.params.thinking {
        body["chat_template_kwargs"] = json!({ "enable_thinking": thinking });
    }
    // Top-level OpenAI param; vLLM folds it into the chat template. Checkpoints
    // whose template has no reasoning_effort variable ignore it silently.
    if let Some(effort) = &req.params.reasoning_effort {
        body["reasoning_effort"] = json!(effort);
    }

    if !req.context.tools.is_empty() {
        body["tools"] = tools_json(&req.context.tools);
        // Only meaningful alongside tools: vLLM 400s on tool_choice without them.
        if let Some(tc) = &req.params.tool_choice {
            body["tool_choice"] = json!(tc);
        }
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::{Context, Message, Request, SamplingParams, ToolSpec};
    use serde_json::json;

    #[test]
    fn builds_openai_chat_body_with_tools_and_stream() {
        let req = Request {
            context: Context {
                system: "be terse".into(),
                messages: vec![Message::user("hi")],
                tools: vec![ToolSpec {
                    name: "read_file".into(),
                    description: "read a file".into(),
                    parameters: json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}),
                }],
            },
            params: SamplingParams { temperature: 0.2, max_tokens: 256, ..Default::default() },
            cache_key: None,
        };
        let body = build_body("accounts/x/models/y#accounts/x/deployments/z", &req);

        assert_eq!(body["model"], "accounts/x/models/y#accounts/x/deployments/z");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["max_tokens"], 256);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be terse");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "hi");
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["name"], "read_file");
    }

    #[test]
    fn tool_choice_rides_with_tools_only() {
        let tools = vec![ToolSpec {
            name: "t".into(),
            description: "d".into(),
            parameters: json!({"type":"object","properties":{}}),
        }];
        let params = SamplingParams { tool_choice: Some("required".into()), ..Default::default() };
        let req = Request {
            context: Context { system: "s".into(), messages: vec![], tools },
            params: params.clone(),
            cache_key: None,
        };
        assert_eq!(build_body("m", &req)["tool_choice"], "required");
        // Without tools the field must be omitted — vLLM rejects it.
        let req = Request {
            context: Context { system: "s".into(), messages: vec![], tools: vec![] },
            params,
            cache_key: None,
        };
        assert!(build_body("m", &req).get("tool_choice").is_none());
    }

    #[test]
    fn omits_tools_key_when_empty() {
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn serializes_tool_call_and_tool_result_messages() {
        use lc_core::Call;

        let mut assistant_msg = Message::assistant("");
        assistant_msg.tool_calls = vec![Call {
            id: "c1".into(),
            name: "read_file".into(),
            arguments: json!({"path": "a.txt"}),
        }];
        let tool_result_msg = Message::tool_result("c1", "file contents");

        let req = Request {
            context: Context {
                system: "s".into(),
                messages: vec![assistant_msg, tool_result_msg],
                tools: vec![],
            },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let body = build_body("m", &req);

        // messages[0] = system, messages[1] = assistant, messages[2] = tool result
        let asst = &body["messages"][1];
        let tc = &asst["tool_calls"][0];
        assert_eq!(tc["id"], "c1");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "read_file");
        // arguments must be a JSON-encoded string, not an object
        assert_eq!(tc["function"]["arguments"], json!({"path": "a.txt"}).to_string());

        let tool_msg = &body["messages"][2];
        assert_eq!(tool_msg["role"], "tool");
        assert_eq!(tool_msg["tool_call_id"], "c1");
        assert_eq!(tool_msg["content"], "file contents");
    }

    /// `messages_json`/`tools_json` are the request body's own serializers,
    /// exposed so the tools dump and the episode context hash reuse them —
    /// this pins that `build_body` really does emit those exact values, so
    /// anything built on the helpers cannot drift from the wire.
    #[test]
    fn body_messages_and_tools_are_the_shared_serializer_values() {
        use lc_core::Call;

        let mut assistant_msg = Message::assistant("");
        assistant_msg.tool_calls =
            vec![Call { id: "c1".into(), name: "hit".into(), arguments: json!({"target": "#3"}) }];
        let req = Request {
            context: Context {
                system: "you are Emil".into(),
                messages: vec![Message::user("obs"), assistant_msg, Message::tool_result("c1", "{\"ok\":true}")],
                tools: vec![ToolSpec {
                    name: "hit".into(),
                    description: "left-click".into(),
                    parameters: json!({"type":"object","properties":{"target":{"type":"string"}}}),
                }],
            },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert_eq!(body["messages"], messages_json(&req.context.system, &req.context.messages));
        assert_eq!(body["tools"], tools_json(&req.context.tools));
    }

    #[test]
    fn emits_prompt_cache_key_when_set() {
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: Some("sess-42".into()),
        };
        let body = build_body("m", &req);
        assert_eq!(body["prompt_cache_key"], "sess-42");
    }

    #[test]
    fn omits_prompt_cache_key_when_none() {
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert!(body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn emits_stop_and_seed_when_set() {
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams { temperature: 0.2, max_tokens: 256,
                stop: Some(vec!["\n\n".into(), "END".into()]), seed: Some(7),
                thinking: Some(false), ..Default::default() },
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert_eq!(body["stop"], json!(["\n\n", "END"]));
        assert_eq!(body["seed"], 7);
        // thinking: Some(false) → per-request template kwarg (two-speed act turns)
        assert_eq!(body["chat_template_kwargs"], json!({"enable_thinking": false}));
    }

    #[test]
    fn reasoning_effort_emitted_only_when_set() {
        let mut req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        assert!(build_body("m", &req).get("reasoning_effort").is_none());
        req.params.reasoning_effort = Some("low".into());
        assert_eq!(build_body("m", &req)["reasoning_effort"], "low");
    }

    #[test]
    fn emits_top_p_and_top_k_when_set() {
        // These must reach the wire. Leaving them off is NOT equivalent to a
        // neutral default: vLLM then applies the checkpoint's own
        // generation_config.json, so the sampling profile follows whatever base
        // is being served instead of what the harness asked for.
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams { temperature: 0.6, top_p: Some(0.95), top_k: Some(20),
                max_tokens: 256, ..Default::default() },
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert_eq!(body["top_p"], json!(0.95));
        assert_eq!(body["top_k"], json!(20));
    }

    #[test]
    fn omits_top_p_and_top_k_when_none() {
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert!(body.get("top_p").is_none());
        assert!(body.get("top_k").is_none());
    }

    #[test]
    fn omits_stop_and_seed_when_none() {
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("hi")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let body = build_body("m", &req);
        assert!(body.get("stop").is_none());
        assert!(body.get("seed").is_none());
    }
}
