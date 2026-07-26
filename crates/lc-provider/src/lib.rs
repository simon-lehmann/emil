mod body;
mod decode;

pub use body::{messages_json, tools_json};

use async_trait::async_trait;
use futures::stream::StreamExt;
use lc_core::{Error, EventStream, Model, Request};

#[derive(Debug, Clone)]
pub struct ProviderConfig {
    pub base_url: String,   // e.g. https://api.fireworks.ai/inference/v1
    pub api_key: String,
    pub model: String,      // adapter handle "<model>#<deployment>", or "" to use base
    pub base_model: String, // fallback when `model` is empty
    /// Process working directory, sent as `X-LC-Cwd` so the collector can attribute
    /// edits to a repo. Inert for the real provider (unknown header).
    pub cwd: String,
    /// Git branch, sent as `X-LC-Branch` so the collector can attribute trajectories
    /// to a branch for edit-survival labeling. "" when not in a git repo. Inert.
    pub branch: String,
}

pub struct FireworksModel { cfg: ProviderConfig, http: reqwest::Client }

/// Per-read socket timeout. This is an IDLE timeout, not a total-request
/// timeout: it fires only when no bytes arrive for this long, so an
/// arbitrarily long streamed generation is fine as long as chunks keep
/// coming. It is the hang guard the outage watchdog (emil's brain) depends
/// on — a server that accepts TCP and never responds, or stalls mid-SSE
/// (the vLLM GPU-wedge failure mode), would otherwise pend `send()` /
/// `bytes_stream()` forever with no error to count. Generous enough to sit
/// out a slow multi-10k-token prefill before the first byte.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

impl FireworksModel {
    pub fn new(cfg: ProviderConfig) -> Self {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&cfg.cwd) {
            headers.insert("x-lc-cwd", v); // skipped if cwd has non-ASCII bytes
        }
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&cfg.branch) {
            headers.insert("x-lc-branch", v); // skipped if branch has non-ASCII bytes
        }
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .read_timeout(READ_TIMEOUT)
            .default_headers(headers)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { cfg, http }
    }
    fn model_handle(&self) -> &str {
        if self.cfg.model.trim().is_empty() { &self.cfg.base_model } else { &self.cfg.model }
    }
}

/// Exponential backoff (250ms · 2^(attempt-1), capped 8s) plus a small jitter
/// derived from the wall clock (no `rand` dependency).
fn backoff_ms(attempt: u64) -> u64 {
    let base = 250u64.saturating_mul(1u64 << (attempt.saturating_sub(1)).min(6)).min(8000);
    base + jitter_ms(base / 4 + 1)
}

fn jitter_ms(span: u64) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    nanos % span
}

/// Honor a numeric `Retry-After` (seconds) when present, clamped to 30s. Never required.
fn retry_after_ms(resp: &reqwest::Response) -> Option<u64> {
    resp.headers()
        .get(reqwest::header::RETRY_AFTER)?
        .to_str().ok()?
        .trim()
        .parse::<u64>().ok()
        .map(|secs| secs.saturating_mul(1000).min(30_000))
}

#[async_trait]
impl Model for FireworksModel {
    async fn complete(&self, req: Request) -> Result<EventStream, Error> {
        let url = format!("{}/chat/completions", self.cfg.base_url.trim_end_matches('/'));
        let payload = body::build_body(self.model_handle(), &req);

        // Retry the initial request (before any bytes) on transport/5xx/429.
        let mut attempt = 0u64;
        let resp = loop {
            attempt += 1;
            let r = self.http.post(&url)
                .bearer_auth(&self.cfg.api_key)
                .json(&payload)
                .send().await;
            match r {
                Ok(resp) if resp.status().is_success() => break resp,
                Ok(resp) => {
                    let status = resp.status();
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    let cap = if status.as_u16() == 503 { 7 } else { 4 };
                    if retryable && attempt < cap {
                        let wait = retry_after_ms(&resp).unwrap_or_else(|| backoff_ms(attempt));
                        tokio::time::sleep(std::time::Duration::from_millis(wait)).await;
                        continue;
                    }
                    let txt = resp.text().await.unwrap_or_default();
                    return Err(Error::Provider(format!("{status}: {txt}")));
                }
                Err(_) if attempt < 4 => {
                    tokio::time::sleep(std::time::Duration::from_millis(backoff_ms(attempt))).await;
                    continue;
                }
                Err(e) => return Err(Error::Provider(e.to_string())),
            }
        };

        // Turn the byte stream into Events via the line-buffered StreamDecoder.
        // Use a raw byte buffer so multibyte UTF-8 codepoints split across chunk
        // boundaries are decoded only once the full sequence is present.
        let byte_stream = resp.bytes_stream();
        let stream = async_stream::stream! {
            let mut decoder = decode::StreamDecoder::new();
            let mut buf: Vec<u8> = Vec::new();
            let mut bytes = byte_stream;
            while let Some(chunk) = bytes.next().await {
                let chunk = match chunk { Ok(c) => c, Err(e) => { yield Err(Error::Provider(e.to_string())); return; } };
                buf.extend_from_slice(&chunk);
                while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                    let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line_bytes);
                    for ev in decoder.push_line(&line) { yield Ok(ev); }
                }
            }
            // Decode any trailing partial line (no terminating \n).
            if !buf.is_empty() {
                let line = String::from_utf8_lossy(&buf);
                for ev in decoder.push_line(&line) { yield Ok(ev); }
            }
            for ev in decoder.finish() { yield Ok(ev); }
        };
        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod integration {
    use super::*;
    use futures::StreamExt;
    use lc_core::{Context, Event, Message, Model, Request, SamplingParams};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn streams_text_and_done_from_server() {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
                   data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse))
            .mount(&server).await;

        let model = FireworksModel::new(ProviderConfig {
            base_url: server.uri(),
            api_key: "test".into(),
            model: "m".into(),
            base_model: "m".into(),
            cwd: "".into(),
            branch: "".into(),
        });
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("q")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let mut stream = model.complete(req).await.unwrap();
        let mut events = vec![];
        while let Some(ev) = stream.next().await { events.push(ev.unwrap()); }

        assert_eq!(events.first(), Some(&Event::TextDelta("hi".into())));
        assert!(matches!(events.last(), Some(Event::Done { .. })));
    }

    #[tokio::test]
    async fn honors_retry_after_then_succeeds() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).insert_header("retry-after", "1"))
            .up_to_n_times(1)
            .mount(&server).await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse))
            .mount(&server).await;

        let model = FireworksModel::new(ProviderConfig {
            base_url: server.uri(), api_key: "test".into(), model: "m".into(), base_model: "m".into(), cwd: "".into(), branch: "".into(),
        });
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("q")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let started = std::time::Instant::now();
        let mut stream = model.complete(req).await.unwrap();
        let mut events = vec![];
        while let Some(ev) = stream.next().await { events.push(ev.unwrap()); }
        let elapsed = started.elapsed();
        assert!(events.iter().any(|e| e == &Event::TextDelta("ok".into())), "events: {events:?}");
        // Honored Retry-After(1s) sleeps ~1000ms before the retry; an ignored header would
        // fall back to backoff_ms(1) ~250ms. The >=800ms floor cleanly separates the two.
        assert!(elapsed >= std::time::Duration::from_millis(800),
            "expected Retry-After(1s) to delay the retry ~1000ms, but only {elapsed:?} elapsed");
    }

    #[tokio::test]
    async fn retries_past_503_before_first_byte() {
        let server = MockServer::start().await;

        // First request gets a 503; wiremock consumes this mock after one match.
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .mount(&server).await;

        // Second (and subsequent) requests get a valid SSE response.
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse))
            .mount(&server).await;

        let model = FireworksModel::new(ProviderConfig {
            base_url: server.uri(),
            api_key: "test".into(),
            model: "m".into(),
            base_model: "m".into(),
            cwd: "".into(),
            branch: "".into(),
        });
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("q")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let mut stream = model.complete(req).await.unwrap();
        let mut events = vec![];
        while let Some(ev) = stream.next().await { events.push(ev.unwrap()); }

        assert!(events.iter().any(|e| e == &Event::TextDelta("ok".into())),
            "expected TextDelta(\"ok\") in events: {events:?}");
        assert!(matches!(events.last(), Some(Event::Done { .. })),
            "expected Done as last event: {events:?}");
    }

    #[tokio::test]
    async fn sends_x_lc_cwd_header() {
        use wiremock::matchers::{header, method, path};
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .and(header("x-lc-cwd", "/test/cwd"))
            .respond_with(ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse))
            .mount(&server).await;

        let model = FireworksModel::new(ProviderConfig {
            base_url: server.uri(), api_key: "test".into(), model: "m".into(),
            base_model: "m".into(), cwd: "/test/cwd".into(), branch: "".into(),
        });
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("q")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let mut stream = model.complete(req).await.unwrap();
        let mut events = vec![];
        while let Some(ev) = stream.next().await { events.push(ev.unwrap()); }
        // If the header were missing, the mock would not match and `complete` would
        // surface an error instead of the streamed "ok".
        assert!(events.iter().any(|e| e == &Event::TextDelta("ok".into())), "events: {events:?}");
    }

    #[tokio::test]
    async fn sends_x_lc_branch_header() {
        use wiremock::matchers::{header, method, path};
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
        Mock::given(method("POST")).and(path("/chat/completions"))
            .and(header("x-lc-branch", "feature/x"))
            .respond_with(ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse))
            .mount(&server).await;

        let model = FireworksModel::new(ProviderConfig {
            base_url: server.uri(), api_key: "test".into(), model: "m".into(),
            base_model: "m".into(), cwd: "/test/cwd".into(), branch: "feature/x".into(),
        });
        let req = Request {
            context: Context { system: "s".into(), messages: vec![Message::user("q")], tools: vec![] },
            params: SamplingParams::default(),
            cache_key: None,
        };
        let mut stream = model.complete(req).await.unwrap();
        let mut events = vec![];
        while let Some(ev) = stream.next().await { events.push(ev.unwrap()); }
        // If the header were missing, the mock would not match and `complete` would
        // surface an error instead of the streamed "ok".
        assert!(events.iter().any(|e| e == &Event::TextDelta("ok".into())), "events: {events:?}");
    }
}
