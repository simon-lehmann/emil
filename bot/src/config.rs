fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

#[derive(Debug, Clone)]
pub struct Config {
    pub mc_host: String,
    pub mc_port: u16,
    pub mc_username: String,
    /// "offline" (training server) | "microsoft" (live server)
    pub mc_auth: String,
    pub llm_base_url: String,
    pub llm_model: String,
    pub llm_api_key: String,
    /// Model context window (tokens) — the agent's window backstop compacts
    /// history to stay under it. Must be the serve's max_model_len MINUS
    /// generation headroom: the compressor targets this figure for the
    /// prompt alone, and the serve rejects prompt+output over max_model_len.
    pub llm_context_window: u32,
    pub llm_max_tokens: u32,
    /// Append-only training-data log, one file per session.
    pub episode_dir: String,
    /// Agent session files (message-shaped history, reloaded on restart).
    pub session_dir: String,
    /// Ceiling for the distance-scaled `goto` timeout, in seconds.
    pub goto_timeout_cap_s: u64,
    /// Per-turn tool-round cap — after this many model rounds the turn ends
    /// gracefully (pending chat still goes out). Bounds turn latency, since a
    /// tool round costs ~20s of inference on the 9B.
    pub turn_round_cap: usize,
    /// Combined recipe+tag dump extracted from the server jar
    /// (scripts/extract_mc_data.py). Missing file → curated fallback table.
    pub mc_data_path: String,
    /// Block loot-table dump from the same extractor. Missing file → mine
    /// results fall back to the (overcounting) whole-inventory delta.
    pub mc_drops_path: String,
    /// Block-tag dump from the same extractor. Feeds the `use {intent}`
    /// affordance families (doors/crops/dirt/…); missing file → every block
    /// affords nothing in particular, so intent/focus mismatches stop being
    /// detectable and the `focus` line loses its verb.
    pub mc_block_tags_path: String,
    /// Curated knowledge corpus directory (how-to notes recalled into context).
    pub knowledge_dir: String,
    /// Diary directory — the NPC's self-authored memories (one file per NPC).
    pub diary_dir: String,
    /// Top-K snippets each memory store returns per recall.
    pub memory_top_k: usize,
    /// Token budget for a single memory recall (split across the stores).
    pub memory_recall_budget: usize,
    /// Memory index: how many `title — hook` lines ride in EVERY observation,
    /// and how wide each may be. Small on purpose — this is a table of contents
    /// so he can see what he has already written down, not a second recall
    /// channel. 12 x 72 chars is under ~250 tokens; raising it competes with
    /// the world for a context window that already overruns.
    pub memory_index_max: usize,
    pub memory_index_chars: usize,
    /// True only on the live server (MC_PORT 25565). Non-live episodes are
    /// stamped sandboxed in their header so build_dataset.py can drop them.
    pub live: bool,
    /// Dispatch tool calls while the model response is still streaming (default
    /// on). A/B knob — turning it off restores drain-then-dispatch; serve
    /// config is untouched either way.
    pub stream_dispatch: bool,
    /// Recognize + statically validate tool mentions in the reasoning stream
    /// (telemetry-only `speculation` episode rows; default on).
    pub speculate: bool,
    /// Stop a round at its first failed tool call and cancel the rest (default
    /// on). A batch of calls is a plan written before any of it ran: when step 1
    /// fails, steps 2..n act on a world that never happened. `EMIL_ABORT_ON_ERROR=0`
    /// restores run-everything-regardless (A/B knob).
    pub abort_on_error: bool,
    /// Consecutive transport-level LLM failures (connection refused/reset,
    /// 5xx, timeout — never ordinary model-output errors) before the brain
    /// probes `llm_base_url`'s `/models` endpoint and, if it's unreachable,
    /// exits so live.sh's restart loop and LLM preflight gate on it coming
    /// back.
    pub transport_fail_threshold: u32,
    /// Two-speed cognition (default on): act turns run with the model's think
    /// block disabled and a small output cap so the body reacts in seconds;
    /// full-reasoning plan turns only happen when it's safe and due. Turn off
    /// to restore uniform full-reasoning turns (models without a switchable
    /// think block should also turn this off).
    pub two_speed: bool,
    /// Output cap for no-think act turns. Tool calls with brief speech fit in
    /// a few hundred tokens; 1024 leaves slack without re-opening the
    /// minutes-long-turn failure mode.
    pub act_max_tokens: u32,
    /// A full-reasoning plan turn becomes due every this many turns (sooner if
    /// the standing plan is empty). Only fires when the situation is safe.
    pub plan_every: u64,
    /// OpenAI tool_choice sent with every request. "required" (default) turns
    /// on vLLM's grammar-constrained tool-call decoding: a call that violates a
    /// tool's JSON Schema is unsamplable, and the model must end its turn with
    /// the explicit end_turn tool instead of a tool-free response.
    /// EMIL_TOOL_CHOICE=auto restores unconstrained calls (A/B knob).
    pub tool_choice: Option<String>,
    /// Egocentric observation layers (`surface` / `objects` /
    /// `distant`) instead of the flat `nearby_blocks` noun list —
    /// OBSERVATION_OVERHAUL.md P2. Off by default: it changes what the model
    /// sees, so a run with it on is NOT comparable to a v1 baseline. Bump
    /// `suite_version` before benching with it.
    pub obs_v2: bool,
    /// Whether `progression` may keep writing the model's call for it
    /// ("mine_block{…} RIGHT NOW", "do this before any crafting"). P4 retires
    /// those imperatives — the harness may improve what Emil can SEE, never say
    /// what he should DO. Defaults to off whenever `obs_v2` is on, since the
    /// layers are what replace them; `EMIL_PROGRESSION_IMPERATIVES=1` forces
    /// them back on for an A/B.
    pub progression_imperatives: bool,
}

impl Config {
    pub fn from_env() -> Self {
        let mc_port: u16 = env_or("MC_PORT", "25566").parse().unwrap_or(25566);
        let obs_v2 = env_or("EMIL_OBS_V2", "0") != "0";
        // Persistent memory (session + diary) follows the NPC across restarts,
        // so anything a test run plants in it surfaces in the live NPC forever
        // (a tellraw'd fake fact once sent live Emil drowning toward a
        // nonexistent base). 25565 is the live server, everything else is a
        // training/eval/smoke run: non-live runs get sandboxed memory dirs
        // unless explicitly overridden.
        let live = mc_port == 25565;
        Self {
            mc_host: env_or("MC_HOST", "127.0.0.1"),
            mc_port,
            mc_username: env_or("MC_USERNAME", "Emil"),
            mc_auth: env_or("MC_AUTH", "offline"),
            llm_base_url: env_or("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            llm_model: env_or("LLM_MODEL", "nemotron-nano"),
            llm_api_key: env_or("LLM_API_KEY", "none"),
            // serve/nemotron.sh max_model_len is 32768. Budget: estimated context +
            // output must fit under it INCLUDING the compressor's ~15% char-based
            // token-estimate error (proven live 2026-07-17: estimate 13.9k = real 15.9k).
            // 20480 estimated ≈ 23.6k real + 4096 output ≤ 32768 with ~5k slack.
            // Legacy 16384 serves (ornith/gemma): export LLM_CONTEXT_WINDOW=10240.
            llm_context_window: env_or("LLM_CONTEXT_WINDOW", "20480").parse().unwrap_or(20480),
            // Reasoning models need output headroom: at 512 the base burned the whole
            // budget thinking and never reached a tool call (eval 20260720-103004,
            // 75 rounds, 0 actions). Raise/lower together with LLM_CONTEXT_WINDOW.
            llm_max_tokens: env_or("LLM_MAX_TOKENS", "2048").parse().unwrap_or(2048),
            episode_dir: env_or("EPISODE_DIR", "../data/episodes"),
            session_dir: env_or(
                "SESSION_DIR",
                if live { "../data/sessions" } else { "../data/sandbox/sessions" },
            ),
            goto_timeout_cap_s: env_or("EMIL_GOTO_TIMEOUT_CAP_S", "120").parse().unwrap_or(120),
            turn_round_cap: env_or("EMIL_TURN_ROUND_CAP", "6").parse().unwrap_or(6),
            mc_data_path: env_or("EMIL_MC_DATA", "../data/mc/recipes.json"),
            mc_drops_path: env_or("EMIL_MC_DROPS", "../data/mc/loot_tables.json"),
            mc_block_tags_path: env_or("EMIL_MC_BLOCK_TAGS", "../data/mc/block_tags.json"),
            knowledge_dir: env_or("EMIL_KNOWLEDGE_DIR", "../data/datasets/knowledge"),
            diary_dir: env_or(
                "EMIL_DIARY_DIR",
                if live { "../data/diary" } else { "../data/sandbox/diary" },
            ),
            memory_top_k: env_or("EMIL_MEMORY_TOP_K", "5").parse().unwrap_or(5),
            memory_recall_budget: env_or("EMIL_MEMORY_RECALL_BUDGET", "2000").parse().unwrap_or(2000),
            memory_index_max: env_or("EMIL_MEMORY_INDEX_MAX", "12").parse().unwrap_or(12),
            memory_index_chars: env_or("EMIL_MEMORY_INDEX_CHARS", "72").parse().unwrap_or(72),
            live,
            stream_dispatch: env_or("EMIL_STREAM_DISPATCH", "1") != "0",
            speculate: env_or("EMIL_SPECULATE", "1") != "0",
            abort_on_error: env_or("EMIL_ABORT_ON_ERROR", "1") != "0",
            transport_fail_threshold: env_or("EMIL_TRANSPORT_FAIL_THRESHOLD", "10")
                .parse()
                .unwrap_or(10),
            two_speed: env_or("EMIL_TWO_SPEED", "1") != "0",
            act_max_tokens: env_or("EMIL_ACT_MAX_TOKENS", "1024").parse().unwrap_or(1024),
            plan_every: env_or("EMIL_PLAN_EVERY", "12").parse().unwrap_or(12),
            tool_choice: match env_or("EMIL_TOOL_CHOICE", "required").as_str() {
                "auto" | "" => None,
                other => Some(other.to_string()),
            },
            obs_v2,
            progression_imperatives: env_or(
                "EMIL_PROGRESSION_IMPERATIVES",
                if obs_v2 { "0" } else { "1" },
            ) != "0",
        }
    }
}
