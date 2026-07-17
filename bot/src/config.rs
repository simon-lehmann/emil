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
    /// history to stay under it.
    pub llm_context_window: u32,
    /// Append-only training-data log, one file per session.
    pub episode_dir: String,
    /// Agent session files (message-shaped history, reloaded on restart).
    pub session_dir: String,
    /// Ceiling for the distance-scaled `goto` timeout, in seconds.
    pub goto_timeout_cap_s: u64,
    /// Per-turn movement-time budget, in seconds — total wall-clock a single
    /// brain turn may spend pathfinding before movement tools fail fast.
    pub turn_move_budget_s: u64,
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            mc_host: env_or("MC_HOST", "127.0.0.1"),
            mc_port: env_or("MC_PORT", "25566").parse().unwrap_or(25566),
            mc_username: env_or("MC_USERNAME", "Emil"),
            mc_auth: env_or("MC_AUTH", "offline"),
            llm_base_url: env_or("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            llm_model: env_or("LLM_MODEL", "ornith-9b"),
            llm_api_key: env_or("LLM_API_KEY", "none"),
            llm_context_window: env_or("LLM_CONTEXT_WINDOW", "32768").parse().unwrap_or(32768),
            episode_dir: env_or("EPISODE_DIR", "../data/episodes"),
            session_dir: env_or("SESSION_DIR", "../data/sessions"),
            goto_timeout_cap_s: env_or("EMIL_GOTO_TIMEOUT_CAP_S", "120").parse().unwrap_or(120),
            turn_move_budget_s: env_or("EMIL_TURN_MOVE_BUDGET_S", "90").parse().unwrap_or(90),
        }
    }
}
