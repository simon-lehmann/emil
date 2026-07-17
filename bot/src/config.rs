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
    /// "llm" | "scripted" (no-LLM smoke test)
    pub brain: String,
    pub llm_base_url: String,
    pub llm_model: String,
    pub llm_api_key: String,
    pub episode_dir: String,
    /// Smoke-test hook: say this once in chat after spawning (scripted mode).
    pub smoke_say: Option<String>,
    /// Scripted autonomous objective: hunt players until dead.
    pub auto_hunt: bool,
    /// Explicit target usernames (csv). Empty = every player that isn't us.
    pub hunt_targets: Vec<String>,
    /// Seek waypoint "x,z" — when no target is in view, travel here to close
    /// distance on a large world until targets come into range.
    pub hunt_seek: Option<(f64, f64)>,
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            mc_host: env_or("MC_HOST", "127.0.0.1"),
            mc_port: env_or("MC_PORT", "25566").parse().unwrap_or(25566),
            mc_username: env_or("MC_USERNAME", "Ory"),
            mc_auth: env_or("MC_AUTH", "offline"),
            brain: env_or("BRAIN", "llm"),
            llm_base_url: env_or("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            llm_model: env_or("LLM_MODEL", "ornith-9b"),
            llm_api_key: env_or("LLM_API_KEY", "none"),
            episode_dir: env_or("EPISODE_DIR", "../data/episodes"),
            smoke_say: std::env::var("SMOKE_SAY").ok(),
            auto_hunt: env_or("AUTO_HUNT", "0") == "1",
            hunt_seek: {
                let s = env_or("HUNT_SEEK", "");
                let mut it = s.split(',').filter_map(|p| p.trim().parse::<f64>().ok());
                match (it.next(), it.next()) {
                    (Some(x), Some(z)) => Some((x, z)),
                    _ => None,
                }
            },
            hunt_targets: env_or("HUNT_TARGETS", "")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
        }
    }
}
