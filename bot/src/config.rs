fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

/// Parse an env knob, WARNING on malformed input instead of silently falling
/// back (A12): the log line names the variable, the rejected value, and the
/// default that will be used — a typo'd `LLM_CONTEXT_WINDOW=20k48` otherwise
/// runs the whole session under a value nobody chose, invisibly.
fn parse_env<T>(key: &str, default: T) -> T
where
    T: std::str::FromStr + std::fmt::Display + Copy,
{
    let raw = std::env::var(key).ok();
    let (v, warn) = parse_with_warning(key, raw.as_deref(), default);
    if let Some(w) = warn {
        tracing::warn!("{w}");
    }
    v
}

/// The pure half of `parse_env`, split out so the warning contract is
/// testable without touching process env.
fn parse_with_warning<T>(key: &str, raw: Option<&str>, default: T) -> (T, Option<String>)
where
    T: std::str::FromStr + std::fmt::Display + Copy,
{
    match raw {
        None => (default, None),
        Some(raw) => match raw.parse::<T>() {
            Ok(v) => (v, None),
            Err(_) => (
                default,
                Some(format!("{key}={raw:?} did not parse; using the default {default}")),
            ),
        },
    }
}

/// Serialized in FULL into the episode header (A12): every field except the
/// API key is provenance. A knob that bypasses `Config` is invisible to that
/// stamp — which is why `turn_fuse` lives here now instead of ad-hoc
/// `std::env::var` reads elsewhere.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Config {
    pub mc_host: String,
    pub mc_port: u16,
    pub mc_username: String,
    /// "offline" (training server) | "microsoft" (real server)
    pub mc_auth: String,
    pub llm_base_url: String,
    pub llm_model: String,
    /// Secret — never serialized into the episode header.
    #[serde(skip_serializing)]
    pub llm_api_key: String,
    /// Append-only training-data log, one file per session.
    pub episode_dir: String,
    /// Memories directory — the NPC's own persistent memory files (one set per NPC).
    pub memories_dir: String,
    /// True only on the real server (MC_PORT 25565). Non-live episodes are
    /// stamped sandboxed in their header so build_dataset.py can drop them.
    pub live: bool,
    /// The baked render assets for his eye (`EMIL_EYE_ASSETS`, eye.rs;
    /// tools/eye/bake_assets.py writes them).
    pub eye_assets: String,
    /// The decision model's `/v1/systemone` base (`EMIL_CLEF_URL`, serve/clef.sh).
    pub clef_url: String,
    /// Stage handshake (`EMIL_HOLD_BRAIN=1`): join the server but hold the
    /// driver — no Clef step, no thought, no episode file — until
    /// `stage_go_file` exists; the body stands idle meanwhile. The hold window is where the stage runner scaffolds
    /// the world (clear/kit/tp/time/summon), so Emil's first observation is a
    /// settled world and an inventory he simply *has* (P1: the stage must be
    /// invisible to him — nothing about the hold may reach his context). Requires `stage_go_file`, and refuses the real server:
    /// stage machinery may never touch the live world.
    pub hold_brain: bool,
    /// The go signal for `hold_brain`: the stage runner touches this file when
    /// world scaffolding is verified. The bot only ever polls for existence —
    /// it never creates, writes, or deletes the file. The runner owns it; a
    /// bot that consumed it would re-hold forever on a crash-rejoin while the
    /// runner believes go was already given.
    pub stage_go_file: Option<String>,
    /// Drill provenance (`EMIL_STAGE_META`, a JSON object from the stage
    /// runner: id/registry_version/spec_hash/rollout), stamped verbatim as the
    /// session header's top-level `stage` field. Header-only by design (P1):
    /// episode_gate.py's narrow drill admission keys on it, and it never
    /// renders into an observation or training row.
    pub stage_meta: Option<serde_json::Value>,
    /// Episode-filename disambiguator (`EMIL_EPISODE_TAG`): appended to the
    /// filename's name component as `ep-<ts>-<npc>_<tag>.jsonl`. Episode ids
    /// are `ep-<epoch-seconds>-<npc>` and epoch has 1s resolution, so two
    /// parallel drill lanes whose bots start in the same second would mint the
    /// SAME id — which build_dataset's drill join treats as a hard error ("a
    /// bug, not data"). The tag makes ids distinct by construction. Filename
    /// only: the header `npc`, chat name, and everything the model sees stay
    /// `MC_USERNAME`. Unset everywhere except parallel stage lanes.
    pub episode_tag: Option<String>,
    /// Navigation drill (`EMIL_NAV_DRILL=min-max`, blocks, e.g. `1-3`): the
    /// driver gives him a target that far away on his own level and a new one
    /// when he stands on it or runs out of steps; the goal is fixed and the
    /// thought lane stays off. Refuses the real server. Unset = no drill.
    pub nav_drill: Option<(u32, u32)>,
    /// A drill's purpose (`EMIL_DRILL_GOAL`, plain words, e.g. "Craft a wooden
    /// pickaxe."): his goal line for the whole episode, standing in for the
    /// thought lane, which stays off. Refuses the real server. Unset = the
    /// thought lane keeps his goal.
    pub drill_goal: Option<String>,
}

/// `EMIL_DRILL_GOAL` parse (pure half). One line of words; the real server is fatal.
fn drill_goal_from_env(raw: Option<&str>, live: bool) -> Result<Option<String>, String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else { return Ok(None) };
    if live {
        return Err("EMIL_DRILL_GOAL on the real server (:25565) — drills never touch the live world".into());
    }
    if raw.contains('\n') || raw.chars().count() > 200 {
        return Err(format!("EMIL_DRILL_GOAL={raw:?} must be one line of at most 200 characters"));
    }
    Ok(Some(raw.to_string()))
}

/// `EMIL_NAV_DRILL` parse (pure half). A malformed range or the real server is
/// fatal: a drill that silently did not run records an episode that looks like data.
fn nav_drill_from_env(raw: Option<&str>, live: bool) -> Result<Option<(u32, u32)>, String> {
    let Some(raw) = raw.filter(|s| !s.is_empty()) else { return Ok(None) };
    let range = raw.split_once('-').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
    match range {
        Some((lo, hi)) if lo >= 1 && hi >= lo && !live => Ok(Some((lo, hi))),
        Some(_) if live => Err("EMIL_NAV_DRILL on the real server (:25565) — drills never touch the live world".into()),
        _ => Err(format!("EMIL_NAV_DRILL={raw:?} is not a block range like 1-3")),
    }
}



/// Stage-handshake env parse (the pure half, testable without process env).
/// Unlike `parse_env`, every violation here is FATAL rather than
/// warn-and-default, because each default would be worse than dying:
/// - `EMIL_STAGE_META` set but not a JSON object → an episode recorded
///   WITHOUT its stage stamp can never be admitted to training
///   (episode_gate keys on the stamp), so recording it silently is data
///   loss dressed as a run;
/// - `EMIL_HOLD_BRAIN=1` without a go file → the driver holds forever with
///   nothing to release it, a run that looks alive and never turns;
/// - `EMIL_HOLD_BRAIN=1` on the real server → stage machinery may never
///   touch the live world.
fn stage_from_env(
    hold_raw: Option<&str>,
    go_raw: Option<&str>,
    meta_raw: Option<&str>,
    live: bool,
) -> Result<(bool, Option<String>, Option<serde_json::Value>), String> {
    let hold_brain = matches!(hold_raw, Some(v) if !v.is_empty() && v != "0");
    let stage_go_file = go_raw.filter(|s| !s.is_empty()).map(str::to_string);
    let stage_meta = match meta_raw {
        None => None,
        Some(raw) => match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(v) if v.is_object() => Some(v),
            Ok(v) => {
                return Err(format!(
                    "EMIL_STAGE_META={raw:?} parses as JSON but not as an object ({v}) — the \
                     session header's `stage` stamp must be the runner's \
                     {{id, registry_version, spec_hash, rollout}} object; refusing to start"
                ));
            }
            Err(e) => {
                return Err(format!(
                    "EMIL_STAGE_META={raw:?} is not valid JSON ({e}) — a drill episode without \
                     its stage stamp can never be admitted to training, so recording one \
                     silently would be data loss; refusing to start"
                ));
            }
        },
    };
    if hold_brain && live {
        return Err(
            "EMIL_HOLD_BRAIN=1 on the real server (MC_PORT 25565) — stage machinery may never \
             touch the live world (STAGE_PLAN.md §10); refusing to start"
                .into(),
        );
    }
    if hold_brain && stage_go_file.is_none() {
        return Err(
            "EMIL_HOLD_BRAIN=1 without EMIL_STAGE_GO_FILE — the driver would hold forever with \
             no go signal to release it; refusing to start"
                .into(),
        );
    }
    Ok((hold_brain, stage_go_file, stage_meta))
}

/// `EMIL_EPISODE_TAG` parse. Fatal on violation like the stage handshake: the
/// tag exists to prevent episode-id collisions between parallel lanes, and a
/// silently-dropped tag would reintroduce exactly the collision it guards
/// against. Constraints: the tag is 1-8 chars, ASCII alphanumeric, AND the
/// filename's whole name component (`<npc>_<tag>`) must fit the
/// `[A-Za-z0-9_]{1,32}` shape every episode-id consumer (dash EPISODE_RE,
/// gate epoch regex) matches — the combined length is enforced here, at
/// parse, because the username is the other half of that contract.
fn episode_tag_from_env(raw: Option<&str>, username: &str) -> Result<Option<String>, String> {
    match raw {
        None => Ok(None),
        Some("") => Ok(None),
        Some(t) if t.len() > 8 || !t.chars().all(|c| c.is_ascii_alphanumeric()) => Err(format!(
            "EMIL_EPISODE_TAG={t:?} must be 1-8 ASCII alphanumeric chars — it rides in the \
             episode filename's name component, and dropping it silently would reintroduce \
             the parallel-lane episode-id collision it exists to prevent; refusing to start"
        )),
        Some(t) => {
            let name = format!("{username}_{t}");
            if name.len() > 32 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(format!(
                    "episode filename name component {name:?} (MC_USERNAME + \"_\" + \
                     EMIL_EPISODE_TAG) must fit [A-Za-z0-9_]{{1,32}} — the shape every \
                     episode-id consumer (dash EPISODE_RE, gate epoch regex) matches; \
                     refusing to start"
                ));
            }
            Ok(Some(t.to_string()))
        }
    }
}

/// The one process-wide Config (A12 residue): `main()` and `start_driver()`
/// each ran `Config::from_env()`, so the env was parsed twice — benign while
/// both reads happened at startup, but two constructions means two chances for
/// the parse-WARN lines to fire and, worse, two Configs that could diverge the
/// moment anything mutates the environment between them. `global()` builds
/// exactly once; `from_env` stays public for tests that stage the env.
static GLOBAL: std::sync::OnceLock<Config> = std::sync::OnceLock::new();

impl Config {
    pub fn global() -> &'static Config {
        GLOBAL.get_or_init(Config::from_env)
    }

    pub fn from_env() -> Self {
        let mc_port: u16 = parse_env("MC_PORT", 25566);
        // Persistent memory (session + memories) follows the NPC across restarts,
        // so anything a test run plants in it surfaces in the live NPC forever
        // (a tellraw'd fake fact once sent live Emil drowning toward a
        // nonexistent base). 25565 is the real server, everything else is a
        // training/eval/smoke run: non-real-server runs get sandboxed memory dirs
        // unless explicitly overridden.
        let live = mc_port == 25565;
        // Stage handshake — fatal on violation, never warn-and-default (see
        // `stage_from_env` for why each default would be worse than dying).
        let (hold_brain, stage_go_file, stage_meta) = stage_from_env(
            std::env::var("EMIL_HOLD_BRAIN").ok().as_deref(),
            std::env::var("EMIL_STAGE_GO_FILE").ok().as_deref(),
            std::env::var("EMIL_STAGE_META").ok().as_deref(),
            live,
        )
        .unwrap_or_else(|e| {
            tracing::error!("{e}");
            eprintln!("{e}");
            std::process::exit(2);
        });
        let mc_username = env_or("MC_USERNAME", "Emil");
        let episode_tag =
            episode_tag_from_env(std::env::var("EMIL_EPISODE_TAG").ok().as_deref(), &mc_username)
                .unwrap_or_else(|e| {
                    tracing::error!("{e}");
                    eprintln!("{e}");
                    std::process::exit(2);
                });
        let nav_drill = nav_drill_from_env(std::env::var("EMIL_NAV_DRILL").ok().as_deref(), live).unwrap_or_else(|e| {
            tracing::error!("{e}");
            eprintln!("{e}");
            std::process::exit(2);
        });
        let drill_goal = drill_goal_from_env(std::env::var("EMIL_DRILL_GOAL").ok().as_deref(), live).unwrap_or_else(|e| {
            tracing::error!("{e}");
            eprintln!("{e}");
            std::process::exit(2);
        });
        Self {
            mc_host: env_or("MC_HOST", "127.0.0.1"),
            mc_port,
            mc_username,
            mc_auth: env_or("MC_AUTH", "offline"),
            llm_base_url: env_or("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            // Base-agnostic alias: every serve/*.sh answers to `emil-base`, so
            // swapping the base model is a serve-script swap and the harness
            // does not name a vendor it has no reason to know about.
            llm_model: env_or("LLM_MODEL", "emil-base"),
            llm_api_key: env_or("LLM_API_KEY", "none"),
            episode_dir: env_or("EPISODE_DIR", "../data/episodes"),
            memories_dir: env_or(
                "EMIL_MEMORIES_DIR",
                if live { "../data/memories" } else { "../data/sandbox/memories" },
            ),
            live,
            eye_assets: env_or("EMIL_EYE_ASSETS", "../data/mc/eye"),
            clef_url: env_or("EMIL_CLEF_URL", "http://127.0.0.1:11437"),
            hold_brain,
            stage_go_file,
            stage_meta,
            episode_tag,
            nav_drill,
            drill_goal,
        }
    }

    /// The episode-header `config` value (A12): the FULL serialized `Config`
    /// (snake_case, `llm_api_key` omitted), plus the era stamps that are not
    /// config — `driver` (the decision model drives; the LLM agent-loop era's
    /// episodes carry `tool_surface`/`turn_shape` instead) and `bot_built`
    /// (running binary's mtime; a stale-binary episode is identifiable from
    /// the header alone).
    pub fn header(&self, bot_built: u64) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap_or_else(|_| serde_json::json!({}));
        if let Some(o) = v.as_object_mut() {
            o.insert("driver".into(), serde_json::json!("clef"));
            o.insert("bot_built".into(), serde_json::json!(bot_built));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_knob_warns_naming_var_and_both_values() {
        // A12: a malformed knob must not fall back silently — the warning has
        // to name the variable, the rejected value, and the default used.
        let (v, warn) = parse_with_warning::<u32>("LLM_CONTEXT_WINDOW", Some("20k48"), 20480);
        assert_eq!(v, 20480);
        let warn = warn.expect("malformed value must warn");
        assert!(warn.contains("LLM_CONTEXT_WINDOW"), "{warn}");
        assert!(warn.contains("20k48"), "{warn}");
        assert!(warn.contains("20480"), "{warn}");
        // valid and unset values stay silent
        assert_eq!(parse_with_warning::<u32>("LLM_CONTEXT_WINDOW", Some("8192"), 20480), (8192, None));
        assert_eq!(parse_with_warning::<u32>("LLM_CONTEXT_WINDOW", None, 20480), (20480, None));
    }

    /// The episode filename's name component is `<npc>_<tag>`, and every
    /// consumer (dash EPISODE_RE, gate epoch regex) matches it as
    /// `[A-Za-z0-9_]{1,32}` — the comment used to promise the combined shape
    /// while only the tag half was checked, so a long username rode a valid
    /// tag straight past the contract.
    #[test]
    fn episode_tag_and_username_must_fit_the_name_component_together() {
        // The tag's own shape, unchanged: 1-8 ASCII alphanumeric, fatal past it.
        assert_eq!(episode_tag_from_env(None, "Emil").unwrap(), None);
        assert_eq!(episode_tag_from_env(Some(""), "Emil").unwrap(), None);
        assert_eq!(episode_tag_from_env(Some("a1"), "Emil").unwrap(), Some("a1".to_string()));
        assert!(episode_tag_from_env(Some("ninechars"), "Emil").is_err());
        assert!(episode_tag_from_env(Some("a-b"), "Emil").is_err());
        // Combined length: 23-char name + "_" + 8-char tag = 32 fits exactly;
        // one more username char breaks the contract and must be fatal.
        assert!(episode_tag_from_env(Some("12345678"), &"a".repeat(23)).is_ok());
        assert!(episode_tag_from_env(Some("12345678"), &"a".repeat(24)).is_err());
        // A username char outside [A-Za-z0-9_] cannot ride into the filename.
        assert!(episode_tag_from_env(Some("a"), "bad name").is_err());
        // No tag, no name component contract to enforce here.
        assert_eq!(episode_tag_from_env(None, &"a".repeat(40)).unwrap(), None);
    }

    #[test]
    fn episode_header_serializes_every_config_knob_and_omits_the_api_key() {
        // A12: the header's `config` is the FULL Config — a knob missing here
        // is invisible provenance.
        let cfg = Config::from_env();
        let header = cfg.header(1234);
        let obj = header.as_object().expect("header config is an object");
        for key in [
            "mc_host", "mc_port", "mc_username", "mc_auth", "llm_base_url", "llm_model",
            "episode_dir", "memories_dir", "live", "eye_assets", "clef_url",
            // stage handshake (absent knobs serialize as null — still present)
            "hold_brain", "stage_go_file", "stage_meta", "nav_drill", "drill_goal",
            // era stamps riding beside the config fields
            "driver", "bot_built",
        ] {
            assert!(obj.contains_key(key), "header config missing knob {key:?}");
        }
        assert!(!obj.contains_key("llm_api_key"), "the API key must never be serialized");
        assert_eq!(obj["driver"], "clef");
        assert_eq!(obj["bot_built"], 1234);
        // The agent-loop era's stamps would claim a tool surface that no
        // longer exists.
        for retired in ["tool_surface", "tool_choice", "turn_shape", "result_shape", "obs_v2", "perception"] {
            assert!(!obj.contains_key(retired), "agent-loop era stamp {retired:?} in a Clef header");
        }
    }

    #[test]
    fn stage_meta_parses_verbatim_and_anything_else_is_fatal() {
        // The runner's object passes through verbatim — this exact value is
        // what EpisodeLog stamps as the session header's top-level `stage`.
        let meta = r#"{"id":"combat_zombie_1v1","registry_version":1,"spec_hash":"ab12","rollout":3}"#;
        let (hold, go, stage) =
            stage_from_env(Some("1"), Some("/tmp/go"), Some(meta), false).unwrap();
        assert!(hold);
        assert_eq!(go.as_deref(), Some("/tmp/go"));
        let stage = stage.unwrap();
        assert_eq!(stage["id"], "combat_zombie_1v1");
        assert_eq!(stage["registry_version"], 1);
        assert_eq!(stage["rollout"], 3);
        // Unset knobs: no hold, no go file, no stamp — the ordinary session.
        assert_eq!(stage_from_env(None, None, None, false).unwrap(), (false, None, None));
        // Set-but-broken stamp is FATAL, never None: an episode recorded
        // without its stamp can't be admitted, so recording it is data loss.
        let err = stage_from_env(None, None, Some("{not json"), false).unwrap_err();
        assert!(err.contains("EMIL_STAGE_META"), "{err}");
        assert!(err.contains("{not json"), "{err}");
        // Valid JSON that isn't an object is equally unusable as a stamp.
        assert!(stage_from_env(None, None, Some("[1,2]"), false).is_err());
        assert!(stage_from_env(None, None, Some("\"combat\""), false).is_err());
    }

    #[test]
    fn hold_brain_requires_a_go_file_and_refuses_the_live_server() {
        // The two startup refusals: a hold with no release, and a hold aimed
        // at the live world (stages never touch :25565).
        let err = stage_from_env(Some("1"), None, None, false).unwrap_err();
        assert!(err.contains("EMIL_STAGE_GO_FILE"), "{err}");
        let err = stage_from_env(Some("1"), Some("/tmp/go"), None, true).unwrap_err();
        assert!(err.contains("live"), "{err}");
        // "0" (and empty) mean off, and off constrains nothing — even on live.
        assert_eq!(stage_from_env(Some("0"), None, None, true).unwrap(), (false, None, None));
        assert_eq!(stage_from_env(Some(""), None, None, true).unwrap(), (false, None, None));
    }


    #[test]
    fn config_is_built_once_via_the_global() {
        // A12 residue: main() at startup AND start_driver() each ran
        // Config::from_env(), parsing (and WARN-ing) twice. Runtime code goes
        // through Config::global() — the only from_env() call sites outside
        // config.rs may live in #[cfg(test)] sections.
        assert!(
            std::ptr::eq(Config::global(), Config::global()),
            "global() must hand out one instance"
        );
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for entry in std::fs::read_dir(&src_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs")
                || path.file_name().and_then(|n| n.to_str()) == Some("config.rs")
            {
                continue;
            }
            let src = std::fs::read_to_string(&path).unwrap();
            let runtime = match src.find("#[cfg(test)]") {
                Some(i) => &src[..i],
                None => &src[..],
            };
            assert!(
                !runtime.contains("Config::from_env"),
                "{} constructs a second Config (use Config::global())",
                path.display()
            );
        }
    }

    #[test]
    fn drill_goal_is_one_line_and_refuses_the_live_server() {
        assert_eq!(drill_goal_from_env(None, true), Ok(None));
        assert_eq!(drill_goal_from_env(Some("  "), false), Ok(None));
        assert_eq!(drill_goal_from_env(Some("Craft a wooden pickaxe."), false), Ok(Some("Craft a wooden pickaxe.".into())));
        assert!(drill_goal_from_env(Some("Craft a wooden pickaxe."), true).is_err());
        assert!(drill_goal_from_env(Some("two\nlines"), false).is_err());
    }

    #[test]
    fn nav_drill_is_a_block_range_and_refuses_the_live_server() {
        assert_eq!(nav_drill_from_env(None, true), Ok(None));
        assert_eq!(nav_drill_from_env(Some("1-3"), false), Ok(Some((1, 3))));
        assert!(nav_drill_from_env(Some("1-3"), true).is_err());
        for bad in ["3", "3-1", "0-2", "a-b"] {
            assert!(nav_drill_from_env(Some(bad), false).is_err(), "{bad}");
        }
    }

    #[test]
    fn env_knobs_are_read_only_in_config() {
        // A12: a knob read outside Config is invisible to the episode
        // header's provenance stamp. Test-only reads (behind #[cfg(test)],
        // e.g. a fixture-regeneration gate) are opt-in harness
        // switches, not session-shaping knobs.
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for entry in std::fs::read_dir(&src_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            if path.file_name().and_then(|n| n.to_str()) == Some("config.rs") {
                continue;
            }
            let src = std::fs::read_to_string(&path).unwrap();
            let runtime = match src.find("#[cfg(test)]") {
                Some(i) => &src[..i],
                None => &src[..],
            };
            assert!(
                !runtime.contains("std::env::var"),
                "{} reads an env var outside Config (A12)",
                path.display()
            );
        }
    }


}
