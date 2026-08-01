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
/// stamp — which is why `turn_fuse` and `craft_chain` live here now instead
/// of ad-hoc `std::env::var` reads in main.rs/skills.rs.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Config {
    pub mc_host: String,
    pub mc_port: u16,
    pub mc_username: String,
    /// "offline" (local server) | "microsoft" (online-mode server)
    pub mc_auth: String,
    pub llm_base_url: String,
    pub llm_model: String,
    /// Secret — never serialized into the episode header.
    #[serde(skip_serializing)]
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
    /// Wall-clock hang net for a body-side `wait`, in seconds. A conditioned
    /// wait (morning / chat) ends honestly at the cap with `woke: gave_up`.
    pub wait_cap_s: u64,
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
    /// True only on the real server (MC_PORT 25565). Non-live episodes are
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
    /// ("mine_block{…} RIGHT NOW", "do this before any crafting"). P-O1
    /// retires the imperative ladder for the world-truth stage pointer — the
    /// harness may improve what Emil can SEE, never say what he should DO.
    /// Off by default everywhere; `EMIL_PROGRESSION_IMPERATIVES=1` forces the
    /// old ladder back for a final A/B, then it dies.
    pub progression_imperatives: bool,
    /// Turn fuse (`EMIL_TURN_FUSE`, 0 disables): after this many repeats of
    /// the same (digit-stripped) tool ERROR within one turn, the turn ends —
    /// fixation costs one turn, not a stage.
    pub turn_fuse: u32,
    /// The same fuse for repeated SUCCESSES (`EMIL_TURN_FUSE_OK`, 0 disables).
    /// Deliberately far looser than `turn_fuse`, because a repeated success is
    /// usually a job that takes more than one call rather than a loop: breaking
    /// a block by hand reports the same honest `broke:[] got:0` on every swing
    /// until the one that lands. Sharing the failure budget capped him at four
    /// swings and made anything he lacked the right tool for unfinishable
    /// (live 2026-07-27, hand-mining deepslate at 15s a block).
    pub turn_fuse_ok: u32,
    /// Craft prerequisite chain (`EMIL_CRAFT_CHAIN=0` disables): the recipe
    /// book's auto-fill as a body skill — "craft WoodenPickaxe" with only
    /// logs held runs logs→planks→sticks first and says so.
    pub craft_chain: bool,
    /// The drowning escape reflex (`EMIL_SWIM_REFLEX=0` disables): with the
    /// breath half gone the tick thread takes the body, searches for the
    /// nearest cell where his head would be in air, and swims there
    /// (`swim.rs`). Off restores "the model has ten seconds to notice".
    pub swim_reflex: bool,
    /// Body-level combat engine (`EMIL_COMBAT_ENGINE=1` enables; default OFF —
    /// repo convention: behavior-changing features ship as opt-in A/B knobs,
    /// like stream_dispatch/obs_v2, and get promoted after validation). When
    /// the brain directs `hit` at a hostile mob, the body sustains the whole
    /// engagement at reflex timescale instead of landing a bounded swing:
    /// cooldown-timed swings, hit-and-jump-back spacing vs melee mobs,
    /// jump-strafe gap-closing vs ranged mobs, and the creeper flinch
    /// (`combat.rs`; STAGE_PLAN.md §2 P8 / §11 decision 5). The brain keeps
    /// target + posture — the engine never picks targets and never flees.
    /// Off restores the D-hitent bounded-swing behavior unchanged.
    pub combat_engine: bool,
    /// Stage handshake (`EMIL_HOLD_BRAIN=1`, STAGE_PLAN.md §5.2/§11.1): join
    /// the server but hold the brain — no LLM call, no episode file, not even
    /// the session header — until `stage_go_file` exists; the body idles under
    /// reflexes meanwhile. The hold window is where the stage runner scaffolds
    /// the world (clear/kit/tp/time/summon), so Emil's first observation is a
    /// settled world and an inventory he simply *has* (P1: the stage must be
    /// invisible to him — nothing about the hold may reach chat, observations,
    /// or tool results). Requires `stage_go_file`, and refuses the real server:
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
}

/// Stage-handshake env parse (the pure half, testable without process env).
/// Unlike `parse_env`, every violation here is FATAL rather than
/// warn-and-default, because each default would be worse than dying:
/// - `EMIL_STAGE_META` set but not a JSON object → an episode recorded
///   WITHOUT its stage stamp can never be admitted to training
///   (episode_gate keys on the stamp), so recording it silently is data
///   loss dressed as a run;
/// - `EMIL_HOLD_BRAIN=1` without a go file → the brain holds forever with
///   nothing to release it, a run that looks alive and never turns;
/// - `EMIL_HOLD_BRAIN=1` on the real server → stage machinery may never
///   touch the live world (STAGE_PLAN.md §10).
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
            "EMIL_HOLD_BRAIN=1 without EMIL_STAGE_GO_FILE — the brain would hold forever with \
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

/// The one process-wide Config (A12 residue): `main()` and `start_brain()`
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
        let obs_v2 = env_or("EMIL_OBS_V2", "0") != "0";
        // Persistent memory (session + diary) follows the NPC across restarts,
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
            // Every serve/*.sh pins max_model_len to 32768. Budget: estimated context +
            // output must fit under it INCLUDING the compressor's ~15% char-based
            // token-estimate error (proven live 2026-07-17: estimate 13.9k = real 15.9k).
            // 20480 estimated ≈ 23.6k real + 4096 output ≤ 32768 with ~5k slack.
            // Legacy 16384 serves (ornith/gemma): export LLM_CONTEXT_WINDOW=10240.
            llm_context_window: parse_env("LLM_CONTEXT_WINDOW", 20480),
            // Reasoning models need output headroom: at 512 the base burned the whole
            // budget thinking and never reached a tool call (eval 20260720-103004,
            // 75 rounds, 0 actions). Raise/lower together with LLM_CONTEXT_WINDOW.
            llm_max_tokens: parse_env("LLM_MAX_TOKENS", 2048),
            episode_dir: env_or("EPISODE_DIR", "../data/episodes"),
            session_dir: env_or(
                "SESSION_DIR",
                if live { "../data/sessions" } else { "../data/sandbox/sessions" },
            ),
            goto_timeout_cap_s: parse_env("EMIL_GOTO_TIMEOUT_CAP_S", 120),
            wait_cap_s: parse_env("EMIL_WAIT_CAP_S", 720),
            turn_round_cap: parse_env("EMIL_TURN_ROUND_CAP", 6),
            mc_data_path: env_or("EMIL_MC_DATA", "../data/mc/recipes.json"),
            mc_drops_path: env_or("EMIL_MC_DROPS", "../data/mc/loot_tables.json"),
            mc_block_tags_path: env_or("EMIL_MC_BLOCK_TAGS", "../data/mc/block_tags.json"),
            knowledge_dir: env_or("EMIL_KNOWLEDGE_DIR", "../data/datasets/knowledge"),
            diary_dir: env_or(
                "EMIL_DIARY_DIR",
                if live { "../data/diary" } else { "../data/sandbox/diary" },
            ),
            memory_top_k: parse_env("EMIL_MEMORY_TOP_K", 5),
            memory_recall_budget: parse_env("EMIL_MEMORY_RECALL_BUDGET", 2000),
            memory_index_max: parse_env("EMIL_MEMORY_INDEX_MAX", 12),
            memory_index_chars: parse_env("EMIL_MEMORY_INDEX_CHARS", 72),
            live,
            stream_dispatch: env_or("EMIL_STREAM_DISPATCH", "1") != "0",
            speculate: env_or("EMIL_SPECULATE", "1") != "0",
            abort_on_error: env_or("EMIL_ABORT_ON_ERROR", "1") != "0",
            transport_fail_threshold: parse_env("EMIL_TRANSPORT_FAIL_THRESHOLD", 10),
            two_speed: env_or("EMIL_TWO_SPEED", "1") != "0",
            act_max_tokens: parse_env("EMIL_ACT_MAX_TOKENS", 1024),
            plan_every: parse_env("EMIL_PLAN_EVERY", 12),
            tool_choice: match env_or("EMIL_TOOL_CHOICE", "required").as_str() {
                "auto" | "" => None,
                other => Some(other.to_string()),
            },
            obs_v2,
            progression_imperatives: env_or("EMIL_PROGRESSION_IMPERATIVES", "0") != "0",
            turn_fuse: parse_env("EMIL_TURN_FUSE", 4),
            // 20: enough swings to finish a hand-mined block within one turn
            // (deepslate is ~15s bare-handed) while still bounding a genuine
            // success-loop. `turn_round_cap` bounds the turn regardless.
            turn_fuse_ok: parse_env("EMIL_TURN_FUSE_OK", 20),
            craft_chain: env_or("EMIL_CRAFT_CHAIN", "1") != "0",
            swim_reflex: env_or("EMIL_SWIM_REFLEX", "1") != "0",
            combat_engine: env_or("EMIL_COMBAT_ENGINE", "0") != "0",
            hold_brain,
            stage_go_file,
            stage_meta,
            episode_tag,
        }
    }

    /// The episode-header `config` value (A12): the FULL serialized `Config`
    /// (snake_case, `llm_api_key` omitted), plus the era stamps that are not
    /// config — `tool_surface`, `result_shape`, `bot_built` (running binary's
    /// mtime; a stale-binary episode is identifiable from the header alone).
    /// `tool_choice` keeps its established header shape ("auto" instead of
    /// null) so existing header readers keep their meaning. Episodes become
    /// SFT data: `build_dataset.py` filters on `obs_v2`/`tool_surface`, and a
    /// knob missing here is a provenance hole (the EMIL_TURN_FUSE /
    /// EMIL_CRAFT_CHAIN hole this closes).
    pub fn header(&self, bot_built: u64) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap_or_else(|_| serde_json::json!({}));
        if let Some(o) = v.as_object_mut() {
            o.insert(
                "tool_choice".into(),
                serde_json::json!(self.tool_choice.as_deref().unwrap_or("auto")),
            );
            o.insert("tool_surface".into(), serde_json::json!("controls-1"));
            o.insert("result_shape".into(), serde_json::json!("json-1"));
            o.insert("bot_built".into(), serde_json::json!(bot_built));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_llm_context_window_warns_naming_var_and_both_values() {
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
        // is invisible provenance (the EMIL_TURN_FUSE / EMIL_CRAFT_CHAIN hole).
        let cfg = Config::from_env();
        let header = cfg.header(1234);
        let obj = header.as_object().expect("header config is an object");
        for key in [
            // connection + serve
            "mc_host", "mc_port", "mc_username", "mc_auth", "llm_base_url", "llm_model",
            "llm_context_window", "llm_max_tokens",
            // paths
            "episode_dir", "session_dir", "mc_data_path", "mc_drops_path",
            "mc_block_tags_path", "knowledge_dir", "diary_dir",
            // behavior knobs
            "goto_timeout_cap_s", "wait_cap_s", "turn_round_cap", "memory_top_k", "memory_recall_budget",
            "memory_index_max", "memory_index_chars", "live", "stream_dispatch", "speculate",
            "abort_on_error", "transport_fail_threshold", "two_speed", "act_max_tokens",
            "plan_every", "tool_choice", "obs_v2", "progression_imperatives",
            "turn_fuse", "turn_fuse_ok", "craft_chain", "swim_reflex", "combat_engine",
            // stage handshake (absent knobs serialize as null — still present)
            "hold_brain", "stage_go_file", "stage_meta",
            // era stamps riding beside the config fields
            "tool_surface", "result_shape", "bot_built",
        ] {
            assert!(obj.contains_key(key), "header config missing knob {key:?}");
        }
        assert!(!obj.contains_key("llm_api_key"), "the API key must never be serialized");
        assert_eq!(obj["result_shape"], "json-1");
        assert_eq!(obj["bot_built"], 1234);
        // pre-A12 header shape kept: tool_choice is a string, never null
        assert!(obj["tool_choice"].is_string(), "tool_choice: {:?}", obj["tool_choice"]);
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
        // at the live world (STAGE_PLAN.md §10 — stages never touch :25565).
        let err = stage_from_env(Some("1"), None, None, false).unwrap_err();
        assert!(err.contains("EMIL_STAGE_GO_FILE"), "{err}");
        let err = stage_from_env(Some("1"), Some("/tmp/go"), None, true).unwrap_err();
        assert!(err.contains("live"), "{err}");
        // "0" (and empty) mean off, and off constrains nothing — even on live.
        assert_eq!(stage_from_env(Some("0"), None, None, true).unwrap(), (false, None, None));
        assert_eq!(stage_from_env(Some(""), None, None, true).unwrap(), (false, None, None));
    }

    #[test]
    fn memory_recall_budget_env_knob_reaches_config() {
        // A11's env end: EMIL_MEMORY_RECALL_BUDGET must land in Config (the
        // agent side is pinned by lc-agent's
        // configured_recall_budget_reaches_memory_not_a_const).
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = LOCK.lock().unwrap();
        unsafe { std::env::set_var("EMIL_MEMORY_RECALL_BUDGET", "777") };
        let cfg = Config::from_env();
        unsafe { std::env::remove_var("EMIL_MEMORY_RECALL_BUDGET") };
        assert_eq!(cfg.memory_recall_budget, 777);
    }

    #[test]
    fn config_is_built_once_via_the_global() {
        // A12 residue: main() at startup AND start_brain() each ran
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
    fn env_knobs_are_read_only_in_config() {
        // A12: a knob read outside Config is invisible to the episode
        // header's provenance stamp. Test-only reads (behind #[cfg(test)],
        // e.g. the EMIL_DUMP_TOOLS regeneration gate) are opt-in harness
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
