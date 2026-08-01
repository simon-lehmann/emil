mod activity;
mod block_tags;
mod brain;
mod combat;
mod config;
mod controls;
mod drops;
mod episode;
mod memory_log;
mod observe;
mod percept;
mod ping;
mod prompt;
mod recipes;
mod reflexes;
mod skills;
mod speculate;
mod swim;
mod types;
mod visibility;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use azalea::inventory::ItemStack;
use azalea::prelude::*;
use azalea::protocol::packets::game::ClientboundGamePacket;
use azalea::registry::builtin::ItemKind;
use lc_agent::Agent;
use lc_core::{Memory, MemoryWriter, SamplingParams};
use lc_provider::{FireworksModel, ProviderConfig};
use tokio::sync::mpsc;

use crate::config::Config;
use crate::types::{GameEvent, Shared, TradeOfferSnap};

#[derive(Default, Clone, Component)]
pub struct State {
    shared: Shared,
}

#[tokio::main]
async fn main() -> AppExit {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,azalea=warn".into()),
        )
        .init();

    let cfg = Config::global();
    // Install the full recipe table (server-jar dump) before anything can
    // query it; on failure the curated fallback in skills.rs serves.
    match recipes::init(&cfg.mc_data_path) {
        Ok(s) => tracing::info!(
            "recipes: {} usable from server {} dump ({} shaped, {} shapeless, {} smelting; \
             {} other-station skipped, {} unknown-item dropped)",
            s.usable(), s.version, s.shaped, s.shapeless, s.smelting, s.other_type, s.unknown_item
        ),
        Err(e) => {
            tracing::error!(
                "recipe dump not loaded ({e}) — using the curated fallback table (a small, \
                 stale, oak-biased subset); run scripts/extract_mc_data.py and restart. Every \
                 craft result will carry a visible warning until this is fixed."
            );
            skills::mark_fallback_recipes_active();
        }
    }
    // Block → drop map from the same server dump, so a mine sweep can report
    // what it actually collected instead of a whole-inventory delta.
    match drops::init(&cfg.mc_drops_path) {
        Ok(s) => tracing::info!(
            "drops: {} block loot tables from server {} dump ({} yield nothing unenchanted)",
            s.blocks, s.version, s.no_drop
        ),
        Err(e) => tracing::warn!(
            "block drop tables not loaded ({e}) — mine results fall back to the whole-inventory \
             delta, which overcounts whenever a sweep picks up anything else; run \
             scripts/extract_mc_data.py and restart"
        ),
    }
    // Block tag families from the same dump: which blocks a right-click can
    // open/activate/till/fertilize (CONTROLS_OVERHAUL.md §6). Tool TIERS do not
    // come from here — those are read from the item rules azalea already
    // carries (controls::yields_drops), so a missing dump costs affordances
    // only, never the mine pre-check.
    match block_tags::init(&cfg.mc_block_tags_path) {
        Ok(s) => tracing::info!(
            "block tags: {} families from server {} dump ({} unknown members dropped)",
            s.tags, s.version, s.unknown_blocks
        ),
        Err(e) => tracing::warn!(
            "block tags not loaded ({e}) — every block will report affording nothing in \
             particular, so the focus line loses its verb and intent/focus mismatches stop \
             being caught; run scripts/extract_mc_data.py and restart"
        ),
    }
    let account = match cfg.mc_auth.as_str() {
        "microsoft" => Account::microsoft(&cfg.mc_username)
            .await
            .expect("microsoft auth failed"),
        _ => Account::offline(&cfg.mc_username),
    };
    let address = format!("{}:{}", cfg.mc_host, cfg.mc_port);
    tracing::info!("joining {address} as {} (model: {})", cfg.mc_username, cfg.llm_model);

    ClientBuilder::new()
        .set_handler(handle)
        .start(account, address.as_str())
        .await
}

async fn handle(bot: Client, event: azalea::Event, state: State) -> eyre::Result<()> {
    match event {
        azalea::Event::Spawn => {
            if !state.shared.brain_started.swap(true, Ordering::SeqCst) {
                let cfg = Config::global();
                match cfg.stage_go_file.clone() {
                    // Stage hold (STAGE_PLAN.md §5.2): joined and in-world, body
                    // idling under reflexes, brain unstarted — no LLM call, no
                    // episode file. The runner scaffolds the world in this
                    // window; nothing about the hold may reach Emil (P1), so
                    // the only output here is tracing. Config construction
                    // already refused hold-on-live and hold-without-go-file.
                    Some(go) if cfg.hold_brain => {
                        let bot = bot.clone();
                        let shared = state.shared.clone();
                        tokio::spawn(async move {
                            hold_brain_until_go(&go).await;
                            start_brain(bot.clone(), shared.clone());
                            // The Spawn-time wake below was dropped (no brain
                            // channel existed yet); re-send it so the first
                            // turn happens now and reads like any other join:
                            // "you spawned into the world".
                            shared.send(GameEvent::Spawned);
                        });
                    }
                    _ => start_brain(bot.clone(), state.shared.clone()),
                }
            }
            state.shared.send(GameEvent::Spawned);
        }
        azalea::Event::Chat(m) => {
            match m.split_sender_and_content() {
                (Some(sender), content) => {
                    // Our own line stays in recent_chat (the model should
                    // remember what it already said) but labeled as self:
                    // rendered as `<Emil> ...` it reads as an incoming question
                    // and Emil politely answers himself, forever (live
                    // self-chat loop, 2026-07-21). And never wake the brain
                    // for our own messages.
                    if sender == bot.username() {
                        state.shared.push_chat(format!("<you ({sender})> {content}"));
                    } else {
                        state.shared.push_chat(format!("<{sender}> {content}"));
                        state.shared.send(GameEvent::Chat { sender, content });
                    }
                }
                (None, content) => {
                    // System line — e.g. death messages ("Prey was slain by Emil").
                    // Pushed raw, it was the one line in `recent_chat` that did
                    // not say whose it was, and a vanilla death message reads
                    // the same either way: "Emil was slain by ExamplePlayer" and
                    // "ExamplePlayer was slain by Emil" differ only by word order.
                    // Live 2026-07-29: with "ExamplePlayer was slain by Emil" the
                    // only death-shaped line in context and no death of his own
                    // that leg, he announced "ok I just died and lost
                    // everything again". So the channel is marked and the
                    // subject named; the server's own sentence follows verbatim.
                    let victim = parse_death(&content);
                    state
                        .shared
                        .push_chat(label_system_line(&content, victim.as_deref(), &bot.username()));
                    if let Some(victim) = victim {
                        if victim == bot.username() {
                            // Our own death: stash the message as the cause for
                            // the tick thread's death event. Don't record it as
                            // a hunt kill (it would pollute kill detection).
                            state.shared.set_death_cause(content.clone());
                        } else {
                            state.shared.note_death(victim);
                        }
                    }
                }
            }
        }
        azalea::Event::Death(payload) => {
            // Authoritative death signal. The tick thread's old health≤0 edge
            // loses the race against AutoRespawnPlugin, so raise a flag the tick
            // thread consumes instead. Handler must not touch the ECS — it only
            // sets the atomic (and, as a fallback cause, stashes the combat-kill
            // message when the chat handler hasn't parsed one already).
            if let Some(pkt) = payload {
                let mut cause = state.shared.death_cause.lock();
                if cause.is_none() {
                    *cause = Some(pkt.message.to_string());
                }
            }
            state.shared.death_signal.store(true, Ordering::SeqCst);
        }
        azalea::Event::Tick => {
            // Handlers are spawned per event — skip a tick rather than let
            // two tick bodies overlap.
            let Some(_gate) = state.shared.tick_gate.try_lock() else {
                return Ok(());
            };
            activity::tick(&bot, &state.shared);
            reflexes::tick(&bot, &state.shared);
        }
        azalea::Event::Packet(packet) => {
            match packet.as_ref() {
                // Villager trading: `interact_entity` needs the offers list,
                // and azalea's own `merchant_offers` packet handler is a no-op
                // stub, so this is the only way to read it. Flattened to plain
                // owned data immediately (the raw packet carries an unsafe
                // data-component union not worth storing across threads).
                ClientboundGamePacket::MerchantOffers(p) => {
                    let offers = p
                        .offers
                        .iter()
                        .map(|o| TradeOfferSnap {
                            cost_a: (o.base_cost_a.item, o.base_cost_a.count),
                            cost_b: o.cost_b.as_ref().map(|c| (c.item, c.count)),
                            result: match &o.result {
                                ItemStack::Present(d) => (d.kind, d.count),
                                ItemStack::Empty => (ItemKind::Air, 0),
                            },
                            out_of_stock: o.out_of_stock,
                            uses: o.uses,
                            max_uses: o.max_uses,
                        })
                        .collect();
                    *state.shared.trade_offers.lock() = Some(offers);
                }
                // Furnace gauges: azalea's `container_set_data` handler is the
                // same kind of no-op stub as `merchant_offers`, so the flame
                // and progress-arrow values a player sees on the furnace
                // screen only exist here. Property ids are menu-type-specific
                // (a brewing stand also sends id 0/1); readers gate on the
                // open menu being a furnace, this hook just records.
                ClientboundGamePacket::ContainerSetData(p) => {
                    let mut slot = state.shared.furnace_gauge.lock();
                    let gauge = match slot.as_mut() {
                        Some(g) if g.container_id == p.container_id => g,
                        _ => slot.insert(crate::types::FurnaceGauge {
                            container_id: p.container_id,
                            ..Default::default()
                        }),
                    };
                    match p.id {
                        0 => gauge.lit_remaining = p.value,
                        1 => gauge.lit_total = p.value,
                        2 => gauge.progress = p.value,
                        3 => gauge.total = p.value,
                        _ => {}
                    }
                }
                // Time of day (H-6): azalea's `set_time` handler is the same
                // kind of no-op stub as `merchant_offers`, so the day-time
                // tick is read here. 26.2 sends named world clocks; the
                // overworld clock's `total_ticks` is the classic 0..24000
                // day-time counter. Prefer the clock that resolves to
                // `overworld`; if resolution isn't available yet (registry
                // still syncing), fall back to the first clock sent.
                ClientboundGamePacket::SetTime(p) => {
                    use azalea::core::data_registry::DataRegistryWithKey;
                    use azalea::registry::data::WorldClockKey;
                    let overworld = p.clock_updates.iter().find(|(clock, _)| {
                        matches!(
                            bot.with_registry_holder(|reg| clock.key_owned(reg)),
                            Ok(Some(WorldClockKey::Overworld))
                        )
                    });
                    let picked = overworld.or_else(|| p.clock_updates.iter().next());
                    if let Some((_, clock_state)) = picked {
                        // 26.x sends SetTime once (plus on rate changes); the
                        // client advances the clock locally. Store an anchor
                        // and extrapolate in `Shared::day_time_now()` — storing
                        // the raw tick froze observed time for whole sessions.
                        *state.shared.day_time.lock() = Some(crate::types::DayClock {
                            base_ticks: clock_state.total_ticks,
                            rate: clock_state.rate,
                            at: std::time::Instant::now(),
                        });
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
    Ok(())
}

/// Label a server broadcast for `recent_chat`, so the one channel that carried
/// no attribution gets some. `<name>` lines already say who spoke and
/// `<you (Emil)>` lines say they are his; a system line said neither, which
/// made a third player's death indistinguishable from his own (A-chat).
///
/// The server's sentence is never rewritten — only prefixed. The prefix states
/// two facts the harness already knows: that the line came from the server
/// rather than a player, and, for a death, who it happened to. "you died:"
/// matches the wording of the death event in `brain::describe`, so his own
/// death reads the same however it reaches him.
fn label_system_line(content: &str, victim: Option<&str>, me: &str) -> String {
    match victim {
        Some(v) if v == me => format!("[server] you died: {content}"),
        Some(v) => format!("[server] {v} died: {content}"),
        None => format!("[server] {content}"),
    }
}

/// Extract the victim name from a vanilla death message. Every `death.*`
/// translation puts the victim first (`%1$s` leads all of them), so the first
/// token is the victim when the line contains a known death phrase.
///
/// Phrase list transcribed from the vanilla `en_us.json` `death.attack.*` /
/// `death.fell.*` translations (1.21 family) with substitutions elided; the
/// server-jar extractor (scripts/extract_mc_data.py) dumps recipes/loot/tags
/// only, so there is no lang dump to derive this from (A18). Phrases shared
/// by several keys are collapsed to their common prefix (" was killed" covers
/// by-magic/whilst-trying-to-hurt/genericKill; " fell off" covers
/// ladder/vines/scaffolding; " was impaled" covers trident + stalagmite;
/// " was shot by" covers arrow + wither skull).
fn parse_death(line: &str) -> Option<String> {
    const PHRASES: [&str; 43] = [
        " was slain by", " was shot by", " was killed", " was pummeled by",
        " was smashed by", " was fireballed by", " was struck by lightning",
        " drowned", " died", " blew up", " was blown up by",
        " hit the ground too hard", " fell from a high place", " fell off",
        " fell while climbing", " fell too far and was finished by",
        " was doomed to fall", " fell out of the world",
        " left the confines of this world", " was squashed by",
        " was squished too much", " was skewered by a falling stalactite",
        " was impaled", " went up in flames", " walked into fire",
        " burned to death", " was burned to a crisp", " tried to swim in lava",
        " discovered the floor was lava", " walked into the danger zone",
        " froze to death", " was frozen to death by", " starved to death",
        " suffocated in a wall", " went off with a bang",
        " was poked to death by a sweet berry bush", " was pricked to death",
        " walked into a cactus", " was stung to death",
        " was obliterated by a sonically-charged shriek",
        " was roasted in dragon's breath", " withered away",
        " experienced kinetic energy",
    ];
    if PHRASES.iter().any(|p| line.contains(p)) {
        return line.split_whitespace().next().map(str::to_string);
    }
    None
}

/// Stage-handshake hold (STAGE_PLAN.md §5.2, §11.1): poll until the runner's
/// go file exists. Existence is the entire protocol — the bot never creates,
/// writes, or deletes the file. It is the runner's: a bot that consumed it
/// would re-hold forever on a crash-rejoin while the runner believes go was
/// already given. 250 ms keeps the post-scaffold start latency well under one
/// world tick's worth of consequence while costing nothing.
async fn hold_brain_until_go(go: &str) {
    let held = std::time::Instant::now();
    tracing::info!("stage hold: brain held until {go} exists (EMIL_HOLD_BRAIN)");
    while !std::path::Path::new(go).exists() {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
    tracing::info!(
        "stage go: {go} present after {:.1}s held — starting the brain",
        held.elapsed().as_secs_f32()
    );
}

/// Rejoin notice (A-O1): what the disconnect ended — the in-flight body work
/// from the handoff note — stated as the loss it was. Whether that work still
/// matters is his judgment, not the harness's.
fn disconnect_notice(note: &str) -> String {
    format!("you just rejoined after a disconnect — it ended what your body was doing: {note}")
}

fn start_brain(bot: Client, shared: Shared) {
    // The SAME Config main() built — never a second from_env() (A12 residue).
    let cfg = Config::global();
    shared.set_move_config(cfg.goto_timeout_cap_s);
    shared.set_wait_cap(cfg.wait_cap_s);
    shared.set_observation_config(cfg.obs_v2, cfg.progression_imperatives);
    shared.set_craft_chain(cfg.craft_chain);
    shared.set_swim_reflex(cfg.swim_reflex);
    shared.set_combat_engine(cfg.combat_engine);
    // Standing plan: reload across restarts (same live/sandbox split as the
    // diary it lives beside) so a supervisor bounce doesn't wipe the day-plan.
    {
        let plan_path = PathBuf::from(&cfg.diary_dir).join(format!("{}.plan.txt", cfg.mc_username));
        shared.load_plan(&plan_path);
        *shared.plan_file.lock() = Some(plan_path);
    }
    // Disconnect handoff: a SIGTERM (supervisor restart / dev-loop rebuild)
    // kills queued body work silently — nothing ever told the model its jobs
    // died, so it re-queued them forever (live 2026-07-22: ~110 queued mines,
    // 4 reported completions). On TERM, write what was in flight; on the next
    // login, surface it as an event and delete the note. (The TERM handler
    // itself is spawned below, once the episode log exists — A14.)
    let handoff = PathBuf::from(&cfg.diary_dir).join(format!("{}.handoff.txt", cfg.mc_username));
    let spatial = PathBuf::from(&cfg.diary_dir).join(format!("{}.spatial.json", cfg.mc_username));
    {
        // Spatial memory persists like the plan does — a restart must not
        // reset "explored" to "nowhere yet" while stale plans survive.
        shared.load_spatial(&spatial);
        // The death ledger, same rule: what killed him is worth more than the
        // exploration map, and it used to survive exactly one turn.
        shared.open_death_log(
            PathBuf::from(&cfg.diary_dir).join(format!("{}.deaths.jsonl", cfg.mc_username)),
        );
        if let Ok(note) = std::fs::read_to_string(&handoff) {
            let _ = std::fs::remove_file(&handoff);
            let note = note.trim().to_string();
            if !note.is_empty() {
                shared.send(GameEvent::Notice(disconnect_notice(&note)));
            }
        }
    }
    let system = prompt::system_prompt(&cfg.mc_username, cfg.obs_v2);

    let model = Box::new(FireworksModel::new(ProviderConfig {
        base_url: cfg.llm_base_url.clone(),
        api_key: cfg.llm_api_key.clone(),
        model: cfg.llm_model.clone(),
        base_model: cfg.llm_model.clone(),
        cwd: String::new(),
        branch: String::new(),
    }));

    // bot_built = the running binary's mtime: a stale-binary episode (quarantine
    // MANIFEST, 07-20) is identifiable from the header alone.
    let bot_built = std::env::current_exe()
        .and_then(|p| p.metadata())
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let log = std::sync::Arc::new(
        episode::EpisodeLog::create_with_stage(
            &cfg.episode_dir,
            &cfg.mc_username,
            &cfg.llm_model,
            &system,
            !cfg.live,
            cfg.mc_port,
            // The FULL Config plus the era stamps (`tool_surface`,
            // `result_shape`, `bot_built`) — see Config::header for why every
            // knob must ride here (A12). Episodes become SFT data;
            // `build_dataset.py` filters on `obs_v2`/`tool_surface`
            // (OBSERVATION_OVERHAUL.md §7, CONTROLS_OVERHAUL.md §7: mixed
            // shapes/eras are indistinguishable after the fact without them).
            cfg.header(bot_built),
            // Drill provenance (STAGE_PLAN.md §6): the runner's stage object,
            // verbatim, header-only. None on every non-drill session.
            cfg.stage_meta.clone(),
            // Parallel-lane filename disambiguator; None everywhere else.
            cfg.episode_tag.as_deref(),
        )
        .expect("cannot create episode log"),
    );
    tracing::info!("episode log: {}", log.path.display());
    // SIGTERM handler (A14): spawned only now, so it can hold the episode
    // writer lock. On TERM it saves spatial memory, writes the body-work
    // handoff note, then takes flush_and_lock — waiting out any in-flight
    // episode row — and exits while holding the guard, so the file's last
    // JSONL line is always whole.
    {
        let shared_sig = shared.clone();
        let log_sig = log.clone();
        let handoff = handoff.clone();
        let spatial = spatial.clone();
        tokio::spawn(async move {
            let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            else {
                return;
            };
            sig.recv().await;
            shared_sig.save_spatial(&spatial);
            let mut parts: Vec<String> = Vec::new();
            if let Some(d) = shared_sig.activity.lock().as_ref().and_then(|r| r.queue_label.clone())
            {
                parts.push(d);
            }
            parts.extend(shared_sig.body_queue.lock().iter().map(|b| b.label.clone()));
            if !parts.is_empty() {
                let _ = std::fs::write(&handoff, parts.join("; "));
            }
            let _guard = log_sig.flush_and_lock();
            // 128+SIGTERM: what the default disposition would have reported.
            std::process::exit(143);
        });
    }

    let cx = skills::SkillCx { bot: bot.clone(), shared: shared.clone(), log: log.clone() };
    // The session file is the NPC's memory across restarts — a live working
    // copy the window backstop rewrites in place (evict/trim/reset), so it is
    // NOT the SFT source of truth. Rebuilds come from the episode log, whose
    // `window` rows record every mutation and whose per-turn `context` row
    // hashes the exact served bytes (docs/INTERFACES.md §2).
    let session_path = PathBuf::from(&cfg.session_dir).join(format!("{}.jsonl", cfg.mc_username));
    tracing::info!("session: {}", session_path.display());

    // Memory: a read-only combined recall over the curated knowledge corpus and
    // the NPC's own diary, plus the diary's write side wired into the `remember`
    // tool (one diary file per NPC username). Both stores are cheap Clone handles.
    let knowledge = lc_rag::KnowledgeStore::open(&cfg.knowledge_dir, cfg.memory_top_k, cfg.memory_recall_budget);
    let diary = lc_rag::DiaryStore::open(
        PathBuf::from(&cfg.diary_dir).join(format!("{}.jsonl", cfg.mc_username)),
        cfg.memory_top_k,
        cfg.memory_recall_budget,
    );
    tracing::info!("knowledge: {} · diary: {}/{}.jsonl", cfg.knowledge_dir, cfg.diary_dir, cfg.mc_username);
    // Table of contents for his own diary, rendered into every observation.
    // Without it he writes memories blind — recall only ever returns snippets a
    // query matched, so he cannot tell that a memory already exists and simply
    // writes it again (263 entries under 100 titles in the live diary).
    shared.set_memory_index(diary.clone(), cfg.memory_index_max, cfg.memory_index_chars);
    // Wrap the combined store in a logging shim so each recall emits a stable
    // `rag_recall:` line (query preview, hit count, sources, size) — proof in
    // bot.log that the knowledge corpus and diary actually reach the model.
    // Pure observability: the snippets handed to the agent are unchanged.
    // FocusedQuery outermost so the logging shim sees (and logs) the focused
    // query the stores actually score, not the raw observation JSON.
    let memory: Box<dyn Memory> = Box::new(memory_log::FocusedQuery(
        memory_log::LoggingMemory::new(lc_rag::CombinedMemory::new(knowledge, diary.clone()))
            .with_episode_log(log.clone()),
    ));
    let writer: Arc<dyn MemoryWriter> = Arc::new(diary.clone());

    let mut agent = Agent::new(
        model,
        Box::new(brain::HorizonCompressor),
        memory,
        skills::all(&cx, writer),
        Box::new(brain::AllowAll),
        system,
        Some(session_path),
    );
    agent.set_max_rounds(Some(cfg.turn_round_cap));
    agent.set_stream_dispatch(cfg.stream_dispatch);
    // Synchronous feedback: the first failed call in a response cancels the rest
    // of it. The model writes a whole batch before seeing any result, so every
    // later call assumes the earlier ones worked — running them anyway turned one
    // bad step into 13 errors and a body walking back and forth between dead
    // waypoints (live 2026-07-26).
    agent.set_abort_round_on_error(cfg.abort_on_error);
    // TWO-SPEED, THINKING-NATIVE (Simon, 2026-07-24: "let a man think"):
    // plan turns request thinking EXPLICITLY — never `None`, which inherits
    // the server default and is how NO_THINK=1 serving silently flattened
    // two-speed into one-speed for three cycles (v6/v7/v8). Act turns stay
    // no-think by design: that's the fast lane, and its latency is the point.
    // Plan-turn latency is managed by the harness (one-think-per-turn in
    // lc-agent, think-overrun retry, turn fuse), never by disabling thinking.
    // The two lanes get DIFFERENT sampling profiles, because the base publishes
    // different ones for thinking and non-thinking and our lanes are exactly that
    // split. Qwen3.6 recommends temp 0.6 / top_p 0.95 / top_k 20 while thinking,
    // and temp 0.7 / top_p 0.80 / top_k 20 while not.
    //
    // top_p/top_k are sent EXPLICITLY rather than left off. Omitting them does not
    // leave sampling "at the default" — vLLM falls back to the checkpoint's
    // generation_config.json, so the profile changes under us whenever the base
    // changes. That is how the plan lane ended up running the base's 0.95 top_p
    // with our 0.7 temperature after the Nemotron -> Qwen swap: one profile that
    // matched neither of the vendor's.
    let plan_params = SamplingParams {
        temperature: 0.6,
        top_p: Some(0.95),
        top_k: Some(20),
        max_tokens: cfg.llm_max_tokens,
        stop: None,
        seed: None,
        thinking: Some(true),
        tool_choice: cfg.tool_choice.clone(),
    };
    let act_params = SamplingParams {
        temperature: 0.7,
        top_p: Some(0.80),
        max_tokens: cfg.act_max_tokens,
        thinking: Some(false),
        ..plan_params.clone()
    };
    // end_turn is the model's explicit stop. Mandatory under tool_choice
    // "required" (a tool-free response is unsamplable there), and honored in
    // auto mode too — calling it should always mean the turn is over.
    agent.set_terminal_tool(Some("end_turn".into()));
    // Fixation costs one turn, not a stage: `turn_fuse` repeats of the same
    // (digit-stripped) tool result end the turn (Config::turn_fuse, 0 disables).
    agent.set_turn_fuse((cfg.turn_fuse > 0).then_some(cfg.turn_fuse));
    agent.set_turn_fuse_ok((cfg.turn_fuse_ok > 0).then_some(cfg.turn_fuse_ok));
    agent.set_recall_budget(cfg.memory_recall_budget);
    agent.set_params(plan_params.clone());
    agent.set_cache_key(Some(format!("emil-{}", cfg.mc_username)));
    agent.set_context_window(Some(cfg.llm_context_window));

    let (tx, rx) = mpsc::unbounded_channel::<()>();
    *shared.tx.lock() = Some(tx);

    let log_brain = log.clone();
    let brain = brain::Brain {
        bot,
        shared,
        agent,
        log,
        speculate: cfg.speculate,
        llm_base_url: cfg.llm_base_url.clone(),
        transport_fail_threshold: cfg.transport_fail_threshold,
        two_speed: cfg.two_speed,
        plan_every: cfg.plan_every,
        act_params,
        plan_params,
    };
    let handle = tokio::spawn(brain.run(rx));
    // A BRAINLESS BOT MUST NOT OUTLIVE ITS BRAIN. Both arms are fatal: a
    // panicked brain and a returned brain leave the same thing behind — a
    // process still logged into the server, still holding the username, still
    // passing `kill -0`, and no longer taking a single turn. That is strictly
    // worse than a crash, because nothing upstream can tell it apart from a
    // healthy run (live 2026-07-27, eight hours). Exit and let run/live.sh do
    // the one thing that recovers him; the log is flushed under the writer
    // lock first, exactly as the SIGTERM path does, so the episode's last
    // JSONL line is whole.
    tokio::spawn(async move {
        match handle.await {
            Ok(()) => tracing::error!("brain task ended — exiting for a supervisor restart"),
            Err(e) => tracing::error!("brain task died: {e} — exiting for a supervisor restart"),
        }
        let _guard = log_brain.flush_and_lock();
        std::process::exit(brain::BRAIN_DEAD_EXIT_CODE);
    });
}

#[cfg(test)]
mod tests {
    use super::parse_death;

    /// A18: table test over the vanilla death-message set (en_us.json
    /// `death.attack.*` / `death.fell.*`, 1.21 family). Every message names
    /// the victim first; every family must parse — the old 10-phrase list
    /// missed anvils, stalactites, cramming, fire variants, berry bushes,
    /// sonic booms, and more, so those deaths never became death events.
    #[test]
    fn parse_death_covers_the_vanilla_death_message_set() {
        let deaths = [
            // combat
            "Emil was slain by Zombie",
            "Emil was slain by Simon using [Iron Sword]",
            "Emil was shot by Skeleton",
            "Emil was shot by a skull from Wither",
            "Emil was killed",
            "Emil was killed by magic",
            "Emil was killed by even more magic",
            "Emil was killed by Witch using magic",
            "Emil was killed while trying to hurt Zombie",
            "Emil was pummeled by Drowned",
            "Emil was smashed by Simon",
            "Emil was fireballed by Ghast",
            "Emil was struck by lightning",
            "Emil was impaled by Drowned",
            "Emil was stung to death",
            "Emil was obliterated by a sonically-charged shriek",
            "Emil was roasted in dragon's breath",
            "Emil withered away",
            // explosions & projectiles
            "Emil blew up",
            "Emil was blown up by Creeper",
            "Emil went off with a bang",
            // falling & world
            "Emil hit the ground too hard",
            "Emil fell from a high place",
            "Emil fell off a ladder",
            "Emil fell off some vines",
            "Emil fell off some twisting vines",
            "Emil fell off some weeping vines",
            "Emil fell off scaffolding",
            "Emil fell while climbing",
            "Emil was doomed to fall",
            "Emil fell too far and was finished by Zombie",
            "Emil experienced kinetic energy",
            "Emil fell out of the world",
            "Emil left the confines of this world",
            // crushing
            "Emil was squashed by a falling anvil",
            "Emil was squashed by a falling block",
            "Emil was squished too much",
            "Emil was skewered by a falling stalactite",
            "Emil was impaled on a stalagmite",
            // fire, lava, environment
            "Emil went up in flames",
            "Emil walked into fire whilst fighting Blaze",
            "Emil burned to death",
            "Emil was burned to a crisp whilst fighting Blaze",
            "Emil tried to swim in lava",
            "Emil discovered the floor was lava",
            "Emil walked into the danger zone due to Magma Cube",
            "Emil froze to death",
            "Emil was frozen to death by Stray",
            // vitals & suffocation
            "Emil starved to death",
            "Emil suffocated in a wall",
            "Emil drowned",
            "Emil drowned whilst trying to escape Drowned",
            "Emil died",
            "Emil died because of Zombie",
            // plants & misc
            "Emil was poked to death by a sweet berry bush",
            "Emil was pricked to death",
            "Emil walked into a cactus while trying to escape Creeper",
        ];
        for msg in deaths {
            assert_eq!(
                parse_death(msg).as_deref(),
                Some("Emil"),
                "death message not recognized: {msg:?}"
            );
        }
        // non-death system lines must not parse as deaths
        for msg in [
            "Emil has made the advancement [Stone Age]",
            "Emil joined the game",
            "Emil left the game",
            "Emil moved too quickly!",
        ] {
            assert_eq!(parse_death(msg), None, "false positive: {msg:?}");
        }
    }

    /// A-chat: every line in `recent_chat` says whose it is. Player lines are
    /// labelled where they are pushed (`<name>` / `<you (Emil)>`); this pins
    /// the third shape, the server broadcast, which used to arrive bare — and
    /// pins that the server's own sentence survives verbatim inside the label,
    /// because the harness reports what was said, it does not restate it.
    #[test]
    fn server_lines_name_who_they_happened_to() {
        use super::{label_system_line, parse_death};
        let label = |line: &str| label_system_line(line, parse_death(line).as_deref(), "Emil");

        // His own death and another player's are one word order apart. They
        // must not read alike (live 2026-07-29: he announced his own death on
        // reading ExamplePlayer's).
        assert_eq!(
            label("Emil was slain by ExamplePlayer"),
            "[server] you died: Emil was slain by ExamplePlayer"
        );
        assert_eq!(
            label("ExamplePlayer was slain by Emil"),
            "[server] ExamplePlayer died: ExamplePlayer was slain by Emil"
        );
        // Not a death: marked as the server's, subject left to the sentence.
        assert_eq!(label("ExamplePlayer joined the game"), "[server] ExamplePlayer joined the game");
        assert_eq!(label("Respawn point set"), "[server] Respawn point set");
        // The sentence itself is never edited.
        for line in ["Emil was slain by ExamplePlayer", "ExamplePlayer was slain by Emil", "1/2 players sleeping"] {
            assert!(label(line).ends_with(line), "server wording altered: {line:?}");
        }
    }

    #[test]
    fn disconnect_notice_states_what_was_lost_without_instruction() {
        // A-O1: the rejoin notice reports the loss (the handoff note's
        // in-flight work) and nothing else — the old wording appended
        // "Re-queue it if it still matters".
        assert_eq!(
            super::disconnect_notice("mine OakLog x4 (2 done)"),
            "you just rejoined after a disconnect — it ended what your body was doing: \
             mine OakLog x4 (2 done)"
        );
    }
}
