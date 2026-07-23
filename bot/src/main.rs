mod activity;
mod brain;
mod config;
mod episode;
mod memory_log;
mod observe;
mod prompt;
mod recipes;
mod reflexes;
mod skills;
mod speculate;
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

    let cfg = Config::from_env();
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
                start_brain(bot.clone(), state.shared.clone());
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
                    state.shared.push_chat(content.clone());
                    if let Some(victim) = parse_death(&content) {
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

/// Extract the victim name from a vanilla death message. Death messages always
/// name the victim first ("X was slain by Y", "X drowned", "X fell…"), so the
/// first token is the victim when the line contains a known death phrase.
fn parse_death(line: &str) -> Option<String> {
    const PHRASES: [&str; 10] = [
        " was slain by ", " was shot by ", " was killed by ", " drowned",
        " blew up", " hit the ground", " fell from", " burned to death",
        " tried to swim in lava", " was pricked to death",
    ];
    if PHRASES.iter().any(|p| line.contains(p)) {
        return line.split_whitespace().next().map(str::to_string);
    }
    None
}

fn start_brain(bot: Client, shared: Shared) {
    let cfg = Config::from_env();
    shared.set_move_config(cfg.goto_timeout_cap_s);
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
    // login, surface it as an event and delete the note.
    {
        let handoff = PathBuf::from(&cfg.diary_dir).join(format!("{}.handoff.txt", cfg.mc_username));
        let spatial = PathBuf::from(&cfg.diary_dir).join(format!("{}.spatial.json", cfg.mc_username));
        // Spatial memory persists like the plan does — a restart must not
        // reset "explored" to "nowhere yet" while stale plans survive.
        shared.load_spatial(&spatial);
        if let Ok(note) = std::fs::read_to_string(&handoff) {
            let _ = std::fs::remove_file(&handoff);
            let note = note.trim().to_string();
            if !note.is_empty() {
                shared.send(GameEvent::Notice(format!(
                    "you just rejoined after a disconnect — it killed what your body was doing: \
                     {note}. Re-queue it if it still matters"
                )));
            }
        }
        let shared_sig = shared.clone();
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
            // 128+SIGTERM: what the default disposition would have reported.
            std::process::exit(143);
        });
    }
    let system = prompt::system_prompt(&cfg.mc_username);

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
        episode::EpisodeLog::create(
            &cfg.episode_dir,
            &cfg.mc_username,
            &cfg.llm_model,
            &system,
            !cfg.live,
            cfg.mc_port,
            serde_json::json!({
                "llm_max_tokens": cfg.llm_max_tokens,
                "llm_context_window": cfg.llm_context_window,
                "stream_dispatch": cfg.stream_dispatch,
                "speculate": cfg.speculate,
                "turn_round_cap": cfg.turn_round_cap,
                "two_speed": cfg.two_speed,
                "act_max_tokens": cfg.act_max_tokens,
                "plan_every": cfg.plan_every,
                "tool_choice": cfg.tool_choice.as_deref().unwrap_or("auto"),
                "bot_built": bot_built,
            }),
        )
        .expect("cannot create episode log"),
    );
    tracing::info!("episode log: {}", log.path.display());

    let cx = skills::SkillCx { bot: bot.clone(), shared: shared.clone(), log: log.clone() };
    // The session file is the NPC's memory across restarts (and is already in
    // the served message shape — the SFT source of truth).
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
    // Full-reasoning params — the plan-turn (and single-speed) profile. The
    // brain swaps act/plan profiles per turn when two-speed is on.
    let plan_params = SamplingParams {
        temperature: 0.7,
        max_tokens: cfg.llm_max_tokens,
        stop: None,
        seed: None,
        thinking: None,
        tool_choice: cfg.tool_choice.clone(),
    };
    let act_params = SamplingParams {
        max_tokens: cfg.act_max_tokens,
        thinking: Some(false),
        ..plan_params.clone()
    };
    // end_turn is the model's explicit stop. Mandatory under tool_choice
    // "required" (a tool-free response is unsamplable there), and honored in
    // auto mode too — calling it should always mean the turn is over.
    agent.set_terminal_tool(Some("end_turn".into()));
    // Fixation costs one turn, not a stage: 4 repeats of the same
    // (digit-stripped) tool result end the turn (EMIL_TURN_FUSE, 0 disables).
    let fuse: u32 = std::env::var("EMIL_TURN_FUSE").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    agent.set_turn_fuse((fuse > 0).then_some(fuse));
    agent.set_params(plan_params.clone());
    agent.set_cache_key(Some(format!("emil-{}", cfg.mc_username)));
    agent.set_context_window(Some(cfg.llm_context_window));

    let (tx, rx) = mpsc::unbounded_channel::<()>();
    *shared.tx.lock() = Some(tx);

    let brain = brain::Brain {
        bot,
        shared,
        agent,
        log,
        speculate: cfg.speculate,
        diary,
        llm_base_url: cfg.llm_base_url.clone(),
        transport_fail_threshold: cfg.transport_fail_threshold,
        two_speed: cfg.two_speed,
        plan_every: cfg.plan_every,
        act_params,
        plan_params,
    };
    let handle = tokio::spawn(brain.run(rx));
    tokio::spawn(async move {
        match handle.await {
            Ok(()) => tracing::warn!("brain task ended"),
            Err(e) => tracing::error!("brain task died: {e}"),
        }
    });
}
