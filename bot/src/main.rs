mod snapshot;
mod clef;
mod config;
mod episode;
mod eye;
mod gui;
mod hud;
mod screen;
mod observe;
mod percept;
mod vitals;
mod types;
mod visibility;

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use azalea::prelude::*;
use azalea::protocol::packets::game::ClientboundGamePacket;

use crate::config::Config;
use crate::types::{GameEvent, Shared, WaypointPoint};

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
    let account = match cfg.mc_auth.as_str() {
        "microsoft" => Account::microsoft(&cfg.mc_username)
            .await
            .expect("microsoft auth failed"),
        _ => Account::offline(&cfg.mc_username),
    };
    let address = format!("{}:{}", cfg.mc_host, cfg.mc_port);
    tracing::info!("joining {address} as {} (thoughts: {})", cfg.mc_username, cfg.llm_model);

    ClientBuilder::new()
        .set_handler(handle)
        .start(account, address.as_str())
        .await
}

async fn handle(bot: Client, event: azalea::Event, state: State) -> eyre::Result<()> {
    match event {
        azalea::Event::Spawn => {
            if !state.shared.driver_started.swap(true, Ordering::SeqCst) {
                let cfg = Config::global();
                match cfg.stage_go_file.clone() {
                    // Stage hold: joined and in-world, body standing idle,
                    // driver unstarted — no Clef step, no thought, no episode
                    // file. The runner scaffolds the world in this window;
                    // nothing about the hold may reach Emil (P1), so what
                    // buffered meanwhile is dropped at go and his first step
                    // reads like any other join. Config construction already
                    // refused hold-on-live and hold-without-go-file.
                    Some(go) if cfg.hold_brain => {
                        let bot = bot.clone();
                        let shared = state.shared.clone();
                        tokio::spawn(async move {
                            hold_until_go(&go).await;
                            shared.drain_events();
                            shared.chat_inbox.lock().clear();
                            shared.send(GameEvent::Spawned);
                            start_driver(bot.clone(), shared.clone());
                        });
                    }
                    _ => start_driver(bot.clone(), state.shared.clone()),
                }
            }
            state.shared.send(GameEvent::Spawned);
        }
        azalea::Event::Chat(m) => {
            match m.split_sender_and_content() {
                (Some(sender), content) => {
                    // Into the inbox, which Clef reads as "Chat". His own
                    // lines stay out: rendered as `<Emil> ...` they read as
                    // an incoming question and he answers himself.
                    if sender != bot.username() {
                        state.shared.push_inbox(&sender, &content);
                    }
                }
                (None, content) => {
                    // System line — e.g. death messages ("Prey was slain by Emil").
                    // A vanilla death message reads the same either way:
                    // "Emil was slain by ExamplePlayer" and "ExamplePlayer was slain by
                    // Emil" differ only by word order. So the channel is
                    // marked and the subject named; the server's own sentence
                    // follows verbatim.
                    let victim = parse_death(&content);
                    let labeled = label_system_line(&content, victim.as_deref(), &bot.username());
                    // Broadcasts are news, not conversation: they reach Clef
                    // once, under "What happened".
                    state.shared.send(GameEvent::Server { line: labeled });
                    // Our own death: stash the message as the cause for the
                    // tick thread's death event.
                    if victim.as_deref() == Some(bot.username().as_str()) {
                        state.shared.set_death_cause(content.clone());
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
            snapshot::tick(&bot, &state.shared);
            clef::tick(&bot, &state.shared);
            vitals::tick(&bot, &state.shared);
        }
        azalea::Event::Packet(packet) => {
            match packet.as_ref() {
                // Time of day: azalea's `set_time` handler is the same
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
                // The locator bar (perception parity): the server's own
                // waypoint feed — the packets behind the vanilla HUD bar.
                // azalea's `waypoint` handler is a no-op stub like
                // `merchant_offers`, so the transmissions are flattened to
                // plain owned data here. Only uuid-identified waypoints are
                // players (the string form is custom/datapack waypoints).
                // Untrack removes the entry — and vanilla untracks a player
                // who sneaks or leaves transmit range, so who is hidden from
                // the bar is the game's decision, never the harness's.
                ClientboundGamePacket::Waypoint(p) => {
                    use azalea::protocol::packets::game::c_waypoint::{
                        WaypointData, WaypointIdentifier, WaypointOperation,
                    };
                    if let WaypointIdentifier::Uuid(u) = &p.waypoint.identifier {
                        let point = match (p.operation, &p.waypoint.data) {
                            (WaypointOperation::Untrack, _) => None,
                            // An empty payload states nothing worth keeping.
                            (_, WaypointData::Empty) => None,
                            (_, WaypointData::Vec3i(v)) => Some(WaypointPoint::Pos(
                                azalea::Vec3::new(v.x as f64, v.y as f64, v.z as f64),
                            )),
                            (_, &WaypointData::Chunk { x, z }) => {
                                Some(WaypointPoint::Chunk { x, z })
                            }
                            (_, &WaypointData::Azimuth { angle }) => {
                                Some(WaypointPoint::Azimuth(angle))
                            }
                        };
                        state.shared.apply_waypoint(u.as_u128(), point);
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
/// matches the wording of the death event in `clef::describe`, so his own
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

/// Stage-handshake hold: poll until the runner's
/// go file exists. Existence is the entire protocol — the bot never creates,
/// writes, or deletes the file. It is the runner's: a bot that consumed it
/// would re-hold forever on a crash-rejoin while the runner believes go was
/// already given. 250 ms keeps the post-scaffold start latency well under one
/// world tick's worth of consequence while costing nothing.
async fn hold_until_go(go: &str) {
    let held = std::time::Instant::now();
    tracing::info!("stage hold: driver held until {go} exists (EMIL_HOLD_BRAIN)");
    while !std::path::Path::new(go).exists() {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
    tracing::info!(
        "stage go: {go} present after {:.1}s held — starting the driver",
        held.elapsed().as_secs_f32()
    );
}

fn start_driver(bot: Client, shared: Shared) {
    // The SAME Config main() built — never a second from_env() (A12 residue).
    let cfg = Config::global();
    shared.open_death_log(
        PathBuf::from(&cfg.memories_dir).join(format!("{}.deaths.jsonl", cfg.mc_username)),
    );
    // bot_built = the running binary's mtime, so a stale-binary episode is
    // identifiable from the header alone.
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
            "",
            !cfg.live,
            cfg.mc_port,
            cfg.header(bot_built),
            // Drill provenance: the runner's stage object, verbatim,
            // header-only. None on every non-drill session.
            cfg.stage_meta.clone(),
            // Parallel-lane filename disambiguator; None everywhere else.
            cfg.episode_tag.as_deref(),
        )
        .expect("cannot create episode log"),
    );
    tracing::info!("episode log: {}", log.path.display());
    // SIGTERM: wait out any in-flight episode row and exit holding the
    // writer lock, so the file's last JSONL line is always whole.
    {
        let log_sig = log.clone();
        tokio::spawn(async move {
            let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            else {
                return;
            };
            sig.recv().await;
            let _guard = log_sig.flush_and_lock();
            // 128+SIGTERM: what the default disposition would have reported.
            std::process::exit(143);
        });
    }
    // The decision model drives (clef.rs): Clef picks every control, the LLM
    // only writes thoughts beside it. A driver that ends leaves a bot still
    // logged in and doing nothing — exit so the supervisor restarts it.
    let log_drv = log.clone();
    let handle = tokio::spawn(clef::run(bot, shared, log));
    tokio::spawn(async move {
        let _ = handle.await;
        tracing::error!("clef driver ended — exiting for a supervisor restart");
        let _guard = log_drv.flush_and_lock();
        std::process::exit(clef::DRIVER_DEAD_EXIT_CODE);
    });
}

#[cfg(test)]
mod tests {
    use super::parse_death;

    /// A18: table test over the vanilla death-message set (en_us.json
    /// `death.attack.*` / `death.fell.*`, 1.21 family). Every message names
    /// the victim first; every family must parse.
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
        // must not read alike.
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
}
