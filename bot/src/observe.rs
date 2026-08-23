use azalea::Vec3;
use serde_json::{Value, json};

use crate::activity::compass;
use crate::types::Shared;


/// Compact JSON observation — the model's entire view of the world, built
/// from the tick-thread snapshot (never queries the ECS directly).
/// Kept small on purpose: prompt tokens are latency on a 273 GB/s box.
///
/// Opportunity percepts (animals, dropped items, notable blocks) are ordered by
/// the salience ledger (perception Phase 2): novelty + recency + a weak distance
/// prior, damped by inhibition-of-return. Hostile mobs stay a force-surfaced
/// *visibility floor* (never ranked away — safety is legibility, not a rank
/// weight); players stay social-first. Membership is unchanged from Phase 1 —
/// only the order within each list moves — so the ranking can be validated in
/// eval before it is allowed to trim what the model sees.
pub fn observation(shared: &Shared, meanwhile: &[String]) -> Value {
    let snap = shared.snapshot.lock().clone();

    // Delta-render gates. Reference sections that repeat
    // unchanged turn after turn (`memories`, `deaths`) render only when they
    // CHANGED, on plan turns (stock-taking happens there), or when history
    // was cut — a trim/reset/failed turn sets `obs_reexpand`, and the next
    // observation is a complete picture again (the window backstop's hard
    // reset keeps exactly the newest user message, so that message must
    // stand alone).
    let full = shared.obs_reexpand.swap(false, std::sync::atomic::Ordering::Relaxed);
    let plan_turn = shared.plan_turn.load(std::sync::atomic::Ordering::Relaxed);
    let reference_due = full || plan_turn;

    let mut obs = json!({
        "you": {
            // No `pos` (cut 2026-08-10 with the ambient panorama): he acts by
            // `see` cell ids, and the panorama is anchored on him — his own
            // coordinate taught coordinate-math play instead of sight play.
            // The body still knows it (snap.pos gates everything below).
            "health": snap.health,
            "hunger": snap.hunger,
            "holding": snap.held,
            "inventory": snap.inventory.iter().map(|(item, n)| format!("{item} x{n}")).collect::<Vec<_>>(),
            "dimension": snap.dimension,
            "biome": snap.biome,
            // Day/night is load-bearing for a survival NPC (mob spawns,
            // sleeping, hazard framing). Real server time from SetTime
            // packets (H-6); absent until the first packet — never faked
            // from wall clock.
            "time": snap.day_time.map(time_of_day),
        },
    });
    // Worn armor lives inside `you` (self-state), only when something is
    // actually worn — four bare slots render nothing (TOOLS.md §3).
    if snap.armor.iter().any(|s| s != "-")
        && let Some(you) = obs.get_mut("you").and_then(|v| v.as_object_mut()) {
            you.insert("armor".to_string(), json!(snap.armor));
        }
    // Empty lists render nothing (TOOLS.md §3): an absent key IS "none seen" /
    // "nothing happened".
    // No passive visual feed: nearby players and hostiles are never rendered
    // as sightings — a hostile in earshot surfaces in `sounds` (below), and
    // players surface through `player_locator` and chat.
    //
    // `meanwhile` (the events cut, 2026-08-10): the old `events` key is gone —
    // world chatter (server lines, damage ticks, reflex lines, idle-wake
    // notes) rendered nothing his senses don't already carry. What remains is
    // NOT perception: late tool results (a queued walk settling between
    // turns) and harness notices, the same lines the mid-turn injector tags
    // `[meanwhile]`.
    if !meanwhile.is_empty() {
        obs["meanwhile"] = json!(meanwhile);
    }
    // What he was thinking one round ago, verbatim and his own. The chat
    // template drops thinking from history, so without this the model's own
    // reasoning never survives the round that produced it and every act turn
    // starts from zero. Absent when the last round produced none (TOOLS.md §3),
    // and never older than one round — a stale think is worse than no think.
    {
        let last = shared.take_last_reasoning();
        if !last.is_empty() {
            obs["you_were_thinking"] = json!(last);
        }
    }
    // The locator channel (perception parity): what a vanilla player's HUD
    // locator bar shows — players known to be out there but not in sight,
    // each a name and a direction, nothing else. Fed by the server's own
    // waypoint transmissions (`Snapshot::locator`), which is also what makes
    // its exclusions vanilla's: a sneaking player stops transmitting and is
    // untracked, so they are absent here because the game hides them, not
    // because the harness decided to. Absent when empty (TOOLS.md §3 — no
    // null noise).
    if !snap.locator.is_empty() {
        obs["player_locator"] = json!(snap.locator.iter().map(locator_line).collect::<Vec<_>>());
    }
    // The standing plan (set_plan tool): the through-line that lets cheap
    // no-think act turns execute the next step instead of re-deriving goals.
    // Verify first: steps whose done_when evidence now holds get stamped
    // [done] before the render, so a completed goal never shows as [next].
    {
        shared.verify_plan();
        let plan = shared.plan_rendered();
        if !plan.is_empty() {
            obs["plan"] = json!(plan);
        }
        // An unrecovered death is world truth the respawn cannot see, so the
        // observation states it: where, how long ago (P-O3). What is lying
        // there is for his eyes when he arrives — anything the eye does see
        // renders in `items` — and despawn mechanics are his knowledge, not
        // the harness's. Cleared on arrival or after 15 min (types.rs).
        if let Some((dpos, age_s, cause)) = shared.active_death_site(snap.pos) {
            let (x, y, z) = (dpos.x.round() as i64, dpos.y.round() as i64, dpos.z.round() as i64);
            // WHAT killed him, not only where. The cause is a fact the server
            // stated.
            obs["death"] = json!(match cause {
                Some(c) => format!(
                    "you died at ({x},{y},{z}) {} — {c}",
                    sighting_age(std::time::Duration::from_secs(age_s))
                ),
                None => format!(
                    "you died at ({x},{y},{z}) {}",
                    sighting_age(std::time::Duration::from_secs(age_s))
                ),
            });
        }
        // THE LEDGER. The pointer above is about the drops and expires with
        // them; this is about the deaths and does not. Facts only — where,
        // what the server said, what the body was doing — most recent first,
        // and absent entirely until he has died once.
        // Delta-rendered: a new death renders immediately (changed);
        // otherwise plan turns and post-cut re-expands carry it.
        let deaths = shared.recent_deaths(3);
        if !deaths.is_empty() {
            let h = lines_hash(&deaths);
            let mut last = shared.deaths_rendered.lock();
            if reference_due || *last != Some(h) {
                obs["deaths"] = json!(deaths);
                *last = Some(h);
            }
        }
    }
    // Body state (Phase 6): what the queued-body plan is doing right now. The
    // model must never have to guess whether it's mid-plan — issuing new body
    // actions replaces what's shown here; just talking leaves it running.
    {
        // A combat engagement is body work: while one runs it IS what the
        // body is doing (facts only — who, for how long, swings sent). The
        // engagement and a queued activity never coexist (a new body action
        // ends the engagement), so the or_else never hides one.
        let engagement = crate::combat::doing_line(shared);
        let engaged = engagement.is_some();
        // A reflex holding the body (fleeing, swimming for air) outranks a
        // queued run: the run is starved while the hold lasts, and showing it
        // as "doing" would claim work the body isn't doing.
        let doing = engagement.or_else(|| shared.reflex_hold_line()).or_else(|| {
            shared.activity.lock().as_ref().and_then(|run| {
                run.from_queue.map(|_| {
                    let label = run.queue_label.as_deref().unwrap_or("busy");
                    format!("{label} ({}s in)", run.started.elapsed().as_secs())
                })
            })
        });
        // The defensive reflex holding a mob off is body activity too: a
        // fight the body is having must be visible where body work is
        // visible, not only as aftermath events.
        let doing = doing_with_defense(doing, engaged, shared.defending_line());
        let queued: Vec<String> =
            shared.body_queue.lock().iter().map(|b| b.label.clone()).collect();
        if doing.is_some() || !queued.is_empty() {
            let mut body = serde_json::Map::new();
            if let Some(d) = doing {
                body.insert("doing".into(), json!(d));
            }
            if !queued.is_empty() {
                body.insert("queued".into(), json!(queued));
            }
            obs["body"] = Value::Object(body);
        }
    }
    // Only surface `furnace_ready` when a furnace has finished output to collect;
    // omit the key entirely otherwise (per TOOLS.md §3 — no null noise).
    if let Some(ready) = &snap.furnace_ready
        && let Some(map) = obs.as_object_mut() {
            map.insert("furnace_ready".to_string(), json!(ready));
        }

    // --- Sight: the ambient panorama (era cut 2026-08-10) -----------------
    // A low-res first-person render of the full sphere, every turn — see
    // `pano.rs`. Rays stop at the first surface (the ping property), so this
    // states only what a player standing there would see. Cell ids are act
    // targets; the frame rendered HERE is the one they resolve against, so
    // `6.15` keeps meaning the block this observation showed even if the body
    // has since moved. Position-gated (P8): a corpse's eye reports nothing.
    if snap.pos.is_some()
        && let Some(frame) = snap.pano.as_ref()
        && let Some(map) = obs.as_object_mut() {
            map.insert("see".to_string(), json!(frame.render()));
            *shared.pano_rendered.lock() = Some(frame.clone());
        }

    // --- Hearing ----------------------------------------------------------
    // Passive sight is the panorama above; hearing stays its own channel:
    // ambient sounds from the
    // perception pass, plus every hostile in earshot (there is no cone with
    // eyes shut) as a direction and a loudness band, never a position.
    // Position-gated (P8): with no position (spawning / dead) nothing is
    // perceived NOW, and the cached pass is from wherever the body last
    // stood — a corpse's ear reports nothing.
    if let Some(bot_pos) = snap.pos
        && let Some(map) = obs.as_object_mut() {
            let heard: Vec<String> = snap
                .monsters
                .iter()
                .filter_map(|m| {
                    let d = bot_pos.distance_to(m.pos);
                    (d <= HOSTILE_EARSHOT).then(|| {
                        let dx = (m.pos.x - bot_pos.x).round() as i32;
                        let dy = (m.pos.y - bot_pos.y).round() as i32;
                        let dz = (m.pos.z - bot_pos.z).round() as i32;
                        format!(
                            "{:?} noises {} {}",
                            m.kind,
                            crate::percept::loudness(d),
                            crate::percept::heard_where(&compass(dx, dy, dz))
                        )
                    })
                })
                .collect();
            let mut sounds = snap.visible.sounds.clone();
            sounds.extend_from_slice(&heard);
            if !sounds.is_empty() {
                map.insert("sounds".to_string(), json!(sounds));
            }
        }

    // The 2026-08-10 strip: `memories`, `memories_more`, `known_places` and
    // `distant` are gone from the observation. Sight is the panorama; his
    // past is his diary (recall); where he has been is his to remember. The
    // underlying stores (block sightings, visited columns) still run — the
    // perception gate and spatial persistence read them — they just no longer
    // render.

    // Self-hazards live inside `you` (self-state), only when non-empty.
    if !snap.hazards.is_empty()
        && let Some(you) = obs.get_mut("you").and_then(|v| v.as_object_mut()) {
            you.insert("hazards".to_string(), json!(snap.hazards));
        }
    // The held shift key (self-state): shown while held, absent otherwise —
    // a player feels their own key, and a sneak that stays on silently is a
    // half-speed walk with no visible cause.
    if shared.sneak_held.load(std::sync::atomic::Ordering::Relaxed)
        && let Some(you) = obs.get_mut("you").and_then(|v| v.as_object_mut()) {
            you.insert("sneaking".to_string(), json!(true));
        }

    // `chat` — the inbox, FIRST key in the observation: player
    // messages nobody has answered yet, oldest first, each led by the id
    // `chat{reply_to}` clears it with. It persists across turns until
    // answered or scrolled off (CHAT_INBOX_CAP), so a request survives a
    // context trim by construction — unanswered means still visible.
    {
        let inbox: Vec<String> =
            shared.chat_inbox.lock().iter().map(|m| format!("[c{}] {}", m.id, m.line)).collect();
        if !inbox.is_empty() {
            let mut m = serde_json::Map::new();
            m.insert("chat".to_string(), json!(inbox));
            if let Value::Object(rest) = obs {
                m.extend(rest);
            }
            obs = Value::Object(m);
        }
    }
    obs
}

/// Order-sensitive content hash for a rendered list — the delta gates compare
/// this turn's section against what was last actually rendered.
fn lines_hash(lines: &[String]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    lines.hash(&mut h);
    h.finish()
}

/// How many blocks above/below a locator entry must sit before its line
/// carries the "above you"/"below you" marker. The bar's own up/down hint is
/// for LARGE offsets; ±10 is comfortably past ordinary walking relief (hills,
/// a tree's height) while a player one cave layer down or up a mountainside
/// always shows. A render threshold only — the offset itself never reaches
/// the prompt.
const LOCATOR_VERTICAL_HINT_DY: i32 = 10;

/// One locator entry as the model reads it: name + direction in the same
/// hearing vocabulary `sounds` uses ("to the NE", "above you"), plus the
/// coarse vertical marker when the offset is large. NO coordinates, NO
/// distance, NO held-item/health — the vanilla bar gives a direction and an
/// up/down hint, and this channel gives exactly that (drill-design skill:
/// direction, not coordinates, or the channel trains x-ray).
fn locator_line(l: &crate::types::LocatorSnap) -> String {
    let mut s = format!("{} {}", l.name, crate::percept::heard_where(&l.dir));
    if matches!(l.dir.as_str(), "up" | "down" | "here") {
        return s; // the direction already is the vertical fact
    }
    match l.dy {
        Some(dy) if dy >= LOCATOR_VERTICAL_HINT_DY => s.push_str(", above you"),
        Some(dy) if dy <= -LOCATOR_VERTICAL_HINT_DY => s.push_str(", below you"),
        _ => {}
    }
    s
}


/// Coarse age of a memory. Bands, not seconds — the precision would be a lie
/// (the sighting clock starts at the pass, not at the glance) and the token
/// cost is per-observation.
fn sighting_age(elapsed: std::time::Duration) -> String {
    let s = elapsed.as_secs();
    if s < 60 {
        return "just now".into();
    }
    let m = (s + 30) / 60;
    if m < 60 {
        format!("~{m}m ago")
    } else {
        format!("~{}h ago", (m + 30) / 60)
    }
}


/// Half-angle of the entity sight cone (P15/D-cone). Generous — a player's
/// effective FOV plus ordinary head glances — but a cone: what is BEHIND is
/// not seen. The observation renders nothing seen; this cone survives for the
/// reflex layer's aggro gate (`reflexes::aggro_wakes`).
const FOV_HALF_ANGLE_DEG: f64 = 60.0;
/// How far hostile noise carries (footsteps/idle sounds). A hostile inside
/// this range is heard.
const HOSTILE_EARSHOT: f64 = 8.0;

/// Is `target` inside the horizontal sight cone around the body's `yaw`?
/// `None` yaw (no look data yet) keeps the gate open — absent data must not
/// blind. Nearly-vertical offsets count as in-cone: there is no facing to
/// argue about for something directly above or below.
pub(crate) fn in_fov(bot_pos: Vec3, yaw: Option<f32>, target: Vec3) -> bool {
    let Some(yaw) = yaw else { return true };
    let (dx, dz) = (target.x - bot_pos.x, target.z - bot_pos.z);
    let horiz = (dx * dx + dz * dz).sqrt();
    if horiz < 1.5 {
        return true;
    }
    // Vanilla yaw: 0 = +Z (south), 90 = -X (west).
    let rad = (yaw as f64).to_radians();
    let (fx, fz) = (-rad.sin(), rad.cos());
    (fx * dx + fz * dz) / horiz >= FOV_HALF_ANGLE_DEG.to_radians().cos()
}

/// Map a Minecraft yaw (degrees; 0 = +Z/South, increasing clockwise) to an
/// 8-way compass heading matching `compass()`'s N/S/E/W convention. The `& 7`
/// wraps negative and past-360 yaw correctly. `pub(crate)`: also turns a
/// far-range locator azimuth into its direction (`activity::build_locator`).
pub(crate) fn facing8(yaw: f32) -> &'static str {
    const DIRS: [&str; 8] = ["S", "SW", "W", "NW", "N", "NE", "E", "SE"];
    DIRS[(((yaw / 45.0).round() as i32) & 7) as usize]
}

/// Merge the defensive reflex's live defense (`Shared::defending_line`) into
/// the body `doing` line, pure. While an engagement runs the engine owns the
/// fight and its own line already reports it — the reflex is suppressed then
/// (same gate, `combat::engaged`), so a lingering defense fact from the
/// seconds before the engagement must not double-report. Alongside a queued
/// activity both facts hold at once — the body really is digging AND holding a
/// zombie off — so the line carries both.
fn doing_with_defense(
    doing: Option<String>,
    engaged: bool,
    defending: Option<String>,
) -> Option<String> {
    if engaged {
        return doing;
    }
    match (doing, defending) {
        (Some(d), Some(f)) => Some(format!("{d} — {f}")),
        (None, f @ Some(_)) => f,
        (d, None) => d,
    }
}

/// Coarse radial motion of `to` (moving with velocity `vel`) relative to
/// `from`: "closing" if approaching `from`, "leaving" if receding, else
/// "static". Manual dot/normalize to avoid assuming `Vec3` helper methods; the
/// 0.05 blocks/tick band is a heuristic (walk ≈ 0.21/tick), not a salience score.
pub(crate) fn approach(from: Vec3, to: Vec3, vel: Vec3) -> &'static str {
    let (dx, dy, dz) = (from.x - to.x, from.y - to.y, from.z - to.z);
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist < 1e-3 {
        return "static";
    }
    let radial = (dx * vel.x + dy * vel.y + dz * vel.z) / dist;
    if radial > 0.05 {
        "closing"
    } else if radial < -0.05 {
        "leaving"
    } else {
        "static"
    }
}

/// Render the day-time tick (0..24000) as phase + tick, e.g.
/// `"night (tick 14200/24000)"`. Vanilla boundaries: day 0–11999, dusk
/// 12000–12999, night 13000–22999, dawn 23000–23999. What a phase means —
/// spawns, beds, sunrise — is his knowledge, not the harness's (P-O4).
fn time_of_day(t: u64) -> String {
    let t = t % 24000;
    let phase = match t {
        0..=11999 => "day",
        12000..=12999 => "dusk",
        13000..=22999 => "night",
        _ => "dawn",
    };
    format!("{phase} (tick {t}/24000)")
}

#[cfg(test)]
mod tests {
    use azalea::BlockPos;

    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3 { x, y, z }
    }

    /// The defensive reflex's live defense shows in
    /// `body.doing` like any other body work — alone, or alongside the queued
    /// activity it is protecting — and never double-reports under an
    /// engagement (the engine's own line is the report then, and the reflex is
    /// suppressed anyway).
    #[test]
    fn the_defense_joins_the_doing_line_except_under_an_engagement() {
        let def = || Some("defending yourself against the Zombie".to_string());
        assert_eq!(
            doing_with_defense(None, false, def()).as_deref(),
            Some("defending yourself against the Zombie")
        );
        assert_eq!(
            doing_with_defense(Some("collecting OakLog (12s in)".into()), false, def()).as_deref(),
            Some("collecting OakLog (12s in) — defending yourself against the Zombie")
        );
        assert_eq!(
            doing_with_defense(Some("engaging the Zombie (3s in, 2 swings)".into()), true, def())
                .as_deref(),
            Some("engaging the Zombie (3s in, 2 swings)"),
            "the engine owns the fight: its line is the whole report"
        );
        assert_eq!(doing_with_defense(None, false, None), None);
        assert_eq!(
            doing_with_defense(Some("walking to (10, 64, 3)".into()), false, None).as_deref(),
            Some("walking to (10, 64, 3)")
        );
    }

    /// A spruce stand in front of the bot, a rock outcrop behind it, a pond to
    /// the west and hidden lava below — enough shape that both observations say
    /// something.
    fn scene() -> (crate::percept::fake::FakeWorld, Vec3) {
        use azalea::registry::builtin::BlockKind as K;
        let mut w = crate::percept::fake::FakeWorld::new();
        w.ground(63, 16, K::GrassBlock);
        for y in 55..63 {
            w.ground(y, 16, K::Stone);
        }
        // Two spruces east and north-east.
        for dy in 0..5 {
            w.set(BlockPos::new(5, 64 + dy, 0), K::SpruceLog);
        }
        for dy in 0..4 {
            w.set(BlockPos::new(6, 64 + dy, -4), K::SpruceLog);
        }
        // A rock step rising to the south.
        for x in -3..=3 {
            for z in 4..=6 {
                w.set(BlockPos::new(x, 64, z), K::Stone);
                w.set(BlockPos::new(x, 65, z), K::Stone);
            }
        }
        // A pond west.
        for x in -7..=-4 {
            for z in -2..=2 {
                w.set(BlockPos::new(x, 63, z), K::Water);
            }
        }
        // Lava in the rock below — heard, never seen.
        w.set(BlockPos::new(2, 58, -2), K::Lava);
        (w, v(0.5, 64.0, 0.5))
    }

    fn snapshot_for(shared: &Shared, world: &crate::percept::fake::FakeWorld, feet: Vec3) -> crate::types::Snapshot {
        let mut ids = shared.object_ids.lock();
        let visible = crate::percept::build(world, feet, &mut *ids);
        drop(ids);
        let nearby_blocks = visible
            .blocks
            .iter()
            .take(10)
            .map(|b| crate::types::BlockSnap { kind: b.kind })
            .collect();
        crate::types::Snapshot {
            pos: Some(feet),
            health: 20.0,
            hunger: 20,
            inventory: vec![],
            nearby_blocks,
            visible: std::sync::Arc::new(visible),
            day_time: Some(1000),
            ..Default::default()
        }
    }

    /// The human checkpoint, as a runnable artefact:
    /// `cargo test -p emil-bot blind_observation -- --nocapture` prints the
    /// observation for a real scene. Read it and judge whether it is
    /// something you could play Minecraft from with your eyes shut plus the
    /// `see` panorama (rendered from `Snapshot::pano` when present).
    #[test]
    fn the_blind_observation_for_a_real_scene() {
        let (world, feet) = scene();
        let shared = Shared::default();
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);
        let obs = observation(&shared, &[]);
        println!("\n===== the observation =====\n{}", serde_json::to_string_pretty(&obs).unwrap());

        // Nothing seen is rendered — no list of blocks, creatures or players.
        for gone in [
            "nearby_blocks", "objects", "horizon", "focus", "surface",
            "players_nearby", "hostile_mobs", "animals", "items", "villagers", "vehicles",
        ] {
            assert!(obs.get(gone).is_none(), "sight surface {gone:?} rendered: {obs}");
        }
        // Hearing stays: the hidden lava is heard, and never located.
        let sounds = obs["sounds"].as_array().unwrap();
        assert!(sounds.iter().any(|s| s.as_str().unwrap().contains("lava")), "{sounds:?}");
        // The 2026-08-10 strip: nothing of the old memory surfaces renders.
        for gone in ["distant", "known_places", "memories", "memories_more", "events"] {
            assert!(obs.get(gone).is_none(), "stripped section {gone:?} rendered: {obs}");
        }
        assert!(obs["you"].get("pos").is_none(), "own coordinate rendered: {obs}");
        // The progression pointer is gone with its channel.
        assert!(obs.get("progression").is_none(), "retired channel rendered: {obs}");
        // And the whole thing stays cheap.
        let est = serde_json::to_string(&obs).unwrap().len() / 4;
        assert!(est < 1200, "observation is {est} est. tokens — too fat");
    }

    /// The §2 invariant on the pass itself: every grouped object resolves
    /// back to a position, and every visible block belongs to a grouped
    /// object. Nothing here reaches the observation any more — the pass
    /// feeds spatial memory and body-side target resolution — but a tool and
    /// the pass must still never disagree.
    #[test]
    fn everything_grouped_is_referenceable() {
        let (world, feet) = scene();
        let shared = Shared::default();
        let snap = snapshot_for(&shared, &world, feet);

        for o in &snap.visible.objects {
            let by_ref = snap.visible.object_by_ref(&format!("#{}", o.id));
            assert!(by_ref.is_some(), "rendered #{} does not resolve", o.id);
            assert_eq!(by_ref.unwrap().nearest, o.nearest);
            // The bare form the model will inevitably type.
            assert!(snap.visible.object_by_ref(&o.id.to_string()).is_some());
        }
        for b in &snap.visible.blocks {
            assert!(
                snap.visible.objects.iter().any(|o| o.id == b.object),
                "visible {:?} at {:?} belongs to no rendered object",
                b.kind,
                b.pos
            );
        }
        assert!(snap.visible.object_by_ref("#9999").is_none(), "a dead reference stays dead");
    }





    /// P8 (the respawn): dead/spawning means pos: None while `snap.visible`
    /// still holds the pass from wherever the body last stood. Nothing may be
    /// narrated from a corpse's eye — or ear: no perception key renders at
    /// all, not even `sounds`.
    #[test]
    fn a_dead_bot_renders_no_perception_at_all() {
        let (world, feet) = scene();
        let shared = Shared::default();
        let mut snap = snapshot_for(&shared, &world, feet); // built while alive
        assert!(!snap.visible.blocks.is_empty(), "fixture: the cache is non-empty");
        snap.pos = None;
        snap.focus = None;
        *shared.snapshot.lock() = snap;
        let obs = observation(&shared, &[]);
        for stale in ["nearby_blocks", "objects", "sounds", "known_places", "distant", "focus"] {
            assert!(obs.get(stale).is_none(), "stale-cache key {stale} rendered: {obs}");
        }
    }

    /// A hostile is never SEEN — within earshot it surfaces in `sounds`: a
    /// kind, a direction and a loudness band, no coordinates — whether he is
    /// facing it or not (there is no cone with eyes shut). Beyond earshot it
    /// is nothing.
    #[test]
    fn a_hostile_is_heard_within_earshot_and_never_seen() {
        use azalea::ecs::entity::Entity;
        use azalea::registry::builtin::EntityKind;
        let (world, feet) = scene();
        let creeper = |z: f64| crate::types::MonsterSnap {
            entity: Entity::PLACEHOLDER,
            kind: EntityKind::Creeper,
            pos: v(0.5, 64.0, z),
            dist: 3.0,
            vel: v(0.0, 0.0, 0.0),
            swelling: false,
        };
        let obs_with = |yaw: f32, z: f64| {
            let shared = Shared::default();
            let mut snap = snapshot_for(&shared, &world, feet);
            snap.yaw = Some(yaw);
            snap.monsters = vec![creeper(z)];
            *shared.snapshot.lock() = snap;
            observation(&shared, &[])
        };

        // Facing south (yaw 0), creeper due north = squarely behind: heard.
        let behind = obs_with(0.0, -2.5);
        assert!(behind.get("hostile_mobs").is_none(), "{behind}");
        let sounds = behind["sounds"].as_array().unwrap().clone();
        let heard = sounds.iter().filter_map(|s| s.as_str()).find(|s| s.contains("Creeper"));
        let heard = heard.expect("within earshot the creeper is heard");
        assert!(heard.contains("close by"), "loudness band: {heard}");
        assert!(heard.contains("to the N"), "direction: {heard}");
        assert!(
            !heard.contains(|c: char| c.is_ascii_digit()),
            "no coordinates in a sound: {heard}"
        );

        // Turned around (yaw 180 = facing north): still heard, never seen.
        let facing = obs_with(180.0, -2.5);
        assert!(facing.get("hostile_mobs").is_none(), "{facing}");
        assert!(facing["sounds"].to_string().contains("Creeper"), "{facing}");

        // Beyond earshot: neither seen nor heard.
        let silent = obs_with(0.0, -12.5);
        assert!(silent.get("hostile_mobs").is_none(), "{silent}");
        assert!(
            silent.get("sounds").is_none_or(|s| !s.to_string().contains("Creeper")),
            "{silent}"
        );
    }

    /// The locator channel (perception parity — the vanilla HUD bar): unseen
    /// players render as a name and a direction in the hearing vocabulary,
    /// with a coarse above/below marker for large vertical offsets — never a
    /// coordinate, a distance, or anything else, and the key is absent when
    /// the channel is empty. (That a VISIBLE player never reaches
    /// `snap.locator` in the first place is pinned tick-side, in
    /// activity::the_locator_lists_unseen_players_and_skips_the_seen.)
    #[test]
    fn unseen_players_render_on_the_locator_without_coordinates() {
        use crate::types::LocatorSnap;
        let (world, feet) = scene();
        let shared = Shared::default();
        let mut snap = snapshot_for(&shared, &world, feet);
        snap.locator = vec![
            LocatorSnap {
                name: "ExamplePlayer".into(),
                dir: "NE".into(),
                dy: Some(22),
                // A distinctive position: it must appear NOWHERE rendered.
                pos: Some(v(123.0, 87.0, -321.0)),
            },
            LocatorSnap { name: "farhild".into(), dir: "S".into(), dy: Some(-4), pos: None },
            LocatorSnap { name: "walter".into(), dir: "down".into(), dy: Some(-30), pos: None },
        ];
        *shared.snapshot.lock() = snap;
        let obs = observation(&shared, &[]);
        let lines: Vec<&str> = obs["player_locator"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l.as_str().unwrap())
            .collect();
        assert_eq!(lines[0], "ExamplePlayer to the NE, above you", "{lines:?}");
        assert_eq!(lines[1], "farhild to the S", "a small offset carries no marker: {lines:?}");
        assert_eq!(lines[2], "walter below you", "a vertical direction needs no second marker");
        // Beyond the name (which may itself carry digits — ExamplePlayer), the
        // channel states no number of any kind: no coordinates, no distance.
        for (l, name) in lines.iter().zip(["ExamplePlayer", "farhild", "walter"]) {
            let rendered = l.strip_prefix(name).unwrap();
            assert!(
                !rendered.contains(|c: char| c.is_ascii_digit()),
                "no coordinates/distances: {l}"
            );
        }
        let all = obs.to_string();
        assert!(!all.contains("123") && !all.contains("321"), "a hidden position leaked: {all}");

        // Empty channel = no key (TOOLS.md §3, no null noise).
        let bare = Shared::default();
        *bare.snapshot.lock() = snapshot_for(&bare, &world, feet);
        assert!(observation(&bare, &[]).get("player_locator").is_none());
    }

    /// The above/below marker fires only past the ±10 threshold, in either
    /// direction, and never doubles a direction that is already vertical.
    #[test]
    fn locator_vertical_marker_bands() {
        use crate::types::LocatorSnap;
        let l = |dir: &str, dy: Option<i32>| LocatorSnap {
            name: "p".into(),
            dir: dir.into(),
            dy,
            pos: None,
        };
        assert_eq!(locator_line(&l("NE", Some(LOCATOR_VERTICAL_HINT_DY))), "p to the NE, above you");
        assert_eq!(locator_line(&l("NE", Some(LOCATOR_VERTICAL_HINT_DY - 1))), "p to the NE");
        assert_eq!(locator_line(&l("W", Some(-LOCATOR_VERTICAL_HINT_DY))), "p to the W, below you");
        assert_eq!(locator_line(&l("W", Some(-3))), "p to the W");
        assert_eq!(locator_line(&l("S", None)), "p to the S", "no fix, no vertical claim");
        assert_eq!(locator_line(&l("up", Some(40))), "p above you");
        assert_eq!(locator_line(&l("down", Some(-40))), "p below you");
    }

    /// The blind contract on a hand-built snapshot: every sight surface is
    /// absent, every hostile in earshot is heard (an in-fov one included),
    /// and self-state/events survive untouched.
    #[test]
    fn no_passive_visual_surface_renders_and_hearing_stays() {
        use azalea::ecs::entity::Entity;
        use azalea::registry::builtin::EntityKind;
        let shared = Shared::default();
        *shared.snapshot.lock() = crate::types::Snapshot {
            pos: Some(v(0.0, 64.0, 0.0)),
            yaw: Some(90.0), // facing the zombie: in-fov, still only HEARD
            monsters: vec![crate::types::MonsterSnap {
                entity: Entity::PLACEHOLDER,
                kind: EntityKind::Zombie,
                pos: v(7.0, 64.0, 0.0),
                dist: 7.0,
                vel: v(0.0, 0.0, 0.0),
                swelling: false,
            }],
            animals: vec![crate::types::AnimalSnap {
                entity: Entity::PLACEHOLDER,
                kind: EntityKind::Cow,
                pos: v(0.0, 64.0, 8.0),
                dist: 8.0,
                handle: Some(1),
            }],
            nearby_blocks: vec![crate::types::BlockSnap {
                kind: azalea::registry::builtin::BlockKind::SpruceLog,
            }],
            ..Default::default()
        };
        let obs = observation(&shared, &["something happened".into()]);
        for gone in [
            "objects", "objects_more", "nearby_blocks", "horizon", "focus",
            "hostile_mobs", "players_nearby", "animals", "items", "villagers", "vehicles",
        ] {
            assert!(obs.get(gone).is_none(), "sight surface {gone:?} rendered: {obs}");
        }
        assert!(
            obs["distant"].get("sightlines").is_none(),
            "sightlines are the eye and must go: {obs}"
        );
        let sounds = obs["sounds"].to_string();
        assert!(sounds.contains("Zombie noises"), "an in-fov hostile is heard, not seen: {obs}");
        assert_eq!(obs["meanwhile"][0], "something happened");
        assert!(obs["you"]["health"].is_number(), "self-state survives: {obs}");
    }

    #[test]
    fn time_of_day_phases() {
        assert!(time_of_day(6000).starts_with("day"));
        assert!(time_of_day(12500).starts_with("dusk"));
        assert!(time_of_day(18000).starts_with("night"));
        assert!(time_of_day(23500).starts_with("dawn"));
        // Total world ticks wrap into the day.
        assert!(time_of_day(24000 + 100).starts_with("day"));
    }

    /// P-O4: phase + tick is the WHOLE string — the spawn/bed/sunrise lessons
    /// are gone. Exact equality so a mechanics clause can't creep back in.
    #[test]
    fn time_of_day_is_phase_and_tick_only() {
        assert_eq!(time_of_day(14200), "night (tick 14200/24000)");
        assert_eq!(time_of_day(6000), "day (tick 6000/24000)");
        assert_eq!(time_of_day(12500), "dusk (tick 12500/24000)");
        assert_eq!(time_of_day(23500), "dawn (tick 23500/24000)");
    }


    /// P-O2: night with no bed adds NO tutorial — `time` states the phase and
    /// that is the harness's whole contribution. Pinned on both sides of the
    /// The tutorial is deleted, not gated.
    #[test]
    fn night_without_a_bed_is_a_time_fact_not_a_tutorial() {
        let (world, feet) = scene();
        let shared = Shared::default();
        *shared.snapshot.lock() = {
            let mut s = snapshot_for(&shared, &world, feet);
            s.day_time = Some(18000); // no bed in the (empty) inventory
            s
        };
        let obs = observation(&shared, &[]);
        assert_eq!(obs["you"]["time"], "night (tick 18000/24000)", "{obs}");
        let all = obs.to_string();
        assert!(!all.contains("survive the night"), "{all}");
        assert!(!all.contains("seal yourself"), "{all}");
    }

    /// P-O3: an unrecovered death renders as facts — where, how long ago, and
    /// WHAT KILLED HIM — with no marching orders and no despawn clock, and
    /// the progression pointer is not hijacked into a recovery order.
    #[test]
    fn a_death_site_is_stated_not_ordered_recovered() {
        let (world, feet) = scene();
        let shared = Shared::default();
        shared.set_death_site(v(200.0, 64.0, -30.0), Some("Emil drowned".into()));
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);
        let obs = observation(&shared, &[]);
        let death = obs["death"].as_str().unwrap();
        assert!(death.contains("(200,64,-30)"), "where he died: {death}");
        assert!(death.contains("just now"), "how long ago is a fact of the memory: {death}");
        assert!(death.contains("Emil drowned"), "what killed him: {death}");
        for order in ["FIRST", "goto", "despawn", "recover", "pick them up"] {
            assert!(!death.contains(order), "marching order {order:?}: {death}");
        }
        assert!(obs.get("progression").is_none(), "retired channel rendered: {obs}");
    }

    /// The ledger is absent until it has something to report, and when it does
    /// it states the death and stops — no lesson, no technique, no order.
    /// Drawing the conclusion is his (.claude/skills/harness-not-oracle); the
    /// harness's job is to stop the fact evaporating after one turn.
    #[test]
    fn the_death_ledger_states_deaths_and_draws_no_lesson() {
        let (world, feet) = scene();
        let shared = Shared::default();
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);
        assert!(
            observation(&shared, &[]).get("deaths").is_none(),
            "no deaths yet, no field"
        );

        shared.note_death_record(
            Some(v(-24.0, -59.0, 12.0)),
            Some("Emil fell from a high place".into()),
            Some("breaking the block at (-24,-60,12)".into()),
        );
        let obs = observation(&shared, &[]);
        let line = obs["deaths"][0].as_str().unwrap().to_string();
        assert!(line.contains("(-24,-59,12)"), "{line}");
        assert!(line.contains("fell from a high place"), "{line}");
        assert!(line.contains("breaking the block at (-24,-60,12)"), "{line}");
        for advice in ["staircase", "don't", "avoid", "instead", "should", "never"] {
            assert!(!line.to_lowercase().contains(advice), "advice {advice:?} in: {line}");
        }
    }

    /// P-O5: the words the model reads describe what a player sees, never
    /// engine state. Pins the three phrases the review found (horizon's
    /// "unloaded terrain", ping's "chunks are not loaded", the pre-spawn "no
    /// world loaded") as gone from activity.rs — the file that rendered them.
    #[test]
    fn the_reviewed_engine_speak_is_gone_from_activity_rs() {
        let activity = include_str!("activity.rs");
        assert!(!activity.contains("\"unloaded terrain\""));
        assert!(!activity.contains("chunks are not loaded"));
        assert!(!activity.contains("no world loaded"));
    }

    #[test]
    fn facing8_cardinals_and_wrap() {
        assert_eq!(facing8(0.0), "S");
        assert_eq!(facing8(90.0), "W");
        assert_eq!(facing8(180.0), "N");
        assert_eq!(facing8(270.0), "E");
        assert_eq!(facing8(45.0), "SW");
        assert_eq!(facing8(315.0), "SE");
        // Wrap: -90 ≡ 270 (E); 360 ≡ 0 (S); 400 ≡ 40 → rounds to 45 → SW.
        assert_eq!(facing8(-90.0), "E");
        assert_eq!(facing8(360.0), "S");
        assert_eq!(facing8(405.0), "SW");
    }

    #[test]
    fn approach_radial_bands() {
        let from = v(0.0, 0.0, 0.0);
        let to = v(10.0, 0.0, 0.0);
        assert_eq!(approach(from, to, v(-1.0, 0.0, 0.0)), "closing");
        assert_eq!(approach(from, to, v(1.0, 0.0, 0.0)), "leaving");
        assert_eq!(approach(from, to, v(0.0, 0.0, 1.0)), "static");
        assert_eq!(approach(from, to, v(0.0, 0.0, 0.0)), "static");
        assert_eq!(approach(from, from, v(1.0, 0.0, 0.0)), "static");
        assert_eq!(approach(from, to, v(-0.02, 0.0, 0.0)), "static");
    }

    /// The sight cone's scope, tied to the code: nothing SEEN renders any
    /// more, so `in_fov` has NO call site in the
    /// renderer — its one consumer is the reflex layer's aggro gate
    /// (`reflexes::aggro_wakes`). The old omnidirectional-entity leak is
    /// closed by construction. The moment `in_fov` gains a call site here,
    /// revisit the doc claims in visibility.rs and
    /// .claude/skills/harness-not-oracle/SKILL.md together with this count.
    #[test]
    fn sight_cone_scope_matches_what_the_docs_claim() {
        let src = include_str!("observe.rs");
        let runtime = &src[..src.find("#[cfg(test)]").unwrap_or(src.len())];
        let call_sites = runtime
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .filter(|l| l.contains("in_fov(") && !l.contains("fn in_fov"))
            .count();
        assert_eq!(
            call_sites, 0,
            "in_fov gained a renderer call site — nothing seen may render. \
             Update the scope claims in visibility.rs and \
             .claude/skills/harness-not-oracle/SKILL.md, then this count."
        );
        let vis = include_str!("visibility.rs");
        assert!(
            vis.contains("reflex layer's aggro gate"),
            "visibility.rs no longer states the cone's one consumer"
        );
        let skill = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../.claude/skills/harness-not-oracle/SKILL.md"),
        )
        .expect("harness-not-oracle skill doc");
        assert!(
            skill.contains("closed by construction"),
            "SKILL.md must state that the omnidirectional-entity leak is closed \
             by the sight cut, not still open"
        );
    }

    /// The chat inbox: an unanswered message renders as the
    /// FIRST key of the observation, keeps rendering until answered, and
    /// disappears the render after `clear_inbox_msg` (the reply path).
    #[test]
    fn an_unanswered_message_renders_first_until_answered() {
        let (world, feet) = scene();
        let shared = Shared::default();
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);

        let id = shared.push_inbox("bob", "Emil, got any spare logs?");
        let obs = observation(&shared, &[]);
        let first_key = obs.as_object().unwrap().keys().next().unwrap().clone();
        assert_eq!(first_key, "chat", "the inbox leads the observation: {obs}");
        let line = obs["chat"][0].as_str().unwrap().to_string();
        assert_eq!(line, format!("[c{id}] <bob> Emil, got any spare logs?"));

        // Unanswered = still there next turn (this is what survives a trim).
        let again = observation(&shared, &[]);
        assert_eq!(again["chat"][0].as_str().unwrap(), line, "{again}");

        // Answered = gone, and the key with it.
        assert!(shared.clear_inbox_msg(id));
        let after = observation(&shared, &[]);
        assert!(after.get("chat").is_none(), "answered means cleared: {after}");
    }

    /// The delta gates: `deaths` renders when it CHANGES, is
    /// omitted while unchanged on act turns, and re-renders on a plan turn
    /// and after a window cut (`obs_reexpand`) — the newest observation after
    /// a trim must stand alone.
    #[test]
    fn deaths_render_on_change_plan_turns_and_reexpand_only() {
        use std::sync::atomic::Ordering;
        let (world, feet) = scene();
        let shared = Shared::default();
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);
        shared.note_death_record(Some(v(1.0, 64.0, 2.0)), Some("Emil drowned".into()), None);

        let first = observation(&shared, &[]);
        assert!(first.get("deaths").is_some(), "a new death renders: {first}");
        let second = observation(&shared, &[]);
        assert!(second.get("deaths").is_none(), "unchanged act turn omits it: {second}");

        shared.plan_turn.store(true, Ordering::Relaxed);
        let plan = observation(&shared, &[]);
        assert!(plan.get("deaths").is_some(), "plan turns re-render: {plan}");
        shared.plan_turn.store(false, Ordering::Relaxed);

        let quiet = observation(&shared, &[]);
        assert!(quiet.get("deaths").is_none(), "{quiet}");
        shared.obs_reexpand.store(true, Ordering::Relaxed);
        let expanded = observation(&shared, &[]);
        assert!(expanded.get("deaths").is_some(), "a window cut re-expands: {expanded}");
        // …and the flag is consumed by that render.
        let consumed = observation(&shared, &[]);
        assert!(consumed.get("deaths").is_none(), "{consumed}");
    }

    /// TOOLS.md §3 across the board: quiet-turn empties render
    /// as ABSENT keys, never `[]` — and worn armor is self-state inside
    /// `you`, absent while every slot is bare.
    #[test]
    fn empty_lists_and_bare_armor_render_nothing() {
        let (world, feet) = scene();
        let shared = Shared::default();
        let mut snap = snapshot_for(&shared, &world, feet);
        snap.armor = vec!["-".into(), "-".into(), "-".into(), "-".into()];
        *shared.snapshot.lock() = snap;
        let obs = observation(&shared, &[]);
        for absent in ["players_nearby", "hostile_mobs", "events", "chat"] {
            assert!(obs.get(absent).is_none(), "{absent} should be absent: {obs}");
        }
        assert!(obs["you"].get("armor").is_none(), "four bare slots: {obs}");

        let mut snap = snapshot_for(&shared, &world, feet);
        snap.armor = vec!["-".into(), "IronChestplate".into(), "-".into(), "-".into()];
        *shared.snapshot.lock() = snap;
        let obs = observation(&shared, &["goto done: arrived".into()]);
        assert_eq!(obs["you"]["armor"][1], "IronChestplate", "{obs}");
        assert_eq!(obs["meanwhile"][0], "goto done: arrived", "{obs}");
    }
}
