use azalea::{BlockPos, Vec3};
use serde_json::{Value, json};

use crate::activity::compass;
use crate::episode::EpisodeLog;
use crate::types::{PerceptFingerprint, PerceptId, PerceptRecord, SalienceLedger, Shared};

// --- Salience scoring tuning (perception Phase 2) -------------------------
// priority = (W_DIST·dist_atten + W_SURP·surprise + W_REC·recency) · habituation.
// Distance is a WEAK prior on purpose — novelty and recency dominate, so a new or
// state-changed percept outranks a nearer stale one. Habituation is multiplicative
// and floored: a percept surfaced turn after turn without changing sinks toward the
// floor but never fully vanishes (inhibition of return, not deletion).
const W_DIST: f32 = 0.30;
const W_SURP: f32 = 0.45;
const W_REC: f32 = 0.25;
/// Blocks per distance-fingerprint bucket — closing in by this much registers as a
/// state change (surprise); ordinary jitter within a band does not.
const DIST_BAND: f64 = 4.0;
/// Distance at which the (weak) distance prior fades to zero.
const DIST_ATTEN_MAX: f64 = 32.0;
/// Recency fade per turn since a percept first appeared.
const REC_DECAY: f32 = 0.15;
/// Habituation lost per consecutive stale surfacing.
const HAB_RATE: f32 = 0.12;
/// Habituation floor — the most a stale-but-still-present percept is suppressed.
const HAB_FLOOR: f32 = 0.30;
const SURPRISE_NEW: f32 = 1.0;
const SURPRISE_CHANGED: f32 = 0.6;
/// Drop ledger records not seen for this many decisions (keeps the map bounded).
const LEDGER_PRUNE_AGE: u64 = 40;

/// The applied weights for one percept — logged to the episode log as an audit
/// trail (§5 of PERCEPTION_ATTENTION.md). LOG-ONLY: never enters the prompt JSON.
#[derive(Debug, Clone, Copy)]
pub struct Provenance {
    pub dist: f32,
    pub surprise: f32,
    pub recency: f32,
    pub habituation: f32,
    pub priority: f32,
}

impl SalienceLedger {
    /// Advance one decision: bump the turn counter and prune records that haven't
    /// been seen for a while, so the map can't grow without bound. Call once per
    /// observation, before scoring.
    pub fn advance(&mut self) {
        self.turn = self.turn.saturating_add(1);
        let now = self.turn;
        self.records
            .retain(|_, r| now.saturating_sub(r.last_seen_turn) <= LEDGER_PRUNE_AGE);
    }

    /// Score one percept against its cross-turn history and fold this sighting
    /// back into the ledger. Surprise = never seen (max) or fingerprint changed;
    /// recency fades from first appearance; habituation suppresses a percept
    /// surfaced repeatedly without changing or being acted on.
    pub fn score(&mut self, id: PerceptId, dist: f64, fp: PerceptFingerprint) -> Provenance {
        let turn = self.turn;
        let prior = self.records.get(&id).copied();

        let surprise = match prior {
            None => SURPRISE_NEW,
            Some(r) if r.fingerprint != fp => SURPRISE_CHANGED,
            Some(_) => 0.0,
        };
        let first_seen = prior.map(|r| r.first_seen_turn).unwrap_or(turn);
        let recency = (-REC_DECAY * turn.saturating_sub(first_seen) as f32).exp();
        let dist_atten = (1.0 - (dist / DIST_ATTEN_MAX).clamp(0.0, 1.0)) as f32;
        // Novelty (a changed fingerprint) or a prior action resets habituation on
        // the SAME turn it is detected, so a percept that "pops back" isn't muted
        // by its own stale streak; only an unchanged repeat carries the streak.
        let reset = surprise > 0.0 || prior.map(|r| r.acted).unwrap_or(false);
        let streak = prior.map(|r| r.surfaced_streak).unwrap_or(0);
        let effective_streak = if reset { 0 } else { streak };
        let habituation = (1.0 - HAB_RATE * effective_streak as f32).max(HAB_FLOOR);

        let priority = (W_DIST * dist_atten + W_SURP * surprise + W_REC * recency) * habituation;

        // Fold this sighting back in.
        self.records.insert(
            id,
            PerceptRecord {
                first_seen_turn: first_seen,
                last_seen_turn: turn,
                last_surfaced_turn: turn,
                surfaced_streak: if reset { 0 } else { streak.saturating_add(1) },
                acted: false,
                fingerprint: fp,
            },
        );

        Provenance { dist: dist_atten, surprise, recency, habituation, priority }
    }
}

/// Coarse distance bucket for a fingerprint (closing in by a band registers).
fn dist_band(dist: f64) -> u8 {
    (dist / DIST_BAND).min(255.0) as u8
}

/// Kind tag for a fingerprint: a stable hash of the percept's kind label
/// (P5). `DefaultHasher::new()` is unkeyed, so the tag is stable for the
/// ledger's in-memory lifetime — which is all a fingerprint ever compares
/// across.
fn kind_tag(label: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    label.hash(&mut h);
    h.finish()
}

/// Which snapshot list a ranked percept came from, and its index there.
#[derive(Clone, Copy)]
enum Slot {
    Animal(usize),
    Item(usize),
    Block(usize),
}

/// Score one decision's opportunity percepts through the ledger, ranked by
/// priority. `rank_blocks` is false under obs_v2: the flat block list is never
/// rendered there, and a percept that is never shown must neither habituate
/// nor leave provenance rows (P5) — the object layer is v2's block surface,
/// and it is not ledger-ranked.
fn ranked_percepts(
    snap: &crate::types::Snapshot,
    ledger: &mut SalienceLedger,
    bot_pos: Vec3,
    rank_blocks: bool,
) -> Vec<(Slot, Provenance, String)> {
    // (Slot, priority, provenance, kind-label for the log).
    let mut ranked: Vec<(Slot, Provenance, String)> = Vec::new();

    for (i, a) in snap.animals.iter().enumerate() {
        let label = format!("{:?}", a.kind);
        let d = bot_pos.distance_to(a.pos);
        let fp = PerceptFingerprint { dist_band: dist_band(d), state: 0, kind: kind_tag(&label) };
        let prov = ledger.score(PerceptId::Animal(a.entity), d, fp);
        ranked.push((Slot::Animal(i), prov, label));
    }
    for (i, it) in snap.items.iter().enumerate() {
        let label = format!("{:?}", it.kind);
        let d = bot_pos.distance_to(it.pos);
        // Count band is fingerprint state — a growing dropped stack is novel.
        let state = it.count.clamp(0, 255) as u8;
        let fp = PerceptFingerprint { dist_band: dist_band(d), state, kind: kind_tag(&label) };
        let prov = ledger.score(PerceptId::Item(it.entity), d, fp);
        ranked.push((Slot::Item(i), prov, label));
    }
    if rank_blocks {
        for (i, b) in snap.nearby_blocks.iter().enumerate() {
            let label = format!("{:?}", b.kind);
            let dist = bot_pos.distance_to(b.pos.center());
            let fp =
                PerceptFingerprint { dist_band: dist_band(dist), state: 0, kind: kind_tag(&label) };
            let prov = ledger.score(PerceptId::Block(b.pos), dist, fp);
            ranked.push((Slot::Block(i), prov, label));
        }
    }

    // Stable sort by priority desc — ties keep insertion (nearest-ish) order.
    ranked.sort_by(|a, b| b.1.priority.total_cmp(&a.1.priority));
    ranked
}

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
/// World-truth stage pointer (P-O1): the highest tech-tree milestone the
/// inventory witnesses, named, plus the item counts that witness it — e.g.
/// `"wood (OakLog x3, OakPlanks x8)"`, or `"start"` with nothing on the tree
/// yet. A fact about what he holds and nothing more: what a stage unlocks,
/// what comes after it and how to get there is his knowledge (weights +
/// diary + RAG), not the harness's. Substring matching because item names
/// carry enchant/durability suffixes.
fn progression_stage(inventory: &[(String, i32)]) -> String {
    // (milestone name, witness items) — scanned top-down, highest reached wins.
    const STAGES: [(&str, &[&str]); 12] = [
        ("ender", &["EnderPearl", "EnderEye"]),
        ("nether", &["BlazeRod", "BlazePowder"]),
        ("obsidian", &["Obsidian"]),
        ("diamond tools", &["DiamondPickaxe"]),
        ("diamond", &["Diamond"]),
        ("iron tools", &["IronPickaxe"]),
        ("iron", &["IronIngot"]),
        ("farm", &["Hoe", "Seeds", "Wheat", "Bread"]),
        ("bed", &["Bed"]),
        ("stone tools", &["StonePickaxe"]),
        ("wooden tools", &["Pickaxe"]),
        // Logs and planks only. A CraftingTable used to witness this stage,
        // and it is the one wood-derived item that buys nothing: it is a
        // placed station, not stock, and no recipe consumes it. Live
        // 2026-07-27, after a death cost him his tools, six `craft
        // CraftingTable` calls turned his last four logs into five tables —
        // and the observation reported `wood (CraftingTable x5)` for the two
        // hours that followed, with zero planks and zero logs to his name.
        // The stage pointer's whole contract is that the counts in the
        // parentheses WITNESS the claim in front of them.
        ("wood", &["Planks", "Log"]),
    ];
    for (name, witnesses) in STAGES {
        let held: Vec<String> = inventory
            .iter()
            .filter(|(item, n)| *n > 0 && witnesses.iter().any(|w| item.contains(w)))
            .map(|(item, n)| format!("{item} x{n}"))
            .collect();
        if !held.is_empty() {
            return format!("{name} ({})", held.join(", "));
        }
    }
    "start".into()
}

/// The RETIRED imperative ladder (P-O1): earliest milestone not yet reached,
/// phrased as marching orders. Alive only under `EMIL_PROGRESSION_IMPERATIVES=1`
/// for a final A/B against `progression_stage` + the v2 layers, then it dies —
/// every line below is the harness teaching the game.
fn progression_hint(inventory: &[(String, i32)]) -> String {
    let has = |name: &str| inventory.iter().any(|(item, n)| *n > 0 && item.starts_with(name));
    let any = |suffix: &str| inventory.iter().any(|(item, n)| *n > 0 && item.contains(suffix));
    // (milestone reached?, what to do next if not)
    let ladder: [(bool, &str); 12] = [
        (any("Planks") || has("CraftingTable"), "punch trees, craft planks + a crafting table"),
        (any("Pickaxe"), "craft a wooden pickaxe (planks + sticks)"),
        (has("StonePickaxe") || has("IronPickaxe") || has("DiamondPickaxe") || has("NetheritePickaxe"),
            "mine stone, craft stone tools + a furnace"),
        // Homestead rungs: a bed and a farm are what turn a spawn point into a
        // base — a real player settles before grinding the tech tree deeper.
        (any("Bed"), "get 3 wool from sheep and craft a bed — sleeping skips the night and sets your respawn"),
        (any("Hoe") || any("Seeds") || has("Wheat") || has("Bread"),
            "craft a hoe and start a farm: till dirt next to water, plant seeds"),
        (has("IronIngot") || has("IronPickaxe"), "mine iron ore (stone pick), smelt it in the furnace"),
        (has("IronPickaxe"), "craft an iron pickaxe (and armor/bucket while at it)"),
        (has("Diamond") || has("DiamondPickaxe"), "dig deep (y≈-58) and mine diamonds with the iron pick"),
        (has("DiamondPickaxe"), "craft a diamond pickaxe"),
        (has("Obsidian"), "get obsidian (bucket water on lava, or mine it) for a nether portal"),
        (has("BlazeRod") || has("BlazePowder"), "build + light the portal, find a fortress, hunt blazes for rods"),
        (has("EnderPearl") || has("EnderEye"), "hunt endermen for pearls, craft eyes of ender"),
    ];
    for (reached, next) in ladder {
        if !reached {
            return format!("next: {next}");
        }
    }
    "next: follow eyes of ender to the stronghold and take on the End".into()
}

pub fn observation(shared: &Shared, events: &[String], log: &EpisodeLog) -> Value {
    let snap = shared.snapshot.lock().clone();

    // Memory hygiene (P4): where this pass's eye re-resolved a remembered
    // position and the block is gone, the memory goes too. The decision is the
    // perception pass's (`percept::disproven_sightings`); the store only
    // executes it. Runs before `known_places` renders, so a disproven place
    // never outlives the pass that disproved it.
    {
        let remembered: Vec<(azalea::registry::builtin::BlockKind, BlockPos)> = {
            let mem = shared.block_sightings.lock();
            mem.iter().flat_map(|(k, v)| v.iter().map(move |&(p, _)| (*k, p))).collect()
        };
        for (kind, pos) in crate::percept::disproven_sightings(&snap.visible, &remembered) {
            shared.remove_block_sighting(kind, pos);
        }
    }

    let mut obs = json!({
        "you": {
            "pos": snap.pos.map(|p| [p.x.round(), p.y.round(), p.z.round()]),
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
        "players_nearby": snap.players.iter().map(|p| {
            // Build mutable so intent keys (facing/approach) are inserted only
            // when known — no null noise (TOOLS.md §3).
            let mut m = serde_json::Map::new();
            m.insert("name".into(), json!(p.name));
            // One epoch (P12): dist from the same pair as the rendered pos.
            let d = snap.pos.map_or(p.dist, |bp| bp.distance_to(p.pos));
            m.insert("dist".into(), json!(d.round()));
            m.insert("pos".into(), json!([p.pos.x.round(), p.pos.y.round(), p.pos.z.round()]));
            m.insert("alive".into(), json!(p.alive));
            if let Some(yaw) = p.yaw {
                m.insert("facing".into(), json!(facing8(yaw)));
            }
            if let (Some(vel), Some(bp)) = (p.vel, snap.pos) {
                let a = approach(bp, p.pos, vel);
                if a != "static" {
                    m.insert("approach".into(), json!(a));
                }
            }
            Value::Object(m)
        }).collect::<Vec<_>>(),
        // Compact "{Kind:?} {DIR}{dist}" strings, e.g. "Blaze E22" — same style
        // as `nearby_blocks` (reuses its `compass` tag), so hunt_mob{kind} can
        // read a kind directly and the scenario bank / dataset renderer line up
        // with live observations. `pos` dropped: direction+dist replaces it.
        // Visibility floor: not ledger-ranked — a threat is always shown.
        // One epoch per line (P12): direction AND distance both come from
        // (snap.pos, m.pos) — the captured `dist` field is the sweep's epoch
        // and can disagree with the pair after a sprint.
        // Sight is a cone under v2 (P15/D-cone): a hostile behind the back is
        // not SEEN — within earshot it surfaces in `sounds` instead.
        "hostile_mobs": snap.pos.map(|bot_pos| snap.monsters.iter()
            .filter(|m| !shared.obs_v2() || in_fov(bot_pos, snap.yaw, m.pos))
            .map(|m| {
            let dx = (m.pos.x - bot_pos.x).round() as i32;
            let dy = (m.pos.y - bot_pos.y).round() as i32;
            let dz = (m.pos.z - bot_pos.z).round() as i32;
            let d = bot_pos.distance_to(m.pos);
            let mut s = format!("{:?} {}{}", m.kind, compass(dx, dy, dz), d.round() as i32);
            // Coarse looming hint (capture-level, not the Phase-4 score).
            if approach(bot_pos, m.pos, m.vel) == "closing" {
                s.push_str(" closing");
            }
            s
        }).collect::<Vec<_>>()).unwrap_or_default(),
        "armor": snap.armor,
        "recent_chat": &*shared.recent_chat.lock(),
        "events": events,
    });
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
        // World-truth stage pointer: where the inventory stands on the tech
        // tree, as fact. The imperative ladder plus the three affordance
        // blocks below it are the retired oracle (P-O1) — each located the
        // resource, picked the goal and wrote the call, teaching the model to
        // wait to be told. They survive only under
        // `EMIL_PROGRESSION_IMPERATIVES=1` for a final A/B, then die. Expect
        // the score to drop before it rises — that number is exactly the
        // measurement of how much of v10's behaviour was hint-driven.
        let imperatives = shared.progression_imperatives();
        let mut prog = if imperatives {
            progression_hint(&snap.inventory)
        } else {
            progression_stage(&snap.inventory)
        };
        // The wood rung with no tree in sight OR memory is the one milestone
        // that needs explicit exploration pressure: the model otherwise grinds
        // stone/dirt plans in place for hours (live, 2026-07-22 — deforested
        // spawn area, nearest logs 26 blocks west and occluded).
        if imperatives && prog.contains("punch trees") {
            // Position-gated (P13): with no position there is no distance to
            // state — the old fallback scored every log 0.0 and the hint went
            // out claiming a log was "0m away" from a corpse.
            let nearest_log = snap.pos.and_then(|p| {
                snap.nearby_blocks
                    .iter()
                    .filter(|b| format!("{:?}", b.kind).ends_with("Log"))
                    .min_by(|a, b| {
                        p.distance_to(a.pos.center()).total_cmp(&p.distance_to(b.pos.center()))
                    })
            });
            let log_known = shared
                .block_sightings
                .lock()
                .iter()
                .any(|(k, v)| !v.is_empty() && format!("{k:?}").ends_with("Log"));
            if let Some(b) = nearest_log {
                // The tree is RIGHT THERE — name the exact call. Recalled
                // later-stage checklists kept out-voting the mineable log two
                // meters away (bench-20260723-160952: correct plan, perfect
                // obs, zero acquisition calls all stage). Nothing in this game
                // happens before wood; make step one a copy-paste.
                //
                // Addressed BY NUMBER, from the same visibility pass the
                // observation printed: a hint that named a kind would be telling
                // the model to make a call the tool surface no longer has
                // (CONTROLS_OVERHAUL.md §4).
                let kind = format!("{:?}", b.kind);
                // `nearest_log` exists only with a position (P13), so the
                // distance is always the real one.
                let dist = snap
                    .pos
                    .map(|p| p.distance_to(b.pos.center()).round() as i32)
                    .expect("nearest_log is position-gated");
                let logs = crate::skills::logs_for_wood_stage();
                let id = snap
                    .visible
                    .blocks
                    .iter()
                    .find(|v| v.pos == b.pos)
                    .map(|v| v.object)
                    .filter(|id| *id != 0);
                let call = match id {
                    Some(id) => format!("hit{{\"target\":\"#{id}\",\"count\":{logs}}}"),
                    // Ungrouped (a stray log): coordinates are the only handle,
                    // and they are a handle the tool really accepts.
                    None => format!(
                        "hit{{\"target\":\"{},{},{}\"}}",
                        b.pos.x, b.pos.y, b.pos.z
                    ),
                };
                prog.push_str(&format!(
                    " — a {kind} is {dist}m away, breakable RIGHT NOW by hand: {call}. \
                     Do this before any crafting — every recipe starts from logs you don't \
                     have yet"
                ));
            } else if !log_known {
                // Never name an item the bot isn't carrying — the hardcoded
                // `pillar_up{item: Dirt}` produced a run of "you don't have any
                // Dirt" errors on the bench (2026-07-25).
                //
                // The call is named with the coordinates he is standing in,
                // because that is what the surface takes now — there is no
                // word for "under me" any more (2026-07-29). Naming the cell
                // is also the honest form: it is one block of height, and the
                // next one needs a fresh position.
                let feet = snap.pos.map(azalea::BlockPos::from);
                let climb = match (crate::skills::placeable_in_inventory(&snap.inventory), feet) {
                    (Some(item), Some(f)) => format!(
                        "use{{\"intent\":\"hand\",\"item\":\"{item}\",\"target\":\"{},{},{}\"}} \
                         places a block in the cell you're standing in — the body jumps and you \
                         end up one higher — or dig a diagonal staircase",
                        f.x, f.y, f.z
                    ),
                    _ => "dig a diagonal staircase up (you have no block to build with)"
                        .to_string(),
                };
                prog.push_str(&format!(
                    " — no tree in sight or memory HERE: get to the surface/open ground, check \
                     `horizon` for a direction that shows logs (or failing that, pick an \
                     unexplored one from `explored`) and walk 30+ blocks that way until you \
                     see trees. To climb out of a hole: {climb}"
                ));
            }
        } else if imperatives && prog.contains("craft a wooden pickaxe") {
            // Same affordance rule as the wood rung: when the chain planner
            // says the rung's target is derivable from the inventory RIGHT
            // NOW, name the one call (s2 bench: 9 turns of stone/torch
            // overshoot without ever asking for the pickaxe it could make).
            let mut inv = crate::skills::inv_by_kind(&snap.inventory);
            let mut steps = vec![];
            if crate::skills::plan_craft_chain(
                azalea::registry::builtin::ItemKind::WoodenPickaxe,
                1,
                &mut inv,
                0,
                &mut steps,
            )
            .is_ok()
            {
                prog.push_str(
                    " — craft{\"item\":\"WoodenPickaxe\"} works RIGHT NOW: the body converts \
                     your logs into planks and sticks by itself. Do this before anything \
                     stone-related — stone needs the pickaxe",
                );
            }
        } else if imperatives && prog.contains("mine stone") {
            // Same affordance for the stone rung: with a pickaxe in hand and
            // stone in sight, the next action is one concrete call.
            let stone = snap.visible.blocks.iter().find(|b| {
                matches!(format!("{:?}", b.kind).as_str(), "Stone" | "Cobblestone")
            });
            let has_pick = snap.inventory.iter().any(|(i, n)| *n > 0 && i.contains("Pickaxe"));
            if let (Some(b), true) = (stone, has_pick) {
                let n = crate::skills::cobble_for_stone_stage();
                let target = if b.object != 0 {
                    format!("#{}", b.object)
                } else {
                    format!("{},{},{}", b.pos.x, b.pos.y, b.pos.z)
                };
                prog.push_str(&format!(
                    " — Stone is in sight and you have a pickaxe: \
                     hit{{\"target\":\"{target}\",\"count\":{n}}} gets furnace + tool material \
                     in one go (stone drops cobblestone)"
                ));
            }
        }
        // An unrecovered death is world truth the respawn cannot see, so the
        // observation states it: where, how long ago (P-O3). What is lying
        // there is for his eyes when he arrives — anything the eye does see
        // renders in `items` — and despawn mechanics are his knowledge, not
        // the harness's. Cleared on arrival or after 15 min (types.rs).
        if let Some((dpos, age_s, cause)) = shared.active_death_site(snap.pos) {
            let (x, y, z) = (dpos.x.round() as i64, dpos.y.round() as i64, dpos.z.round() as i64);
            // WHAT killed him, not only where. The cause is a fact the server
            // stated, and it used to be dropped here — the pointer that stays
            // up for the next five minutes said "you died at (x,y,z) 2m ago"
            // and nothing else, so the one durable trace of a death carried no
            // reason (2026-07-29).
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
        // and absent entirely until he has died once (2026-07-29).
        let deaths = shared.recent_deaths(3);
        if !deaths.is_empty() {
            obs["deaths"] = json!(deaths);
        }
        obs["progression"] = json!(prog);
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
        // as "doing" would claim work the body isn't doing. Without this line
        // the drowning escape stalled every call for up to a minute with
        // nothing in the observation saying why.
        let doing = engagement.or_else(|| shared.reflex_hold_line()).or_else(|| {
            shared.activity.lock().as_ref().and_then(|run| {
                run.from_queue.map(|_| {
                    let label = run.queue_label.as_deref().unwrap_or("busy");
                    format!("{label} ({}s in)", run.started.elapsed().as_secs())
                })
            })
        });
        // The defensive reflex holding a mob off is body activity too
        // (doctrine 2026-07-30): a fight the body is having must be visible
        // where body work is visible, not only as aftermath events.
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
    // Restrictions as visible state: what `craft` would succeed at right now.
    if !snap.craftable.is_empty() {
        obs["craftable_now"] = json!(snap.craftable);
    }
    // Only surface `furnace_ready` when a furnace has finished output to collect;
    // omit the key entirely otherwise (per TOOLS.md §3 — no null noise).
    if let Some(ready) = &snap.furnace_ready {
        if let Some(map) = obs.as_object_mut() {
            map.insert("furnace_ready".to_string(), json!(ready));
        }
    }

    // --- Salience-ranked opportunity percepts -----------------------------
    // Score animals, dropped items, and notable blocks through the cross-turn
    // ledger, then render each list in ranked order. One `advance()` per decision.
    let mut ledger = shared.salience_ledger.lock();
    ledger.advance();

    if let Some(bot_pos) = snap.pos {
        let origin: BlockPos = bot_pos.into();
        let ranked = ranked_percepts(&snap, &mut ledger, bot_pos, !shared.obs_v2());

        // Render each list in the ranked order, preserving the identity of the
        // "+N far" tails from Phase 1 (membership unchanged; only order moves).
        // One epoch per line (P12): every direction and distance below comes
        // from the same (snap.pos, entity.pos) pair — never the captured
        // `dist` field, which is the sweep's epoch and goes stale mid-sprint.
        let mut animals: Vec<String> = Vec::new();
        let mut items: Vec<String> = Vec::new();
        let mut blocks: Vec<String> = Vec::new();
        for (slot, _, _) in &ranked {
            match *slot {
                Slot::Animal(i) => {
                    let a = &snap.animals[i];
                    let dx = (a.pos.x - bot_pos.x).round() as i32;
                    let dy = (a.pos.y - bot_pos.y).round() as i32;
                    let dz = (a.pos.z - bot_pos.z).round() as i32;
                    let d = bot_pos.distance_to(a.pos);
                    animals.push(format!("{:?} {}{}", a.kind, compass(dx, dy, dz), d.round() as i32));
                }
                Slot::Item(i) => {
                    let it = &snap.items[i];
                    let dx = (it.pos.x - bot_pos.x).round() as i32;
                    let dy = (it.pos.y - bot_pos.y).round() as i32;
                    let dz = (it.pos.z - bot_pos.z).round() as i32;
                    let d = bot_pos.distance_to(it.pos);
                    let base = format!("{:?} {}{}", it.kind, compass(dx, dy, dz), d.round() as i32);
                    items.push(if it.count > 1 { format!("{base} x{}", it.count) } else { base });
                }
                Slot::Block(i) => {
                    let b = &snap.nearby_blocks[i];
                    let dx = b.pos.x - origin.x;
                    let dy = b.pos.y - origin.y;
                    let dz = b.pos.z - origin.z;
                    let dist = bot_pos.distance_to(b.pos.center());
                    blocks.push(format!("{:?} {}{}", b.kind, compass(dx, dy, dz), dist.round() as i32));
                }
            }
        }
        if snap.animals_more > 0 {
            animals.push(format!("+{} far", snap.animals_more));
        }
        if snap.items_more > 0 {
            items.push(format!("+{} far", snap.items_more));
        }

        // Villagers/vehicles aren't ledger-ranked (not opportunity percepts in
        // the Phase-2 sense) — plain nearest-first, same rendering as above.
        // Visible targets for the trading/riding tools (parallel track).
        let mut villagers: Vec<String> = snap.villagers.iter().map(|v| {
            let dx = (v.pos.x - bot_pos.x).round() as i32;
            let dy = (v.pos.y - bot_pos.y).round() as i32;
            let dz = (v.pos.z - bot_pos.z).round() as i32;
            let d = bot_pos.distance_to(v.pos);
            format!("{:?} {}{}", v.kind, compass(dx, dy, dz), d.round() as i32)
        }).collect();
        if snap.villagers_more > 0 {
            villagers.push(format!("+{} far", snap.villagers_more));
        }
        let mut vehicles: Vec<String> = snap.vehicles.iter().map(|v| {
            let dx = (v.pos.x - bot_pos.x).round() as i32;
            let dy = (v.pos.y - bot_pos.y).round() as i32;
            let dz = (v.pos.z - bot_pos.z).round() as i32;
            let d = bot_pos.distance_to(v.pos);
            format!("{:?} {}{}", v.kind, compass(dx, dy, dz), d.round() as i32)
        }).collect();
        if snap.vehicles_more > 0 {
            vehicles.push(format!("+{} far", snap.vehicles_more));
        }

        if let Some(map) = obs.as_object_mut() {
            if shared.obs_v2() {
                // Hostiles outside the sight cone but within earshot are HEARD
                // (P15): direction and a loudness band, never a position.
                let heard: Vec<String> = snap
                    .monsters
                    .iter()
                    .filter(|m| !in_fov(bot_pos, snap.yaw, m.pos))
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
                render_layers(map, shared, &snap.visible, &heard);
                render_focus(map, &snap);
            } else {
                map.insert("nearby_blocks".to_string(), json!(blocks));
            }
            if !animals.is_empty() {
                map.insert("animals".to_string(), json!(animals));
            }
            if !items.is_empty() {
                map.insert("items".to_string(), json!(items));
            }
            if !villagers.is_empty() {
                map.insert("villagers".to_string(), json!(villagers));
            }
            if !vehicles.is_empty() {
                map.insert("vehicles".to_string(), json!(vehicles));
            }
        }

        log_provenance(log, &ranked);
    } else {
        // No position (spawning / dead): can't compass-tag or rank. Nothing is
        // perceived NOW — and the snapshot's cached pass (`snap.visible`) is
        // from wherever the body last stood, so rendering it here would
        // describe the world from a corpse's eye (P8). The stale cache is
        // gated out: v2 renders its empty shape (the focus line, which is
        // honestly `None` without a hit-result); v1 keeps its kind-only list.
        if let Some(map) = obs.as_object_mut() {
            if shared.obs_v2() {
                render_focus(map, &snap);
            } else {
                let blocks: Vec<String> =
                    snap.nearby_blocks.iter().map(|b| format!("{:?}", b.kind)).collect();
                map.insert("nearby_blocks".to_string(), json!(blocks));
            }
        }
    }
    drop(ledger);

    // `memories`: the titles he has already written, newest first. This is a
    // table of contents, NOT recall — recall still selects by relevance and
    // carries the bodies. It exists so a write is an informed act: he can see
    // that `FirstNightShelter` is already on the shelf instead of writing a
    // 60th copy of it. Bounded hard (see Config::memory_index_max) because it
    // rides in every observation.
    {
        let (lines, more) = shared.memory_index();
        if !lines.is_empty() {
            obs["memories"] = json!(lines);
            if more > 0 {
                // Report the remainder rather than implying the shelf is this
                // short — the rest are still recallable.
                obs["memories_more"] = json!(more);
            }
        }
    }

    // --- Cognitive map (research digest 2026-07-22: landmark graph + frontier) ---
    // `known_places`: freshest remembered sighting per notable kind, with
    // direction and distance PRE-COMPUTED by the harness (verbalized geometry
    // degrades LLM spatial reasoning — VSI-Bench finding). `explored`: per-
    // sector coverage from visited columns, so exploring has a frontier to aim
    // at instead of a random walk.
    if let Some(bot_pos) = snap.pos {
        // Dedupe against what is actually RENDERED (P11): under v2 that is the
        // visibility pass (`objects` come from it), not the v1 nearby list —
        // a tree at 28 m is in the pass but past the nearby radius, and it
        // must not show up as both an object and a known place.
        let visible_kinds: std::collections::HashSet<azalea::registry::builtin::BlockKind> =
            if shared.obs_v2() {
                snap.visible.blocks.iter().map(|b| b.kind).collect()
            } else {
                snap.nearby_blocks.iter().map(|b| b.kind).collect()
            };
        let places = render_known_places(shared, bot_pos, &visible_kinds);
        if !places.is_empty() {
            obs["known_places"] = json!(places);
        }
        let explored = render_explored(shared, bot_pos);
        if shared.obs_v2() {
            // The `distant` layer: one line per sector, plus the frontier. Both
            // halves were already occlusion-honest — v2 only groups them under
            // the layer they belong to.
            obs["distant"] = json!({
                "sightlines": snap.horizon,
                "coverage": explored,
            });
        } else {
            obs["explored"] = json!(explored);
        }
    }
    // Long-range sightlines (only present with sky access): what the eye hits
    // first out to ~96 blocks per compass direction. This is how the model
    // aims a trek — `nearby_blocks` stops at 24 blocks, a surfaced player
    // sees much farther.
    if !snap.horizon.is_empty() && !shared.obs_v2() {
        obs["horizon"] = json!(snap.horizon);
    }

    // Self-hazards live inside `you` (self-state), only when non-empty.
    if !snap.hazards.is_empty() {
        if let Some(you) = obs.get_mut("you").and_then(|v| v.as_object_mut()) {
            you.insert("hazards".to_string(), json!(snap.hazards));
        }
    }
    // The held shift key (self-state): shown while held, absent otherwise —
    // a player feels their own key, and a sneak that stays on silently is a
    // half-speed walk with no visible cause.
    if shared.sneak_held.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(you) = obs.get_mut("you").and_then(|v| v.as_object_mut()) {
            you.insert("sneaking".to_string(), json!(true));
        }
    }
    obs
}

/// The four-layer egocentric observation (OBSERVATION_OVERHAUL.md §4), replacing
/// the flat `nearby_blocks` noun list when `EMIL_OBS_V2=1`.
///
/// ```text
/// surface    15×15 top-down, material glyph + relative height
/// objects    #3 SpruceTree (-44,72,-31) 7m S — 5 visible, 5 tall
/// ```
///
/// Why layers and not a voxel dump: a 16³ cube is 4,096 voxels ≈ 6,000+ tokens
/// against a 20,480 window, ~90% of it air — and OmniVLN measured the flat dump
/// as not merely dearer but *worse* (16% vs 80% navigation success). Resolution
/// varies with distance instead.
///
/// Every layer is line-of-sight gated. `?` cells are the honest answer for
/// terrain the eye cannot reach, and they are the only thing in the whole
/// observation that has ever made exploring a rational action.
fn render_layers(
    map: &mut serde_json::Map<String, Value>,
    shared: &Shared,
    vis: &crate::percept::VisibleSet,
    heard: &[String],
) {
    let origin = vis.surface.origin;
    let rows = vis.surface.rows(|dx, dz| shared.remembered_column(origin.x + dx, origin.z + dz));
    map.insert(
        "surface".into(),
        json!({
            "note": format!(
                "{}×{} top-down map, north up, west left, you at the centre",
                2 * vis.surface.half + 1,
                2 * vis.surface.half + 1
            ),
            "legend": crate::percept::SURFACE_LEGEND,
            "rows": rows,
        }),
    );

    // Objects carry identity: `hit{target:"#3"}` acts on one of these.
    // A component qualifies only because ≥1 of its blocks passed the sight
    // gate, and `count` is what is VISIBLE — the far side of a trunk is not
    // perceived and the observation must not pretend otherwise.
    let objects: Vec<String> = vis.objects.iter().take(OBJECT_CAP).map(|o| o.render()).collect();
    if !objects.is_empty() {
        map.insert("objects".into(), json!(objects));
    }
    if vis.objects.len() > OBJECT_CAP {
        map.insert("objects_more".into(), json!(vis.objects.len() - OBJECT_CAP));
    }

    // Restoring a channel the game gives players and Emil never had. Direction
    // and loudness only — never a position. World audio from the pass, plus
    // hostiles heard outside the sight cone (P15).
    let mut sounds = vis.sounds.clone();
    sounds.extend_from_slice(heard);
    if !sounds.is_empty() {
        map.insert("sounds".into(), json!(sounds));
    }
}

/// How many objects the `objects` layer lists before it starts counting.
const OBJECT_CAP: usize = 12;

/// The `focus` line: what the crosshair is on, and what a right-click would do
/// to it (CONTROLS_OVERHAUL.md P0).
///
/// Always rendered, including the miss case — "nothing in focus" is the fact
/// that makes a bare `use` fall through to the held item, and hiding it would
/// leave the model guessing at exactly the state the harness checks its calls
/// against. The value is `snap.focus`, derived from the body's own hit-result;
/// this function only formats it.
fn render_focus(map: &mut serde_json::Map<String, Value>, snap: &crate::types::Snapshot) {
    map.insert(
        "focus".into(),
        json!(match &snap.focus {
            Some(f) => f.render(),
            None => "none — your crosshair is not on any block in reach".to_string(),
        }),
    );
}

/// Remembered landmarks: freshest sighting per kind from the block-sighting
/// ledger, skipping any kind in `visible_kinds` — the RENDERED live truth
/// (P11: `VisibleSet.blocks` under v2, the nearby list under v1), so a kind
/// appears in exactly one section. Rendered
/// `"Kind DIR dist (x,y,z) seen ~20m ago"`, nearest first, capped.
/// Coordinates are included because these are exactly the places the model
/// may want to walk back to; the age is a fact OF the memory — a stale
/// sighting and a fresh one are different facts, and without it they rendered
/// identically (P4).
fn render_known_places(
    shared: &Shared,
    bot_pos: azalea::Vec3,
    visible_kinds: &std::collections::HashSet<azalea::registry::builtin::BlockKind>,
) -> Vec<String> {
    const CAP: usize = 8;
    let mem = shared.block_sightings.lock();
    let mut rows: Vec<(f64, String)> = Vec::new();
    for (kind, sightings) in mem.iter() {
        let Some(&(pos, at)) = sightings.first() else { continue };
        if visible_kinds.contains(kind) {
            continue; // live perception already covers this kind
        }
        let d = bot_pos.distance_to(pos.center());
        let dx = pos.x - bot_pos.x.floor() as i32;
        let dy = pos.y - bot_pos.y.floor() as i32;
        let dz = pos.z - bot_pos.z.floor() as i32;
        rows.push((
            d,
            format!(
                "{kind:?} {}{} ({},{},{}) seen {}",
                compass(dx, dy, dz),
                d.round() as i32,
                pos.x, pos.y, pos.z,
                sighting_age(at.elapsed()),
            ),
        ));
    }
    // Total order (P7): the sightings map iterates in hash order, and two
    // kinds can sit at exactly the same distance — the rendered line is the
    // tie-break, so the list (and the CAP cut) never depends on map order.
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    rows.truncate(CAP);
    rows.into_iter().map(|(_, s)| s).collect()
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

/// Coverage summary over visited columns, per 8 compass sectors around the
/// bot: how far each direction has been walked, and which directions are
/// still frontier. One compact line, e.g.
/// `"been: W~120m S~40m — unexplored: N NE E SE"`.
fn render_explored(shared: &Shared, bot_pos: azalea::Vec3) -> String {
    const DIRS: [&str; 8] = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"];
    let mut max_d = [0f64; 8];
    for &(cx, cz) in shared.visited_cols.lock().iter() {
        // Chunk center in block coords.
        let (wx, wz) = ((cx * 16 + 8) as f64, (cz * 16 + 8) as f64);
        let (dx, dz) = (wx - bot_pos.x, wz - bot_pos.z);
        let d = (dx * dx + dz * dz).sqrt();
        if d < 12.0 {
            continue; // own/adjacent chunk says nothing about a direction
        }
        // atan2 in MC's XZ plane; 8 sectors of 45° with E at angle 0.
        let sector = (((dz.atan2(dx).to_degrees() + 382.5) / 45.0) as usize) % 8;
        if d > max_d[sector] {
            max_d[sector] = d;
        }
    }
    let mut been: Vec<String> = Vec::new();
    let mut frontier: Vec<&str> = Vec::new();
    for (i, dir) in DIRS.iter().enumerate() {
        if max_d[i] > 0.0 {
            been.push(format!("{dir}~{}m", (max_d[i] / 10.0).round() as i64 * 10));
        } else {
            frontier.push(dir);
        }
    }
    match (been.is_empty(), frontier.is_empty()) {
        (true, _) => "nowhere yet — every direction is unexplored".into(),
        (false, true) => format!("been: {}", been.join(" ")),
        (false, false) => {
            format!("been: {} — unexplored: {}", been.join(" "), frontier.join(" "))
        }
    }
}

/// One compact per-decision provenance row (the top few percepts by priority).
/// LOG-ONLY: never enters the prompt. Lets the teacher/audit reconstruct *why* a
/// percept ranked where it did (distance | surprise | recency | habituation).
fn log_provenance(log: &EpisodeLog, ranked: &[(Slot, Provenance, String)]) {
    if ranked.is_empty() {
        return;
    }
    let top: Vec<String> = ranked
        .iter()
        .take(4)
        .map(|(_, p, label)| {
            format!(
                "{label} d{:.2}/s{:.2}/r{:.2}/h{:.2}={:.2}",
                p.dist, p.surprise, p.recency, p.habituation, p.priority
            )
        })
        .collect();
    log.event(
        "salience",
        &format!("ranked {} percepts; top: {}", ranked.len(), top.join(" | ")),
    );
}

/// Half-angle of the entity sight cone (P15/D-cone). Generous — a player's
/// effective FOV plus ordinary head glances — but a cone: what is BEHIND is
/// not seen.
const FOV_HALF_ANGLE_DEG: f64 = 60.0;
/// How far hostile noise carries (footsteps/idle sounds). An out-of-cone
/// hostile inside this range is heard, not seen.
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
/// wraps negative and past-360 yaw correctly.
fn facing8(yaw: f32) -> &'static str {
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
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3 { x, y, z }
    }

    /// Doctrine 2026-07-30: the defensive reflex's live defense shows in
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

    /// A throwaway log — `observation` only writes a provenance row to it.
    fn scratch_log() -> EpisodeLog {
        let dir = std::env::temp_dir().join("emil-obs-test");
        EpisodeLog::create(dir.to_str().unwrap(), "test", "none", "", true, 0, json!({}))
            .expect("scratch episode log")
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
        let visible = {
            let mut cols = shared.seen_columns.lock();
            crate::percept::build(world, feet, &mut *ids, |x, z, kind, y| {
                cols.insert((x, z), (kind, y));
            })
        };
        drop(ids);
        let nearby_blocks = visible
            .blocks
            .iter()
            .take(10)
            .map(|b| crate::types::BlockSnap { pos: b.pos, kind: b.kind })
            .collect();
        crate::types::Snapshot {
            pos: Some(feet),
            health: 20.0,
            hunger: 20,
            inventory: vec![],
            nearby_blocks,
            visible: std::sync::Arc::new(visible),
            horizon: vec!["E: SpruceLog ~5m".into(), "W: open 96m+".into()],
            day_time: Some(1000),
            ..Default::default()
        }
    }

    /// The P2 human checkpoint, as a runnable artefact:
    /// `cargo test -p emil-bot side_by_side -- --nocapture` prints the OLD and
    /// the NEW observation for the identical spot in the identical world.
    /// Read them next to each other and judge whether the new one is something
    /// you could play Minecraft from.
    #[test]
    fn side_by_side_observations_for_the_same_spot() {
        let (world, feet) = scene();

        let v1 = Shared::default();
        v1.set_observation_config(false, true);
        *v1.snapshot.lock() = snapshot_for(&v1, &world, feet);
        let old = observation(&v1, &[], &scratch_log());

        let v2 = Shared::default();
        v2.set_observation_config(true, false);
        *v2.snapshot.lock() = snapshot_for(&v2, &world, feet);
        let new = observation(&v2, &[], &scratch_log());

        println!("\n===== v1 (flat noun list) =====\n{}", serde_json::to_string_pretty(&old).unwrap());
        println!("\n===== v2 (four layers) =====\n{}", serde_json::to_string_pretty(&new).unwrap());

        // v1 is the flat list and the imperative hint. The call it writes is a
        // CONTROL now (`hit`) — the imperative survived the controls overhaul,
        // the noun-catalogue tool it used to name did not.
        assert!(old.get("nearby_blocks").is_some());
        assert!(old["progression"].as_str().unwrap().contains("hit{"), "v1 writes the call");

        // v2 is the layers, and nothing writes the call for him any more.
        assert!(new.get("nearby_blocks").is_none(), "the flat list is gone");
        for layer in ["surface", "objects", "distant", "focus"] {
            assert!(new.get(layer).is_some(), "missing layer {layer}: {new}");
        }
        let prog = new["progression"].as_str().unwrap();
        assert!(!prog.contains("hit{"), "P4: no pre-written call: {prog}");
        assert!(!prog.contains("RIGHT NOW"), "P4: no imperative: {prog}");
        // Inverted at P-O1: the ladder's lesson is gone too — the pointer
        // states the stage the inventory witnesses, nothing more.
        assert!(!prog.contains("punch trees"), "P-O1: no lesson: {prog}");
        assert_eq!(prog, "start", "empty inventory = the start of the tree");

        // The tree is a numbered object the model can act on.
        let objects = new["objects"].as_array().unwrap();
        assert!(
            objects.iter().any(|o| o.as_str().unwrap().contains("SpruceTree")),
            "{objects:?}"
        );
        // Hidden lava is heard, and never located.
        let sounds = new["sounds"].as_array().unwrap();
        assert!(sounds.iter().any(|s| s.as_str().unwrap().contains("lava")), "{sounds:?}");

        // And the whole thing stays cheap: the plan budgets ~450 tokens for the
        // layers against a 20,480 window. Chars/4 is the usual rough estimate.
        let est = serde_json::to_string(&new).unwrap().len() / 4;
        assert!(est < 1200, "v2 observation is {est} est. tokens — too fat");
    }

    /// The §2 invariant, end to end: everything the observation NAMES as an
    /// object is resolvable back to a position, and every visible block belongs
    /// to an object that is rendered. This is what makes "no X in sight" against
    /// a positive observation structurally impossible.
    #[test]
    fn everything_rendered_is_referenceable() {
        let (world, feet) = scene();
        let shared = Shared::default();
        shared.set_observation_config(true, false);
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

    #[test]
    fn explored_sectors_render_been_and_frontier() {
        let shared = Shared::default();
        // Walk a line of chunks due west and one to the south.
        for cx in -8..=0 {
            shared.note_visit(v(cx as f64 * 16.0 + 8.0, 64.0, 8.0));
        }
        shared.note_visit(v(8.0, 64.0, 40.0));
        let s = render_explored(&shared, v(8.0, 64.0, 8.0));
        assert!(s.contains("W~"), "west distance rendered: {s}");
        assert!(s.contains("S~"), "south visit rendered: {s}");
        assert!(s.contains("unexplored:"), "frontier listed: {s}");
        assert!(s.contains('N'), "north is frontier: {s}");
        // Fresh agent: nothing visited beyond the own chunk.
        let fresh = Shared::default();
        fresh.note_visit(v(8.0, 64.0, 8.0));
        assert!(render_explored(&fresh, v(8.0, 64.0, 8.0)).contains("every direction"));
    }

    #[test]
    fn known_places_skip_visible_kinds_and_sort_by_distance() {
        use azalea::registry::builtin::BlockKind;
        let shared = Shared::default();
        shared.note_block_sightings([
            (BlockKind::CraftingTable, BlockPos::new(20, 64, 0)),
            (BlockKind::BirchLog, BlockPos::new(-40, 64, 0)),
            (BlockKind::Furnace, BlockPos::new(5, 64, 0)),
        ]);
        let visible = std::collections::HashSet::from([BlockKind::Furnace]);
        let rows = render_known_places(&shared, v(0.0, 64.0, 0.0), &visible);
        assert_eq!(rows.len(), 2, "visible Furnace skipped: {rows:?}");
        assert!(rows[0].starts_with("CraftingTable E21"), "nearest first: {rows:?}");
        assert!(rows[1].contains("(-40,64,0)"), "coords included: {rows:?}");
    }

    /// P11 (the 28 m tree): under v2 the dedupe set is the VisibleSet — the
    /// rendered truth. A trunk at 28 m is inside the pass radius (32) but past
    /// the v1 nearby list, and with a remembered sighting on the same spot it
    /// used to render as BOTH an object and a known place. Exactly one section.
    #[test]
    fn a_kind_visible_at_28m_is_not_also_a_known_place() {
        use azalea::registry::builtin::BlockKind as K;
        let shared = Shared::default();
        shared.set_observation_config(true, false);
        let mut w = crate::percept::fake::FakeWorld::new();
        w.ground(63, 16, K::GrassBlock);
        for dy in 0..4 {
            w.set(BlockPos::new(28, 64 + dy, 0), K::BirchLog);
        }
        shared.note_block_sightings([(K::BirchLog, BlockPos::new(28, 64, 0))]);
        *shared.snapshot.lock() = {
            let mut s = snapshot_for(&shared, &w, v(0.5, 64.0, 0.5));
            // The v1 nearby list never carried it (24 m radius) — the old
            // dedupe read exactly this and missed.
            s.nearby_blocks.clear();
            s
        };
        let obs = observation(&shared, &[], &scratch_log());
        let objects = obs["objects"].to_string();
        assert!(objects.contains("BirchTree"), "the tree renders as an object: {obs}");
        let places = obs.get("known_places").map(|p| p.to_string()).unwrap_or_default();
        assert!(
            !places.contains("BirchLog"),
            "a rendered kind must not double as a known place: {places}"
        );
    }

    /// P7: two kinds remembered at exactly the same distance render in a
    /// stable order across rebuilt stores — the sightings map's hash order
    /// never reaches the prompt.
    #[test]
    fn known_places_order_is_total_across_rebuilt_stores() {
        use azalea::registry::builtin::BlockKind as K;
        fn rows() -> Vec<String> {
            let shared = Shared::default();
            shared.note_block_sightings([
                (K::CraftingTable, BlockPos::new(20, 64, 0)),
                (K::Furnace, BlockPos::new(0, 64, 20)), // same distance, other axis
            ]);
            render_known_places(&shared, v(0.0, 64.0, 0.0), &Default::default())
        }
        let first = rows();
        assert_eq!(first.len(), 2, "{first:?}");
        for _ in 0..8 {
            assert_eq!(rows(), first, "same memories, different order");
        }
    }

    /// P4: every known_places row states how old the memory is, and the bands
    /// are coarse on purpose (the sighting clock starts at the pass, not at
    /// the glance).
    #[test]
    fn known_places_render_the_age_of_the_memory() {
        use azalea::registry::builtin::BlockKind;
        let shared = Shared::default();
        shared.note_block_sightings([(BlockKind::CraftingTable, BlockPos::new(20, 64, 0))]);
        let rows = render_known_places(&shared, v(0.0, 64.0, 0.0), &Default::default());
        assert!(rows[0].ends_with("seen just now"), "{rows:?}");

        use std::time::Duration;
        assert_eq!(sighting_age(Duration::from_secs(5)), "just now");
        assert_eq!(sighting_age(Duration::from_secs(20 * 60 + 10)), "~20m ago");
        assert_eq!(sighting_age(Duration::from_secs(59 * 60 + 45)), "~1h ago");
        assert_eq!(sighting_age(Duration::from_secs(2 * 3600 + 100)), "~2h ago");
    }

    /// P4 fixture (the chopped birch): a remembered tree is revisited and the
    /// eye resolves the spot as empty — the sighting is deleted and
    /// `known_places` stops advertising it, while an UNRESOLVED memory of the
    /// same kind (far away, never re-seen) survives untouched.
    #[test]
    fn a_chopped_birch_sighting_is_dropped_on_revisit() {
        use azalea::registry::builtin::BlockKind as K;
        let shared = Shared::default();
        shared.set_observation_config(true, false);
        let near = BlockPos::new(3, 64, 0);
        let far = BlockPos::new(-90, 64, -90);
        shared.note_block_sightings([(K::BirchLog, far), (K::BirchLog, near)]);
        // The revisit: same spot, tree chopped — plain grass where it stood.
        let w = {
            let mut w = crate::percept::fake::FakeWorld::new();
            w.ground(63, 16, K::GrassBlock);
            w
        };
        *shared.snapshot.lock() = snapshot_for(&shared, &w, v(0.5, 64.0, 0.5));
        let obs = observation(&shared, &[], &scratch_log());

        {
            let mem = shared.block_sightings.lock();
            let v = &mem[&K::BirchLog];
            assert_eq!(v.len(), 1, "the resolved-empty sighting is gone: {v:?}");
            assert_eq!(v[0].0, far, "the unresolved one survives");
        }
        let places = obs.get("known_places").map(|p| p.to_string()).unwrap_or_default();
        assert!(!places.contains("(3,64,0)"), "chopped birch still advertised: {places}");
        assert!(places.contains("(-90,64,-90)"), "far memory still rendered: {places}");
    }

    /// P8 (the respawn): dead/spawning means pos: None while `snap.visible`
    /// still holds the pass from wherever the body last stood. Under v2 the
    /// stale cache must not render, and no v1 key may leak in — the v2 empty
    /// shape is the focus miss line and nothing else.
    #[test]
    fn a_dead_bot_renders_the_v2_empty_shape_not_the_stale_cache() {
        let (world, feet) = scene();
        let shared = Shared::default();
        shared.set_observation_config(true, false);
        let mut snap = snapshot_for(&shared, &world, feet); // built while alive
        assert!(!snap.visible.blocks.is_empty(), "fixture: the cache is non-empty");
        snap.pos = None;
        snap.focus = None;
        *shared.snapshot.lock() = snap;
        let obs = observation(&shared, &[], &scratch_log());
        assert!(obs.get("nearby_blocks").is_none(), "v1 key under v2: {obs}");
        for stale in ["surface", "objects", "objects_more", "sounds", "known_places", "distant"] {
            assert!(obs.get(stale).is_none(), "stale-cache layer {stale} rendered: {obs}");
        }
        assert!(
            obs["focus"].as_str().unwrap().starts_with("none"),
            "the v2 empty shape keeps its focus line: {obs}"
        );
    }

    /// P15/D-cone: sight is a cone. A creeper 3 m BEHIND the bot never enters
    /// `hostile_mobs`; being within earshot it surfaces in `sounds` — a kind,
    /// a direction and a loudness band, no coordinates. Turning around moves
    /// it back into sight. Beyond earshot, an out-of-cone hostile is nothing.
    #[test]
    fn a_behind_the_back_creeper_is_heard_not_seen() {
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
            shared.set_observation_config(true, false);
            let mut snap = snapshot_for(&shared, &world, feet);
            snap.yaw = Some(yaw);
            snap.monsters = vec![creeper(z)];
            *shared.snapshot.lock() = snap;
            observation(&shared, &[], &scratch_log())
        };

        // Facing south (yaw 0), creeper due north = squarely behind.
        let behind = obs_with(0.0, -2.5);
        assert!(behind["hostile_mobs"].as_array().unwrap().is_empty(), "{behind}");
        let sounds = behind["sounds"].as_array().unwrap().clone();
        let heard = sounds.iter().filter_map(|s| s.as_str()).find(|s| s.contains("Creeper"));
        let heard = heard.expect("within earshot the creeper is heard");
        assert!(heard.contains("close by"), "loudness band: {heard}");
        assert!(heard.contains("to the N"), "direction: {heard}");
        assert!(
            !heard.contains(|c: char| c.is_ascii_digit()),
            "no coordinates in a sound: {heard}"
        );

        // Turned around (yaw 180 = facing north): the same creeper is seen.
        let facing = obs_with(180.0, -2.5);
        let hostiles = facing["hostile_mobs"].as_array().unwrap().clone();
        assert!(
            hostiles.iter().any(|h| h.as_str().unwrap().starts_with("Creeper N3")),
            "{hostiles:?}"
        );
        assert!(
            facing.get("sounds").map_or(true, |s| !s.to_string().contains("Creeper")),
            "seen means not also narrated: {facing}"
        );

        // Behind AND beyond earshot: neither seen nor heard.
        let silent = obs_with(0.0, -12.5);
        assert!(silent["hostile_mobs"].as_array().unwrap().is_empty(), "{silent}");
        assert!(
            silent.get("sounds").map_or(true, |s| !s.to_string().contains("Creeper")),
            "{silent}"
        );
    }

    /// P13: with no position the wood-rung imperative cannot state a distance.
    /// The old fallback compared every log at 0.0 and told a corpse a log was
    /// "0m away, breakable RIGHT NOW".
    #[test]
    fn no_position_means_no_fake_log_distance() {
        use azalea::registry::builtin::BlockKind as K;
        let shared = Shared::default();
        shared.set_observation_config(false, true); // v1 with imperatives
        *shared.snapshot.lock() = crate::types::Snapshot {
            pos: None,
            nearby_blocks: vec![crate::types::BlockSnap {
                pos: BlockPos::new(4, 64, 0),
                kind: K::SpruceLog,
            }],
            ..Default::default()
        };
        let obs = observation(&shared, &[], &scratch_log());
        let prog = obs["progression"].as_str().unwrap();
        assert!(prog.contains("punch trees"), "{prog}");
        assert!(!prog.contains("0m away"), "a fake distance reached the prompt: {prog}");
        assert!(!prog.contains("breakable RIGHT NOW"), "{prog}");
    }

    /// P12 (the sprint): an entity line's compass and distance come from the
    /// SAME snapshot pair (snap.pos, entity.pos). The captured `dist` field
    /// belongs to the sweep's epoch — here it still says 3 (and 2) from before
    /// the sprint while the pair says 10 (and 8) — and it must not reach the
    /// rendered line.
    #[test]
    fn entity_lines_use_one_epoch_for_compass_and_distance() {
        use azalea::ecs::entity::Entity;
        use azalea::registry::builtin::EntityKind;
        let shared = Shared::default();
        shared.set_observation_config(false, false);
        *shared.snapshot.lock() = crate::types::Snapshot {
            pos: Some(v(0.0, 64.0, 0.0)),
            monsters: vec![crate::types::MonsterSnap {
                entity: Entity::PLACEHOLDER,
                kind: EntityKind::Zombie,
                pos: v(10.0, 64.0, 0.0),
                dist: 3.0, // stale: captured before the sprint
                vel: v(0.0, 0.0, 0.0),
                swelling: false,
            }],
            animals: vec![crate::types::AnimalSnap {
                entity: Entity::PLACEHOLDER,
                kind: EntityKind::Cow,
                pos: v(0.0, 64.0, 8.0),
                dist: 2.0, // stale
            }],
            ..Default::default()
        };
        let obs = observation(&shared, &[], &scratch_log());
        assert_eq!(obs["hostile_mobs"][0], "Zombie E10", "{obs}");
        assert_eq!(obs["animals"][0], "Cow S8", "{obs}");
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

    /// P-O1: `progression` names the stage the inventory witnesses plus the
    /// counts that witness it — never a recipe, a y-level, or an instruction.
    #[test]
    fn progression_is_a_stage_pointer_with_counts_not_a_lesson() {
        fn inv(items: &[(&str, i32)]) -> Vec<(String, i32)> {
            items.iter().map(|(s, n)| (s.to_string(), *n)).collect()
        }
        assert_eq!(progression_stage(&[]), "start");
        assert_eq!(progression_stage(&inv(&[("Dirt", 7)])), "start");
        assert_eq!(progression_stage(&inv(&[("OakLog", 3), ("Dirt", 7)])), "wood (OakLog x3)");
        assert_eq!(
            progression_stage(&inv(&[("OakPlanks", 8), ("WoodenPickaxe", 1)])),
            "wooden tools (WoodenPickaxe x1)"
        );
        assert_eq!(
            progression_stage(&inv(&[("StonePickaxe", 1), ("Cobblestone", 30)])),
            "stone tools (StonePickaxe x1)"
        );
        assert_eq!(
            progression_stage(&inv(&[("IronIngot", 2), ("StonePickaxe", 1)])),
            "iron (IronIngot x2)"
        );
        // A depleted stack (x0) witnesses nothing.
        assert_eq!(progression_stage(&inv(&[("OakPlanks", 0)])), "start");
        // A crafting table is a station, not wood. The live 2026-07-27
        // inventory — every log spent on tables, nothing left to craft with —
        // must not report the wood stage back at him.
        assert_eq!(
            progression_stage(&inv(&[
                ("CraftingTable", 5),
                ("Dirt", 2),
                ("Flint", 2),
                ("Gravel", 2)
            ])),
            "start"
        );
        // ...but real stock still witnesses it, tables alongside or not.
        assert_eq!(
            progression_stage(&inv(&[("CraftingTable", 5), ("BirchLog", 1)])),
            "wood (BirchLog x1)"
        );
        // The retired ladder's prose never rides along, whatever the stage.
        for items in [
            vec![],
            inv(&[("OakLog", 3)]),
            inv(&[("StonePickaxe", 1)]),
            inv(&[("Diamond", 2), ("IronPickaxe", 1)]),
        ] {
            let s = progression_stage(&items);
            for lesson in ["punch", "craft a", "mine ", "dig ", "smelt", "next:", "y≈"] {
                assert!(!s.contains(lesson), "lesson {lesson:?} in stage pointer: {s}");
            }
        }
    }

    /// P-O1: the imperative ladder answers only to
    /// `EMIL_PROGRESSION_IMPERATIVES=1` — the same world renders the stage
    /// pointer without the flag (v1 AND v2) and the old marching orders under
    /// it, until the A/B retires it for good.
    #[test]
    fn the_ladder_lives_only_under_the_imperatives_flag() {
        let (world, feet) = scene();
        for obs_v2 in [false, true] {
            let off = Shared::default();
            off.set_observation_config(obs_v2, false);
            *off.snapshot.lock() = snapshot_for(&off, &world, feet);
            let obs = observation(&off, &[], &scratch_log());
            assert_eq!(obs["progression"], "start", "obs_v2={obs_v2}: {obs}");
        }
        let on = Shared::default();
        on.set_observation_config(false, true);
        *on.snapshot.lock() = snapshot_for(&on, &world, feet);
        let prog = observation(&on, &[], &scratch_log())["progression"].to_string();
        assert!(prog.contains("punch trees"), "the A/B flag resurrects the ladder: {prog}");
    }

    /// P-O2: night with no bed adds NO tutorial — `time` states the phase and
    /// that is the harness's whole contribution. Pinned on both sides of the
    /// imperatives flag: the tutorial is deleted, not gated.
    #[test]
    fn night_without_a_bed_is_a_time_fact_not_a_tutorial() {
        let (world, feet) = scene();
        for imperatives in [false, true] {
            let shared = Shared::default();
            shared.set_observation_config(false, imperatives);
            *shared.snapshot.lock() = {
                let mut s = snapshot_for(&shared, &world, feet);
                s.day_time = Some(18000); // no bed in the (empty) inventory
                s
            };
            let obs = observation(&shared, &[], &scratch_log());
            assert_eq!(obs["you"]["time"], "night (tick 18000/24000)", "{obs}");
            let all = obs.to_string();
            assert!(!all.contains("survive the night"), "imperatives={imperatives}: {all}");
            assert!(!all.contains("seal yourself"), "imperatives={imperatives}: {all}");
        }
    }

    /// P-O3: an unrecovered death renders as facts — where, how long ago, and
    /// (2026-07-29) WHAT KILLED HIM — with no marching orders and no despawn
    /// clock, and the progression pointer is not hijacked into a recovery
    /// order. The cause used to be parsed, carried into the event, and then
    /// dropped here, so the pointer that stayed up for the next five minutes
    /// was a location and nothing else.
    #[test]
    fn a_death_site_is_stated_not_ordered_recovered() {
        let (world, feet) = scene();
        let shared = Shared::default();
        shared.set_observation_config(true, false);
        shared.set_death_site(v(200.0, 64.0, -30.0), Some("Emil drowned".into()));
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);
        let obs = observation(&shared, &[], &scratch_log());
        let death = obs["death"].as_str().unwrap();
        assert!(death.contains("(200,64,-30)"), "where he died: {death}");
        assert!(death.contains("just now"), "how long ago is a fact of the memory: {death}");
        assert!(death.contains("Emil drowned"), "what killed him: {death}");
        for order in ["FIRST", "goto", "despawn", "recover", "pick them up"] {
            assert!(!death.contains(order), "marching order {order:?}: {death}");
        }
        assert_eq!(obs["progression"], "start", "the pointer is not hijacked: {obs}");
    }

    /// The ledger is absent until it has something to report, and when it does
    /// it states the death and stops — no lesson, no technique, no order.
    /// Drawing the conclusion is his (.claude/skills/harness-not-oracle); the
    /// harness's job is to stop the fact evaporating after one turn.
    #[test]
    fn the_death_ledger_states_deaths_and_draws_no_lesson() {
        let (world, feet) = scene();
        let shared = Shared::default();
        shared.set_observation_config(true, false);
        *shared.snapshot.lock() = snapshot_for(&shared, &world, feet);
        assert!(
            observation(&shared, &[], &scratch_log()).get("deaths").is_none(),
            "no deaths yet, no field"
        );

        shared.note_death_record(
            Some(v(-24.0, -59.0, 12.0)),
            Some("Emil fell from a high place".into()),
            Some("breaking the block at (-24,-60,12)".into()),
        );
        let obs = observation(&shared, &[], &scratch_log());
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

    fn fp(band: u8) -> PerceptFingerprint {
        PerceptFingerprint { dist_band: band, ..Default::default() }
    }

    // A stand-in PerceptId::Block using an arbitrary position — the ledger is
    // generic over id, so blocks are the simplest to construct in a test.
    fn block(n: i32) -> PerceptId {
        PerceptId::Block(BlockPos::new(n, 0, 0))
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

    /// P5: the fingerprint carries WHAT the percept is, not only where and how
    /// far. Digging dirt away to expose stone keeps the id (same position) and
    /// the distance band — only the kind changes, and that must be surprise.
    #[test]
    fn a_kind_change_at_the_same_position_scores_surprise() {
        let mut led = SalienceLedger::default();
        let id = block(4);
        let dirt = PerceptFingerprint { dist_band: 2, state: 0, kind: kind_tag("Dirt") };
        for _ in 0..6 {
            led.advance();
            led.score(id, 9.0, dirt);
        }
        led.advance();
        let p =
            led.score(id, 9.0, PerceptFingerprint { dist_band: 2, state: 0, kind: kind_tag("Stone") });
        assert_eq!(p.surprise, SURPRISE_CHANGED, "same place, different block = surprise");
        assert_eq!(p.habituation, 1.0, "…and the stale streak resets");
    }

    /// P5: under obs_v2 the flat block list is never rendered, so the block
    /// ranking arm is skipped whole — no scoring, no habituation, no
    /// provenance rows for percepts the model was never shown.
    #[test]
    fn v2_never_scores_or_logs_the_unrendered_block_arm() {
        use azalea::registry::builtin::BlockKind as K;
        let snap = crate::types::Snapshot {
            pos: Some(v(0.0, 64.0, 0.0)),
            nearby_blocks: vec![crate::types::BlockSnap {
                pos: BlockPos::new(3, 64, 0),
                kind: K::IronOre,
            }],
            ..Default::default()
        };
        let mut ledger = SalienceLedger::default();
        ledger.advance();
        let ranked = ranked_percepts(&snap, &mut ledger, v(0.0, 64.0, 0.0), false);
        assert!(ranked.is_empty(), "v2: nothing ranked, so nothing logged: {:?}", ranked.len());
        assert!(ledger.records.is_empty(), "no habituation for a percept never rendered");
        // v1 still ranks the same snapshot's blocks.
        ledger.advance();
        let ranked = ranked_percepts(&snap, &mut ledger, v(0.0, 64.0, 0.0), true);
        assert_eq!(ranked.len(), 1);
        assert!(ledger.records.contains_key(&PerceptId::Block(BlockPos::new(3, 64, 0))));
    }

    #[test]
    fn new_percept_outranks_a_nearer_stale_one() {
        let mut led = SalienceLedger::default();
        // Turn 1: a distant block appears and is surfaced.
        led.advance();
        let far = block(1);
        led.score(far, 20.0, fp(5));
        // Turns 2..N: the same block keeps appearing unchanged (habituates).
        for _ in 0..6 {
            led.advance();
            led.score(far, 20.0, fp(5));
        }
        // A brand-new, NEARER block shows up on the current turn.
        led.advance();
        let fresh = block(2);
        let p_fresh = led.score(fresh, 6.0, fp(1));
        let p_stale = led.score(far, 20.0, fp(5));
        assert!(
            p_fresh.priority > p_stale.priority,
            "fresh {:.3} should outrank habituated-but-nearer stale {:.3}",
            p_fresh.priority,
            p_stale.priority
        );
        assert_eq!(p_fresh.surprise, SURPRISE_NEW);
        assert_eq!(p_stale.surprise, 0.0);
    }

    #[test]
    fn habituation_decays_then_floors() {
        let mut led = SalienceLedger::default();
        let id = block(9);
        led.advance();
        let first = led.score(id, 10.0, fp(2)).habituation;
        assert_eq!(first, 1.0, "first sighting is not yet habituated");
        // Many unchanged repeats drive habituation to the floor, never below.
        let mut last = first;
        for _ in 0..30 {
            led.advance();
            last = led.score(id, 10.0, fp(2)).habituation;
        }
        assert_eq!(last, HAB_FLOOR);
    }

    #[test]
    fn fingerprint_change_resets_habituation() {
        let mut led = SalienceLedger::default();
        let id = block(3);
        // Habituate on an unchanging fingerprint.
        for _ in 0..8 {
            led.advance();
            led.score(id, 12.0, fp(3));
        }
        led.advance();
        let habituated = led.score(id, 12.0, fp(3));
        assert!(habituated.habituation < 1.0);
        // A band change (it moved closer) is surprise → habituation snaps back.
        led.advance();
        let moved = led.score(id, 4.0, fp(1));
        assert_eq!(moved.surprise, SURPRISE_CHANGED);
        assert_eq!(moved.habituation, 1.0);
    }

    #[test]
    fn stale_records_are_pruned() {
        let mut led = SalienceLedger::default();
        led.advance();
        led.score(block(1), 5.0, fp(1));
        assert_eq!(led.records.len(), 1);
        // Advance well past the prune age without re-seeing it.
        for _ in 0..(LEDGER_PRUNE_AGE + 2) {
            led.advance();
        }
        assert!(led.records.is_empty(), "unseen record should be pruned");
    }

    /// P15 residue (re-review 2026-07-27): the sight cone gates `hostile_mobs`
    /// ONLY — players, animals, dropped items, villagers and vehicles still
    /// render omnidirectionally, an OPEN leak that the docs briefly claimed
    /// closed ("what is behind him is not seen"). This test ties the claims to
    /// the code: the moment `in_fov` gains or loses a call site, the doc scope
    /// in visibility.rs and the skill must be revisited together with it.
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
            call_sites, 2,
            "in_fov call sites changed (was: hostile_mobs render + sounds fallback). \
             Update the cone-scope claims in visibility.rs and \
             .claude/skills/harness-not-oracle/SKILL.md to match, then this count."
        );
        // Both docs state the honest scope: hostiles-only, leak still open.
        let vis = include_str!("visibility.rs");
        assert!(
            vis.contains("`hostile_mobs` ONLY") && vis.contains("KNOWN open leak"),
            "visibility.rs no longer scopes the cone claim to hostiles"
        );
        let skill = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../.claude/skills/harness-not-oracle/SKILL.md"),
        )
        .expect("harness-not-oracle skill doc");
        assert!(
            skill.contains("still-open leak"),
            "SKILL.md must not claim the omnidirectional-entity leak closed while \
             players/animals/items/villagers/vehicles render behind his back"
        );
    }
}
