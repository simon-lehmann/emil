//! What Emil perceives, rebuilt every tick: the `Snapshot` the observation,
//! the thought lane and Clef's HUD read, plus the lost-sight cue.

use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use azalea::block::BlockStates;
use azalea::ecs::prelude::*;
use azalea::entity::metadata::{
    AbstractMonster, AirSupply, OnFire, Player,
};
use azalea::entity::{
    ActiveEffects, Dead, EntityKindComponent, LocalEntity, LookDirection, Physics,
    Position,
};
use azalea::inventory::components::{
    Damage, Enchantments, MaxDamage,
};
use azalea::inventory::{ItemStack, ItemStackData};
use azalea::player::GameProfileComponent;
use azalea::registry::builtin::{BlockKind, MobEffect};
use azalea::registry::tags::blocks;
use azalea::registry::DataRegistry;
use azalea::world::WorldName;
use azalea::{BlockPos, Client, Vec3};

use crate::types::{
    BlockSnap, EntityScan, GameEvent, MonsterSnap, PlayerIntent, PlayerSnap, Shared, Snapshot,
};

const NEARBY_THROTTLE: Duration = Duration::from_millis(500);
/// Only surface notable blocks within this many blocks of the bot.
const NEARBY_RADIUS: f64 = 24.0;
/// How often the slow-cadence entity sweep (player intent) may run — ~3 Hz, within the design's 2–5 Hz slow band. These classes
/// never touch the 20 Hz survival path (two-cadence invariant).
const ENTITY_THROTTLE: Duration = Duration::from_millis(350);
/// Curated harmful status effects surfaced as self-hazard tags. Beneficial and
/// neutral effects are intentionally omitted (not a hazard).
const HAZARD_EFFECTS: [(MobEffect, &str); 6] = [
    (MobEffect::Poison, "poison"),
    (MobEffect::Wither, "wither"),
    (MobEffect::Hunger, "hunger"),
    (MobEffect::Weakness, "weakness"),
    (MobEffect::Blindness, "blindness"),
    (MobEffect::Nausea, "nausea"),
];
const LOST_SIGHT_CD: Duration = Duration::from_secs(10);

/// `interact_entity` reach — vanilla's entity interaction range is ~3 blocks;
/// a touch of slack for float/ping (mirrors `REACH_DIST`'s block slack).

fn collect_lost_sight(
    bot: &Client,
    shared: &Shared,
    prev: &Snapshot,
    new: &Snapshot,
) -> Vec<GameEvent> {
    if prev.monsters.is_empty() && prev.players.is_empty() {
        return vec![];
    }
    let Some(pos) = new.pos else { return vec![] };
    let Ok(world) = bot.world() else { return vec![] };
    let world = world.read();
    let eye = crate::visibility::eye(pos);
    lost_sight_events(shared, prev, new, pos, &mut |last| {
        crate::visibility::sees_entity(&world, eye, last)
    })
}

/// The pure half of [`collect_lost_sight`] (`sees` abstracts the world ray so
/// the wake is testable). A player who slipped behind cover raises the wake
/// even when `Snapshot::locator` still carries them: the locator keeps them
/// ADDRESSABLE, not seen — losing sight remains the fact the model reacts to.
fn lost_sight_events(
    shared: &Shared,
    prev: &Snapshot,
    new: &Snapshot,
    pos: Vec3,
    sees: &mut impl FnMut(Vec3) -> bool,
) -> Vec<GameEvent> {
    let mut out: Vec<GameEvent> = Vec::new();
    let mut cd = shared.lost_sight_cd.lock();
    cd.retain(|_, t| t.elapsed() < LOST_SIGHT_CD);

    let mut consider = |what: String, last: Vec3, dist: f64| {
        if cd.contains_key(&what) {
            return;
        }
        if sees(last) {
            return; // last spot still visible — it left, it didn't hide
        }
        let d = last - pos;
        let dir = compass(d.x.round() as i32, d.y.round() as i32, d.z.round() as i32);
        cd.insert(what.clone(), Instant::now());
        out.push(GameEvent::LostSight { what, dir, dist: dist.round() as u32 });
    };
    for m in &prev.monsters {
        if !new.monsters.iter().any(|n| n.entity == m.entity) {
            consider(format!("{:?}", m.kind), m.pos, m.dist);
        }
    }
    for p in &prev.players {
        if p.alive && !new.players.iter().any(|n| n.name == p.name) {
            consider(p.name.clone(), p.pos, p.dist);
        }
    }
    out
}



/// Runs on every Event::Tick, on the tick task — the ONLY place that queries
/// the ECS. Rebuilds the world snapshot, then steps the active activity.
pub fn tick(bot: &Client, shared: &Shared) {
    let snap = build_snapshot(bot, shared);
    // Orienting cue, not a reflex: things we were seeing that slipped behind
    // cover become LostSight events (the model decides how to react). Computed
    // against the outgoing snapshot before the swap.
    let lost = {
        let prev = shared.snapshot.lock();
        collect_lost_sight(bot, shared, &prev, &snap)
    };
    *shared.snapshot.lock() = snap.clone();
    for ev in lost {
        shared.send(ev);
    }
}

fn roman_numeral(n: i32) -> String {
    const NUMS: [&str; 10] = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];
    if (1..=10).contains(&n) {
        NUMS[(n - 1) as usize].to_string()
    } else {
        n.to_string()
    }
}

/// Durability/enchantment suffix for an item, e.g. `" [dur 40% LOW]"` or
/// `" [Sharpness II]"`. Empty for a plain item at full durability with no
/// enchantments. Enchantment names come from the server's data-driven registry
/// (`Enchantment` ids aren't fixed like `ItemKind`/`BlockKind` — they're
/// assigned per-server and synced at login); an id the registry sync hasn't
/// resolved yet falls back to `Ench#<id>` rather than guessing a name.
fn item_nbt_suffix(bot: &Client, d: &ItemStackData) -> String {
    let mut tags: Vec<String> = Vec::new();
    if let (Some(dmg), Some(max)) = (d.get_component::<Damage>(), d.get_component::<MaxDamage>())
        && max.amount > 0 && dmg.amount > 0 {
            let used = ((dmg.amount * 100) / max.amount).clamp(0, 100);
            let pct = 100 - used;
            if pct < 15 {
                tags.push(format!("dur {pct}% LOW"));
            } else if pct < 100 {
                tags.push(format!("dur {pct}%"));
            }
        }
    if let Some(ench) = d.get_component::<Enchantments>() {
        for (e, lvl) in &ench.levels {
            let name = bot
                .resolve_registry_key(e)
                .ok()
                .flatten()
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|| format!("Ench#{}", e.protocol_id()));
            tags.push(format!("{name} {}", roman_numeral(*lvl)));
        }
    }
    if tags.is_empty() {
        String::new()
    } else {
        format!(" [{}]", tags.join(", "))
    }
}

/// First slot in `range` holding `kind`.

pub(crate) fn build_locator(
    waypoints: &std::collections::HashMap<u128, crate::types::WaypointPoint>,
    tab_names: &[(u128, String)],
    visible: &[PlayerSnap],
    bot_pos: Option<Vec3>,
) -> Vec<crate::types::LocatorSnap> {
    use crate::types::{LocatorSnap, WaypointPoint};
    let Some(me) = bot_pos else { return Vec::new() };
    let mut out: Vec<LocatorSnap> = Vec::new();
    for (uuid, name) in tab_names {
        let Some(point) = waypoints.get(uuid) else { continue };
        if visible.iter().any(|p| &p.name == name) {
            continue; // sight already covers them, with more detail
        }
        let (dir, dy, pos) = match *point {
            WaypointPoint::Pos(p) => {
                let (dx, dy, dz) = (
                    (p.x - me.x).round() as i32,
                    (p.y - me.y).round() as i32,
                    (p.z - me.z).round() as i32,
                );
                (compass(dx, dy, dz), Some(dy), Some(p))
            }
            WaypointPoint::Chunk { x, z } => {
                // Chunk-granular: direction to the chunk's center column; the
                // transmission carries no height and no exact spot, so the
                // entry carries neither.
                let (cx, cz) = ((x * 16 + 8) as f64, (z * 16 + 8) as f64);
                (
                    compass((cx - me.x).round() as i32, 0, (cz - me.z).round() as i32),
                    None,
                    None,
                )
            }
            // Far range: a horizontal angle is the whole transmission.
            WaypointPoint::Azimuth(angle) => {
                (crate::observe::facing8(angle.to_degrees()).to_string(), None, None)
            }
        };
        out.push(LocatorSnap { name: name.clone(), dir, dy, pos });
    }
    // Total order (P7): the waypoint map iterates in hash order, and that
    // order must never reach the prompt.
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn build_snapshot(bot: &Client, shared: &Shared) -> Snapshot {
    let pos = bot.position().ok();
    if let Some(p) = pos {
        shared.note_visit(p);
    }
    let health = bot.health().unwrap_or(20.0);
    let mut hunger = 20u32;
    // Raw item data captured under the ecs lock below; formatted into the
    // final `held`/`armor`/`inventory` strings afterward (durability/enchant
    // rendering needs `bot.resolve_registry_key`, which takes its own ecs
    // read lock — calling it while still holding the write guard deadlocks).
    let mut held_raw: Option<ItemStackData> = None;
    let mut inv_raw: Vec<ItemStackData> = Vec::new();
    let mut players = vec![];
    let mut monsters = vec![];
    // [head, chest, legs, feet]; `None` for empty. Rebuilt from the armor slots below.
    let mut armor_raw: Vec<Option<ItemStackData>> = vec![None, None, None, None];
    // health ≤ 0 is how azalea's own `add_dead` system marks an entity dead.
    let mut dead = health <= 0.0;
    // Dimension the bot is currently in ("overworld" / "the_nether" / "the_end").
    let mut dimension: Option<String> = None;
    // Self-hazard / homeostatic tags, filled from the bot's own entity below
    // (self-state, permitted on the fast path — no entity scan).
    let mut hazards: Vec<String> = vec![];
    // Breath left (`Snapshot::air`) — the drowning reflex's trigger.
    let mut air: Option<i32> = None;
    // Slow-cadence entity sweep result (animals, dropped items, player intent);
    // populated inside the ecs block by the throttled gate, then folded into the
    // Snapshot on this tick thread. Empty on ticks with no bot position.
    let mut escan = EntityScan::default();
    // True only on ticks where the slow-cadence sweep actually ran: those are
    // the ticks that must pay the entity LOS gate and refresh the cache.
    let mut escan_fresh = false;

    // Self look yaw (self-state, fast path) — anchors the entity sight cone
    // (P15/D-cone) in `observe`.
    let mut self_yaw: Option<f32> = None;
    // (uuid, username) of every OTHER connected player, from the client's own
    // tab list — the locator channel's name resolution. The tab list, not the
    // entity query: the server's waypoint feed reaches past render distance,
    // where no ECS entity exists to ask.
    let mut tab_names: Vec<(u128, String)> = Vec::new();
    if let Some(bot_pos) = pos {
        let mut ecs = bot.ecs.write();
        dead = dead || ecs.get::<Dead>(bot.entity).is_some();
        dimension = ecs.get::<WorldName>(bot.entity).map(|w| w.0.path().to_string());
        self_yaw = ecs.get::<LookDirection>(bot.entity).map(|l| l.y_rot());
        // Self-hazards: all reads are on the bot's OWN entity (self-state,
        // explicitly permitted on the 20 Hz path; no entity scan).
        if let Some(eff) = ecs.get::<ActiveEffects>(bot.entity) {
            for (m, tag) in HAZARD_EFFECTS {
                if eff.0.contains_key(&m) {
                    hazards.push(tag.into());
                }
            }
        }
        if ecs.get::<OnFire>(bot.entity).is_some_and(|f| f.0) {
            hazards.push("on_fire".into());
        }
        // AirSupply maxes at 300 and drops one per tick with his head under
        // water. Absent metadata stays `None` (see `Snapshot::air`) and reads
        // as "unknown", never as "empty".
        air = ecs.get::<AirSupply>(bot.entity).map(|a| a.0);
        if air.is_some_and(|a| a < 150) {
            hazards.push("low_air".into());
        }
        if let Some(h) = ecs.get::<azalea::local_player::Hunger>(bot.entity) {
            hunger = h.food;
        }
        if let Some(inv) = ecs.get::<azalea::entity::inventory::Inventory>(bot.entity) {
            if let azalea::inventory::ItemStack::Present(d) = inv.held_item() {
                held_raw = Some(d.clone());
            }
            let menu = inv.inventory_menu.as_player();
            // Worn armor, in [head, chest, legs, feet] order (the menu's slot order).
            for (i, slot) in menu.armor.iter().enumerate().take(4) {
                if let azalea::inventory::ItemStack::Present(d) = slot {
                    armor_raw[i] = Some(d.clone());
                }
            }
            let slots = menu
                .inventory
                .iter()
                .chain(menu.armor.iter())
                .chain(std::iter::once(&menu.offhand));
            for slot in slots {
                if let azalea::inventory::ItemStack::Present(d) = slot {
                    inv_raw.push(d.clone());
                }
            }
            // Main-storage fullness: no free main slot ⇒ pickups spill.
            let free = menu
                .inventory
                .iter()
                .filter(|s| !matches!(s, ItemStack::Present(_)))
                .count();
            if free == 0 {
                hazards.push("inventory_full".into());
            }
        }
        {
            let mut q = ecs.query_filtered::<(
                Entity,
                &Position,
                &GameProfileComponent,
                Option<&Dead>,
            ), (With<Player>, Without<LocalEntity>)>();
            for (entity, position, profile, dead_marker) in q.iter(&ecs) {
                let dist = bot_pos.distance_to(**position);
                if dist <= 64.0 {
                    players.push(PlayerSnap {
                        name: profile.name.clone(),
                        entity,
                        pos: **position,
                        dist,
                        alive: dead_marker.is_none(),
                        // Slow-cadence intent attached after the sort below.
                        vel: None,
                        yaw: None,
                    });
                }
            }
        }
        {
            // Locator name resolution: uuid → username, own uuid excluded —
            // your own dot is not on your bar.
            let own_uuid =
                ecs.get::<GameProfileComponent>(bot.entity).map(|p| p.uuid.as_u128());
            if let Some(tab) = ecs.get::<azalea::local_player::TabList>(bot.entity) {
                tab_names = tab
                    .iter()
                    .filter(|(u, _)| Some(u.as_u128()) != own_uuid)
                    .map(|(u, info)| (u.as_u128(), info.profile.name.clone()))
                    .collect();
            }
        }
        {
            // Wider projection (one extra Copy component, `&Physics`) on the
            // SAME distance-capped monster iteration — not a new scan. Monsters
            // are already 20 Hz + survival-critical; vel feeds looming/closing.
            let mut q = ecs.query_filtered::<(
                Entity,
                &Position,
                &EntityKindComponent,
                &Physics,
            ), (
                With<AbstractMonster>,
                Without<LocalEntity>,
                Without<Dead>,
            )>();
            for (entity, position, kind, physics) in q.iter(&ecs) {
                let dist = bot_pos.distance_to(**position);
                if dist <= 24.0 {
                    monsters.push(MonsterSnap {
                        entity,
                        kind: kind.0,
                        pos: **position,
                        dist,
                        vel: physics.velocity,
                    });
                }
            }
        }
        // TWO-CADENCE INVARIANT: dropped items are the most numerous, uncapped
        // entity class, so animals/items/player-intent NEVER ride the per-tick
        // monster path above. They run only here, behind the `entity_scan_at`
        // throttle (~3 Hz), hard-capped nearest-K, with an `examined` early-break.
        {
            let due = {
                let mut at = shared.entity_scan_at.lock();
                match *at {
                    Some(t) if t.elapsed() < ENTITY_THROTTLE => false,
                    _ => {
                        *at = Some(Instant::now());
                        true
                    }
                }
            };
            escan = if !due {
                shared.entity_cache.lock().clone()
            } else {
                let mut scan = EntityScan::default();
                // player intent (few players ⇒ direct component gets)
                for p in &players {
                    if let (Some(ph), Some(dir)) = (
                        ecs.get::<Physics>(p.entity),
                        ecs.get::<LookDirection>(p.entity),
                    ) {
                        scan.player_intent
                            .push((p.entity, PlayerIntent { vel: ph.velocity, yaw: dir.y_rot() }));
                    }
                }
                escan_fresh = true;
                scan
            };
        }
    }
    // HONEST PERCEPTION GATE: nothing enters the Snapshot without line of
    // sight from the eye (visibility.rs) — what walls hide does not exist to
    // the model. Players/monsters are the small per-tick lists and are gated
    // every tick.
    if let (Some(bot_pos), Ok(world)) = (pos, bot.world()) {
        let world = world.read();
        let eye = crate::visibility::eye(bot_pos);
        players.retain(|p| crate::visibility::sees_entity(&world, eye, p.pos));
        monsters.retain(|m| crate::visibility::sees_entity(&world, eye, m.pos));
    } else {
        // No position or world: nothing to raycast from — surface nothing
        // rather than an unverified through-wall list.
        players.clear();
        monsters.clear();
    }
    if escan_fresh {
        *shared.entity_cache.lock() = escan.clone();
    }
    players.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    monsters.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    // The locator channel (perception parity): the server's waypoint feed for
    // players NOT currently seen. Built after the LOS gate on purpose, so
    // "seen" means exactly what `players_nearby` will render.
    let locator = build_locator(&shared.player_waypoints.lock(), &tab_names, &players, pos);
    // Fold the slow-cadence intent onto the fast-path players (few players ⇒ the
    // linear lookup is trivial). Intent is ≤ ENTITY_THROTTLE stale and absent for
    // players first seen since the last slow tick — both ride the one swap.
    for p in players.iter_mut() {
        if let Some((_, it)) = escan.player_intent.iter().find(|(e, _)| *e == p.entity) {
            p.vel = Some(it.vel);
            p.yaw = Some(it.yaw);
        }
    }

    // Durability/enchantment rendering happens off the ecs lock (needs
    // `bot.resolve_registry_key`, which takes its own ecs read — recursing on
    // the write guard held above would deadlock).
    let held = held_raw.as_ref().map(|d| format!("{:?} x{}{}", d.kind, d.count, item_nbt_suffix(bot, d)));
    let armor: Vec<String> = armor_raw
        .iter()
        .map(|slot| match slot {
            Some(d) => format!("{:?}{}", d.kind, item_nbt_suffix(bot, d)),
            None => "-".to_string(),
        })
        .collect();
    let mut inv_counts = std::collections::BTreeMap::<String, i32>::new();
    for d in &inv_raw {
        let key = format!("{:?}{}", d.kind, item_nbt_suffix(bot, d));
        *inv_counts.entry(key).or_insert(0) += d.count;
    }
    let inventory: Vec<(String, i32)> = inv_counts.into_iter().collect();

    // Biome at the bot's feet. A second `bot.world()` (cheap; the read guard
    // above is already dropped) — data-driven like enchantments, so the name
    // needs the same registry resolution.
    let biome_raw = pos.and_then(|p| {
        let origin: BlockPos = p.into();
        bot.world().ok()?.read().get_biome(origin)
    });
    let biome = biome_raw.and_then(|b| bot.resolve_registry_key(&b).ok().flatten()).map(|k| format!("{k:?}"));

    // Notable-block sweep is far heavier than the reads above, so throttle it and
    // reuse the cached result between scans (this runs on every 20 Hz tick).
    let visible = visible_set(bot, shared, pos);
    // Interaction-updated hint (set by the craft furnace path); no passive scan
    // is possible because azalea doesn't sync furnace contents until opened.
    Snapshot {
        pos,
        health,
        hunger,
        held,
        inventory,
        players,
        locator,
        monsters,
        visible,
        armor,
        dead,
        dimension,
        biome,
        day_time: shared.day_time_now(),
        air,
        hazards,
        yaw: self_yaw,
    }
}


/// Notable blocks (ores, logs, water/lava, functional stations) near the bot,
/// priority-ordered (ores/stations before common terrain) then nearest-first
/// within a tier, cap `NEARBY_CAP` — "PascalCase dir+dist" like `"OakLog N4"`.
/// Throttled: only re-sweeps every `NEARBY_THROTTLE`, otherwise returns the
/// cached result.
fn nearby_blocks(visible: &crate::percept::VisibleSet) -> Vec<BlockSnap> {
    let mut found: Vec<(f64, BlockSnap)> = visible
        .blocks
        .iter()
        .filter(|b| b.dist <= NEARBY_RADIUS)
        .map(|b| (b.dist, BlockSnap { kind: b.kind }))
        .collect();
    // Priority tier first (ores/stations before common terrain), distance
    // breaks ties within a tier — a torch-lit CraftingTable at N10 must not be
    // bumped off the raised cap by a wall of OakLog at N4.
    found.sort_by(|a, b| notable_tier(a.1.kind).cmp(&notable_tier(b.1.kind)).then(a.0.total_cmp(&b.0)));
    found.truncate(NEARBY_CAP);
    found.into_iter().map(|(_, b)| b).collect()
}

/// Should the cached visibility pass be reused, or is it stale?
///
/// Time alone is not enough. The pre-overhaul sweep answered from a cache keyed
/// only on elapsed time, so after a few blocks of walking the observation
/// described the view from where Emil *had been* while every tool raycast from
/// where he *was*. Any real movement invalidates.
fn rescan_due(last_at: Option<Instant>, last_pos: Option<Vec3>, now: Option<Vec3>) -> bool {
    let Some(t) = last_at else { return true };
    if t.elapsed() >= NEARBY_THROTTLE {
        return true;
    }
    match (last_pos, now) {
        (Some(a), Some(b)) => a.distance_to(b) > MOVED_ENOUGH,
        // Gaining or losing a position is itself a change.
        (a, b) => a.is_some() != b.is_some(),
    }
}

/// How far the bot may move before the cached pass is thrown away. Under a
/// block: line of sight past a corner changes within one step.
const MOVED_ENOUGH: f64 = 0.75;

/// THE visibility pass. One per turn (throttled, and invalidated by movement),
/// feeding the renderer, the object grouper and every tool that resolves a
/// target. There is no second sight computation anywhere in the bot.
fn visible_set(bot: &Client, shared: &Shared, pos: Option<Vec3>) -> Arc<crate::percept::VisibleSet> {
    {
        let at = *shared.nearby_scan_at.lock();
        let last = *shared.nearby_scan_pos.lock();
        if !rescan_due(at, last, pos) {
            return shared.visible_cache.lock().clone();
        }
    }
    let Some(bot_pos) = pos else { return shared.visible_cache.lock().clone() };
    let Ok(world) = bot.world() else { return shared.visible_cache.lock().clone() };
    *shared.nearby_scan_at.lock() = Some(Instant::now());
    *shared.nearby_scan_pos.lock() = Some(bot_pos);

    let world = world.read();
    let view = crate::percept::LiveWorld(&world);
    let set = Arc::new(crate::percept::build(&view, bot_pos));
    // Spatial memory: everything that passed the LOS gate is worth
    // remembering — a player doesn't forget the forest when he climbs into
    // a hole (feeds `known_places`).
    shared.note_block_sightings(set.blocks.iter().map(|b| (b.kind, b.pos)));
    *shared.visible_cache.lock() = set.clone();
    *shared.nearby_cache.lock() = nearby_blocks(&set);
    set
}

/// A compact compass tag for a block offset: `up`/`down` when clearly vertical,
/// else an 8-way `N`/`S`/`E`/`W` combination. `pub(crate)`: also used by
/// `observe::observation` to direction-tag `hostile_mobs`.
pub(crate) fn compass(dx: i32, dy: i32, dz: i32) -> String {
    if dy.abs() > dx.abs().max(dz.abs()) * 2 && dy.abs() > 1 {
        return if dy > 0 { "up".into() } else { "down".into() };
    }
    let mut s = String::new();
    if dz <= -1 {
        s.push('N');
    } else if dz >= 1 {
        s.push('S');
    }
    if dx >= 1 {
        s.push('E');
    } else if dx <= -1 {
        s.push('W');
    }
    if s.is_empty() {
        // Directly above, directly below — or NEITHER. dy == 0 with no
        // horizontal offset is the cell he is standing in, and calling that
        // "up" is a claim about where a thing is that contradicts the
        // coordinate printed beside it.
        s.push_str(match dy.cmp(&0) {
            std::cmp::Ordering::Greater => "up",
            std::cmp::Ordering::Less => "down",
            std::cmp::Ordering::Equal => "here",
        });
    }
    s
}

/// Raised nearby-block cap (was 6) — priority ordering (see `notable_tier`)
/// means the extra slots go to ores/stations first, so this doesn't just dilute
/// the list with more of whatever terrain happens to be closest.
const NEARBY_CAP: usize = 10;

/// Functional stations with no ready-made azalea tag to derive them from.
/// Cross-checked against `BlockKind` in azalea-registry/src/builtin.rs at the
/// rev pinned in Cargo.toml. `Anvil`/`Campfire` variants come from their tags
/// instead (see `NOTABLE_STATES` / `is_station`).
const STATION_SINGLES: [BlockKind; 15] = [
    BlockKind::CraftingTable,
    BlockKind::Furnace,
    BlockKind::BlastFurnace,
    BlockKind::Smoker,
    BlockKind::Chest,
    BlockKind::EnderChest,
    BlockKind::Barrel,
    BlockKind::EnchantingTable,
    BlockKind::BrewingStand,
    BlockKind::SmithingTable,
    BlockKind::Grindstone,
    BlockKind::Stonecutter,
    BlockKind::Bell,
    BlockKind::Lectern,
    BlockKind::Spawner,
];

/// Ores with no combined tag (nether quartz isn't grouped with the metal ores;
/// ancient debris has no tag at all).
const ORE_SINGLES: [BlockKind; 2] = [BlockKind::NetherQuartzOre, BlockKind::AncientDebris];

/// Non-ore resources worth surfacing, without a ready-made tag (beehives come
/// from the `BEEHIVES` tag instead).
const RESOURCE_SINGLES: [BlockKind; 17] = [
    BlockKind::Sand,
    BlockKind::Gravel,
    BlockKind::Clay,
    BlockKind::Cactus,
    BlockKind::SugarCane,
    BlockKind::Pumpkin,
    BlockKind::Melon,
    // Field crops. Sugar cane, pumpkin and melon have always been here and a
    // wheat field is the same thing — food standing in the world. A vanilla
    // player at that spot sees the field with their eyes. All growth stages,
    // not just ripe ones: a player sees the sprouts too, and `objects` groups
    // the whole plot into one entry with a count, so a 16-square field costs
    // one line.
    BlockKind::Wheat,
    BlockKind::Carrots,
    BlockKind::Potatoes,
    BlockKind::Beetroots,
    BlockKind::AmethystCluster,
    BlockKind::Glowstone,
    BlockKind::Obsidian,
    BlockKind::CryingObsidian,
    BlockKind::NetherWart,
    BlockKind::SoulSand,
];

/// Blocks worth surfacing to the model in `nearby_blocks`: every ore (tag-
/// derived per metal so new variants — e.g. a future ore — never need a
/// manual add), water/lava, every log/stem/wood species and bamboo (the
/// `LOGS`/`BAMBOO_BLOCKS` tags — cross-checked against `skills::LOG_TO_PLANKS`,
/// every entry there is covered), every bed color (`BEDS` tag), every fence
/// (`FENCES` tag), and the early/mid/late-game functional stations. Built once (the sweep itself is
/// throttled in `nearby_blocks`, but the union/hashing here is redone per call
/// otherwise).
pub(crate) static NOTABLE_STATES: LazyLock<BlockStates> = LazyLock::new(|| {
    BlockStates::from(&blocks::COAL_ORES)
        + BlockStates::from(&blocks::IRON_ORES)
        + BlockStates::from(&blocks::COPPER_ORES)
        + BlockStates::from(&blocks::GOLD_ORES) // includes NetherGoldOre
        + BlockStates::from(&blocks::REDSTONE_ORES)
        + BlockStates::from(&blocks::LAPIS_ORES)
        + BlockStates::from(&blocks::DIAMOND_ORES)
        + BlockStates::from(&blocks::EMERALD_ORES)
        + BlockStates::from(&ORE_SINGLES[..])
        + BlockStates::from(&STATION_SINGLES[..])
        + BlockStates::from(&blocks::ANVIL)
        + BlockStates::from(&blocks::CAMPFIRES)
        + BlockStates::from(&RESOURCE_SINGLES[..])
        + BlockStates::from(&blocks::BEEHIVES)
        + BlockStates::from(&blocks::LOGS)
        + BlockStates::from(&blocks::BAMBOO_BLOCKS)
        + BlockStates::from(&blocks::BEDS)
        // Fences ride with the beds: built structure a player reads at a
        // glance (a pen is its ring), and the FENCES tag covers every wood
        // species plus nether brick in one entry.
        + BlockStates::from(&blocks::FENCES)
        // Farmland rides with the crops but stays TIER 2 (it is not in
        // RESOURCE_SINGLES): prepared ground is terrain, and it is what a seed
        // has to be aimed at — a plot he has to find is a plot he has to see.
        + BlockStates::from(&[BlockKind::Farmland][..])
        + BlockStates::from(&[BlockKind::Water, BlockKind::Lava][..])
});

/// Whether `kind` is an ore (any metal/gem tag, or the untagged nether quartz
/// / ancient debris).
fn is_ore(kind: BlockKind) -> bool {
    blocks::COAL_ORES.contains(&kind)
        || blocks::IRON_ORES.contains(&kind)
        || blocks::COPPER_ORES.contains(&kind)
        || blocks::GOLD_ORES.contains(&kind)
        || blocks::REDSTONE_ORES.contains(&kind)
        || blocks::LAPIS_ORES.contains(&kind)
        || blocks::DIAMOND_ORES.contains(&kind)
        || blocks::EMERALD_ORES.contains(&kind)
        || ORE_SINGLES.contains(&kind)
}

/// Whether `kind` is a functional station (crafting/smelting/storage/etc).
pub(crate) fn is_station_kind(kind: BlockKind) -> bool {
    STATION_SINGLES.contains(&kind) || blocks::ANVIL.contains(&kind) || blocks::CAMPFIRES.contains(&kind)
}

/// Whether `kind` is a resource worth calling out but not an ore or station.
fn is_resource(kind: BlockKind) -> bool {
    RESOURCE_SINGLES.contains(&kind) || blocks::BEEHIVES.contains(&kind)
}

/// Priority tier for `nearby_blocks` ordering: 0 = ores/stations, 1 = other
/// notable resources, 2 = common terrain (logs, beds, water/lava). Lower
/// sorts first, so with the raised cap a distant ore still beats a nearby log.
pub(crate) fn notable_tier(kind: BlockKind) -> u8 {
    if is_ore(kind) || is_station_kind(kind) {
        0
    } else if is_resource(kind) {
        1
    } else {
        2
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Snapshot;

    fn player_at(name: &str, pos: Vec3, dist: f64) -> crate::types::PlayerSnap {
        crate::types::PlayerSnap {
            name: name.into(),
            entity: azalea::ecs::entity::Entity::PLACEHOLDER,
            pos,
            dist,
            alive: true,
            vel: None,
            yaw: None,
        }
    }

    #[test]
    fn the_locator_lists_unseen_players_and_skips_the_seen() {
        use super::build_locator;
        use crate::types::WaypointPoint;
        let me = Vec3::new(0.5, 64.0, 0.5);
        let visible = vec![player_at("Simon", Vec3::new(6.5, 64.0, 0.5), 6.0)];
        let tab = vec![
            (1u128, "Simon".to_string()),
            (2u128, "ExamplePlayer".to_string()),
            (3u128, "farhild".to_string()),
            (4u128, "walter".to_string()),
        ];
        let mut wp = std::collections::HashMap::new();
        wp.insert(1, WaypointPoint::Pos(Vec3::new(6.5, 64.0, 0.5)));
        // NE of the bot, 22 blocks up, behind terrain — unseen.
        wp.insert(2, WaypointPoint::Pos(Vec3::new(30.5, 86.0, -30.5)));
        // Far: the server degraded to an azimuth. 0 rad = due south (yaw 0).
        wp.insert(3, WaypointPoint::Azimuth(0.0));
        // Mid: chunk-granular. Chunk (-5, 0) centers at (-72, 8) → SW-ish.
        wp.insert(4, WaypointPoint::Chunk { x: -5, z: 0 });

        let out = build_locator(&wp, &tab, &visible, Some(me));
        assert_eq!(out.len(), 3, "the seen player is not duplicated: {out:?}");
        // Name-sorted (P7): the waypoint map's hash order never renders.
        assert_eq!(out[0].name, "ExamplePlayer");
        assert_eq!(out[0].dir, "NE");
        assert_eq!(out[0].dy, Some(22));
        assert_eq!(out[0].pos, Some(Vec3::new(30.5, 86.0, -30.5)), "body-side fix kept");
        assert_eq!(out[1].name, "farhild");
        assert_eq!((out[1].dir.as_str(), out[1].dy, out[1].pos), ("S", None, None));
        assert_eq!(out[2].name, "walter");
        assert_eq!((out[2].dir.as_str(), out[2].dy, out[2].pos), ("SW", None, None));

        // No own position (dead/spawning): nothing is perceived from nowhere.
        assert!(build_locator(&wp, &tab, &visible, None).is_empty());
        // A waypoint the tab list cannot name renders nothing.
        let ghost = std::collections::HashMap::from([(9u128, WaypointPoint::Azimuth(0.0))]);
        assert!(build_locator(&ghost, &tab, &visible, Some(me)).is_empty());
    }

    #[test]
    fn an_untracked_player_leaves_the_locator() {
        use super::build_locator;
        use crate::types::{Shared, WaypointPoint};
        let shared = Shared::default();
        let tab = vec![(7u128, "ExamplePlayer".to_string())];
        let me = Some(Vec3::new(0.5, 64.0, 0.5));
        shared.apply_waypoint(7, Some(WaypointPoint::Pos(Vec3::new(-20.5, 64.0, 0.5))));
        let seen = build_locator(&shared.player_waypoints.lock(), &tab, &[], me);
        assert_eq!(seen.len(), 1, "{seen:?}");
        assert_eq!(seen[0].dir, "W");
        // They sneak: the server untracks them.
        shared.apply_waypoint(7, None);
        assert!(build_locator(&shared.player_waypoints.lock(), &tab, &[], me).is_empty());
    }

    #[test]
    fn losing_sight_of_a_locator_known_player_still_raises_the_wake() {
        use super::lost_sight_events;
        use crate::types::{GameEvent, LocatorSnap, Shared};
        let shared = Shared::default();
        let pos = Vec3::new(0.5, 64.0, 0.5);
        let mut prev = Snapshot::default();
        prev.players.push(player_at("Simon", Vec3::new(7.5, 64.0, 0.5), 7.0));
        let mut new = Snapshot { pos: Some(pos), ..Default::default() };
        new.locator.push(LocatorSnap {
            name: "Simon".into(),
            dir: "E".into(),
            dy: None,
            pos: Some(Vec3::new(9.5, 64.0, 0.5)),
        });
        // The corner: the ray to where they were last seen is blocked.
        let events = lost_sight_events(&shared, &prev, &new, pos, &mut |_| false);
        match events.as_slice() {
            [GameEvent::LostSight { what, dir, dist }] => {
                assert_eq!(what, "Simon");
                assert_eq!(dir, "E");
                assert_eq!(*dist, 7);
            }
            e => panic!("expected one LostSight, got {e:?}"),
        }
        // Cooldown holds: the same loss does not flap on the next tick.
        assert!(lost_sight_events(&shared, &prev, &new, pos, &mut |_| false).is_empty());
    }

    #[test]
    fn a_cached_visibility_pass_does_not_survive_movement() {
        let now = Instant::now();
        let here = Vec3::new(10.0, 64.0, 10.0);
        // Standing still inside the throttle: reuse is correct and cheap.
        assert!(!rescan_due(Some(now), Some(here), Some(here)));
        assert!(!rescan_due(Some(now), Some(here), Some(Vec3::new(10.2, 64.0, 10.1))));
        // One step is enough to change what a corner hides.
        assert!(rescan_due(Some(now), Some(here), Some(Vec3::new(11.0, 64.0, 10.0))));
        assert!(rescan_due(Some(now), Some(here), Some(Vec3::new(10.0, 66.0, 10.0))));
        // Gaining or losing a position is a change; so is never having scanned.
        assert!(rescan_due(Some(now), None, Some(here)));
        assert!(rescan_due(Some(now), Some(here), None));
        assert!(rescan_due(None, Some(here), Some(here)));
        // And the plain time bound still applies when standing still.
        let old = now - NEARBY_THROTTLE - Duration::from_millis(1);
        assert!(rescan_due(Some(old), Some(here), Some(here)));
    }

    #[test]
    fn roman_numeral_covers_vanilla_range_and_falls_back_above_it() {
        assert_eq!(roman_numeral(1), "I");
        assert_eq!(roman_numeral(4), "IV");
        assert_eq!(roman_numeral(10), "X");
        // Datapack enchants can exceed vanilla's cap — don't guess, show the number.
        assert_eq!(roman_numeral(11), "11");
        // Defensive: a 0/negative level should never panic (underflow), even
        // though the protocol says levels are 1-indexed.
        assert_eq!(roman_numeral(0), "0");
        assert_eq!(roman_numeral(-1), "-1");
    }

    #[test]
    fn notable_tier_ranks_ores_and_stations_before_common_terrain() {
        assert_eq!(notable_tier(BlockKind::DiamondOre), 0);
        assert_eq!(notable_tier(BlockKind::DeepslateGoldOre), 0);
        assert_eq!(notable_tier(BlockKind::NetherGoldOre), 0);
        assert_eq!(notable_tier(BlockKind::CraftingTable), 0);
        assert_eq!(notable_tier(BlockKind::ChippedAnvil), 0);
        assert_eq!(notable_tier(BlockKind::Sand), 1);
        assert_eq!(notable_tier(BlockKind::Beehive), 1);
        assert_eq!(notable_tier(BlockKind::OakLog), 2);
        assert_eq!(notable_tier(BlockKind::WhiteBed), 2);
        assert_eq!(notable_tier(BlockKind::Water), 2);
    }
}
