use serde_json::{Value, json};

use crate::activity::compass;
use crate::types::Shared;

/// Compact JSON observation — the model's entire view of the world, built
/// from the tick-thread snapshot (never queries the ECS directly).
/// Kept small on purpose: prompt tokens are latency on a 273 GB/s box.
pub fn observation(shared: &Shared, events: &[String]) -> Value {
    let snap = shared.snapshot.lock().clone();

    let mut obs = json!({
        "you": {
            "pos": snap.pos.map(|p| [p.x.round(), p.y.round(), p.z.round()]),
            "health": snap.health,
            "hunger": snap.hunger,
            "holding": snap.held,
            "inventory": snap.inventory.iter().map(|(item, n)| format!("{item} x{n}")).collect::<Vec<_>>(),
        },
        "players_nearby": snap.players.iter().map(|p| json!({
            "name": p.name,
            "dist": p.dist.round(),
            "pos": [p.pos.x.round(), p.pos.y.round(), p.pos.z.round()],
            "alive": p.alive,
        })).collect::<Vec<_>>(),
        // Compact "{Kind:?} {DIR}{dist}" strings, e.g. "Blaze E22" — same style
        // as `nearby_blocks` (reuses its `compass` tag), so hunt_mob{kind} can
        // read a kind directly and the scenario bank / dataset renderer line up
        // with live observations. `pos` dropped: direction+dist replaces it.
        "hostile_mobs": snap.pos.map(|bot_pos| snap.monsters.iter().map(|m| {
            let dx = (m.pos.x - bot_pos.x).round() as i32;
            let dy = (m.pos.y - bot_pos.y).round() as i32;
            let dz = (m.pos.z - bot_pos.z).round() as i32;
            format!("{:?} {}{}", m.kind, compass(dx, dy, dz), m.dist.round() as i32)
        }).collect::<Vec<_>>()).unwrap_or_default(),
        "nearby_blocks": snap.nearby_blocks,
        "armor": snap.armor,
        "recent_chat": &*shared.recent_chat.lock(),
        "events": events,
    });
    // Only surface `furnace_ready` when a furnace has finished output to collect;
    // omit the key entirely otherwise (per TOOLS.md §3 — no null noise).
    if let Some(ready) = &snap.furnace_ready {
        if let Some(map) = obs.as_object_mut() {
            map.insert("furnace_ready".to_string(), json!(ready));
        }
    }
    obs
}
