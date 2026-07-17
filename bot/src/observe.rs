use serde_json::{Value, json};

use crate::types::Shared;

/// Compact JSON observation — the model's entire view of the world, built
/// from the tick-thread snapshot (never queries the ECS directly).
/// Kept small on purpose: prompt tokens are latency on a 273 GB/s box.
pub fn observation(shared: &Shared, events: &[String]) -> Value {
    let snap = shared.snapshot.lock().clone();

    json!({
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
        "hostile_mobs": snap.monsters.iter().map(|m| json!({
            "dist": m.dist.round(),
            "pos": [m.pos.x.round(), m.pos.y.round(), m.pos.z.round()],
        })).collect::<Vec<_>>(),
        "recent_chat": &*shared.recent_chat.lock(),
        "events": events,
    })
}
