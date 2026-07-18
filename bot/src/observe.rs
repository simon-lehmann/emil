use azalea::Vec3;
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
        "players_nearby": snap.players.iter().map(|p| {
            // Build mutable so intent keys (facing/approach) are inserted only
            // when known — no null noise (TOOLS.md §3).
            let mut m = serde_json::Map::new();
            m.insert("name".into(), json!(p.name));
            m.insert("dist".into(), json!(p.dist.round()));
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
        "hostile_mobs": snap.pos.map(|bot_pos| snap.monsters.iter().map(|m| {
            let dx = (m.pos.x - bot_pos.x).round() as i32;
            let dy = (m.pos.y - bot_pos.y).round() as i32;
            let dz = (m.pos.z - bot_pos.z).round() as i32;
            let mut s = format!("{:?} {}{}", m.kind, compass(dx, dy, dz), m.dist.round() as i32);
            // Coarse looming hint (capture-level, not the Phase-4 score).
            if approach(bot_pos, m.pos, m.vel) == "closing" {
                s.push_str(" closing");
            }
            s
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
    // Animals / dropped items: nearest-K compass strings with an identity-
    // preserving "+N far" tail, keyed only when non-empty. Same compass style as
    // hostile_mobs / nearby_blocks. Phase 1 capture — no salience ranking (Phase 2).
    if let (Some(bot_pos), Some(map)) = (snap.pos, obs.as_object_mut()) {
        if !snap.animals.is_empty() {
            let mut list: Vec<String> = snap
                .animals
                .iter()
                .map(|a| {
                    let dx = (a.pos.x - bot_pos.x).round() as i32;
                    let dy = (a.pos.y - bot_pos.y).round() as i32;
                    let dz = (a.pos.z - bot_pos.z).round() as i32;
                    format!("{:?} {}{}", a.kind, compass(dx, dy, dz), a.dist.round() as i32)
                })
                .collect();
            if snap.animals_more > 0 {
                list.push(format!("+{} far", snap.animals_more));
            }
            map.insert("animals".to_string(), json!(list));
        }
        if !snap.items.is_empty() {
            let mut list: Vec<String> = snap
                .items
                .iter()
                .map(|it| {
                    let dx = (it.pos.x - bot_pos.x).round() as i32;
                    let dy = (it.pos.y - bot_pos.y).round() as i32;
                    let dz = (it.pos.z - bot_pos.z).round() as i32;
                    let base =
                        format!("{:?} {}{}", it.kind, compass(dx, dy, dz), it.dist.round() as i32);
                    if it.count > 1 { format!("{base} x{}", it.count) } else { base }
                })
                .collect();
            if snap.items_more > 0 {
                list.push(format!("+{} far", snap.items_more));
            }
            map.insert("items".to_string(), json!(list));
        }
    }
    // Self-hazards live inside `you` (self-state), only when non-empty.
    if !snap.hazards.is_empty() {
        if let Some(you) = obs.get_mut("you").and_then(|v| v.as_object_mut()) {
            you.insert("hazards".to_string(), json!(snap.hazards));
        }
    }
    obs
}

/// Map a Minecraft yaw (degrees; 0 = +Z/South, increasing clockwise) to an
/// 8-way compass heading matching `compass()`'s N/S/E/W convention. The `& 7`
/// wraps negative and past-360 yaw correctly.
fn facing8(yaw: f32) -> &'static str {
    const DIRS: [&str; 8] = ["S", "SW", "W", "NW", "N", "NE", "E", "SE"];
    DIRS[(((yaw / 45.0).round() as i32) & 7) as usize]
}

/// Coarse radial motion of `to` (moving with velocity `vel`) relative to
/// `from`: "closing" if approaching `from`, "leaving" if receding, else
/// "static". Manual dot/normalize to avoid assuming `Vec3` helper methods; the
/// 0.05 blocks/tick band is a heuristic (walk ≈ 0.21/tick), not a salience score.
fn approach(from: Vec3, to: Vec3, vel: Vec3) -> &'static str {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3 { x, y, z }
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
        // Moving -x = toward `from` ⇒ closing.
        assert_eq!(approach(from, to, v(-1.0, 0.0, 0.0)), "closing");
        // Moving +x = away ⇒ leaving.
        assert_eq!(approach(from, to, v(1.0, 0.0, 0.0)), "leaving");
        // Perpendicular ⇒ no radial component ⇒ static.
        assert_eq!(approach(from, to, v(0.0, 0.0, 1.0)), "static");
        // Zero velocity ⇒ static.
        assert_eq!(approach(from, to, v(0.0, 0.0, 0.0)), "static");
        // Coincident points ⇒ static (guards the divide-by-zero).
        assert_eq!(approach(from, from, v(1.0, 0.0, 0.0)), "static");
        // Below the 0.05 band ⇒ static (heuristic dead-zone).
        assert_eq!(approach(from, to, v(-0.02, 0.0, 0.0)), "static");
    }
}
