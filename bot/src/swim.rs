//! Getting his head back into air — the drowning escape route.
//!
//! "Swim up" is not a plan. The three ways it fails, all of them seen live:
//!
//! 1. **The ceiling.** Straight up from a submerged Emil is very often not the
//!    surface — an overhang, an ice sheet, the roof of a flooded cave, or the
//!    lip of the hole he just dug himself into. Holding jump against a solid
//!    block burns the whole breath and moves him nowhere.
//! 2. **The current.** Flowing water pushes (azalea implements the vanilla
//!    fluid push, `update_in_water_state_and_do_fluid_pushing`), so a heading
//!    chosen once is wrong a second later. The escape has to be re-aimed
//!    continuously, which is what the reflex's replan cadence is for.
//! 3. **The pathfinder can't do it.** azalea's A* only ever stands on solid
//!    ground: `is_standable` requires a solid block below the feet, and there
//!    is no vertical swim move in its move set. It can wade along a seabed; it
//!    cannot ascend through open water. `start_goto` is not a drowning escape,
//!    and no flag makes it one.
//!
//! So the search lives here: a small uniform-cost search over *feet cells*,
//! through water, for the nearest cell where his head would be in air. Up is
//! cheaper than sideways and sideways than down, so in the ordinary case (open
//! water above him) it finds the surface almost immediately, and only fans out
//! sideways when it has to — which is exactly the overhang case.
//!
//! Generic over [`WorldView`], so the whole thing is testable against a
//! hand-built world (see the tests) with no Minecraft server in the loop.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use azalea::BlockPos;
use azalea::registry::builtin::BlockKind;

use crate::percept::WorldView;

/// How far the search looks sideways from where he is now.
pub const REACH_H: i32 = 20;
/// How far up. A breath is 15 s and he ascends a few blocks a second, so
/// there is no point pathing to air he cannot reach before he drowns.
pub const REACH_UP: i32 = 24;
/// How far down. Going down to come up elsewhere is a real escape (under a
/// ledge), but a deep one is a suicide.
pub const REACH_DOWN: i32 = 6;

/// Node budget. Bounds the cost of a replan; the search runs at a few hertz
/// while he is drowning, on the 20 Hz tick thread.
pub const NODE_CAP: usize = 4000;

/// Move costs. Up is the cheapest direction because it is the one that ends
/// the emergency; down is expensive because it usually makes things worse.
const COST_UP: u32 = 2;
const COST_FLAT: u32 = 3;
const COST_DOWN: u32 = 6;

/// A block his head can breathe in.
pub fn breathable(kind: BlockKind) -> bool {
    matches!(kind, BlockKind::Air | BlockKind::CaveAir | BlockKind::VoidAir)
}

/// A block he can swim through. Kelp and seagrass are water — a kelp forest
/// must not read as a wall, or an ocean escape thinks it is sealed in.
pub fn swimmable(kind: BlockKind) -> bool {
    matches!(
        kind,
        BlockKind::Water
            | BlockKind::BubbleColumn
            | BlockKind::Kelp
            | BlockKind::KelpPlant
            | BlockKind::Seagrass
            | BlockKind::TallSeagrass
    )
}

/// A block his body can be inside. Deliberately a short allow-list rather than
/// "not solid": a wrong `true` here routes him into a wall while he suffocates,
/// and every block worth escaping through is water or air.
fn passable(kind: BlockKind) -> bool {
    breathable(kind) || swimmable(kind)
}

/// Can his body stand/float with its feet in this cell? He is two blocks tall,
/// so the cell above has to be clear as well. An unloaded chunk answers `None`
/// from [`WorldView::kind_at`] and is NOT a route — unknown terrain is not air.
fn occupiable<W: WorldView + ?Sized>(world: &W, feet: BlockPos) -> bool {
    let clear = |bp: BlockPos| world.kind_at(bp).is_some_and(passable);
    clear(feet) && clear(feet.up(1))
}

/// Where the escape is headed and how it gets there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Escape {
    /// Feet cells to swim through in order, starting with the first cell to
    /// leave for. Never empty.
    pub route: Vec<BlockPos>,
    /// `true` when the last cell puts his head in air. `false` means the
    /// search found no reachable air at all and this is the best it could do —
    /// the shallowest place it could get to.
    pub to_air: bool,
}

impl Escape {
    /// Where he is trying to end up.
    pub fn target(&self) -> BlockPos {
        *self.route.last().expect("route is never empty")
    }
}

/// One drowning escape in flight, owned by the tick thread.
#[derive(Debug)]
pub struct SwimRun {
    /// Feet cells still to swim through, nearest first. Empty means "replan"
    /// (or, if the last plan was `trapped`, "nowhere left to go").
    pub route: Vec<BlockPos>,
    /// Where the current route ends, kept after `route` drains so the report
    /// can name it.
    pub target: Option<BlockPos>,
    /// Did the last plan reach actual air?
    pub trapped: bool,
    /// When the current route was computed (replan cadence).
    pub planned: std::time::Instant,
    /// When the escape started — the runaway cap, and the report's duration.
    pub started: std::time::Instant,
    /// Set once the "nothing reachable" line has been sent, so it is said once
    /// per escape instead of at 2.5 Hz.
    pub reported_trapped: bool,
}

impl SwimRun {
    pub fn new() -> Self {
        let now = std::time::Instant::now();
        Self {
            route: Vec::new(),
            target: None,
            trapped: false,
            planned: now - std::time::Duration::from_secs(1),
            started: now,
            reported_trapped: false,
        }
    }

    /// Adopt a fresh plan.
    pub fn install(&mut self, plan: Option<Escape>) {
        self.planned = std::time::Instant::now();
        match plan {
            Some(e) => {
                self.target = Some(e.target());
                self.trapped = !e.to_air;
                self.route = e.route;
            }
            None => {
                self.target = None;
                self.trapped = true;
                self.route.clear();
            }
        }
    }

    /// Drop every waypoint up to and including the cell he is standing in.
    pub fn advance(&mut self, feet: BlockPos) {
        if let Some(i) = self.route.iter().rposition(|&c| c == feet) {
            self.route.drain(..=i);
        }
    }
}

/// Search for the nearest cell where his head is out of the water.
///
/// `feet` is the block cell his feet are in. Returns `None` only when he
/// cannot move at all — sealed in place, or the surrounding chunks are not
/// loaded.
pub fn escape<W: WorldView + ?Sized>(world: &W, feet: BlockPos) -> Option<Escape> {
    // cell -> (cost so far, the cell we came from)
    let mut seen: HashMap<BlockPos, (u32, BlockPos)> = HashMap::new();
    // `BlockPos` is not `Ord`, so the heap carries its coordinate key and the
    // cell is rebuilt on the way out. The key is also the tie-break, which is
    // what makes a replan deterministic: the search runs several times a
    // second, and a target that flaps is a bot swimming in place.
    type HeapEntry = Reverse<(u32, (i32, i32, i32))>;
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();
    seen.insert(feet, (0, feet));
    heap.push(Reverse((0, key(feet))));

    // Already breathing (he surfaced between the plan and now): the route is
    // where he stands. The caller drops reached waypoints, so this reads as
    // "nothing left to swim".
    if world.kind_at(feet.up(1)).is_some_and(breathable) {
        return Some(Escape { route: vec![feet], to_air: true });
    }

    // Best-effort fallback for the sealed case: the highest cell reached, then
    // the cheapest one to get to.
    let mut shallowest: Option<(i32, u32, BlockPos)> = None;
    let mut nodes = 0usize;

    while let Some(Reverse((cost, k))) = heap.pop() {
        let cell = BlockPos::new(k.0, k.1, k.2);
        // Stale heap entry from a cheaper route found later.
        if seen.get(&cell).is_some_and(|&(c, _)| c < cost) {
            continue;
        }
        nodes += 1;
        if nodes > NODE_CAP {
            break;
        }
        for (step, dir_cost) in neighbors(cell) {
            if !in_reach(feet, step) {
                continue;
            }
            let next_cost = cost + dir_cost;
            match seen.get(&step) {
                Some(&(c, _)) if c <= next_cost => continue,
                _ => {}
            }
            if !occupiable(world, step) {
                continue;
            }
            // `occupiable` already proved both cells are loaded and passable.
            let Some(head) = world.kind_at(step.up(1)) else { continue };
            seen.insert(step, (next_cost, cell));
            if breathable(head) {
                return Some(Escape { route: trace(&seen, feet, step), to_air: true });
            }
            // Only water carries him onward. (A cell that is neither water nor
            // air can't be reached at all — `occupiable` already refused it.)
            if !world.kind_at(step).is_some_and(swimmable) {
                continue;
            }
            // Shallowest-then-cheapest: the fallback target when there is no
            // air to swim to.
            let better = match shallowest {
                None => true,
                Some((y, c, _)) => step.y > y || (step.y == y && next_cost < c),
            };
            if better {
                shallowest = Some((step.y, next_cost, step));
            }
            heap.push(Reverse((next_cost, key(step))));
        }
    }

    let (_, _, best) = shallowest?;
    Some(Escape { route: trace(&seen, feet, best), to_air: false })
}

/// The six face neighbours with their step cost.
fn neighbors(c: BlockPos) -> [(BlockPos, u32); 6] {
    [
        (c.up(1), COST_UP),
        (BlockPos::new(c.x + 1, c.y, c.z), COST_FLAT),
        (BlockPos::new(c.x - 1, c.y, c.z), COST_FLAT),
        (BlockPos::new(c.x, c.y, c.z + 1), COST_FLAT),
        (BlockPos::new(c.x, c.y, c.z - 1), COST_FLAT),
        (c.down(1), COST_DOWN),
    ]
}

fn in_reach(from: BlockPos, p: BlockPos) -> bool {
    (p.x - from.x).abs() <= REACH_H
        && (p.z - from.z).abs() <= REACH_H
        && p.y - from.y <= REACH_UP
        && from.y - p.y <= REACH_DOWN
}

fn key(p: BlockPos) -> (i32, i32, i32) {
    (p.x, p.y, p.z)
}

/// Walk the parent chain back to the start, then reverse it: the route never
/// includes the cell he is already in.
fn trace(seen: &HashMap<BlockPos, (u32, BlockPos)>, from: BlockPos, to: BlockPos) -> Vec<BlockPos> {
    let mut out = vec![to];
    let mut cur = to;
    while cur != from {
        let Some(&(_, parent)) = seen.get(&cur) else { break };
        if parent == from {
            break;
        }
        out.push(parent);
        cur = parent;
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::percept::fake::FakeWorld;
    use azalea::registry::builtin::BlockKind as K;

    /// A block of water from `y0..=y1` inside a solid box, open to the sky
    /// above `y1` unless the caller roofs it.
    fn pool(y0: i32, y1: i32, half: i32) -> FakeWorld {
        let mut w = FakeWorld::new();
        for x in -half..=half {
            for z in -half..=half {
                for y in y0..=y1 {
                    w.set(BlockPos::new(x, y, z), K::Water);
                }
            }
        }
        // Walls and floor, so "unset = air" can never be the escape.
        for x in -half - 1..=half + 1 {
            for z in -half - 1..=half + 1 {
                w.set(BlockPos::new(x, y0 - 1, z), K::Stone);
                for y in y0..=y1 + 2 {
                    if x.abs() > half || z.abs() > half {
                        w.set(BlockPos::new(x, y, z), K::Stone);
                    }
                }
            }
        }
        w
    }

    /// The ordinary case: open water overhead, so the route is straight up and
    /// ends the moment his head clears the surface.
    #[test]
    fn straight_up_when_the_surface_is_open() {
        let w = pool(60, 70, 3);
        let e = escape(&w, BlockPos::new(0, 61, 0)).expect("an escape");
        assert!(e.to_air, "{e:?}");
        // Head in air at y+1 ⇒ feet at 70, the top water cell.
        assert_eq!(e.target(), BlockPos::new(0, 70, 0));
        // Straight up: one cell per level, no detours.
        assert_eq!(e.route.len(), 9);
        assert!(e.route.iter().all(|c| c.x == 0 && c.z == 0), "{:?}", e.route);
    }

    /// THE CASE THAT KILLS HIM: the water is roofed over where he is, and the
    /// only air is off to one side. Swimming up is a wall; the search goes
    /// sideways first, then up.
    #[test]
    fn around_the_overhang_when_the_ceiling_is_solid() {
        let mut w = pool(60, 70, 3);
        // Roof the pool except one column at (3, z=0) — the hole in the ice.
        for x in -3..=3 {
            for z in -3..=3 {
                if !(x == 3 && z == 0) {
                    w.set(BlockPos::new(x, 71, z), K::Stone);
                }
            }
        }
        let e = escape(&w, BlockPos::new(0, 61, 0)).expect("an escape");
        assert!(e.to_air, "{e:?}");
        assert_eq!(e.target(), BlockPos::new(3, 70, 0));
        assert!(e.route.iter().all(|c| c.z == 0), "{:?}", e.route);
    }

    /// An air pocket under the roof counts: his head only has to leave the
    /// water, not the cave.
    #[test]
    fn an_air_pocket_under_the_roof_is_a_destination() {
        let mut w = pool(60, 70, 3);
        for x in -3..=3 {
            for z in -3..=3 {
                w.set(BlockPos::new(x, 71, z), K::Stone);
            }
        }
        // One cell of trapped air against the roof.
        w.set(BlockPos::new(-2, 70, 1), K::Air);
        let e = escape(&w, BlockPos::new(0, 61, 0)).expect("an escape");
        assert!(e.to_air, "{e:?}");
        // Feet in the top water cell, head in the pocket.
        assert_eq!(e.target(), BlockPos::new(-2, 69, 1));
    }

    /// Kelp is water. A kelp forest between him and the surface must not read
    /// as a wall.
    #[test]
    fn kelp_is_water_not_a_wall() {
        let mut w = pool(60, 70, 3);
        // The ONLY hole in the roof is above the kelp column, so the escape
        // has to swim through the kelp or not at all.
        for x in -3..=3 {
            for z in -3..=3 {
                if !(x == 0 && z == 0) {
                    w.set(BlockPos::new(x, 71, z), K::Stone);
                }
            }
        }
        for y in 62..=70 {
            w.set(BlockPos::new(0, y, 0), K::KelpPlant);
        }
        let e = escape(&w, BlockPos::new(0, 61, 0)).expect("an escape");
        assert!(e.to_air, "{e:?}");
        assert_eq!(e.target(), BlockPos::new(0, 70, 0));
    }

    /// Sealed in: no air anywhere in reach. The escape is the best it could do
    /// (the shallowest cell), flagged as NOT air — the reflex says so instead
    /// of pretending it is swimming to safety.
    #[test]
    fn sealed_in_reports_the_shallowest_cell_it_could_reach() {
        let mut w = pool(60, 70, 3);
        for x in -3..=3 {
            for z in -3..=3 {
                w.set(BlockPos::new(x, 71, z), K::Stone);
            }
        }
        let e = escape(&w, BlockPos::new(0, 61, 0)).expect("a best effort");
        assert!(!e.to_air, "{e:?}");
        assert_eq!(e.target().y, 69, "{:?}", e.target());
    }

    /// Entombed with no room to move at all: nothing to report.
    #[test]
    fn no_room_to_move_is_none() {
        let mut w = FakeWorld::new();
        for x in -1..=1 {
            for y in 59..=63 {
                for z in -1..=1 {
                    w.set(BlockPos::new(x, y, z), K::Stone);
                }
            }
        }
        w.set(BlockPos::new(0, 61, 0), K::Water);
        w.set(BlockPos::new(0, 62, 0), K::Water);
        assert_eq!(escape(&w, BlockPos::new(0, 61, 0)), None);
    }

    /// An unloaded chunk is not a route. Unknown terrain must never be walked
    /// into as if it were air (the same rule the sight gate follows).
    #[test]
    fn unloaded_chunks_are_not_an_escape() {
        let mut w = pool(60, 70, 3);
        for x in -3..=3 {
            for z in -3..=3 {
                w.set(BlockPos::new(x, 71, z), K::Stone);
                // Everything above the roof is unknown, not air.
                for y in 72..=76 {
                    w.unloaded.insert(BlockPos::new(x, y, z));
                }
            }
        }
        let e = escape(&w, BlockPos::new(0, 61, 0)).expect("a best effort");
        assert!(!e.to_air, "{e:?}");
    }
}
