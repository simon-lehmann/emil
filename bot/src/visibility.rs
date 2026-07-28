//! Line-of-sight: the honest-perception gate.
//!
//! Everything the model perceives (blocks, mobs, animals, items, players) must
//! pass a voxel raycast from Emil's eye — no x-ray, no through-wall targeting.
//! BLOCK vision is omnidirectional: a player scans terrain freely, and a
//! flickering cone tied to pathfinder-controlled yaw would be noise. HOSTILE
//! sight additionally passes a yaw-anchored cone at render time
//! (`observe::in_fov`, P15/D-cone) — a hostile behind the back is heard, not
//! seen. The cone applies to `hostile_mobs` ONLY: players, animals, dropped
//! items, villagers and vehicles are still rendered omnidirectionally — a
//! KNOWN open leak (re-review 2026-07-27; extending the cone needs a
//! per-channel audio design D-cone never specified, and silently deleting
//! what is behind him without one would blind, not honest-perceive). What
//! walls hide, Emil does not know.
//!
//! Occlusion rule: a voxel blocks sight iff its collision shape is a full
//! 1×1×1 cube AND it is not see-through (glass, leaves, ice, ...). Water,
//! fences, slabs, torches etc. have non-full collision and never occlude.
//! An UNLOADED chunk occludes: unknown terrain is not transparent terrain.

use azalea::BlockPos;
use azalea::Vec3;
use azalea::physics::collision::BlockWithShape;
use azalea::registry::builtin::BlockKind;
use azalea::world::World;

/// Eye height of a standing player (vanilla 1.62 over feet).
pub const EYE_HEIGHT: f64 = 1.62;

/// Emil's eye position given his feet position.
pub fn eye(feet: Vec3) -> Vec3 {
    feet.up(EYE_HEIGHT)
}

/// Is this block one of the six touching the player's own body — the walls,
/// floor and ceiling of the cell he is standing in?
///
/// THE LOS GATE DOES NOT APPLY TO THESE. Sight-testing a block you are already
/// touching is a category error: there is nothing that could be between you
/// and a block whose face you share, and a ray from the eye to its centre can
/// still fail when the eye is itself buried inside a solid cell. Entombed in a
/// deepslate pocket at (67,-58,6) — the observation's own `focus` line reading
/// `Deepslate (66,-57,6) 1.0m` — `hit` on all four surrounding blocks came back
/// `no_target: "not in sight"`, so the six blocks forming his prison were the
/// exact six he was forbidden to touch (live 2026-07-28). Vanilla lets a buried
/// player mine straight out; the harness must not be stricter than the game.
///
/// Deliberately face-adjacency only, from the feet cell and the head cell. This
/// cannot re-open x-ray mining: you cannot see through a block you are inside.
pub fn touching(feet: Vec3, target: BlockPos) -> bool {
    let f = feet.to_block_pos_floor();
    for body in [f, BlockPos::new(f.x, f.y + 1, f.z)] {
        let (dx, dy, dz) =
            ((target.x - body.x).abs(), (target.y - body.y).abs(), (target.z - body.z).abs());
        if dx + dy + dz <= 1 {
            return true;
        }
    }
    false
}

/// Full-cube blocks the eye can nevertheless see through. Matched on the
/// `BlockKind` debug name so one substring covers whole families (16 stained
/// glass colors, all leaf types, ...). Only consulted for collision-full
/// states, so the string render is off the hot path.
fn see_through(kind: BlockKind) -> bool {
    let name = format!("{kind:?}");
    ["Glass", "Leaves", "Ice", "Slime", "Honey", "Barrier", "Spawner"]
        .iter()
        .any(|t| name.contains(t))
}

/// Does this block state block sight?
fn occludes(state: azalea::block::BlockState) -> bool {
    if state.is_air() || !state.is_collision_shape_full() {
        return false;
    }
    !see_through(state.as_block_kind())
}

/// Why a [`walk_voxels`] traversal ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkEnd {
    /// The next boundary crossing lies past `t_max`.
    OutOfRange,
    /// The visitor returned `false`.
    Stopped,
    /// The step backstop tripped (degenerate direction).
    StepCap,
}

/// Amanatides–Woo voxel traversal — THE one ray implementation in the tree.
/// The sight gate and the ping both drive their rays through it (P10), so
/// there can never be a second idea of which voxels a ray crosses.
///
/// Walks from `from` along `dir`, visiting every voxel after the start voxel
/// in crossing order with its entry parameter `t` (in units of `dir`'s
/// length — pass a unit vector to get metres). The start voxel itself is never
/// visited: the eye may sit in a non-full block.
pub fn walk_voxels(
    from: Vec3,
    dir: Vec3,
    t_max: f64,
    max_steps: usize,
    visit: &mut impl FnMut(BlockPos, f64) -> bool,
) -> WalkEnd {
    let start = from.to_block_pos_floor();
    let (mut x, mut y, mut z) = (start.x, start.y, start.z);
    let step = |v: f64| if v > 0.0 { 1i32 } else { -1i32 };
    let (sx, sy, sz) = (step(dir.x), step(dir.y), step(dir.z));
    // Parametric t to the first boundary crossing per axis, and per-voxel delta.
    let bound = |p: f64, d: f64| -> f64 {
        if d == 0.0 {
            return f64::INFINITY;
        }
        let frac = p - p.floor();
        let dist = if d > 0.0 { 1.0 - frac } else { frac };
        dist / d.abs()
    };
    let (mut tx, mut ty, mut tz) = (bound(from.x, dir.x), bound(from.y, dir.y), bound(from.z, dir.z));
    let inf = f64::INFINITY;
    let (dtx, dty, dtz) = (
        if dir.x == 0.0 { inf } else { 1.0 / dir.x.abs() },
        if dir.y == 0.0 { inf } else { 1.0 / dir.y.abs() },
        if dir.z == 0.0 { inf } else { 1.0 / dir.z.abs() },
    );
    for _ in 0..max_steps {
        // Advance to the next voxel along the smallest t.
        let t = if tx <= ty && tx <= tz {
            let t = tx;
            if t > t_max {
                return WalkEnd::OutOfRange;
            }
            x += sx;
            tx += dtx;
            t
        } else if ty <= tz {
            let t = ty;
            if t > t_max {
                return WalkEnd::OutOfRange;
            }
            y += sy;
            ty += dty;
            t
        } else {
            let t = tz;
            if t > t_max {
                return WalkEnd::OutOfRange;
            }
            z += sz;
            tz += dtz;
            t
        };
        if !visit(BlockPos::new(x, y, z), t) {
            return WalkEnd::Stopped;
        }
    }
    WalkEnd::StepCap
}

/// Sight ray from `from` to `to`. Returns true when no voxel strictly between
/// the endpoints' voxels occludes (per the closure). The start and end voxels
/// themselves are never tested: the eye may sit in a non-full block, and a
/// target block obviously occupies its own voxel.
pub fn ray_clear_with(mut occ: impl FnMut(BlockPos) -> bool, from: Vec3, to: Vec3) -> bool {
    let d = to - from;
    let len = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
    if len < 1e-9 {
        return true;
    }
    let end = to.to_block_pos_floor();
    let mut verdict: Option<bool> = None;
    // `dir` is the full segment, so t is parametric with t_max = 1.0 at `to`.
    // Worst case (64 m player range) is ~200 voxels; 512 is a hard backstop.
    let ended = walk_voxels(from, d, 1.0, 512, &mut |bp, _t| {
        if bp == end {
            verdict = Some(true);
            return false;
        }
        if occ(bp) {
            verdict = Some(false);
            return false;
        }
        true
    });
    // Running out of range before meeting the end voxel is clear (endpoint
    // rounding); exhausting the step backstop is not.
    verdict.unwrap_or(ended == WalkEnd::OutOfRange)
}

/// Ray test against the live world. Unloaded chunks occlude.
fn ray_clear(world: &World, from: Vec3, to: Vec3) -> bool {
    ray_clear_with(
        |bp| world.get_block_state(bp).map_or(true, occludes),
        from,
        to,
    )
}

/// First voxel that blocks sight along `from → to`, or `None` when the ray
/// runs clear. Distinguishes "hit something at X" from "open that way" — the
/// horizon scan's primitive. Same occlusion rule as every other sight test
/// (unloaded chunks occlude), so it can never see farther than the eye could.
pub fn first_occluder(world: &World, from: Vec3, to: Vec3) -> Option<BlockPos> {
    let mut hit = None;
    ray_clear_with(
        |bp| {
            let occ = world.get_block_state(bp).map_or(true, occludes);
            if occ && hit.is_none() {
                hit = Some(bp);
            }
            occ
        },
        from,
        to,
    );
    hit
}

/// Can the eye see this block? Casts to the center, then to a point pulled
/// 0.499 toward the eye along the dominant axis (the face we'd be looking at),
/// so a block exposed only on one face still registers.
///
/// Generic over the occlusion predicate so the *one* sight rule can be reused
/// against a fake world in tests and against the live `World` in the bot —
/// there must never be a second implementation of "can Emil see this"
/// (OBSERVATION_OVERHAUL.md §2, "one source of truth").
pub fn sees_block_with(mut occ: impl FnMut(BlockPos) -> bool, eye: Vec3, target: BlockPos) -> bool {
    let center = target.center();
    if ray_clear_with(&mut occ, eye, center) {
        return true;
    }
    let d = eye - center;
    let (ax, ay, az) = (d.x.abs(), d.y.abs(), d.z.abs());
    let face = if ax >= ay && ax >= az {
        Vec3::new(center.x + 0.499 * d.x.signum(), center.y, center.z)
    } else if ay >= az {
        Vec3::new(center.x, center.y + 0.499 * d.y.signum(), center.z)
    } else {
        Vec3::new(center.x, center.y, center.z + 0.499 * d.z.signum())
    };
    if ray_clear_with(&mut occ, eye, face) {
        return true;
    }
    // Grazing terrain: from eye height, the visible face of the ground you are
    // walking across is its TOP, but the dominant axis to a cell six blocks
    // away is horizontal, and that side face is buried in its neighbour. Test
    // the top face whenever the eye is above the block — without this a player
    // standing on a flat plain perceives nothing but his own feet, which is how
    // the first render of the surface map came out ~90% `?`.
    //
    // Mirrored downward (P3): with the eye BELOW the block — ore in a cave
    // ceiling — the visible face is its BOTTOM, and the same horizontal
    // dominant axis buries the side face in the neighbouring ceiling stone.
    //
    // Neither direction can x-ray anything: a buried block's top face is still
    // covered by whatever sits on it and its bottom face by whatever hangs
    // under it, and that cover is what the ray hits.
    if d.y == 0.0 {
        return false;
    }
    ray_clear_with(&mut occ, eye, Vec3::new(center.x, center.y + 0.499 * d.y.signum(), center.z))
}

/// Does this block state block sight? Public so a `WorldView` adapter over the
/// live world can answer `occludes_at` with the same rule.
pub fn state_occludes(state: azalea::block::BlockState) -> bool {
    occludes(state)
}

/// Can the eye see this block, in the live world? Thin wrapper over
/// [`sees_block_with`].
pub fn sees_block(world: &World, eye: Vec3, target: BlockPos) -> bool {
    sees_block_with(
        |bp| world.get_block_state(bp).map_or(true, occludes),
        eye,
        target,
    )
}

/// Can the eye see an entity standing at `feet`? Tests torso height then feet,
/// which covers tall and short mobs without per-kind hitboxes.
pub fn sees_entity(world: &World, eye: Vec3, feet: Vec3) -> bool {
    ray_clear(world, eye, feet.up(0.9)) || ray_clear(world, eye, feet.up(0.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall_at_x(wx: i32) -> impl FnMut(BlockPos) -> bool {
        move |bp: BlockPos| bp.x == wx
    }

    /// The six blocks forming the cell he stands in are always addressable.
    /// Sealed at (67,-58,6) on 2026-07-28, every one of them answered "not in
    /// sight" and he could not dig out of a pocket vanilla would have let him
    /// dig out of.
    #[test]
    fn the_blocks_touching_him_never_need_line_of_sight() {
        let feet = Vec3::new(67.5, -58.0, 6.5);
        let f = BlockPos::new(67, -58, 6);
        let head = BlockPos::new(67, -57, 6);
        // The cell he occupies, and its floor/ceiling/walls.
        for t in [
            f,
            head,
            BlockPos::new(67, -59, 6),
            BlockPos::new(66, -58, 6),
            BlockPos::new(68, -58, 6),
            BlockPos::new(67, -58, 5),
            BlockPos::new(67, -58, 7),
            BlockPos::new(66, -57, 6),
            BlockPos::new(67, -56, 6),
        ] {
            assert!(touching(feet, t), "{t:?} touches his body and must be addressable");
        }
        // Two blocks out is NOT touching — that still has to earn its sightline,
        // or the exemption becomes x-ray mining.
        for t in [
            BlockPos::new(65, -58, 6),
            BlockPos::new(67, -60, 6),
            BlockPos::new(67, -55, 6),
            BlockPos::new(66, -57, 5),
        ] {
            assert!(!touching(feet, t), "{t:?} is beyond arm's length");
        }
    }

    #[test]
    fn clear_ray_passes() {
        assert!(ray_clear_with(|_| false, Vec3::new(0.5, 1.6, 0.5), Vec3::new(10.5, 1.5, 4.5)));
    }

    #[test]
    fn wall_blocks() {
        assert!(!ray_clear_with(wall_at_x(5), Vec3::new(0.5, 1.6, 0.5), Vec3::new(10.5, 1.6, 0.5)));
    }

    #[test]
    fn target_voxel_itself_never_blocks() {
        // Occluder only at the endpoint's own voxel — must still be visible.
        assert!(ray_clear_with(
            |bp| bp == BlockPos::new(10, 1, 0),
            Vec3::new(0.5, 1.6, 0.5),
            BlockPos::new(10, 1, 0).center(),
        ));
    }

    #[test]
    fn start_voxel_never_blocks() {
        assert!(ray_clear_with(
            |bp| bp == BlockPos::new(0, 1, 0),
            Vec3::new(0.5, 1.6, 0.5),
            Vec3::new(6.5, 1.6, 0.5),
        ));
    }

    #[test]
    fn vertical_ray_terminates() {
        assert!(ray_clear_with(|_| false, Vec3::new(0.5, 1.6, 0.5), Vec3::new(0.5, 60.0, 0.5)));
        assert!(!ray_clear_with(
            |bp| bp.y == 30,
            Vec3::new(0.5, 1.6, 0.5),
            Vec3::new(0.5, 60.0, 0.5),
        ));
    }

    #[test]
    fn diagonal_wall_blocks() {
        // Solid plane x=3 with no holes; diagonal ray must be caught crossing it.
        assert!(!ray_clear_with(wall_at_x(3), Vec3::new(0.5, 1.6, 0.5), Vec3::new(7.3, 4.2, 6.8)));
    }

    /// P3: a block in a solid ceiling plane, eye below it a few blocks away
    /// horizontally. Center and side-face rays die in the neighbouring ceiling
    /// voxels; only the bottom-face graze — the face a player in the cave is
    /// actually looking at — reaches it, exactly mirroring the top-face case
    /// for ground seen from above.
    #[test]
    fn bottom_face_grazing_mirrors_the_top_face_case() {
        let target = BlockPos::new(5, 67, 0);
        let ceiling = move |bp: BlockPos| bp.y == 67 && bp != target;
        let eye = Vec3::new(0.5, 65.62, 0.5);
        assert!(
            sees_block_with(ceiling, eye, target),
            "a ceiling block's bottom face is visible from below"
        );
        // The unmirrored halves still hold: the same geometry flipped (floor
        // plane seen from above) was already visible via the top-face graze.
        let floor_target = BlockPos::new(5, 63, 0);
        let floor = move |bp: BlockPos| bp.y == 63 && bp != floor_target;
        assert!(sees_block_with(floor, eye, floor_target));
    }
}
