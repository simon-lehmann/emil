//! The ping: an on-demand sonar sweep of the surroundings.
//!
//! Emil casts rays outward in every direction. Each ray travels until it meets
//! something solid, and reports **that surface** — plus every non-solid block it
//! passed through on the way (leaves, water, glass, tall grass), because those
//! are things a ray genuinely reaches.
//!
//! ## Why this and not the perception layers
//!
//! The layers it replaces were quietly cheating. `underfoot` reported up to ten
//! blocks of buried composition BY NAME — "Dirt ×3, Stone ×6" — which is x-ray
//! vision through solid ground, and it is the reason Emil never had to work out
//! where stone comes from. He is an LLM: that dirt sits over stone is in his
//! pretraining, from every wiki and tutorial ever written. Handing him the
//! answer both cheats and teaches him to wait for the harness to state facts he
//! already knows.
//!
//! A ping cannot do that. It only ever returns what a surface shows you, so
//! "what is under this dirt" stays unanswerable until he digs — exactly as in
//! the game. The honesty is structural, not a rule someone has to remember.
//!
//! ## What it costs
//!
//! Rays terminate at the first solid, so in a cave or a forest almost every ray
//! dies within a few blocks and the sweep is cheap. Only sky-facing rays run to
//! full length. That makes the worst case (standing in the open, radius 100) the
//! rare one, and it is still bounded by `rays × radius` voxel steps.
//!
//! Angular resolution is fixed, so a distant sweep is SPARSE — at 100 blocks
//! adjacent rays are several blocks apart and small things fall between them.
//! That is a faithful property of sonar rather than a defect to engineer away: a
//! distant thing gives a weaker return, and Emil has to go closer to be sure.

use azalea::registry::builtin::BlockKind;
use azalea::{BlockPos, Vec3};

use crate::percept::WorldView;

/// Hard ceiling on how far a ping reaches, in blocks.
pub const MAX_RADIUS: f64 = 100.0;
/// Default when the call names no radius — comfortably past the 32 m the
/// passive observation covers, without paying for the full sweep.
pub const DEFAULT_RADIUS: f64 = 48.0;
/// Directions sampled per sweep. Fixed, so cost scales with radius alone.
///
/// ~2k rays over a sphere puts neighbours ~4.5° apart: under 3 blocks at 32 m,
/// ~8 at 100 m. Enough to find a tree line or a cliff face, deliberately not
/// enough to guarantee spotting one loose ore at maximum range.
pub const RAYS: usize = 2048;

/// One thing a ray came back with.
#[derive(Debug, Clone, PartialEq)]
pub struct PingHit {
    pub pos: BlockPos,
    pub kind: BlockKind,
    pub dist: f64,
    /// `true` = the ray STOPPED here: this is a surface, and nothing behind it
    /// was seen. `false` = the ray passed through (leaves, water, glass) and
    /// carried on, so this block is reported *and* whatever is beyond it may be
    /// too.
    pub surface: bool,
}

/// Sweep the surroundings from `eye`, out to `radius`.
///
/// Pure over a [`WorldView`], so the whole thing is testable against a fake
/// world. Returns one entry per distinct block reached, nearest first.
///
/// Unloaded chunks stop a ray exactly like stone does: unknown terrain is not
/// transparent terrain, and a ping must never report through it.
pub fn ping<W: WorldView + ?Sized>(world: &W, eye: Vec3, radius: f64) -> Vec<PingHit> {
    let radius = radius.clamp(1.0, MAX_RADIUS);
    // Nearest-wins per voxel: many rays converge on the same block, and the
    // shortest one carries the honest distance. A surface hit also beats a
    // pass-through for the same voxel (a ray that grazed a leaf corner should
    // not downgrade a ray that stopped on it).
    let mut found: std::collections::HashMap<BlockPos, PingHit> = std::collections::HashMap::new();
    for dir in directions(RAYS) {
        march(world, eye, dir, radius, &mut |hit: PingHit| {
            found
                .entry(hit.pos)
                .and_modify(|e| {
                    if hit.surface && !e.surface || hit.dist < e.dist {
                        *e = hit.clone();
                    }
                })
                .or_insert(hit);
        });
    }
    let mut out: Vec<PingHit> = found.into_values().collect();
    out.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    out
}

/// Evenly spread unit directions over the sphere (Fibonacci lattice).
///
/// Even spacing matters: the naive lat/long nest bunches rays at the poles, so a
/// sweep would resolve straight up and straight down far better than the horizon
/// — which is the one band that matters most.
fn directions(n: usize) -> impl Iterator<Item = Vec3> {
    // Golden angle: successive points land maximally out of phase.
    let ga = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..n).map(move |i| {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / (n as f64);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let th = ga * i as f64;
        Vec3::new(th.cos() * r, y, th.sin() * r)
    })
}

/// Walk one ray voxel by voxel, reporting what it meets, until it is stopped or
/// runs out of range.
///
/// Amanatides–Woo DDA, the same traversal the sight gate uses — there must not
/// be a second idea in this process of which voxels a ray crosses.
fn march<W: WorldView + ?Sized>(
    world: &W,
    eye: Vec3,
    dir: Vec3,
    radius: f64,
    emit: &mut impl FnMut(PingHit),
) {
    let (mut x, mut y, mut z) = (
        eye.x.floor() as i32,
        eye.y.floor() as i32,
        eye.z.floor() as i32,
    );
    let step = |v: f64| if v > 0.0 { 1i32 } else { -1i32 };
    let (sx, sy, sz) = (step(dir.x), step(dir.y), step(dir.z));
    let bound = |p: f64, d: f64| -> f64 {
        if d == 0.0 {
            return f64::INFINITY;
        }
        let frac = p - p.floor();
        let dist = if d > 0.0 { 1.0 - frac } else { frac };
        dist / d.abs()
    };
    let (mut tx, mut ty, mut tz) = (bound(eye.x, dir.x), bound(eye.y, dir.y), bound(eye.z, dir.z));
    let inf = f64::INFINITY;
    let (dtx, dty, dtz) = (
        if dir.x == 0.0 { inf } else { 1.0 / dir.x.abs() },
        if dir.y == 0.0 { inf } else { 1.0 / dir.y.abs() },
        if dir.z == 0.0 { inf } else { 1.0 / dir.z.abs() },
    );
    // `t` is distance along a unit direction, so it is metres directly. The step
    // cap is a backstop against a degenerate direction, never the real bound.
    let cap = (radius * 3.0) as usize + 8;
    for _ in 0..cap {
        let t = if tx <= ty && tx <= tz {
            x += sx;
            let t = tx;
            tx += dtx;
            t
        } else if ty <= tz {
            y += sy;
            let t = ty;
            ty += dty;
            t
        } else {
            z += sz;
            let t = tz;
            tz += dtz;
            t
        };
        if t > radius {
            return;
        }
        let pos = BlockPos::new(x, y, z);
        let Some(kind) = world.kind_at(pos) else {
            // Unloaded: unknown terrain stops the ray and reports nothing.
            return;
        };
        if kind == BlockKind::Air || kind == BlockKind::CaveAir || kind == BlockKind::VoidAir {
            continue;
        }
        let solid = world.occludes_at(pos);
        emit(PingHit { pos, kind, dist: t, surface: solid });
        if solid {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::percept::fake::FakeWorld;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3::new(x, y, z)
    }

    /// The property the whole design rests on: a ping reports SURFACES, and
    /// learns nothing about what is behind one. This is what makes it honest
    /// where `underfoot` was not — buried stone stays unknown until he digs.
    #[test]
    fn a_ping_never_reports_through_solid_ground() {
        let mut w = FakeWorld::new();
        w.ground(63, 12, BlockKind::GrassBlock);
        for y in 55..63 {
            w.ground(y, 12, BlockKind::Stone);
        }
        // Ore buried two layers down, directly below.
        w.set(BlockPos::new(0, 61, 0), BlockKind::IronOre);

        let hits = ping(&w, v(0.5, 64.6, 0.5), 32.0);
        assert!(!hits.is_empty(), "standing on ground, something must return");
        assert!(
            hits.iter().all(|h| h.kind != BlockKind::IronOre),
            "buried ore must NOT come back — that is the x-ray this replaces"
        );
        assert!(
            hits.iter().all(|h| h.kind != BlockKind::Stone),
            "stone under the turf is behind a surface and must stay unknown"
        );
        // The turf itself is a surface and does come back.
        assert!(hits.iter().any(|h| h.kind == BlockKind::GrassBlock));
    }

    /// Exposed things DO come back — the ping is not blind, it is bounded.
    #[test]
    fn an_exposed_face_returns() {
        let mut w = FakeWorld::new();
        w.ground(63, 12, BlockKind::GrassBlock);
        // Ore sitting out in the open, a few blocks away.
        w.set(BlockPos::new(5, 64, 0), BlockKind::IronOre);
        let hits = ping(&w, v(0.5, 64.6, 0.5), 32.0);
        let ore = hits.iter().find(|h| h.kind == BlockKind::IronOre).expect("exposed ore returns");
        assert!(ore.surface, "a solid block is a surface hit");
        assert!((ore.dist - 4.5).abs() < 1.5, "distance is roughly right: {}", ore.dist);
    }

    /// Non-solid blocks pass the ping AND report themselves — the user-facing
    /// half of "leaves should let it through but still come back".
    #[test]
    fn leaves_report_themselves_and_let_the_ping_past() {
        let mut w = FakeWorld::new();
        w.ground(63, 12, BlockKind::GrassBlock);
        // A leaf screen, with a log behind it on the same line.
        for y in 64..67 {
            for z in -2..=2 {
                w.set(BlockPos::new(4, y, z), BlockKind::OakLeaves);
            }
        }
        w.set(BlockPos::new(7, 65, 0), BlockKind::OakLog);

        let hits = ping(&w, v(0.5, 64.6, 0.5), 32.0);
        let leaf = hits
            .iter()
            .find(|h| h.kind == BlockKind::OakLeaves)
            .expect("the leaves themselves return");
        assert!(!leaf.surface, "leaves are passed through, not a surface");
        assert!(
            hits.iter().any(|h| h.kind == BlockKind::OakLog),
            "the log behind the leaves is reached: {:?}",
            hits.iter().map(|h| h.kind).collect::<Vec<_>>()
        );
    }

    /// Range is a real bound, and the caller cannot exceed the ceiling.
    #[test]
    fn radius_bounds_the_sweep_and_is_clamped() {
        let mut w = FakeWorld::new();
        w.ground(63, 120, BlockKind::GrassBlock);
        w.set(BlockPos::new(40, 64, 0), BlockKind::IronOre);

        let near = ping(&w, v(0.5, 64.6, 0.5), 16.0);
        assert!(near.iter().all(|h| h.dist <= 16.0), "nothing beyond the radius");
        assert!(near.iter().all(|h| h.kind != BlockKind::IronOre), "40m away, not at r=16");

        // Reach is tested with a WALL, not the single ore: at 40 blocks the
        // rays are ~3 blocks apart, so whether one loose block falls between
        // them is luck. That sparsity is the design (see the module docs) —
        // asserting a lone ore at range would be asserting a guarantee the
        // ping deliberately does not make.
        let mut w2 = FakeWorld::new();
        w2.ground(63, 120, BlockKind::GrassBlock);
        for y in 64..70 {
            for z in -10..=10 {
                w2.set(BlockPos::new(40, y, z), BlockKind::Stone);
            }
        }
        let far = ping(&w2, v(0.5, 64.6, 0.5), 64.0);
        assert!(
            far.iter().any(|h| h.kind == BlockKind::Stone && h.dist > 30.0),
            "a wall 40 blocks out is reached at r=64"
        );
        assert!(
            ping(&w2, v(0.5, 64.6, 0.5), 16.0)
                .iter()
                .all(|h| h.kind != BlockKind::Stone),
            "…and not at r=16"
        );

        // Over the ceiling clamps rather than refusing.
        let huge = ping(&w, v(0.5, 64.6, 0.5), 10_000.0);
        assert!(huge.iter().all(|h| h.dist <= MAX_RADIUS));
    }

    /// Unloaded terrain stops a ray, exactly like stone. A ping must never
    /// report across a chunk we do not have.
    #[test]
    fn unloaded_terrain_stops_a_ray() {
        // FakeWorld returns None outside what was set, which IS the unloaded
        // case — so a sweep in an empty world comes back with nothing at all.
        let w = FakeWorld::new();
        assert!(ping(&w, v(0.5, 64.6, 0.5), 32.0).is_empty());
    }

    /// Directions must be spread evenly, or the sweep resolves the poles far
    /// better than the horizon — the one band that matters most.
    #[test]
    fn directions_cover_the_sphere_evenly() {
        let dirs: Vec<Vec3> = directions(RAYS).collect();
        assert_eq!(dirs.len(), RAYS);
        for d in &dirs {
            let len = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
            assert!((len - 1.0).abs() < 1e-9, "not a unit vector: {len}");
        }
        // On a sphere, equal slices of `y` are equal slices of AREA, so an even
        // sampling puts the same number of rays in each — including the band
        // around the zenith. That is the property the lat/long nest fails, and
        // it is the one that matters: the horizon must resolve as well as
        // straight up.
        const BANDS: usize = 16;
        let mut counts = [0usize; BANDS];
        for d in &dirs {
            let b = (((d.y + 1.0) / 2.0) * BANDS as f64) as usize;
            counts[b.min(BANDS - 1)] += 1;
        }
        let mean = RAYS as f64 / BANDS as f64;
        for (i, c) in counts.iter().enumerate() {
            let off = (*c as f64 - mean).abs() / mean;
            assert!(off < 0.10, "band {i} holds {c} rays, mean {mean} — not even");
        }
    }
}

#[cfg(test)]
mod perf {
    use super::*;
    use crate::percept::fake::FakeWorld;

    /// The ping runs on the 20 Hz tick thread, so its worst case is a real
    /// budget. Worst case is standing in the OPEN at max radius: nothing stops
    /// the sky-facing rays, so they all run the full length. In terrain almost
    /// every ray dies within a few blocks and this is far cheaper.
    #[test]
    fn worst_case_sweep_is_affordable() {
        let mut w = FakeWorld::new();
        w.ground(63, 110, BlockKind::GrassBlock);
        let t = std::time::Instant::now();
        let hits = ping(&w, Vec3::new(0.5, 64.6, 0.5), MAX_RADIUS);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        println!("ping r={MAX_RADIUS} in the open: {} hits in {ms:.1}ms", hits.len());
        // A tick is 50ms. This is on-demand, not per-tick, so a sizeable slice
        // of one tick is acceptable — but it must not blow the frame budget.
        assert!(ms < 50.0, "worst-case ping took {ms:.1}ms — too slow for the tick thread");
    }
}
