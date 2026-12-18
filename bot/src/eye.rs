//! Emil's eye: a first-person picture of the world, drawn from what the bot
//! already holds — the loaded chunks and the tracked entities — from his exact
//! eye position and view direction. No second client, no browser, no GPU.
//!
//! One ray per pixel walks the block grid (Amanatides–Woo). In every non-air
//! cell the ray is tested against that block state's real model: the box
//! elements Minecraft itself draws (a stair is two boxes, a fence a post and
//! bars, grass two crossed planes, a torch a thin stick), each face sampled from
//! the real texture at the exact spot the ray hit. Entities are drawn the same
//! way from their model cubes (head, body, legs), placed at their position and
//! turned to their yaw. Shading is per face direction, time of day dims the
//! whole frame, and distance fades into the sky.
//!
//! Assets are baked once by tools/eye/bake_assets.py into data/mc/eye/
//! (Minecraft 1.21.4 models and textures from prismarine-viewer); a block or
//! entity the bundle does not know is drawn as a plain box, never skipped.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use azalea::BlockPos;
use azalea::Vec3;
use azalea::block::BlockState;
use azalea::block::BlockTrait;
use azalea::block::fluid_state::{FluidKind, FluidState};
use azalea::core::position::{ChunkPos, ChunkSectionBlockPos};
use azalea::world::palette::Palette;
use azalea::world::{Chunk, ChunkStorage};
use parking_lot::{Mutex, RwLock, RwLockReadGuard};
use serde_json::Value;

pub const WIDTH: usize = 384;
pub const HEIGHT: usize = 224;
/// Minecraft's default field of view (vertical), degrees.
const FOV_Y: f64 = 70.0;
const MAX_DIST: f64 = 48.0;
const ATLAS: usize = 1024;

pub type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: V3) -> V3 { let l = dot(a, a).sqrt(); mul(a, 1.0 / l) }

/// Row-major 3x3.
type M3 = [[f64; 3]; 3];
const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 { for j in 0..3 { r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum(); } }
    r
}
fn mv(a: &M3, v: V3) -> V3 {
    [dot(a[0], v), dot(a[1], v), dot(a[2], v)]
}
fn transpose(a: &M3) -> M3 {
    [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]
}
/// Right-handed rotation by `deg` about axis 0=x, 1=y, 2=z.
fn rot(axis: usize, deg: f64) -> M3 {
    let (s, c) = deg.to_radians().sin_cos();
    match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

// ---------------------------------------------------------------------------
// Assets
// ---------------------------------------------------------------------------

/// A face's texture: atlas rect (fractions), uv rotation, tint index.
#[derive(Clone, Copy)]
struct Tex { u: f64, v: f64, su: f64, sv: f64, rot: i32, tint: i32 }

#[derive(Clone)]
struct Element { from: V3, to: V3, rot: Option<(usize, f64, V3, bool)>, shade: bool, faces: [Option<Tex>; 6] }

struct Model { elems: Vec<Element>, particle: Option<Tex> }

/// An element placed in a block: maps block-local pixels (0..16) to element space.
struct Placed {
    inv: M3,
    fwd: M3,
    t: V3,
    lo: V3,
    hi: V3,
    inv_span: V3,
    is_identity: bool,
    shade: bool,
    faces: [Option<Tex>; 6],
}

/// Pre-resolved block state data, cached lock-free by `BlockState::id()`.
struct CachedBlock {
    fluid: FluidState,
    tint: [f64; 3],
    placed: Box<[Placed]>,
    fallback_particle: Option<Tex>,
}

/// One cube of an entity model, in model pixels.
#[derive(Clone)]
struct EBox { c: V3, axes: M3, h: V3, faces: [[f64; 8]; 6] }

pub struct Assets {
    blocks: HashMap<String, Value>,
    models: Vec<Model>,
    atlas: Vec<u8>,
    entities: HashMap<String, Vec<EBox>>,
    eatlas: Vec<u8>,
    ew: usize,
    eh: usize,
    cache: Box<[OnceLock<CachedBlock>]>,
    water: Option<Tex>,
    lava: Option<Tex>,
}

/// Face order everywhere: down, up, north, south, west, east.
const DIRS: [&str; 6] = ["down", "up", "north", "south", "west", "east"];

fn tex_of(v: &Value) -> Option<Tex> {
    let a = v.as_array()?;
    Some(Tex {
        u: a.first()?.as_f64()?,
        v: a.get(1)?.as_f64()?,
        su: a.get(2)?.as_f64()?,
        sv: a.get(3)?.as_f64()?,
        rot: a.get(4).and_then(Value::as_i64).unwrap_or(0) as i32,
        tint: a.get(5).and_then(Value::as_i64).unwrap_or(-1) as i32,
    })
}

fn v3(v: &Value) -> V3 {
    let a = v.as_array().cloned().unwrap_or_default();
    let g = |i: usize| a.get(i).and_then(Value::as_f64).unwrap_or(0.0);
    [g(0), g(1), g(2)]
}

static ASSETS: OnceLock<Option<Assets>> = OnceLock::new();

/// Load the baked bundle once; `None` (logged) when it is missing.
pub fn assets(dir: &str) -> Option<&'static Assets> {
    ASSETS
        .get_or_init(|| match Assets::load(Path::new(dir)) {
            Ok(a) => {
                tracing::info!("eye: assets from {dir} ({} models, {} entity models)", a.models.len(), a.entities.len());
                Some(a)
            }
            Err(e) => {
                tracing::error!("eye: no assets in {dir} ({e}) — run tools/eye/bake_assets.py");
                None
            }
        })
        .as_ref()
}

impl Assets {
    fn load(dir: &Path) -> eyre::Result<Self> {
        let mut blocks: HashMap<String, Value> = serde_json::from_slice(&std::fs::read(dir.join("blocks.json"))?)?;
        let raw_models = blocks.remove("_models").unwrap_or(Value::Null);
        let models: Vec<Model> = raw_models
            .as_array()
            .map(|ms| {
                ms.iter()
                    .map(|m| Model {
                        elems: m["e"]
                            .as_array()
                            .map(|es| {
                                es.iter()
                                    .map(|e| {
                                        let mut faces: [Option<Tex>; 6] = [None; 6];
                                        for (i, d) in DIRS.iter().enumerate() {
                                            faces[i] = tex_of(&e["x"][d]);
                                        }
                                        let rot = e["r"].as_array().map(|r| {
                                            let axis = match r[0].as_str() { Some("x") => 0, Some("y") => 1, _ => 2 };
                                            (
                                                axis,
                                                r[1].as_f64().unwrap_or(0.0),
                                                [r[2].as_f64().unwrap_or(8.0), r[3].as_f64().unwrap_or(8.0), r[4].as_f64().unwrap_or(8.0)],
                                                r[5].as_bool().unwrap_or(false),
                                            )
                                        });
                                        Element { from: v3(&e["f"]), to: v3(&e["t"]), rot, shade: e["s"].as_bool().unwrap_or(true), faces }
                                    })
                                    .collect()
                            })
                            .unwrap_or_default(),
                        particle: tex_of(&m["p"]),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let atlas = std::fs::read(dir.join("atlas.rgba"))?;
        eyre::ensure!(atlas.len() == ATLAS * ATLAS * 4, "atlas.rgba is not {ATLAS}x{ATLAS} RGBA");
        let ents: Value = serde_json::from_slice(&std::fs::read(dir.join("entities.json"))?)?;
        let mut entities = HashMap::new();
        for (name, e) in ents.as_object().into_iter().flatten() {
            let boxes = e["boxes"]
                .as_array()
                .map(|bs| {
                    bs.iter()
                        .map(|b| {
                            let m = b["m"].as_array().cloned().unwrap_or_default();
                            let axes = [v3(&m[0]), v3(&m[1]), v3(&m[2])];
                            let mut faces = [[0.0; 8]; 6];
                            for (i, d) in DIRS.iter().enumerate() {
                                if let Some(a) = b["x"][d].as_array() {
                                    for (k, x) in a.iter().take(8).enumerate() {
                                        faces[i][k] = x.as_f64().unwrap_or(0.0);
                                    }
                                }
                            }
                            EBox { c: v3(&b["c"]), axes, h: v3(&b["h"]), faces }
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            entities.insert(name.clone(), boxes);
        }
        let meta: Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
        let ew = meta["entity_atlas"][0].as_u64().unwrap_or(0) as usize;
        let eh = meta["entity_atlas"][1].as_u64().unwrap_or(0) as usize;
        let eatlas = std::fs::read(dir.join("entity_atlas.rgba"))?;
        eyre::ensure!(eatlas.len() == ew * eh * 4, "entity_atlas.rgba size does not match meta.json");
        let particle_of = |id: &str| -> Option<Tex> {
            let idx = blocks.get(id)?["v"][0][1].as_u64()? as usize;
            models.get(idx)?.particle
        };
        let water = particle_of("water");
        let lava = particle_of("lava");
        let cache = (0..=BlockState::MAX_STATE as usize).map(|_| OnceLock::new()).collect::<Vec<_>>().into_boxed_slice();
        Ok(Assets { blocks, models, atlas, entities, eatlas, ew, eh, cache, water, lava })
    }

    /// Pre-resolved data for one block state (resolved once, then cached lock-free).
    #[inline]
    fn cached(&self, state: BlockState) -> &CachedBlock {
        let idx = state.id() as usize;
        if let Some(slot) = self.cache.get(idx) {
            slot.get_or_init(|| self.resolve_block(state))
        } else {
            // Unreachable for valid states, fallback to air slot 0.
            self.cache[0].get_or_init(|| self.resolve_block(BlockState::AIR))
        }
    }

    fn resolve_block(&self, state: BlockState) -> CachedBlock {
        let block: &'static dyn BlockTrait = state.into();
        let id = block.id();
        let fluid = FluidState::from(state);
        let tint = tint_for(id);
        let placed = self.resolve(state, block).into_boxed_slice();
        let fallback_particle = if placed.is_empty() && fluid.amount == 0 && !state.is_air() {
            self.blocks
                .get(id)
                .and_then(|def| def["v"][0][1].as_u64())
                .and_then(|i| self.models.get(i as usize))
                .and_then(|m| m.particle)
        } else {
            None
        };
        CachedBlock { fluid, tint, placed, fallback_particle }
    }

    fn resolve(&self, _state: BlockState, block: &'static dyn BlockTrait) -> Vec<Placed> {
        let props = block.property_map();
        let Some(def) = self.blocks.get(block.id()) else {
            return vec![];
        };
        let mut picks: Vec<(usize, f64, f64)> = Vec::new();
        let pick = |e: &Value| (e[1].as_u64().unwrap_or(0) as usize, e[2].as_f64().unwrap_or(0.0), e[3].as_f64().unwrap_or(0.0));
        if let Some(vs) = def["v"].as_array() {
            if let Some(e) = vs.iter().find(|e| cond_matches(e[0].as_str().unwrap_or(""), &props)) {
                picks.push(pick(e));
            }
        } else if let Some(ms) = def["m"].as_array() {
            for e in ms {
                if when_matches(&e[0], &props) {
                    picks.push(pick(e));
                }
            }
        }
        let mut out = Vec::new();
        for (mi, x, y) in picks {
            let Some(model) = self.models.get(mi) else { continue };
            // Blockstate rotations turn the model about the block centre: x first,
            // then y, both clockwise looking down the axis (hence the minus).
            let rv = mm(&rot(1, -y), &rot(0, -x));
            for el in &model.elems {
                let (re, origin) = match el.rot {
                    Some((axis, angle, o, rescale)) => {
                        let mut r = rot(axis, angle);
                        if rescale && angle != 0.0 {
                            let k = 1.0 / angle.to_radians().cos();
                            let mut s = [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]];
                            s[axis][axis] = 1.0;
                            r = mm(&r, &s);
                        }
                        (r, o)
                    }
                    None => (I3, [8.0, 8.0, 8.0]),
                };
                // block = Rv (Re (e - o) + o - c) + c
                let a = mm(&rv, &re);
                let c = [8.0, 8.0, 8.0];
                let t = add(mv(&rv, sub(sub(origin, c), mv(&re, origin))), c);
                let inv = invert(&a);
                let lo = [el.from[0].min(el.to[0]), el.from[1].min(el.to[1]), el.from[2].min(el.to[2])];
                let hi = [el.from[0].max(el.to[0]), el.from[1].max(el.to[1]), el.from[2].max(el.to[2])];
                let inv_span = [
                    1.0 / (hi[0] - lo[0]).abs().max(1e-6),
                    1.0 / (hi[1] - lo[1]).abs().max(1e-6),
                    1.0 / (hi[2] - lo[2]).abs().max(1e-6),
                ];
                let is_identity = x == 0.0 && y == 0.0 && el.rot.is_none();
                out.push(Placed { inv, fwd: a, t, lo, hi, inv_span, is_identity, shade: el.shade, faces: el.faces });
            }
        }
        out
    }

    fn texel(&self, tex: &Tex, s: f64, t: f64) -> [u8; 4] {
        let (s, t) = match tex.rot.rem_euclid(360) {
            90 => (t, 1.0 - s),
            180 => (1.0 - s, 1.0 - t),
            270 => (1.0 - t, s),
            _ => (s, t),
        };
        let x = ((tex.u + s.clamp(0.0, 0.9999) * tex.su) * ATLAS as f64) as usize;
        let y = ((tex.v + t.clamp(0.0, 0.9999) * tex.sv) * ATLAS as f64) as usize;
        let i = (y.min(ATLAS - 1) * ATLAS + x.min(ATLAS - 1)) * 4;
        [self.atlas[i], self.atlas[i + 1], self.atlas[i + 2], self.atlas[i + 3]]
    }

    fn etexel(&self, x: f64, y: f64) -> [u8; 4] {
        let (x, y) = (x as usize, y as usize);
        if x >= self.ew || y >= self.eh {
            return [0, 0, 0, 0];
        }
        let i = (y * self.ew + x) * 4;
        [self.eatlas[i], self.eatlas[i + 1], self.eatlas[i + 2], self.eatlas[i + 3]]
    }
}

fn invert(a: &M3) -> M3 {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 {
        return transpose(a);
    }
    let d = 1.0 / det;
    [
        [(a[1][1] * a[2][2] - a[1][2] * a[2][1]) * d, (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * d, (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * d],
        [(a[1][2] * a[2][0] - a[1][0] * a[2][2]) * d, (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * d, (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * d],
        [(a[1][0] * a[2][1] - a[1][1] * a[2][0]) * d, (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * d, (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * d],
    ]
}

fn prop_eq(props: &HashMap<&'static str, &'static str>, k: &str, want: &str) -> bool {
    let have = props.get(k).copied().unwrap_or("");
    want.split('|').any(|w| w == have)
}

fn cond_matches(cond: &str, props: &HashMap<&'static str, &'static str>) -> bool {
    cond.is_empty()
        || cond.split(',').all(|kv| match kv.split_once('=') {
            Some((k, v)) => prop_eq(props, k, v),
            None => true,
        })
}

fn when_matches(w: &Value, props: &HashMap<&'static str, &'static str>) -> bool {
    match w {
        Value::Null => true,
        Value::Object(o) => {
            if let Some(Value::Array(any)) = o.get("OR") {
                return any.iter().any(|x| when_matches(x, props));
            }
            if let Some(Value::Array(all)) = o.get("AND") {
                return all.iter().all(|x| when_matches(x, props));
            }
            o.iter().all(|(k, v)| {
                let want = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                prop_eq(props, k, &want)
            })
        }
        _ => true,
    }
}

/// Biome-free tints: the plains greens, the fixed spruce/birch foliage, water blue.
fn tint_for(id: &str) -> [f64; 3] {
    let hex = |h: u32| [((h >> 16) & 255) as f64 / 255.0, ((h >> 8) & 255) as f64 / 255.0, (h & 255) as f64 / 255.0];
    match id {
        "spruce_leaves" => hex(0x619961),
        "birch_leaves" => hex(0x80A755),
        "lily_pad" => hex(0x208030),
        "water" | "bubble_column" => hex(0x3F76E4),
        "redstone_wire" => hex(0xB00000),
        s if s.ends_with("_leaves") || s == "vine" => hex(0x77AB2F),
        s if s.contains("stem") => hex(0x8FB03C),
        _ => hex(0x91BD59),
    }
}

// ---------------------------------------------------------------------------
// The scene and the render
// ---------------------------------------------------------------------------

/// An entity to draw: its kind as a model id ("zombie"), feet position, yaw (vanilla degrees).
#[derive(Clone, Debug)]
pub struct Seen {
    pub kind: String,
    pub pos: Vec3,
    pub yaw: f32,
}

pub struct View {
    pub eye: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Ticks into the day (0 = sunrise), for brightness and sky.
    pub day_time: Option<u64>,
    pub entities: Vec<Seen>,
}

/// An entity cube placed in the world (block units), with precomputed screen-space bounds.
struct WBox {
    c: V3,
    axes: M3,
    axes_t: M3,
    h: V3,
    faces: [[f64; 8]; 6],
    plain: bool,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
}

/// Snapshot of the loaded chunks within `MAX_DIST` of the eye.
/// Grabbed under a brief `world.read()` so the world lock can be dropped
/// before raycasting starts.
pub struct ChunkGrid {
    min_cx: i32,
    min_cz: i32,
    nx: usize,
    nz: usize,
    min_y: i32,
    max_y: i32,
    chunks: Vec<Option<Arc<RwLock<Chunk>>>>,
}

impl ChunkGrid {
    /// Snapshot chunk `Arc`s covering `[eye - MAX_DIST, eye + MAX_DIST]`.
    pub fn snapshot(storage: &ChunkStorage, eye: Vec3) -> Self {
        let min_cx = ((eye.x - MAX_DIST).floor() as i32) >> 4;
        let max_cx = ((eye.x + MAX_DIST).floor() as i32) >> 4;
        let min_cz = ((eye.z - MAX_DIST).floor() as i32) >> 4;
        let max_cz = ((eye.z + MAX_DIST).floor() as i32) >> 4;
        let nx = (max_cx - min_cx + 1) as usize;
        let nz = (max_cz - min_cz + 1) as usize;
        let mut chunks = Vec::with_capacity(nx * nz);
        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                chunks.push(storage.get(&ChunkPos::new(cx, cz)));
            }
        }
        let min_y = storage.min_y();
        let max_y = min_y + storage.height() as i32;
        ChunkGrid { min_cx, min_cz, nx, nz, min_y, max_y, chunks }
    }

    /// Render one frame directly from the snapshotted chunks.
    pub fn render(&self, a: &Assets, view: &View) -> Vec<u8> {
        let guards: Vec<Option<RwLockReadGuard<'_, Chunk>>> =
            self.chunks.iter().map(|c| c.as_ref().map(|arc| arc.read())).collect();
        let locked = LockedChunks {
            min_cx: self.min_cx,
            min_cz: self.min_cz,
            nx: self.nx,
            nz: self.nz,
            min_y: self.min_y,
            max_y: self.max_y,
            guards,
        };
        render_with(a, view, &locked)
    }
}

struct LockedChunks<'a> {
    min_cx: i32,
    min_cz: i32,
    nx: usize,
    nz: usize,
    min_y: i32,
    max_y: i32,
    guards: Vec<Option<RwLockReadGuard<'a, Chunk>>>,
}

enum VoxelSample {
    /// Outside loaded chunks / world height bounds.
    Unloaded,
    /// Entire 16x16x16 chunk section is air.
    EmptySection,
    /// Concrete block state at this voxel.
    Block(BlockState),
}

trait BlockSource: Sync {
    fn sample(&self, pos: BlockPos) -> VoxelSample;
    fn block_at(&self, pos: BlockPos) -> Option<BlockState>;
}

impl BlockSource for LockedChunks<'_> {
    #[inline]
    fn sample(&self, pos: BlockPos) -> VoxelSample {
        if pos.y < self.min_y || pos.y >= self.max_y {
            return VoxelSample::Unloaded;
        }
        let cx = (pos.x >> 4) - self.min_cx;
        let cz = (pos.z >> 4) - self.min_cz;
        if cx < 0 || cz < 0 || (cx as usize) >= self.nx || (cz as usize) >= self.nz {
            return VoxelSample::Unloaded;
        }
        let Some(chunk) = self.guards[cz as usize * self.nx + cx as usize].as_ref() else {
            return VoxelSample::Unloaded;
        };
        let sec_idx = ((pos.y - self.min_y) >> 4) as usize;
        let Some(sec) = chunk.sections.get(sec_idx) else {
            return VoxelSample::Unloaded;
        };
        if let Palette::SingleValue(s) = sec.states.palette {
            return if s.is_air() { VoxelSample::EmptySection } else { VoxelSample::Block(s) };
        }
        let local = ChunkSectionBlockPos {
            x: (pos.x & 15) as u8,
            y: ((pos.y - self.min_y) & 15) as u8,
            z: (pos.z & 15) as u8,
        };
        VoxelSample::Block(sec.states.get(local))
    }

    #[inline]
    fn block_at(&self, pos: BlockPos) -> Option<BlockState> {
        match self.sample(pos) {
            VoxelSample::Unloaded => None,
            VoxelSample::EmptySection => Some(BlockState::AIR),
            VoxelSample::Block(s) => Some(s),
        }
    }
}

#[allow(dead_code)]
struct FnSource<'a>(&'a (dyn Fn(BlockPos) -> Option<BlockState> + Sync));

impl BlockSource for FnSource<'_> {
    #[inline]
    fn sample(&self, pos: BlockPos) -> VoxelSample {
        match (self.0)(pos) {
            Some(s) => VoxelSample::Block(s),
            None => VoxelSample::Unloaded,
        }
    }

    #[inline]
    fn block_at(&self, pos: BlockPos) -> Option<BlockState> {
        (self.0)(pos)
    }
}

struct Hit { t: f64, rgb: [f64; 3], normal: V3, alpha: f64 }

fn daylight(day_time: Option<u64>) -> f64 {
    let Some(t) = day_time else { return 1.0 };
    let t = (t % 24000) as f64;
    match t {
        t if t < 12000.0 => 1.0,
        t if t < 13800.0 => 1.0 - 0.75 * (t - 12000.0) / 1800.0,
        t if t < 22200.0 => 0.25,
        t => 0.25 + 0.75 * (t - 22200.0) / 1800.0,
    }
}

fn face_light(n: V3) -> f64 {
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    if ay >= ax && ay >= az {
        if n[1] > 0.0 { 1.0 } else { 0.5 }
    } else if az >= ax {
        0.8
    } else {
        0.6
    }
}

/// Slab test of a ray against an axis-aligned box; returns (t, face index) of entry.
fn slab(o: V3, d: V3, lo: V3, hi: V3) -> Option<(f64, usize)> {
    let mut tmin = f64::NEG_INFINITY;
    let mut tmax = f64::INFINITY;
    let mut face = 0;
    for a in 0..3 {
        if d[a].abs() < 1e-12 {
            if o[a] < lo[a] - 1e-9 || o[a] > hi[a] + 1e-9 {
                return None;
            }
            continue;
        }
        let (mut t1, mut t2) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
        // Entering through the low side means the face pointing to -axis.
        let (mut f1, mut f2) = (a * 2, a * 2 + 1);
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
            std::mem::swap(&mut f1, &mut f2);
        }
        if t1 > tmin {
            tmin = t1;
            face = f1;
        }
        tmax = tmax.min(t2);
        if tmin > tmax {
            return None;
        }
    }
    (tmax >= 0.0).then_some((tmin.max(0.0), face))
}

/// Axis-face index (0 = -x, 1 = +x, 2 = -y, 3 = +y, 4 = -z, 5 = +z) -> DIRS index.
const AXIS_FACE_TO_DIR: [usize; 6] = [4, 5, 0, 1, 2, 3];

/// Vanilla's default face uv for a hit point p on an element [from, to] (pixels),
/// using precomputed inverse spans.
#[inline]
fn face_st_inv(dir: usize, p: V3, lo: V3, inv_span: V3) -> (f64, f64) {
    let fx = (p[0] - lo[0]) * inv_span[0];
    let fy = (p[1] - lo[1]) * inv_span[1];
    let fz = (p[2] - lo[2]) * inv_span[2];
    match dir {
        1 => (fx, fz),           // up
        0 => (fx, 1.0 - fz),     // down
        2 => (1.0 - fx, 1.0 - fy), // north
        3 => (fx, 1.0 - fy),     // south
        4 => (fz, 1.0 - fy),     // west
        _ => (1.0 - fz, 1.0 - fy), // east
    }
}

/// Vanilla's default face uv for a hit point p on an element [from, to] (pixels).
fn face_st(dir: usize, p: V3, from: V3, to: V3) -> (f64, f64) {
    let inv_span = [
        1.0 / (to[0] - from[0]).abs().max(1e-6),
        1.0 / (to[1] - from[1]).abs().max(1e-6),
        1.0 / (to[2] - from[2]).abs().max(1e-6),
    ];
    face_st_inv(dir, p, from, inv_span)
}

/// The camera's (forward, right, up) in world axes for a yaw and pitch in degrees.
pub fn camera(yaw: f32, pitch: f32) -> (V3, V3, V3) {
    let (yaw, pitch) = ((yaw as f64).to_radians(), (pitch as f64).to_radians());
    let fwd = [-yaw.sin() * pitch.cos(), -pitch.sin(), yaw.cos() * pitch.cos()];
    let right = norm([-yaw.cos(), 0.0, -yaw.sin()]);
    let up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];
    (fwd, right, up)
}

/// Render one frame as RGB (WIDTH x HEIGHT x 3): the world only. What the game
/// draws over it (HUD, debug overlay, an open screen) is gui.rs.
#[allow(dead_code)]
pub fn render(a: &Assets, view: &View, block_at: &(dyn Fn(BlockPos) -> Option<BlockState> + Sync)) -> Vec<u8> {
    render_with(a, view, &FnSource(block_at))
}

/// Render one frame directly from azalea's `ChunkStorage` (snapshots & locks
/// only the ~49 chunks around the eye once instead of locking per voxel).
#[allow(dead_code)]
pub fn render_chunks(a: &Assets, view: &View, storage: &ChunkStorage) -> Vec<u8> {
    ChunkGrid::snapshot(storage, view.eye).render(a, view)
}

fn render_with<S: BlockSource>(a: &Assets, view: &View, world: &S) -> Vec<u8> {
    let day = daylight(view.day_time);
    let sky_day = [0.47, 0.65, 1.0];
    let sky_night = [0.03, 0.04, 0.10];
    let sky = [0, 1, 2].map(|i| sky_night[i] + (sky_day[i] - sky_night[i]) * ((day - 0.25) / 0.75).clamp(0.0, 1.0));
    let eye = [view.eye.x, view.eye.y, view.eye.z];
    let (fwd, right, up) = camera(view.yaw, view.pitch);
    let th = (FOV_Y.to_radians() / 2.0).tan();
    let tw = th * WIDTH as f64 / HEIGHT as f64;
    let wboxes = place_entities(a, view, eye, fwd, right, up, tw, th);

    // Bucket visible entity boxes by screen row so rows with no entities skip hit_entities.
    let mut row_boxes: Vec<Vec<u16>> = vec![Vec::new(); HEIGHT];
    for (idx, b) in wboxes.iter().enumerate() {
        for row in row_boxes.iter_mut().take(b.max_y + 1).skip(b.min_y) {
            row.push(idx as u16);
        }
    }

    // Does the eye sit inside water? Then everything is seen through it.
    let eye_cell = BlockPos::new(eye[0].floor() as i32, eye[1].floor() as i32, eye[2].floor() as i32);
    let eye_fluid = world.block_at(eye_cell).map(|s| a.cached(s).fluid.kind).unwrap_or(FluidKind::Empty);

    let mut img = vec![0u8; WIDTH * HEIGHT * 3];
    let num_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    const CHUNK_ROWS: usize = 4;
    let row_bytes = WIDTH * 3;
    let work: Mutex<Vec<(usize, &mut [u8])>> = Mutex::new(
        img.chunks_mut(row_bytes * CHUNK_ROWS)
            .enumerate()
            .map(|(c, slice)| (c * CHUNK_ROWS, slice))
            .collect(),
    );

    let wboxes_ref = &wboxes;
    let row_boxes_ref = &row_boxes;
    std::thread::scope(|s| {
        for _ in 0..num_threads {
            s.spawn(|| loop {
                let Some((j0, slice)) = work.lock().pop() else { break };
                let rows = slice.len() / row_bytes;
                for dj in 0..rows {
                    let j = j0 + dj;
                    let y = (1.0 - 2.0 * (j as f64 + 0.5) / HEIGHT as f64) * th;
                    let base = add(fwd, mul(up, y));
                    let row_ent = &row_boxes_ref[j];
                    let row_px = &mut slice[dj * row_bytes..(dj + 1) * row_bytes];
                    for i in 0..WIDTH {
                        let x = (2.0 * (i as f64 + 0.5) / WIDTH as f64 - 1.0) * tw;
                        let d = norm(add(base, mul(right, x)));
                        let rgb = trace(a, eye, d, i, wboxes_ref, row_ent, world, sky, day, eye_fluid);
                        let k = i * 3;
                        row_px[k] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                        row_px[k + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                        row_px[k + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                    }
                }
            });
        }
    });
    img
}

/// Project a world-space OBB onto screen pixel bounds `[min_x..=max_x, min_y..=max_y]`.
/// Returns `None` if the box is completely outside the frustum or beyond `MAX_DIST`.
#[allow(clippy::too_many_arguments)]
fn project_box(c: V3, axes: &M3, h: V3, eye: V3, fwd: V3, right: V3, up: V3, tw: f64, th: f64) -> Option<(usize, usize, usize, usize)> {
    let rel_c = sub(c, eye);
    let r = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    if dot(rel_c, rel_c).sqrt() - r > MAX_DIST {
        return None;
    }
    // Note: `axes` rows are world-space local axes (since `lo = mv(&axes, rel)`).
    let mut min_px = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    let mut min_py = f64::INFINITY;
    let mut max_py = f64::NEG_INFINITY;
    let mut any_front = false;
    let mut any_near = false;
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let corner = [
                    rel_c[0] + axes[0][0] * (sx * h[0]) + axes[1][0] * (sy * h[1]) + axes[2][0] * (sz * h[2]),
                    rel_c[1] + axes[0][1] * (sx * h[0]) + axes[1][1] * (sy * h[1]) + axes[2][1] * (sz * h[2]),
                    rel_c[2] + axes[0][2] * (sx * h[0]) + axes[1][2] * (sy * h[1]) + axes[2][2] * (sz * h[2]),
                ];
                let cz = dot(corner, fwd);
                if cz > 0.0 {
                    any_front = true;
                }
                if cz <= 1e-4 {
                    any_near = true;
                    continue;
                }
                let cx = dot(corner, right) / cz;
                let cy = dot(corner, up) / cz;
                let px = ((cx / tw) + 1.0) * 0.5 * WIDTH as f64;
                let py = (1.0 - (cy / th)) * 0.5 * HEIGHT as f64;
                min_px = min_px.min(px);
                max_px = max_px.max(px);
                min_py = min_py.min(py);
                max_py = max_py.max(py);
            }
        }
    }
    if !any_front {
        return None;
    }
    if any_near {
        return Some((0, WIDTH - 1, 0, HEIGHT - 1));
    }
    if max_px < -1.0 || min_px > WIDTH as f64 + 1.0 || max_py < -1.0 || min_py > HEIGHT as f64 + 1.0 {
        return None;
    }
    let min_x = (min_px.floor() as isize - 1).clamp(0, WIDTH as isize - 1) as usize;
    let max_x = (max_px.ceil() as isize + 1).clamp(0, WIDTH as isize - 1) as usize;
    let min_y = (min_py.floor() as isize - 1).clamp(0, HEIGHT as isize - 1) as usize;
    let max_y = (max_py.ceil() as isize + 1).clamp(0, HEIGHT as isize - 1) as usize;
    Some((min_x, max_x, min_y, max_y))
}

#[allow(clippy::too_many_arguments)]
fn place_entities(a: &Assets, view: &View, eye: V3, fwd: V3, right: V3, up: V3, tw: f64, th: f64) -> Vec<WBox> {
    let mut out = Vec::new();
    for e in &view.entities {
        // Quick per-entity distance cull (entities are at most ~4 blocks tall).
        let dx = e.pos.x - eye[0];
        let dy = e.pos.y - eye[1];
        let dz = e.pos.z - eye[2];
        if dx * dx + dy * dy + dz * dz > (MAX_DIST + 4.0) * (MAX_DIST + 4.0) {
            continue;
        }
        // The model faces -z at rotation 0; prismarine turns it by (PI - yaw).
        let r = rot(1, 180.0 - e.yaw as f64);
        let p = [e.pos.x, e.pos.y, e.pos.z];
        match a.entities.get(&e.kind) {
            Some(boxes) if !boxes.is_empty() => {
                for b in boxes {
                    let c = add(p, mul(mv(&r, b.c), 1.0 / 16.0));
                    let axes = [mv(&r, b.axes[0]), mv(&r, b.axes[1]), mv(&r, b.axes[2])];
                    let h = mul(b.h, 1.0 / 16.0);
                    if let Some((min_x, max_x, min_y, max_y)) = project_box(c, &axes, h, eye, fwd, right, up, tw, th) {
                        out.push(WBox { c, axes_t: transpose(&axes), axes, h, faces: b.faces, plain: false, min_x, max_x, min_y, max_y });
                    }
                }
            }
            _ => {
                // Unknown model: a plain box of a plausible size, never invisible.
                let small = matches!(e.kind.as_str(), "item" | "experience_orb" | "arrow" | "snowball" | "egg");
                let h = if small { [0.125, 0.125, 0.125] } else { [0.3, 0.9, 0.3] };
                let c = add(p, [0.0, h[1], 0.0]);
                if let Some((min_x, max_x, min_y, max_y)) = project_box(c, &I3, h, eye, fwd, right, up, tw, th) {
                    out.push(WBox { c, axes: I3, axes_t: I3, h, faces: [[0.0; 8]; 6], plain: true, min_x, max_x, min_y, max_y });
                }
            }
        }
    }
    out
}

fn hit_entities(a: &Assets, o: V3, d: V3, px_x: usize, boxes: &[WBox], row_ent: &[u16], tmax: f64) -> Option<Hit> {
    if row_ent.is_empty() {
        return None;
    }
    let mut best: Option<Hit> = None;
    for &idx in row_ent {
        let b = &boxes[idx as usize];
        if px_x < b.min_x || px_x > b.max_x {
            continue;
        }
        // Ray into the box's local frame (axes are rows).
        let rel = sub(o, b.c);
        let lo_ = mv(&b.axes, rel);
        let ld = mv(&b.axes, d);
        let neg = mul(b.h, -1.0);
        let Some((t, af)) = slab(lo_, ld, neg, b.h) else { continue };
        if t > tmax || best.as_ref().is_some_and(|h| h.t <= t) {
            continue;
        }
        let p = add(lo_, mul(ld, t));
        let mut nl = [0.0; 3];
        nl[af / 2] = if af % 2 == 0 { -1.0 } else { 1.0 };
        let normal = mv(&b.axes_t, nl);
        let rgb = if b.plain {
            [0.55, 0.55, 0.6]
        } else {
            let f = b.faces[AXIS_FACE_TO_DIR[af]];
            let frac = |axis: usize| ((p[axis] + b.h[axis]) / (2.0 * b.h[axis]).max(1e-9)).clamp(0.0, 0.9999);
            let pu = if f[5] > 0.5 { 1.0 - frac(f[4] as usize) } else { frac(f[4] as usize) };
            let pv = if f[7] > 0.5 { 1.0 - frac(f[6] as usize) } else { frac(f[6] as usize) };
            let px = a.etexel(f[0] + pu * f[2], f[1] + pv * f[3]);
            if px[3] < 26 {
                continue;
            }
            [px[0] as f64 / 255.0, px[1] as f64 / 255.0, px[2] as f64 / 255.0]
        };
        best = Some(Hit { t, rgb, normal, alpha: 1.0 });
    }
    best
}

/// Nearest textured hit inside one block cell, or None.
fn hit_block(a: &Assets, cb: &CachedBlock, state: BlockState, cell: BlockPos, o: V3, d: V3, fluid_above_same: bool, skip_fluid: bool) -> Option<Hit> {
    let lo_ = mul(sub(o, [cell.x as f64, cell.y as f64, cell.z as f64]), 16.0);
    let ld = mul(d, 16.0);
    let mut best: Option<Hit> = None;
    for pl in cb.placed.iter() {
        let (eo, ed) = if pl.is_identity {
            (lo_, ld)
        } else {
            (mv(&pl.inv, sub(lo_, pl.t)), mv(&pl.inv, ld))
        };
        let Some((t, af)) = slab(eo, ed, pl.lo, pl.hi) else { continue };
        if best.as_ref().is_some_and(|h| h.t <= t) {
            continue;
        }
        let dir = AXIS_FACE_TO_DIR[af];
        // A flat element (a cross plane) is hit on whichever side the ray comes from.
        let tex = pl.faces[dir].or_else(|| pl.faces[dir ^ 1]);
        let Some(tex) = tex else { continue };
        let p = add(eo, mul(ed, t));
        let (s, tt) = face_st_inv(dir, p, pl.lo, pl.inv_span);
        let px = a.texel(&tex, s, tt);
        if px[3] < 26 {
            continue;
        }
        let mut rgb = [px[0] as f64 / 255.0, px[1] as f64 / 255.0, px[2] as f64 / 255.0];
        if tex.tint >= 0 {
            let k = cb.tint;
            rgb = [rgb[0] * k[0], rgb[1] * k[1], rgb[2] * k[2]];
        }
        let mut nl = [0.0; 3];
        nl[af / 2] = if af % 2 == 0 { -1.0 } else { 1.0 };
        let normal = if !pl.shade {
            [0.0, 1.0, 0.0]
        } else if pl.is_identity {
            nl
        } else {
            norm(mv(&pl.fwd, nl))
        };
        best = Some(Hit { t, rgb, normal, alpha: px[3] as f64 / 255.0 });
    }
    // Fluids are drawn from their level, not from a model.
    let fl = &cb.fluid;
    if fl.amount > 0 && !skip_fluid {
        let h = if fluid_above_same { 16.0 } else { fl.amount as f64 / 9.0 * 16.0 };
        if let Some((t, af)) = slab(lo_, ld, [0.0, 0.0, 0.0], [16.0, h, 16.0])
            && best.as_ref().is_none_or(|b| t < b.t)
        {
            let water = fl.kind == FluidKind::Water;
            let tex = if water { a.water } else { a.lava };
            let p = add(lo_, mul(ld, t));
            let mut rgb = match tex {
                Some(tex) => {
                    let px = a.texel(&tex, (p[0] / 16.0).fract(), (p[2] / 16.0).fract());
                    [px[0] as f64 / 255.0, px[1] as f64 / 255.0, px[2] as f64 / 255.0]
                }
                None if water => [0.25, 0.4, 0.9],
                None => [0.9, 0.4, 0.1],
            };
            if water {
                let k = tint_for("water");
                rgb = [rgb[0] * k[0], rgb[1] * k[1], rgb[2] * k[2]];
            }
            let mut nl = [0.0; 3];
            nl[af / 2] = if af % 2 == 0 { -1.0 } else { 1.0 };
            return Some(Hit { t, rgb, normal: nl, alpha: if water { 0.6 } else { 1.0 } });
        }
    }
    // A solid block the bundle cannot draw (a block entity like a chest or a
    // sign, or a block newer than the bundle) still occupies its cell.
    if best.is_none() && cb.placed.is_empty() && fl.amount == 0 && !state.is_air() {
        if let Some((t, af)) = slab(lo_, ld, [1.0, 0.0, 1.0], [15.0, 14.0, 15.0]) {
            let p = add(lo_, mul(ld, t));
            let rgb = match cb.fallback_particle {
                Some(tex) => {
                    let (s, tt) = face_st(AXIS_FACE_TO_DIR[af], p, [1.0, 0.0, 1.0], [15.0, 14.0, 15.0]);
                    let px = a.texel(&tex, s, tt);
                    [px[0] as f64 / 255.0, px[1] as f64 / 255.0, px[2] as f64 / 255.0]
                }
                None => [0.8, 0.2, 0.8],
            };
            let mut nl = [0.0; 3];
            nl[af / 2] = if af % 2 == 0 { -1.0 } else { 1.0 };
            return Some(Hit { t, rgb, normal: nl, alpha: 1.0 });
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn trace<S: BlockSource>(
    a: &Assets,
    o: V3,
    d: V3,
    px_x: usize,
    boxes: &[WBox],
    row_ent: &[u16],
    world: &S,
    sky: [f64; 3],
    day: f64,
    eye_fluid: FluidKind,
) -> [f64; 3] {
    let ent = hit_entities(a, o, d, px_x, boxes, row_ent, MAX_DIST);
    let ent_t = ent.as_ref().map(|h| h.t).unwrap_or(f64::INFINITY);
    let limit = MAX_DIST.min(ent_t);
    // Front-to-back compositing for translucent layers (water, glass).
    let mut acc = [0.0; 3];
    let mut trans = 1.0;
    let shade = |h: &Hit| -> [f64; 3] {
        let l = face_light(h.normal) * day;
        let fog = (h.t / MAX_DIST).powi(2).clamp(0.0, 1.0);
        [0, 1, 2].map(|c| h.rgb[c] * l * (1.0 - fog) + sky[c] * fog)
    };
    let mut cell = [o[0].floor() as i32, o[1].floor() as i32, o[2].floor() as i32];
    let step = [d[0].signum() as i32, d[1].signum() as i32, d[2].signum() as i32];
    let mut tmax = [0.0; 3];
    let mut tdelta = [0.0; 3];
    for k in 0..3 {
        if d[k].abs() < 1e-12 {
            tmax[k] = f64::INFINITY;
            tdelta[k] = f64::INFINITY;
        } else {
            let next = if d[k] > 0.0 { cell[k] as f64 + 1.0 } else { cell[k] as f64 };
            tmax[k] = (next - o[k]) / d[k];
            tdelta[k] = 1.0 / d[k].abs();
        }
    }
    let mut prev_fluid = eye_fluid;
    let mut t_cell = 0.0;
    while t_cell < limit {
        let pos = BlockPos::new(cell[0], cell[1], cell[2]);
        match world.sample(pos) {
            VoxelSample::Unloaded => break,
            VoxelSample::EmptySection => {
                prev_fluid = FluidKind::Empty;
                // Advance through the rest of this all-air 16x16x16 section in registers.
                let (scx, scy, scz) = (cell[0] >> 4, cell[1] >> 4, cell[2] >> 4);
                loop {
                    let k = if tmax[0] < tmax[1] && tmax[0] < tmax[2] { 0 } else if tmax[1] < tmax[2] { 1 } else { 2 };
                    t_cell = tmax[k];
                    tmax[k] += tdelta[k];
                    cell[k] += step[k];
                    if t_cell >= limit || (cell[0] >> 4) != scx || (cell[1] >> 4) != scy || (cell[2] >> 4) != scz {
                        break;
                    }
                }
                continue;
            }
            VoxelSample::Block(state) => {
                if state.is_air() {
                    prev_fluid = FluidKind::Empty;
                } else {
                    let cb = a.cached(state);
                    let fl = cb.fluid.kind;
                    let above_same = fl != FluidKind::Empty
                        && world.block_at(pos.up(1)).is_some_and(|s| !s.is_air() && a.cached(s).fluid.kind == fl);
                    if let Some(h) = hit_block(a, cb, state, pos, o, d, above_same, fl != FluidKind::Empty && fl == prev_fluid)
                        && h.t < ent_t
                    {
                        let c = shade(&h);
                        for k in 0..3 {
                            acc[k] += trans * h.alpha * c[k];
                        }
                        trans *= 1.0 - h.alpha;
                        if trans < 0.05 {
                            return acc;
                        }
                    }
                    prev_fluid = fl;
                }
            }
        }
        let k = if tmax[0] < tmax[1] && tmax[0] < tmax[2] { 0 } else if tmax[1] < tmax[2] { 1 } else { 2 };
        t_cell = tmax[k];
        tmax[k] += tdelta[k];
        cell[k] += step[k];
    }
    let back = match &ent {
        Some(h) if h.t < MAX_DIST => shade(h),
        _ => sky,
    };
    [0, 1, 2].map(|c| acc[c] + trans * back[c])
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

/// Encode RGB as PNG (the decision server opens it with PIL; people open it too).
pub fn png(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = crc32fast::Hasher::new();
        c.update(kind);
        c.update(data);
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&c.finalize().to_be_bytes());
    }
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for row in rgb.chunks(w * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::with_capacity(w * h / 4), flate2::Compression::fast());
    let _ = z.write_all(&raw);
    let idat = z.finish().unwrap_or_default();
    let mut out = Vec::with_capacity(idat.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &idat);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_conditions_match_like_vanilla() {
        let props: HashMap<&'static str, &'static str> = [("facing", "east"), ("half", "bottom")].into_iter().collect();
        assert!(cond_matches("", &props));
        assert!(cond_matches("facing=east,half=bottom", &props));
        assert!(!cond_matches("facing=west,half=bottom", &props));
        assert!(when_matches(&serde_json::json!({"facing": "north|east"}), &props));
        assert!(when_matches(&serde_json::json!({"OR": [{"facing": "west"}, {"half": "bottom"}]}), &props));
        assert!(!when_matches(&serde_json::json!({"AND": [{"facing": "east"}, {"half": "top"}]}), &props));
    }

    #[test]
    fn slab_reports_the_entry_face() {
        // Looking down +x into a unit box: entered through its -x face.
        let (t, f) = slab([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], [0.0; 3], [1.0; 3]).unwrap();
        assert!((t - 1.0).abs() < 1e-9);
        assert_eq!(f, 0);
        assert_eq!(DIRS[AXIS_FACE_TO_DIR[f]], "west");
    }

    #[test]
    fn png_has_signature_and_chunks() {
        let p = png(&[255, 0, 0, 0, 255, 0], 2, 1);
        assert_eq!(&p[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&p[12..16], b"IHDR");
    }

    #[test]
    fn render_chunks_matches_callback_render() {
        let dir = if Path::new("../data/mc/eye").exists() {
            "../data/mc/eye"
        } else if Path::new("/home/simon/repo/emil/data/mc/eye").exists() {
            "/home/simon/repo/emil/data/mc/eye"
        } else {
            return;
        };
        let Some(a) = assets(dir) else { return };
        let (chunks, view, _) = bench_scene();
        let via_fn = render(a, &view, &|p| chunks.get_block_state(p));
        let via_grid = render_chunks(a, &view, &chunks);
        assert_eq!(via_fn, via_grid, "ChunkGrid render must match callback render bit-for-bit");
    }

    /// Build a realistic 7x7-chunk Minecraft scene for benchmarking and pixel-diff verification.
    fn bench_scene() -> (azalea::world::ChunkStorage, View, crate::hud::Hud) {
        use azalea::block::BlockState;
        use azalea::core::position::ChunkPos;
        use azalea::registry::builtin::BlockKind;
        use azalea::world::{Chunk, ChunkStorage};

        let mut chunks = ChunkStorage::new(384, -64);
        let stone: BlockState = BlockKind::Stone.into();
        let dirt: BlockState = BlockKind::Dirt.into();
        let grass: BlockState = BlockKind::GrassBlock.into();
        let oak_log: BlockState = BlockKind::OakLog.into();
        let oak_leaves: BlockState = BlockKind::OakLeaves.into();
        let short_grass: BlockState = BlockKind::ShortGrass.into();
        let water: BlockState = BlockKind::Water.into();
        let stairs: BlockState = BlockKind::OakStairs.into();
        let fence: BlockState = BlockKind::OakFence.into();

        // Keep strong Arc handles alive (WeakChunkStorage holds Weak refs).
        let mut _guards = Vec::new();
        for cz in -3..=3 {
            for cx in -3..=3 {
                let mut chunk = Chunk::default();
                for lz in 0..16i32 {
                    for lx in 0..16i32 {
                        let wx = cx * 16 + lx;
                        let wz = cz * 16 + lz;
                        // Gentle hills around y = 63..69
                        let h = 64 + ((wx as f64 * 0.12).sin() * 2.5 + (wz as f64 * 0.15).cos() * 2.5) as i32;
                        for y in 58..h {
                            let st = if y < h - 2 { stone } else { dirt };
                            chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(lx as u8, y, lz as u8), st, -64);
                        }
                        let is_pond = (wx - 8).pow(2) + (wz - 14).pow(2) < 25;
                        if is_pond && h <= 65 {
                            for y in h..=65 {
                                chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(lx as u8, y, lz as u8), water, -64);
                            }
                        } else {
                            chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(lx as u8, h, lz as u8), grass, -64);
                            if (wx * 31 + wz * 17).rem_euclid(11) == 0 {
                                chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(lx as u8, h + 1, lz as u8), short_grass, -64);
                            }
                        }
                    }
                }
                // Place a couple of trees + stairs + fence in chunks ahead of the camera (+z).
                if cx.abs() <= 1 && cz >= 0 && cz <= 2 {
                    let tx = 6u8;
                    let tz = 8u8;
                    let base = 66;
                    for dy in 0..5 {
                        chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(tx, base + dy, tz), oak_log, -64);
                    }
                    for dy in 3..=6 {
                        for dx in -2i32..=2 {
                            for dz in -2i32..=2 {
                                if dx.abs() + dz.abs() <= 3 {
                                    let x = (tx as i32 + dx) as u8;
                                    let z = (tz as i32 + dz) as u8;
                                    if !(dx == 0 && dz == 0 && dy < 5) {
                                        chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(x, base + dy, z), oak_leaves, -64);
                                    }
                                }
                            }
                        }
                    }
                    chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(4, base, 6), stairs, -64);
                    chunk.set_block_state(&azalea::core::position::ChunkBlockPos::new(5, base, 6), fence, -64);
                }
                let arc = chunks.upsert(ChunkPos::new(cx, cz), chunk);
                // Leak intentionally in test so WeakChunkStorage keeps chunks alive for benchmark.
                _guards.push(arc);
            }
        }
        // Keep guards alive by leaking in this test-only helper.
        std::mem::forget(_guards);

        let entities = vec![
            Seen { kind: "zombie".into(), pos: Vec3::new(2.0, 66.0, 10.0), yaw: 180.0 },
            Seen { kind: "cow".into(), pos: Vec3::new(-4.0, 66.0, 15.0), yaw: 45.0 },
            Seen { kind: "pig".into(), pos: Vec3::new(6.0, 66.0, 20.0), yaw: -30.0 },
            Seen { kind: "skeleton".into(), pos: Vec3::new(-1.5, 66.0, 26.0), yaw: 90.0 },
            Seen { kind: "creeper".into(), pos: Vec3::new(9.0, 66.0, 18.0), yaw: 120.0 },
            Seen { kind: "sheep".into(), pos: Vec3::new(-8.0, 66.0, 22.0), yaw: 0.0 },
            // Entities behind the camera (should be frustum-culled!)
            Seen { kind: "zombie".into(), pos: Vec3::new(0.0, 66.0, -10.0), yaw: 0.0 },
            Seen { kind: "cow".into(), pos: Vec3::new(5.0, 66.0, -15.0), yaw: 0.0 },
            Seen { kind: "pig".into(), pos: Vec3::new(-5.0, 66.0, -12.0), yaw: 0.0 },
            Seen { kind: "spider".into(), pos: Vec3::new(3.0, 66.0, -20.0), yaw: 0.0 },
            Seen { kind: "item".into(), pos: Vec3::new(1.0, 66.0, 8.0), yaw: 0.0 },
            Seen { kind: "villager".into(), pos: Vec3::new(-15.0, 66.0, -5.0), yaw: 60.0 },
        ];
        let view = View {
            eye: Vec3::new(0.5, 67.62, 0.5),
            yaw: 0.0,
            pitch: 10.0,
            day_time: Some(6000),
            entities,
        };
        let mut hotbar = vec![None; 9];
        hotbar[0] = Some(crate::gui::Stack { item: "stone_pickaxe".into(), count: 1, durability: Some(0.6) });
        hotbar[1] = Some(crate::gui::Stack { item: "cobblestone".into(), count: 42, durability: None });
        hotbar[2] = Some(crate::gui::Stack { item: "torch".into(), count: 16, durability: None });
        let hud = crate::hud::Hud {
            health: 18.0,
            food: 16,
            air: None,
            hotbar,
            selected: 0,
            feet: Vec3::new(0.5, 66.0, 0.5),
            yaw: 0.0,
            pitch: 10.0,
            target: Some(crate::hud::Target::Block {
                id: "minecraft:grass_block".into(),
                pos: [0, 65, 5],
                props: vec![("snowy".into(), "false".into())],
            }),
            biome: Some("minecraft:plains".into()),
            dimension: Some("minecraft:overworld".into()),
            clock: Some(6000),
            chat: vec![
                (10.0, "<Simon> hey Emil, let's build a shelter before night".into()),
                (3.0, "<Emil> On my way!".into()),
            ],
        };
        (chunks, view, hud)
    }

    #[test]
    #[ignore]
    fn bench_snap_pipeline() {
        let dir = std::env::var("BENCH_EYE_ASSETS").unwrap_or_else(|_| "/home/simon/repo/emil/data/mc/eye".into());
        let a = assets(&dir).expect("eye assets");
        let g = crate::gui::assets(&dir).expect("gui assets");
        let (chunks, view, hud) = bench_scene();

        // Warmup
        let rgb = render_chunks(a, &view, &chunks);
        let full = crate::gui::render(g, &rgb, &hud, None);
        let png_bytes = png(&full, crate::gui::WIDTH, crate::gui::HEIGHT);

        if let Ok(path) = std::env::var("BENCH_SAVE_RGB") {
            std::fs::write(&path, &full).unwrap();
            eprintln!("saved reference RGB ({} bytes) to {path}", full.len());
        }
        if let Ok(path) = std::env::var("BENCH_COMPARE_RGB") {
            let ref_rgb = std::fs::read(&path).unwrap();
            assert_eq!(ref_rgb.len(), full.len());
            let mut max_diff = 0u8;
            let mut diff_px = 0usize;
            for (a, b) in ref_rgb.chunks_exact(3).zip(full.chunks_exact(3)) {
                let d = a[0].abs_diff(b[0]).max(a[1].abs_diff(b[1])).max(a[2].abs_diff(b[2]));
                if d > 0 {
                    diff_px += 1;
                    max_diff = max_diff.max(d);
                }
            }
            eprintln!("pixel diff vs ref: {diff_px}/{} px differ, max channel diff = {max_diff}", full.len() / 3);
            assert!(max_diff <= 1, "rendered image diverged from baseline: max_diff={max_diff}");
        }

        let n = 15;
        let mut t_eye = Vec::with_capacity(n);
        let mut t_gui = Vec::with_capacity(n);
        let mut t_png = Vec::with_capacity(n);
        let mut t_b64 = Vec::with_capacity(n);
        for _ in 0..n {
            let t0 = std::time::Instant::now();
            let rgb = render_chunks(a, &view, &chunks);
            let t1 = std::time::Instant::now();
            let full = crate::gui::render(g, &rgb, &hud, None);
            let t2 = std::time::Instant::now();
            let p = png(&full, crate::gui::WIDTH, crate::gui::HEIGHT);
            let t3 = std::time::Instant::now();
            let _b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &p);
            let t4 = std::time::Instant::now();
            t_eye.push((t1 - t0).as_secs_f64() * 1000.0);
            t_gui.push((t2 - t1).as_secs_f64() * 1000.0);
            t_png.push((t3 - t2).as_secs_f64() * 1000.0);
            t_b64.push((t4 - t3).as_secs_f64() * 1000.0);
        }
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (me, mg, mp, mb) = (med(t_eye), med(t_gui), med(t_png), med(t_b64));
        eprintln!(
            "BENCH (median of {n}): eye={me:.2}ms  gui={mg:.2}ms  png={mp:.2}ms ({} KB)  b64={mb:.2}ms  TOTAL_SNAP={:.2}ms",
            png_bytes.len() / 1024,
            me + mg + mp
        );
    }
}
