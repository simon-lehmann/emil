//! The panorama: Emil's ambient sight, a low-res first-person render of the
//! full sphere around his eyes. Era cut 2026-08-10 (perception): sight stops
//! being a tool call and becomes part of every observation — the `ping` tool
//! (removed the same day) survives only as the honesty pattern below.
//!
//! ## The shape
//!
//! Columns are compass bearing (48 columns, 7.5° apart, column 1 = north,
//! wrapping), rows are pitch (35 rows, +85° down to −85°, 5° apart), plus one
//! cell for each pole — straight up and straight down are single directions,
//! not rings, so they are single cells. Each cell is what the ray in that
//! direction reached:
//!
//! ```text
//! T7sw-6.15        log, 7 m, its south and west faces visible, cell 6.15
//! L5swd/T8sw-6.11  a leaf — and BEHIND it, seen through it, a log
//! .                sky / nothing within range
//! ```
//!
//! The trailing `col.row` is the cell's id: the model acts with the whole
//! token (`hit{target:"T8sw-6.15"}`) and [`PanoFrame::resolve`] maps it back
//! to the block, checking the kind code so a stale copy can never silently
//! hit a different block than the one named.
//!
//! ## The two numbers he reads (2026-08-14)
//!
//! The kind code is [`CODES`] — assigned once over the whole block registry,
//! never per frame. The distance is measured from where he STANDS to the
//! block, the same measure `hit` and `goto` compare against, so the number in
//! the token predicts what the tools do with it. Both were per-frame
//! conveniences before, and both cost him ten hours live (see the constants).
//!
//! ## Ways out
//!
//! A surface-only render has a hole in it: inside his own tunnel every cell
//! is a wall at 1–2 m, `goto` refuses anything that close, and there is
//! nothing in 1682 cells he can legally walk to. [`PanoFrame::ways`] closes
//! it — eight bearings, each answering "how far does solid floor run this
//! way, and where would that put me", as coordinates `goto` already takes.
//!
//! ## Honesty (the ping property, kept)
//!
//! Rays march [`crate::visibility::walk_voxels`] — the ONE traversal — and
//! stop at the first occluding voxel. Pass-through kinds (leaves, water,
//! glass) report themselves and let the ray continue: what is behind a
//! surface stays unknown until he digs. Unloaded chunks stop
//! a ray and report nothing. Faces are the entry faces of the rays that
//! actually reached the block — the complete set of faces he could click.
//!
//! Angular resolution is a real limit: at 32 m adjacent rays are ~4 blocks
//! apart and small things fall between them. Distant returns are weak returns;
//! going closer is his move, as in the game.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use azalea::registry::Registry;
use azalea::registry::builtin::BlockKind;
use azalea::{BlockPos, Vec3};

use crate::percept::WorldView;

/// How far the ambient sweep reaches, in blocks. Past this, walking IS
/// looking — the panorama refreshes as he moves.
pub const RADIUS: f64 = 32.0;
/// Bearing columns per row; 360/48 = 7.5° apart.
pub const YAW_COLS: usize = 48;
/// Pitch rows, +85°..−85° inclusive, 5° apart.
pub const PITCH_ROWS: usize = 35;
/// A cell reports at most this many pass-through links before the surface —
/// a canopy three leaves deep ends in "…": deeper is not visible in any
/// useful sense, and unbounded chains are unbounded tokens.
const CHAIN_CAP: usize = 3;

/// Kind → code, assigned ONCE over the whole block registry.
///
/// It used to be assigned per frame — first letter, extended until unique
/// among the kinds that happened to be in view — which made a code's meaning
/// depend on what else he could see. Live 2026-08-14: `S` meant Sandstone in
/// 331 frames, Stone in 185 and Sand in 180, and flipped referent between two
/// CONSECUTIVE frames 14 times, while he carried "S…" from one turn's
/// reasoning into the next (`C` was CoalOre and CopperOre the same way). A
/// short code that changes referent under a standing belief is worse than a
/// longer code that never does, so the universe is the registry, not the view.
///
/// Order is (length, name): the short names — the common terrain he stares at
/// all day — win the short codes, and the assignment is fixed for a given
/// block registry. Same shortest-unique-prefix rule as before, so `Stone` is
/// `St` and `Sandstone` is `Sa` for good.
static CODES: LazyLock<HashMap<BlockKind, String>> = LazyLock::new(|| {
    let mut names: Vec<(String, BlockKind)> =
        (0u32..).map_while(BlockKind::from_u32).map(|k| (format!("{k:?}"), k)).collect();
    names.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
    let mut taken: HashSet<String> = HashSet::new();
    let mut out: HashMap<BlockKind, String> = HashMap::new();
    for (name, kind) in names {
        let mut code = name[..1].to_string();
        let mut i = 1;
        while taken.contains(&code) && i < name.len() {
            code = format!("{}{}", &name[..1], name[1..=i].to_lowercase());
            i += 1;
        }
        let mut n = 2;
        while taken.contains(&code) {
            code = format!("{}{}", &name[..1], n);
            n += 1;
        }
        taken.insert(code.clone());
        out.insert(kind, code);
    }
    out
});

/// The eight bearings [`ways`] probes, north-first and clockwise — the same
/// order and the same words the rest of the harness uses for directions.
const BEARINGS: [(&str, f64); 8] = [
    ("n", 0.0),
    ("ne", 45.0),
    ("e", 90.0),
    ("se", 135.0),
    ("s", 180.0),
    ("sw", 225.0),
    ("w", 270.0),
    ("nw", 315.0),
];

/// One block a ray reported: a pass-through link or the terminal surface.
///
/// `dist` is measured from his FEET to the block's centre — what `hit`
/// compares against `REACH_DIST` and (within half a block) what `goto`
/// compares against [`crate::activity::ARRIVED_DIST`] — not the ray parameter
/// from his eye. The two differ by up to the 1.62 m of his own height, which
/// is the whole range in which the near cells live: a floor block rendered
/// `2 m` from the eye is 1 m from the feet, and `goto` calls that "already
/// there". He issued 391 such walks in one episode.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub kind: BlockKind,
    pub pos: BlockPos,
    pub dist: f64,
}

/// How far he could WALK along one bearing, and where that would put him.
///
/// `pos` is a standing spot — feet-level air with headroom over solid floor —
/// reached by a straight line of standable ground from where he is now, so
/// `dist` is walking distance, not sight distance. It is rendered as bare
/// coordinates because that is a `goto` target as it stands.
#[derive(Debug, Clone, PartialEq)]
pub struct Way {
    pub bearing: &'static str,
    pub dist: f64,
    pub pos: BlockPos,
}

/// One direction's worth of sight. Empty links = sky / out of range /
/// unloaded — nothing seen.
#[derive(Debug, Clone, Default)]
pub struct Cell {
    pub links: Vec<Link>,
}

/// A full sweep: the grid, the poles, per-block visible-face sets, and the
/// kind→code legend the render uses. Everything needed to render AND to
/// resolve an id back to a block, so the model can only ever act on exactly
/// what it was shown.
#[derive(Debug, Clone)]
pub struct PanoFrame {
    pub up: Cell,
    pub down: Cell,
    /// `[row][col]`, row 0 = +85°, col 0 = north.
    pub rows: Vec<Vec<Cell>>,
    /// Where he could walk, per bearing — bearings with no room are absent.
    pub ways: Vec<Way>,
    /// Visible-face bitmask per block, bit order `nsewud`.
    faces: HashMap<BlockPos, u8>,
    /// The kinds this frame shows, sorted by name, with their [`CODES`] code —
    /// the legend line is the frame's subset of a fixed table, never its own
    /// assignment (P7: deterministic).
    codes: Vec<(BlockKind, String)>,
}

const FACE_LETTERS: [char; 6] = ['n', 's', 'e', 'w', 'u', 'd'];

/// Entry face of a DDA step `prev → cur` (single-axis, adjacent voxels), as a
/// bit index into [`FACE_LETTERS`]. Stepping +x enters through the block's
/// west face, etc.
fn entry_face_bit(prev: BlockPos, cur: BlockPos) -> u8 {
    match (cur.x - prev.x, cur.y - prev.y, cur.z - prev.z) {
        (0, 0, 1) => 0,  // stepping south (+z) enters the north face
        (0, 0, -1) => 1, // north step → south face
        (-1, 0, 0) => 2, // west step → east face
        (1, 0, 0) => 3,  // east step → west face
        (0, -1, 0) => 4, // down step → top face
        (0, 1, 0) => 5,  // up step → underside
        _ => 7,          // non-adjacent (cannot happen off walk_voxels)
    }
}

fn is_air(kind: BlockKind) -> bool {
    matches!(kind, BlockKind::Air | BlockKind::CaveAir | BlockKind::VoidAir)
}

/// Unit direction for a bearing/pitch pair. Bearing 0 = north (−z), 90° =
/// east (+x); pitch +90 = up.
fn direction(yaw_deg: f64, pitch_deg: f64) -> Vec3 {
    let yaw = yaw_deg.to_radians();
    let pit = pitch_deg.to_radians();
    Vec3::new(yaw.sin() * pit.cos(), pit.sin(), -yaw.cos() * pit.cos())
}

/// Sweep the sphere from `eye`. Pure over a [`WorldView`], testable against a
/// fake world, deterministic over identical worlds (P7: fixed ray order, and
/// nothing rendered ever iterates a map).
pub fn sweep<W: WorldView + ?Sized>(world: &W, eye: Vec3) -> PanoFrame {
    // Rays leave the eye; distances are reported from the feet, because that
    // is where the acting surface measures from (see [`Link`]).
    let feet = Vec3::new(eye.x, eye.y - crate::visibility::EYE_HEIGHT, eye.z);
    let mut faces: HashMap<BlockPos, u8> = HashMap::new();
    let mut march = |dir: Vec3| -> Cell {
        let mut links: Vec<Link> = Vec::new();
        let mut prev = eye.to_block_pos_floor();
        let cap = (RADIUS * 3.0) as usize + 8;
        crate::visibility::walk_voxels(eye, dir, RADIUS, cap, &mut |pos, _t| {
            let Some(kind) = world.kind_at(pos) else {
                return false; // unloaded: unknown terrain stops the ray
            };
            let face_bit = entry_face_bit(prev, pos);
            prev = pos;
            if is_air(kind) {
                return true;
            }
            let solid = world.occludes_at(pos);
            // A run of the same pass-through kind reports once (its nearest
            // block): "L/L/L/T" says nothing "L/T" doesn't.
            let dup = !solid && links.last().is_some_and(|l| l.kind == kind);
            if (!dup && links.len() < CHAIN_CAP) || solid {
                if face_bit < 6 {
                    *faces.entry(pos).or_insert(0) |= 1 << face_bit;
                }
                if !dup {
                    links.push(Link { kind, pos, dist: feet.distance_to(pos.center()) });
                }
            }
            !solid && links.len() < CHAIN_CAP
        });
        // A chain that hit the cap without a surface saw only screens; keep
        // what was seen.
        Cell { links }
    };

    let up = march(Vec3::new(0.0, 1.0, 0.0));
    let down = march(Vec3::new(0.0, -1.0, 0.0));
    let mut rows: Vec<Vec<Cell>> = Vec::with_capacity(PITCH_ROWS);
    for r in 0..PITCH_ROWS {
        let pitch = 85.0 - (r as f64) * 5.0;
        let mut row = Vec::with_capacity(YAW_COLS);
        for c in 0..YAW_COLS {
            let yaw = (c as f64) * (360.0 / YAW_COLS as f64);
            row.push(march(direction(yaw, pitch)));
        }
        rows.push(row);
    }

    // Legend: every kind that appears, sorted by name, with the code CODES
    // already holds for it — this frame decides which kinds are listed, never
    // what a code means.
    let mut names: Vec<(String, BlockKind)> = {
        let mut seen: Vec<BlockKind> = Vec::new();
        let mut note = |c: &Cell| {
            for l in &c.links {
                if !seen.contains(&l.kind) {
                    seen.push(l.kind);
                }
            }
        };
        note(&up);
        note(&down);
        for row in &rows {
            for c in row {
                note(c);
            }
        }
        seen.into_iter().map(|k| (format!("{k:?}"), k)).collect()
    };
    names.sort();
    let codes: Vec<(BlockKind, String)> =
        names.into_iter().map(|(_, k)| (k, code_for(k).to_string())).collect();

    PanoFrame { up, down, rows, ways: ways(world, feet), faces, codes }
}

/// This kind's code, from the fixed table. Unknown only if the registry grew
/// under us, which the `?` states rather than papering over.
fn code_for(kind: BlockKind) -> &'static str {
    CODES.get(&kind).map(String::as_str).unwrap_or("?")
}

/// Can he stand here — feet in this voxel, head above it, solid ground under
/// it? Unloaded is not standable in any of the three: `occludes_at` calls
/// unknown terrain solid (right for sight, wrong for a floor), so each voxel
/// is checked for being loaded first.
///
/// Water and lava are not standing room even though neither occludes. Live
/// 2026-08-14, first ten minutes after this shipped: he was on an ocean floor,
/// the probe offered `n 10m` of submerged ground, and every walk he started
/// toward it was preempted by the out-of-air reflex. Swimming is `swim.rs`'s
/// job and drowning is a real cost — a way out has to be one he can breathe in.
fn standable<W: WorldView + ?Sized>(world: &W, p: BlockPos) -> bool {
    let clear = |q: BlockPos| {
        world
            .kind_at(q)
            .is_some_and(|k| !crate::percept::is_bulk_fluid(k) && !world.occludes_at(q))
    };
    let floor = |q: BlockPos| world.kind_at(q).is_some() && world.occludes_at(q);
    clear(p) && clear(p.up(1)) && floor(p.down(1))
}

/// How far solid floor runs from `feet` along each bearing, and where it ends.
///
/// A straight walk, one block-column at a time, allowing the one-block step up
/// and step down a player's legs allow: the line stops at the first column he
/// could not stand in — a wall, a ceiling, a drop, unloaded chunks. That makes
/// the reported spot a place he can actually reach on foot, not merely see;
/// `goto` still pathfinds it and may still say otherwise.
///
/// Corners are not cut: a diagonal step needs one of its two orthogonal
/// neighbours standable too, because a player cannot squeeze between two
/// blocks that meet at a corner. Bearings with no room at all are absent from
/// the result — an empty list means sealed in, which is a fact worth having.
fn ways<W: WorldView + ?Sized>(world: &W, feet: Vec3) -> Vec<Way> {
    let start = feet.to_block_pos_floor();
    let mut out = Vec::new();
    for (bearing, yaw) in BEARINGS {
        let dir = direction(yaw, 0.0);
        let mut cur = start;
        let mut best: Option<BlockPos> = None;
        for step in 1..=(RADIUS as i32) {
            let x = start.x + (dir.x * step as f64).round() as i32;
            let z = start.z + (dir.z * step as f64).round() as i32;
            if x == cur.x && z == cur.z {
                continue; // same column, the ray hasn't left it yet
            }
            let Some(next) = [0, 1, -1]
                .into_iter()
                .map(|dy| BlockPos::new(x, cur.y + dy, z))
                .find(|p| standable(world, *p))
            else {
                break;
            };
            if x != cur.x
                && z != cur.z
                && !standable(world, BlockPos::new(x, next.y, cur.z))
                && !standable(world, BlockPos::new(cur.x, next.y, z))
            {
                break; // the diagonal is a corner he cannot squeeze through
            }
            cur = next;
            best = Some(next);
        }
        // Only spots `goto` would actually walk to: a way it answers "already
        // there" is not a way out, it is the loop this exists to end.
        if let Some(pos) = best {
            let dist = feet.distance_to(pos.center_bottom());
            if dist > crate::activity::ARRIVED_DIST {
                out.push(Way { bearing, dist, pos });
            }
        }
    }
    out
}

impl PanoFrame {
    fn code_of(&self, kind: BlockKind) -> &str {
        code_for(kind)
    }

    fn faces_of(&self, pos: BlockPos) -> String {
        let bits = self.faces.get(&pos).copied().unwrap_or(0);
        FACE_LETTERS
            .iter()
            .enumerate()
            .filter(|(i, _)| bits & (1 << i) != 0)
            .map(|(_, ch)| *ch)
            .collect()
    }

    fn cell_str(&self, cell: &Cell, id: &str) -> String {
        if cell.links.is_empty() {
            return ".".into();
        }
        let body: Vec<String> = cell
            .links
            .iter()
            .map(|l| format!("{}{}{}", self.code_of(l.kind), l.dist.round() as i64, self.faces_of(l.pos)))
            .collect();
        format!("{}-{}", body.join("/"), id)
    }

    /// The ways-out line: every bearing with room to walk, as the coordinates
    /// `goto` takes. `none` when there is no room in any direction — sealed in
    /// is a fact, and an omitted line states nothing.
    fn ways_str(&self) -> String {
        if self.ways.is_empty() {
            return "open (straight walk, farthest standing spot): none".into();
        }
        let ways: Vec<String> = self
            .ways
            .iter()
            .map(|w| {
                format!(
                    "{} {}m {},{},{}",
                    w.bearing,
                    w.dist.round() as i64,
                    w.pos.x,
                    w.pos.y,
                    w.pos.z
                )
            })
            .collect();
        format!("open (straight walk, farthest standing spot): {}", ways.join(" | "))
    }

    /// Render as prompt lines: the legend, the ways out, the up cell, 35 grid
    /// rows north-first, the down cell. Single-space joined — padding is token
    /// spend.
    pub fn render(&self) -> Vec<String> {
        let legend: Vec<String> =
            self.codes.iter().map(|(k, c)| format!("{c}={k:?}")).collect();
        let mut out = Vec::with_capacity(PITCH_ROWS + 4);
        out.push(format!("legend: {} | cell: kind,dist_m,faces-id", legend.join(" ")));
        out.push(self.ways_str());
        out.push(format!("[ {} ]", self.cell_str(&self.up, "up")));
        for (r, row) in self.rows.iter().enumerate() {
            let cells: Vec<String> = row
                .iter()
                .enumerate()
                .map(|(c, cell)| self.cell_str(cell, &format!("{}.{}", c + 1, r + 1)))
                .collect();
            out.push(format!("[ {} ]", cells.join(" ")));
        }
        out.push(format!("[ {} ]", self.cell_str(&self.down, "down")));
        out
    }

    /// Map a cell token back to the block it names. Accepts the id alone
    /// (`"13.16"`, `"up"`), or any single link copied whole (`"T8sw-6.15"`) —
    /// the kind code is then CHECKED against the cell, so a token can only
    /// ever resolve to the block it displayed. A full multi-link copy
    /// (`"L5swd/T8sw-6.11"`) resolves to the nearest link, which is what a
    /// click reaches first. An optional `:face` suffix is stripped (the body
    /// picks a reachable face from the visible set).
    pub fn resolve(&self, raw: &str) -> Option<(BlockPos, BlockKind)> {
        let t = raw.trim();
        let t = t.split(':').next().unwrap_or(t).trim();
        let (body, id) = match t.rsplit_once('-') {
            Some((b, i)) => (b, i),
            None => ("", t),
        };
        let cell = if id.eq_ignore_ascii_case("up") {
            &self.up
        } else if id.eq_ignore_ascii_case("down") {
            &self.down
        } else {
            let (c, r) = id.split_once('.')?;
            let c: usize = c.parse().ok()?;
            let r: usize = r.parse().ok()?;
            self.rows.get(r.checked_sub(1)?)?.get(c.checked_sub(1)?)?
        };
        let segments: Vec<&str> = body.split('/').filter(|s| !s.is_empty()).collect();
        let link = match segments.as_slice() {
            [] => cell.links.first()?,
            [one] => {
                let code: String = one.chars().take_while(|ch| ch.is_ascii_alphabetic()).collect();
                cell.links.iter().find(|l| self.code_of(l.kind) == code)?
            }
            _ => cell.links.first()?,
        };
        Some((link.pos, link.kind))
    }
}

/// Which side of a block a face letter is on: the north face is its −z side,
/// the up face its +y side. Mirrors [`entry_face_bit`] — a ray stepping south
/// (+z) enters the block's NORTH face, so that face looks back north.
fn face_offset(f: char) -> Option<(i32, i32, i32)> {
    Some(match f {
        'n' => (0, 0, -1),
        's' => (0, 0, 1),
        'e' => (1, 0, 0),
        'w' => (-1, 0, 0),
        'u' => (0, 1, 0),
        'd' => (0, -1, 0),
        _ => return None,
    })
}

/// The faces a rendered token says it shows, in the order it shows them —
/// pure syntax over the token he was handed, not a fresh world read. An
/// explicit `:face` suffix wins over the rendered set: it is him naming one of
/// the faces the token already offered.
///
/// `St1u-down` → `['u']`, `St3sw-6.15` → `['s','w']`, `St3sw-6.15:w` → `['w']`.
/// A multi-link chain reports the NEAREST link's faces, matching
/// [`PanoFrame::resolve`], which returns that link's block.
pub fn token_faces(raw: &str) -> Vec<char> {
    let t = raw.trim();
    if let Some((_, suffix)) = t.split_once(':') {
        let picked: Vec<char> =
            suffix.trim().chars().filter(|c| face_offset(*c).is_some()).collect();
        if !picked.is_empty() {
            return picked;
        }
    }
    let t = t.split(':').next().unwrap_or(t);
    let body = match t.rsplit_once('-') {
        Some((b, _)) => b,
        None => return Vec::new(),
    };
    let Some(seg) = body.split('/').next() else { return Vec::new() };
    // `<code><dist><faces>`: the faces are the trailing letters, after the
    // digits that separate them from the kind code.
    let after_digits = match seg.rfind(|c: char| c.is_ascii_digit()) {
        Some(i) => &seg[i + 1..],
        None => return Vec::new(),
    };
    after_digits.chars().filter(|c| face_offset(*c).is_some()).collect()
}

/// Where a block placed against this token goes: the cell on the far side of
/// one of the faces it shows.
///
/// This is the vanilla right-click — you never name the empty cell a block
/// goes into, you point at a FACE and the block appears on that side — and the
/// panorama has been rendering those faces all along. `prefer` breaks a tie
/// between several visible faces (the caller passes his own feet cell, so the
/// gesture that puts a block under himself resolves the same way no matter
/// what order the faces happened to render in).
///
/// `None` when the token showed no face: nothing to place against.
pub fn place_cell(raw: &str, anchor: BlockPos, prefer: Option<BlockPos>) -> Option<BlockPos> {
    let cells: Vec<BlockPos> = token_faces(raw)
        .into_iter()
        .filter_map(face_offset)
        .map(|(dx, dy, dz)| BlockPos::new(anchor.x + dx, anchor.y + dy, anchor.z + dz))
        .collect();
    cells.iter().find(|c| Some(**c) == prefer).copied().or_else(|| cells.first().copied())
}

/// Does this string look like a panorama cell token? Pure syntax, no world —
/// the dispatch half of [`PanoFrame::resolve`]: `"13.16"`, `"T8sw-6.15"`,
/// `"G1u-down"`, with an optional `:face` suffix. Coordinates (`"12,68,-4"`)
/// and object refs (`"#3"`) never match (no `,`, and a bare number has no
/// `.`). A bare `"up"`/`"down"` does NOT match either: a direction word alone
/// is not a target (the `underfoot` lesson) — the pole cells are addressed by
/// the full token as rendered, kind code included.
pub fn is_cell_token(raw: &str) -> bool {
    let t = raw.trim();
    let t = t.split(':').next().unwrap_or(t).trim();
    if t.is_empty() || t.contains(',') || t.contains(char::is_whitespace) {
        return false;
    }
    if let Some((body, id)) = t.rsplit_once('-')
        && !body.is_empty()
        && (id.eq_ignore_ascii_case("up") || id.eq_ignore_ascii_case("down")) {
            return true;
        }
    let id = t.rsplit_once('-').map(|(_, i)| i).unwrap_or(t);
    match id.split_once('.') {
        Some((c, r)) => {
            !c.is_empty()
                && !r.is_empty()
                && c.chars().all(|ch| ch.is_ascii_digit())
                && r.chars().all(|ch| ch.is_ascii_digit())
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::percept::fake::FakeWorld;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3::new(x, y, z)
    }

    /// The prototype scene: grass plain, oak NE with the trunk inside the
    /// canopy, a face-on wall south, an oblique wall east, a corner boulder
    /// SW, a sunken pool west over dirt.
    fn scene() -> (FakeWorld, Vec3) {
        use BlockKind as K;
        let mut w = FakeWorld::new();
        w.ground(62, 24, K::Dirt);
        w.ground(63, 24, K::GrassBlock);
        for y in 64..=68 {
            w.set(BlockPos::new(5, y, -6), K::OakLog);
        }
        for x in 3..=7 {
            for y in 67..=69 {
                for z in -8..=-4 {
                    if !(x == 5 && z == -6) {
                        w.set(BlockPos::new(x, y, z), K::OakLeaves);
                    }
                }
            }
        }
        for x in -6..=6 {
            for y in 64..=66 {
                w.set(BlockPos::new(x, y, 10), K::Stone);
            }
        }
        for z in -3..=5 {
            for y in 64..=66 {
                w.set(BlockPos::new(9, y, z), K::Stone);
            }
        }
        for x in -6..=-5 {
            for y in 64..=65 {
                for z in 6..=7 {
                    w.set(BlockPos::new(x, y, z), K::Stone);
                }
            }
        }
        for x in -9..=-5 {
            for z in -2..=2 {
                w.set(BlockPos::new(x, 63, z), K::Water);
            }
        }
        (w, v(0.5, 65.1, 0.5))
    }

    /// The ping property, kept: nothing behind a surface is ever reported.
    #[test]
    fn a_sweep_never_reports_through_solid_ground() {
        let (mut w, eye) = scene();
        w.set(BlockPos::new(0, 61, 0), BlockKind::IronOre); // buried
        let f = sweep(&w, eye);
        let all = |f: &PanoFrame| {
            let mut v: Vec<BlockKind> = Vec::new();
            for c in f.rows.iter().flatten().chain([&f.up, &f.down]) {
                v.extend(c.links.iter().map(|l| l.kind));
            }
            v
        };
        assert!(all(&f).iter().all(|k| *k != BlockKind::IronOre), "buried ore must not render");
        assert!(all(&f).iter().all(|k| *k != BlockKind::Dirt), "the dirt UNDER the turf is hidden");
    }

    /// Wood is visible through the canopy: some cell chains leaf → log.
    #[test]
    fn the_trunk_shows_through_the_leaves() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        let chained = f.rows.iter().flatten().any(|c| {
            c.links.len() >= 2
                && c.links[0].kind == BlockKind::OakLeaves
                && c.links.iter().any(|l| l.kind == BlockKind::OakLog)
        });
        assert!(chained, "a leaf/log chain must exist somewhere in the canopy");
    }

    /// Faces are exact: a continuous wall seen at an angle shows ONLY the
    /// face toward him; a free-standing corner shows two.
    #[test]
    fn faces_flat_wall_one_corner_two() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        // East wall (x=9, continuous in z): only its west face is exposed.
        for z in -3..=5 {
            for y in 64..=66 {
                let fs = f.faces_of(BlockPos::new(9, y, z));
                assert!(fs.is_empty() || fs == "w", "east wall block showed '{fs}'");
            }
        }
        // The SW boulder's near corner shows north AND east.
        let corner = f.faces_of(BlockPos::new(-5, 64, 6));
        assert!(corner.contains('n') && corner.contains('e'), "corner faces: '{corner}'");
    }

    /// The poles are single cells: down is the block he stands on, up is sky
    /// in the open — and the ring rows next to the poles carry full columns.
    #[test]
    fn poles_and_their_rings() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        assert!(f.up.links.is_empty(), "open sky above");
        assert_eq!(f.down.links.first().map(|l| l.kind), Some(BlockKind::GrassBlock));
        assert_eq!(f.rows.len(), PITCH_ROWS);
        assert!(f.rows.iter().all(|r| r.len() == YAW_COLS));
        // The −85° ring sees the ground right around his feet.
        assert!(f.rows[PITCH_ROWS - 1].iter().all(|c| !c.links.is_empty()));
    }

    /// Render → resolve round-trip: every rendered non-sky token resolves,
    /// and resolves to a block of exactly the kind the token displayed.
    #[test]
    fn every_rendered_token_resolves_to_its_own_kind() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        let mut checked = 0;
        // Cell rows only: the legend and the ways-out line are prose about the
        // frame, not cells of it.
        for line in f.render().iter().filter(|l| l.starts_with('[')) {
            for tok in line.trim_matches(['[', ']', ' ']).split_whitespace() {
                if tok == "." {
                    continue;
                }
                assert!(is_cell_token(tok), "rendered token not recognized: {tok}");
                let (pos, kind) = f.resolve(tok).unwrap_or_else(|| panic!("unresolvable: {tok}"));
                // The token's first segment code is the kind resolve returns
                // (nearest link wins on a full copy).
                let code: String =
                    tok.split('/').next().unwrap().chars().take_while(|c| c.is_ascii_alphabetic()).collect();
                assert_eq!(f.code_of(kind), code, "token {tok} resolved off-kind at {pos:?}");
                checked += 1;
            }
        }
        assert!(checked > 100, "the scene renders plenty of tokens ({checked})");
    }

    /// A single-link copy is kind-checked: a token naming a kind the cell
    /// does not show resolves to nothing rather than to a different block.
    #[test]
    fn a_stale_kind_code_refuses_instead_of_hitting_something_else() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        // Find a grass cell and ask for stone at its id.
        let (id, _) = f
            .rows
            .iter()
            .enumerate()
            .flat_map(|(r, row)| row.iter().enumerate().map(move |(c, cell)| ((c, r), cell)))
            .find(|(_, cell)| cell.links.first().is_some_and(|l| l.kind == BlockKind::GrassBlock))
            .expect("grass in view");
        let stone_code = f.code_of(BlockKind::Stone).to_string();
        let tok = format!("{}9-{}.{}", stone_code, id.0 + 1, id.1 + 1);
        assert_eq!(f.resolve(&tok), None, "{tok} must refuse, the cell shows grass");
    }

    /// A placement token reads its faces off the token he was handed, and the
    /// block goes on the far side of one.
    #[test]
    fn a_token_places_against_the_face_it_shows() {
        let anchor = BlockPos::new(57, 2, 23);
        // The block under his feet shows only its top: the placement goes on
        // top of it — which is the cell he is standing in.
        assert_eq!(token_faces("St1u-down"), vec!['u']);
        assert_eq!(place_cell("St1u-down", anchor, None), Some(BlockPos::new(57, 3, 23)));
        // Its south face is showing, so he is standing south of it: the block
        // lands on that side, between him and the wall.
        assert_eq!(place_cell("St3s-6.15", anchor, None), Some(BlockPos::new(57, 2, 24)));
        // Several faces: an explicit `:face` picks one of the ones shown.
        assert_eq!(token_faces("St3sw-6.15"), vec!['s', 'w']);
        assert_eq!(place_cell("St3sw-6.15:w", anchor, None), Some(BlockPos::new(56, 2, 23)));
        // A chain reports the NEAREST link's faces — the block `resolve` returns.
        assert_eq!(token_faces("L5swd/T8sw-6.11"), vec!['s', 'w', 'd']);
        // No face shown, nothing to place against.
        assert_eq!(place_cell("St3-6.15", anchor, None), None);
    }

    /// End to end through the real geometry, not through my reading of the
    /// face convention: sweep a scene, take the token the render actually
    /// produced for the ground, and place against it. The block must land in
    /// the cell his feet occupy — that is the whole gesture.
    #[test]
    fn placing_against_the_rendered_ground_token_lands_at_his_feet() {
        // The tunnel scene, not `scene()`: the prototype scene's eye sits at
        // 65.1 over ground at y=63, which floors his feet INTO the ground —
        // fine for the sight assertions it was written for, not a posture a
        // standing player is ever in.
        let (w, eye) = tunnel();
        let f = sweep(&w, eye);
        let down = f.render().last().expect("the down pole renders").clone();
        let tok = down.trim_matches(['[', ']', ' ']).to_string();
        assert!(is_cell_token(&tok), "the down pole rendered {tok}");
        let (anchor, _) = f.resolve(&tok).expect("it resolves");
        let feet = Vec3::new(eye.x, eye.y - crate::visibility::EYE_HEIGHT, eye.z)
            .to_block_pos_floor();
        assert_eq!(
            place_cell(&tok, anchor, Some(feet)),
            Some(feet),
            "token {tok} anchored at {anchor:?} must place into the feet cell {feet:?}"
        );
        // And with no preference at all, the ground's only visible face is its
        // top, so the answer is the same.
        assert_eq!(place_cell(&tok, anchor, None), Some(feet));
    }

    /// The tie-break is the gesture, not the render order: when one of the
    /// faces would put the block where he stands, that face wins however the
    /// letters happened to come out.
    #[test]
    fn the_face_that_reaches_his_own_feet_wins_the_tie() {
        let anchor = BlockPos::new(57, 2, 23);
        let feet = BlockPos::new(57, 3, 23);
        // `n` renders first, but `u` is the one that reaches his feet.
        assert_eq!(token_faces("St1nu-down"), vec!['n', 'u']);
        assert_eq!(place_cell("St1nu-down", anchor, Some(feet)), Some(feet));
        // With no preference the render order stands.
        assert_eq!(
            place_cell("St1nu-down", anchor, None),
            Some(BlockPos::new(57, 2, 22))
        );
        // An explicit face still wins over the preference — he named it.
        assert_eq!(
            place_cell("St1nu-down:n", anchor, Some(feet)),
            Some(BlockPos::new(57, 2, 22))
        );
    }

    /// Token syntax is disjoint from every other target form.
    #[test]
    fn cell_tokens_do_not_swallow_other_syntaxes() {
        for yes in ["13.16", "T8sw-6.15", "L5swd/T8sw-6.11", "G1u-down", "S9w-13.16:w"] {
            assert!(is_cell_token(yes), "{yes} is a cell token");
        }
        // Bare direction words stay refusable prose — the `underfoot` lesson.
        for no in ["12,68,-4", "12 68 -4", "#3", "3", "Zombie", "Simon", "", "OakLog", "up", "down"]
        {
            assert!(!is_cell_token(no), "{no} must NOT read as a cell token");
        }
    }

    /// The human checkpoint, as a runnable artefact:
    /// `cargo test -p emil-bot print_the_panorama -- --nocapture` prints the
    /// render for a real scene. Read it and judge whether you could aim from
    /// it — that is the game he plays with it.
    #[test]
    fn print_the_panorama_for_a_real_scene() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        println!("\n===== see =====");
        for line in f.render() {
            println!("{line}");
        }
        // And the scene that broke him: inside his own 1-wide tunnel, where
        // every cell is a wall at 1–2 m and the ways-out line is the only
        // thing in the frame he can walk to.
        let (tw, teye) = tunnel();
        let tf = sweep(&tw, teye);
        println!("\n===== see (inside his own tunnel) =====");
        for line in tf.render().iter().take(2) {
            println!("{line}");
        }
        println!("(… {} cell rows)", tf.rows.len());
    }

    /// A 1×2 corridor running east through solid stone, him standing in it.
    fn tunnel() -> (FakeWorld, Vec3) {
        use BlockKind as K;
        let mut w = FakeWorld::new();
        for x in -4..=20 {
            for y in 58..=70 {
                for z in -4..=4 {
                    w.set(BlockPos::new(x, y, z), K::Stone);
                }
            }
        }
        for x in 0..=16 {
            w.set(BlockPos::new(x, 64, 0), K::CaveAir);
            w.set(BlockPos::new(x, 65, 0), K::CaveAir);
        }
        (w, v(0.5, 65.62, 0.5))
    }

    /// The whole point of the ways line: in a corridor the matrix is wall
    /// skin, and the one direction with floor under it is named as ground he
    /// can walk to — the corridor's far END renders as a cell, but a cell is a
    /// block, and the walkable spot in front of it is not one.
    #[test]
    fn inside_a_tunnel_the_ways_line_names_the_corridor() {
        let (w, eye) = tunnel();
        let f = sweep(&w, eye);
        assert_eq!(f.ways.len(), 1, "only east has floor: {:?}", f.ways);
        let east = &f.ways[0];
        assert_eq!(east.bearing, "e");
        assert!(east.dist > 10.0, "the corridor is 16 long, the way ran {:.1} m", east.dist);
        assert!(standable(&w, east.pos), "the way names a spot he cannot stand in");
        assert_eq!(east.pos, BlockPos::new(16, 64, 0), "the way ends at the dead end");
    }

    /// The floor he stands on is never a destination: dug one block into a
    /// wall, the cell under his feet reads as the touching block it is and the
    /// one step east is the only thing offered as somewhere to go. This is the
    /// frame he answered with `goto{target:"S2u-4.35"}` 85 times.
    #[test]
    fn the_block_underfoot_is_never_offered_as_a_way() {
        use BlockKind as K;
        let mut w = FakeWorld::new();
        for x in -4..=4 {
            for y in 58..=70 {
                for z in -4..=4 {
                    w.set(BlockPos::new(x, y, z), K::Stone);
                }
            }
        }
        for x in 0..=2 {
            w.set(BlockPos::new(x, 64, 0), K::CaveAir);
            w.set(BlockPos::new(x, 65, 0), K::CaveAir);
        }
        let f = sweep(&w, v(0.5, 65.62, 0.5));
        let floor = f.down.links.first().expect("floor underfoot");
        assert_eq!(floor.pos, BlockPos::new(0, 63, 0));
        assert!(floor.dist < 1.2, "the floor reads {:.2} m — goto refuses it", floor.dist);
        assert_eq!(f.ways.len(), 1, "the one step east is still a step: {:?}", f.ways);
        assert!(f.ways.iter().all(|way| way.pos != floor.pos), "the floor was offered as a way");
    }

    /// P7: byte-identical render across rebuilt worlds.
    #[test]
    fn a_sweep_renders_identically_across_rebuilt_worlds() {
        let render = || {
            let (w, eye) = scene();
            sweep(&w, eye).render().join("\n")
        };
        let first = render();
        for _ in 0..4 {
            assert_eq!(render(), first, "same world, different bytes");
        }
    }

    /// A code means one kind, in every frame, whatever else is in view.
    ///
    /// The live failure this pins: `S` was Sandstone, Stone and Sand in the
    /// same episode, changing between consecutive frames, while he carried a
    /// belief about "S…" across turns.
    #[test]
    fn a_kind_keeps_its_code_when_the_view_changes() {
        use BlockKind as K;
        let code_in = |kinds: &[K]| {
            let mut w = FakeWorld::new();
            w.ground(63, 24, K::Stone);
            for (i, k) in kinds.iter().enumerate() {
                w.set(BlockPos::new(3 + i as i32, 65, 0), *k);
            }
            let f = sweep(&w, v(0.5, 65.1, 0.5));
            kinds.iter().map(|k| f.code_of(*k).to_string()).collect::<Vec<_>>()
        };
        // Sand alone, then Sand beside the two kinds that used to steal its
        // code — the assignment must not move.
        assert_eq!(code_in(&[K::Sand]), vec!["S"]);
        assert_eq!(code_in(&[K::Sand, K::Sandstone, K::Stone]), vec!["S", "Sa", "St"]);
        assert_eq!(code_in(&[K::Sandstone]), vec!["Sa"]);
        assert_eq!(code_in(&[K::CoalOre, K::CopperOre]), code_in(&[K::CoalOre, K::CopperOre]));
        assert_ne!(code_for(K::CoalOre), code_for(K::CopperOre));
    }

    /// Every kind in the registry gets a code, and no two share one — the
    /// table is the whole universe, so a kind he meets underground can never
    /// arrive without one.
    #[test]
    fn the_code_table_covers_the_registry_without_collisions() {
        let mut seen: HashSet<&str> = HashSet::new();
        for code in CODES.values() {
            assert!(seen.insert(code), "two kinds share the code {code}");
        }
        assert!(CODES.len() > 500, "only {} kinds in the table", CODES.len());
        assert_eq!(code_for(BlockKind::Stone), "St");
        assert!(!CODES.values().any(|c| c == "?"), "'?' is the unknown marker, never a code");
    }

    /// Distance is measured from the feet, not the eye: the block he stands on
    /// reads as the touching block it is, and the tools agree with the number.
    #[test]
    fn distance_is_measured_from_his_feet() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        let floor = f.down.links.first().expect("ground under him");
        assert!(
            floor.dist < 1.2,
            "the block underfoot reads {:.2} m — goto refuses anything under {}",
            floor.dist,
            crate::activity::ARRIVED_DIST
        );
        // A far wall is unchanged by the origin swap (the two differ by his
        // height, which only matters up close).
        let far = f
            .rows
            .iter()
            .flatten()
            .flat_map(|c| c.links.iter())
            .find(|l| l.pos == BlockPos::new(9, 65, 0))
            .expect("the east wall is in view");
        assert!((far.dist - 8.5).abs() < 1.0, "east wall at {:.2} m", far.dist);
    }

    /// The ways-out line names ground he could walk to, in the directions that
    /// have room — and every spot it names is far enough that `goto` will take
    /// it rather than answer "already standing there".
    #[test]
    fn open_ways_name_walkable_ground_goto_would_accept() {
        let (w, eye) = scene();
        let f = sweep(&w, eye);
        assert!(!f.ways.is_empty(), "an open plain has ways out");
        for way in &f.ways {
            assert!(
                way.dist > crate::activity::ARRIVED_DIST,
                "{} at {:.2} m is inside goto's no-op radius",
                way.bearing,
                way.dist
            );
            assert!(standable(&w, way.pos), "{} names a spot he cannot stand in", way.bearing);
        }
        // North is open plain: the walk runs the full sweep. South is walled
        // at z=10, so it stops short of it.
        let north = f.ways.iter().find(|w| w.bearing == "n").expect("north is open");
        assert!(north.dist > 20.0, "north ran only {:.1} m", north.dist);
        let south = f.ways.iter().find(|w| w.bearing == "s").expect("south has floor");
        assert!(south.pos.z < 10, "south walked into the wall at z=10");
    }

    /// Sealed in his own pocket: no bearing has room, and the line says so
    /// rather than going missing. This is the state he spent four hours in.
    #[test]
    fn a_sealed_pocket_reports_no_ways_out() {
        use BlockKind as K;
        let mut w = FakeWorld::new();
        // Solid stone everywhere around a 1×2 hole at (0,64..65,0).
        for x in -3..=3 {
            for y in 60..=70 {
                for z in -3..=3 {
                    w.set(BlockPos::new(x, y, z), K::Stone);
                }
            }
        }
        w.set(BlockPos::new(0, 64, 0), K::Air);
        w.set(BlockPos::new(0, 65, 0), K::Air);
        let f = sweep(&w, v(0.5, 65.62, 0.5));
        assert!(f.ways.is_empty(), "a sealed pocket has no way out: {:?}", f.ways);
        assert!(f.render()[1].ends_with("none"), "the line states it: {}", f.render()[1]);
    }

    /// Submerged ground is not a way out: he cannot breathe there, and the
    /// out-of-air reflex takes the body off any walk he starts toward it.
    #[test]
    fn a_flooded_direction_is_not_a_way_out() {
        use BlockKind as K;
        let mut w = FakeWorld::new();
        w.ground(63, 24, K::Stone);
        // Everything north of him is under two blocks of water.
        for z in -12..=-1 {
            for x in -2..=2 {
                for y in 64..=65 {
                    w.set(BlockPos::new(x, y, z), K::Water);
                }
            }
        }
        let f = sweep(&w, v(0.5, 65.62, 0.5));
        assert!(
            !f.ways.iter().any(|way| way.bearing == "n"),
            "north is ocean floor, not walkable ground: {:?}",
            f.ways
        );
        assert!(f.ways.iter().any(|way| way.bearing == "s"), "dry south is still a way");
    }

    /// A diagonal way never squeezes between two blocks meeting at a corner —
    /// a spot he could see past but not walk through.
    #[test]
    fn a_diagonal_way_does_not_cut_a_corner() {
        use BlockKind as K;
        let mut w = FakeWorld::new();
        w.ground(63, 24, K::Stone);
        // Pillars at the two orthogonal neighbours of the NE diagonal, leaving
        // only the corner gap open.
        for y in 64..=65 {
            w.set(BlockPos::new(1, y, 0), K::Stone);
            w.set(BlockPos::new(0, y, -1), K::Stone);
        }
        let f = sweep(&w, v(0.5, 65.62, 0.5));
        assert!(
            !f.ways.iter().any(|way| way.bearing == "ne"),
            "NE squeezed through a corner: {:?}",
            f.ways
        );
        assert!(f.ways.iter().any(|way| way.bearing == "s"), "south is still open");
    }

    /// Unloaded terrain stops rays and renders nothing — a sweep in a fully
    /// unknown world is all sky, never a report across missing chunks.
    #[test]
    fn unloaded_terrain_reports_nothing() {
        let w = FakeWorld::new();
        let f = sweep(&w, v(0.5, 65.1, 0.5));
        assert!(f.rows.iter().flatten().all(|c| c.links.is_empty()));
    }
}

#[cfg(test)]
mod perf {
    use super::*;
    use crate::percept::fake::FakeWorld;

    /// The sweep runs on the tick thread next to the visibility pass, so the
    /// worst case (standing in the open — sky rays run full length) is a real
    /// budget, same bar as `ping`'s.
    #[test]
    fn worst_case_sweep_is_affordable() {
        let mut w = FakeWorld::new();
        w.ground(63, 110, azalea::registry::builtin::BlockKind::GrassBlock);
        let t = std::time::Instant::now();
        let f = sweep(&w, Vec3::new(0.5, 65.1, 0.5));
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        println!("pano sweep in the open: {} rows in {ms:.1}ms", f.rows.len());
        assert!(ms < 50.0, "worst-case sweep took {ms:.1}ms — too slow for the tick thread");
    }
}
