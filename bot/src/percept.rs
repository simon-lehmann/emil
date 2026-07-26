//! One visibility pass per observation — the single source of truth for what
//! Emil can see (OBSERVATION_OVERHAUL.md §2 "one source of truth", P1/P2).
//!
//! Before this module there were two independent visibility computations: the
//! tick thread's notable-block sweep (which fed `nearby_blocks` and every hint
//! derived from it) and the mine planner's own `find_blocks` + `sees_block`
//! scan. They used different origins (one of them a *cached* origin from up to
//! half a second and several blocks ago), different radii (24 vs 32) and
//! different candidate budgets (96 vs 256), so the observation could say
//! "a SpruceLog is 2m away" in the same turn the mine planner said "no
//! SpruceLog in sight within 32 blocks". See `P0` in the plan.
//!
//! Everything here hangs off ONE `VisiblePass`: one eye position, one occlusion
//! predicate, one memo of per-block sight verdicts. The renderer, the object
//! grouper and every tool that resolves a target read that pass. Anything
//! rendered is resolvable and anything resolvable is rendered, by construction.
//!
//! The pass is generic over a [`WorldView`] so the whole thing — sight gate,
//! grouping, surface shadowcast — is testable against a fake
//! world without a Minecraft server.

use std::collections::{HashMap, HashSet};

use azalea::registry::builtin::BlockKind;
use azalea::{BlockPos, Vec3};

use crate::visibility::{eye, sees_block_with};

/// How far the one pass looks for notable blocks. Deliberately equal to the
/// `mine_block` radius ceiling: the tool can never ask about something the
/// observation did not consider.
pub const VIS_RADIUS: f64 = 32.0;
/// Candidate budget for the notable sweep (raycasts are not free). Solids
/// only: bulk fluids have their own budget below.
pub const NOTABLE_BUDGET: usize = 256;
/// Candidate budget for bulk fluids (water/lava). A pond is hundreds of
/// blocks of one substance — letting them compete with solids starved the
/// whole notable budget (256 nearest all water; the forest behind the pond
/// vanished from perception, P1). Fluids come in through their own channel.
pub const FLUID_BUDGET: usize = 64;
/// Half-extent of the surface grid: `2*SURFACE_HALF+1` columns per side.
pub const SURFACE_HALF: i32 = 7;
/// How far above/below the feet a surface column is probed for its top block.
const SURFACE_UP: i32 = 6;
const SURFACE_DOWN: i32 = 10;
/// How far `sounds` listens. Hearing is not sight: it is not LOS-gated, which
/// is exactly why it may only ever yield a direction and a loudness band.
const HEARING_RADIUS: f64 = 20.0;

// ---------------------------------------------------------------------------
// World access
// ---------------------------------------------------------------------------

/// Read-only voxel access, abstracted so the sight rules can be tested.
///
/// `None` from [`WorldView::kind_at`] means an UNLOADED chunk — unknown
/// terrain, not air, and it occludes.
pub trait WorldView {
    fn kind_at(&self, bp: BlockPos) -> Option<BlockKind>;
    /// Does this voxel block sight? Unloaded occludes.
    fn occludes_at(&self, bp: BlockPos) -> bool;
    /// Positions of `kind` near `origin`, nearest-first, at most `budget`
    /// candidates examined. This is the world's spatial index (x-ray!) — every
    /// result still has to pass the sight gate.
    fn find_kind(&self, origin: BlockPos, kind: BlockKind, budget: usize) -> Vec<BlockPos>;
    /// Positions of any notable SOLID kind near `origin` (same contract as
    /// above). Bulk fluids never count against this budget — they are fetched
    /// per kind via [`WorldView::find_kind`] with [`FLUID_BUDGET`] (P1).
    fn find_notable(&self, origin: BlockPos, budget: usize) -> Vec<BlockPos>;
}

/// Bulk fluids: excluded from the solid notable budget, perceived through
/// their own capped channel.
pub fn is_bulk_fluid(kind: BlockKind) -> bool {
    matches!(kind, BlockKind::Water | BlockKind::Lava)
}

/// Position as a totally ordered sort key — the distance tie-break every
/// rendered ordering uses (P7).
fn pos_key(p: BlockPos) -> (i32, i32, i32) {
    (p.x, p.y, p.z)
}

/// [`WorldView`] over azalea's live chunk storage. The ONLY adapter used in the
/// running bot — every sight question in the process funnels through it.
pub struct LiveWorld<'a>(pub &'a azalea::world::World);

impl WorldView for LiveWorld<'_> {
    fn kind_at(&self, bp: BlockPos) -> Option<BlockKind> {
        self.0.get_block_state(bp).map(|s| s.as_block_kind())
    }

    fn occludes_at(&self, bp: BlockPos) -> bool {
        // Unloaded occludes: unknown terrain is not transparent terrain.
        self.0
            .get_block_state(bp)
            .map_or(true, crate::visibility::state_occludes)
    }

    fn find_kind(&self, origin: BlockPos, kind: BlockKind, budget: usize) -> Vec<BlockPos> {
        let states: azalea::block::BlockStates = kind.into();
        self.0.find_blocks(origin, &states).take(budget).collect()
    }

    fn find_notable(&self, origin: BlockPos, budget: usize) -> Vec<BlockPos> {
        // NOTABLE_STATES includes water/lava (v1's nearby list wants them);
        // filter them out BEFORE the budget bites, or a pond eats every slot.
        self.0
            .find_blocks(origin, &crate::activity::NOTABLE_STATES)
            .filter(|&bp| !self.kind_at(bp).is_some_and(is_bulk_fluid))
            .take(budget)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

/// One turn's visibility computation. Construct once per observation, ask it
/// everything, then freeze it into a [`VisibleSet`].
pub struct VisiblePass<'w, W: WorldView + ?Sized> {
    world: &'w W,
    pub feet: Vec3,
    pub eye: Vec3,
    memo: HashMap<BlockPos, bool>,
    /// Raycasts actually cast — instrumentation for the P0 investigation and a
    /// cheap regression guard against the sweep getting expensive again.
    pub rays: u32,
}

impl<'w, W: WorldView + ?Sized> VisiblePass<'w, W> {
    pub fn new(world: &'w W, feet: Vec3) -> Self {
        Self { world, feet, eye: eye(feet), memo: HashMap::new(), rays: 0 }
    }

    /// The sight gate. Memoized: within one pass a block has exactly one
    /// verdict, so two consumers can never disagree about it.
    pub fn sees(&mut self, bp: BlockPos) -> bool {
        if let Some(&v) = self.memo.get(&bp) {
            return v;
        }
        let world = self.world;
        let v = sees_block_with(|p| world.occludes_at(p), self.eye, bp);
        self.rays += 1;
        self.memo.insert(bp, v);
        v
    }

    fn dist(&self, bp: BlockPos) -> f64 {
        self.feet.distance_to(bp.center())
    }

    /// Every notable block the eye can reach, nearest-first. Solids and bulk
    /// fluids draw on separate candidate budgets (P1): a pond is hundreds of
    /// blocks of one substance, and when they shared one budget the 256
    /// nearest candidates could all be water while the forest on the far bank
    /// never even reached the sight gate.
    pub fn notable(&mut self, radius: f64) -> Vec<VisibleBlock> {
        let origin: BlockPos = self.feet.into();
        let mut out: Vec<VisibleBlock> = Vec::new();
        for bp in self.world.find_notable(origin, NOTABLE_BUDGET) {
            if let Some(vb) = self.gate(bp, radius) {
                out.push(vb);
            }
        }
        for kind in [BlockKind::Water, BlockKind::Lava] {
            for bp in self.world.find_kind(origin, kind, FLUID_BUDGET) {
                if let Some(vb) = self.gate(bp, radius) {
                    out.push(vb);
                }
            }
        }
        // Total order (P7): equal distances tie-break on position, so the
        // candidate index's iteration order can never reach the model (block
        // order decides component discovery order, hence object numbering).
        out.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| pos_key(a.pos).cmp(&pos_key(b.pos))));
        out
    }

    /// The per-candidate gate both sweeps share: range, loaded, line of sight.
    fn gate(&mut self, bp: BlockPos, radius: f64) -> Option<VisibleBlock> {
        let d = self.dist(bp);
        if d > radius {
            return None;
        }
        let kind = self.world.kind_at(bp)?;
        if !self.sees(bp) {
            return None;
        }
        Some(VisibleBlock { pos: bp, kind, dist: d, object: 0 })
    }

    /// The 15×15 top-down surface map. One column probe per cell plus one sight
    /// ray — `O(cells)`, ~225 rays once per observation.
    ///
    /// Cells the eye cannot reach render `?`. That glyph is the point, not a
    /// defect: it is the only thing in the observation that has ever made
    /// exploration a rational action.
    pub fn surface(&mut self, half: i32) -> Surface {
        let base: BlockPos = self.feet.into();
        let mut cells = Vec::with_capacity(((2 * half + 1) * (2 * half + 1)) as usize);
        for dz in -half..=half {
            for dx in -half..=half {
                cells.push(self.column(BlockPos::new(base.x + dx, base.y, base.z + dz)));
            }
        }
        Surface { half, origin: base, cells }
    }

    /// Top non-air block of one column, and whether the eye can see it.
    fn column(&mut self, at: BlockPos) -> Cell {
        for dy in (-SURFACE_DOWN..=SURFACE_UP).rev() {
            let bp = BlockPos::new(at.x, at.y + dy, at.z);
            let Some(kind) = self.world.kind_at(bp) else {
                // Unloaded occludes (module rule, P9): the probe cannot see
                // into or past terrain we do not have, so the column is
                // unknown — not whatever loaded block happens to sit below
                // the gap.
                return Cell { kind: None, dy: 0, seen: false };
            };
            if kind == BlockKind::Air {
                continue;
            }
            let seen = self.sees(bp);
            return Cell { kind: Some(kind), dy, seen };
        }
        // Nothing but air in the whole band — a void/overhang column. Honest
        // answer is "unknown", not "flat ground".
        Cell { kind: None, dy: 0, seen: false }
    }

    /// The audio channel: what a player would *hear* without seeing it.
    ///
    /// Not a wallhack — Minecraft gives players lava crackling, flowing water
    /// and mob noise, and Emil has had none of it. It yields a direction and a
    /// loudness band only, never a position, and it is the honest counterweight
    /// to the `underfoot` mask.
    pub fn sounds(&mut self) -> Vec<String> {
        let origin: BlockPos = self.feet.into();
        let mut out = Vec::new();
        for (kind, noise) in [(BlockKind::Lava, "lava crackling"), (BlockKind::Water, "running water")] {
            // Candidate = nearest UNSEEN instance of the kind (P6). The
            // channel only reports what sight does not already give you — but
            // a pond in plain sight must not silence the hidden flow behind
            // the hill, so visible instances are skipped, never the kind.
            let mut nearest: Option<(f64, BlockPos)> = None;
            for bp in self.world.find_kind(origin, kind, 64) {
                let d = self.dist(bp);
                if d > HEARING_RADIUS || self.sees(bp) {
                    continue;
                }
                // Total order (P7): equal distances tie-break on position so
                // the pick never depends on the world index's order.
                let better = match nearest {
                    None => true,
                    Some((bd, bbp)) => {
                        d < bd || (d == bd && (bp.x, bp.y, bp.z) < (bbp.x, bbp.y, bbp.z))
                    }
                };
                if better {
                    nearest = Some((d, bp));
                }
            }
            if let Some((d, bp)) = nearest {
                let dir = crate::activity::compass(bp.x - origin.x, bp.y - origin.y, bp.z - origin.z);
                out.push(format!("{noise} {} {}", loudness(d), heard_where(&dir)));
            }
        }
        out
    }
}

/// Render a compass tag as a hearing direction ("above you", "to the NE").
/// Shared with the entity audio channel in `observe` (P15).
pub(crate) fn heard_where(dir: &str) -> String {
    match dir {
        "up" => "above you".to_string(),
        "down" => "below you".to_string(),
        d => format!("to the {d}"),
    }
}

/// Coarse loudness band — hearing localises direction well and distance badly.
/// Shared with the entity audio channel in `observe` (P15).
pub(crate) fn loudness(d: f64) -> &'static str {
    if d <= 6.0 {
        "close by"
    } else if d <= 12.0 {
        "nearby"
    } else {
        "faintly"
    }
}

// ---------------------------------------------------------------------------
// Frozen result
// ---------------------------------------------------------------------------

/// One turn's perception, frozen into plain data and carried on the
/// `Snapshot`. Everything the model is shown, and everything a tool resolves a
/// target against, comes from here.
#[derive(Clone, Debug)]
pub struct VisibleSet {
    /// Where the pass was taken from. Provenance, not a percept: it is what
    /// makes "which eye said this?" answerable, and the absence of that answer
    /// is what let the two pre-overhaul paths disagree for weeks.
    #[allow(dead_code)]
    pub feet: Vec3,
    #[allow(dead_code)]
    pub eye: Vec3,
    /// Every notable block the eye reached, nearest-first, each tagged with the
    /// object it belongs to.
    pub blocks: Vec<VisibleBlock>,
    pub objects: Vec<Object>,
    pub surface: Surface,
    pub sounds: Vec<String>,
}

impl Default for VisibleSet {
    fn default() -> Self {
        Self {
            feet: Vec3::new(0.0, 0.0, 0.0),
            eye: Vec3::new(0.0, 0.0, 0.0),
            blocks: Vec::new(),
            objects: Vec::new(),
            surface: Surface::default(),
            sounds: Vec::new(),
        }
    }
}

impl VisibleSet {
    /// Resolve a `"#3"` reference.
    ///
    /// Tolerant of the three forms the model actually produces: `"#3"`, a bare
    /// `"3"` (it drops the hash sooner or later), and — the one that mattered
    /// live on 2026-07-26 — `"#1 CraftingTable"`, the whole rendered line copied
    /// back verbatim. That last one is the most natural thing for a model to do
    /// with a list it was just shown, and refusing it produced the absurd
    /// *"#1 CraftingTable isn't in view any more … In view now: #1
    /// CraftingTable"*. Only the leading id is significant; anything after it is
    /// the label we printed in the first place.
    pub fn object_by_ref(&self, s: &str) -> Option<&Object> {
        let t = s.trim().trim_start_matches('#').trim_start();
        let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            return None;
        }
        // Guard against `"3rd tree"`-style prose: the id must be followed by the
        // end of the string or whitespace, never by more word characters.
        let rest = &t[digits.len()..];
        if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
            return None;
        }
        let id: u32 = digits.parse().ok()?;
        self.objects.iter().find(|o| o.id == id)
    }
}

/// Build the whole per-turn perception in ONE pass. `ids` keeps object numbers
/// stable across turns; `remember` is handed every surface column that was
/// actually seen, so the memory tier can dim it in later turns.
pub fn build<W: WorldView + ?Sized>(
    world: &W,
    feet: Vec3,
    ids: &mut dyn IdRegistry,
    mut remember: impl FnMut(i32, i32, BlockKind, i32),
) -> VisibleSet {
    let mut pass = VisiblePass::new(world, feet);
    let mut blocks = pass.notable(VIS_RADIUS);
    let objects = group(&mut blocks, feet, ids);
    let surface = pass.surface(SURFACE_HALF);
    for dz in -surface.half..=surface.half {
        for dx in -surface.half..=surface.half {
            if let Some(c) = surface.get(dx, dz) {
                if let (true, Some(kind)) = (c.seen, c.kind) {
                    remember(surface.origin.x + dx, surface.origin.z + dz, kind, surface.origin.y + c.dy);
                }
            }
        }
    }
    let sounds = pass.sounds();
    VisibleSet { feet, eye: pass.eye, blocks, objects, surface, sounds }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisibleBlock {
    pub pos: BlockPos,
    pub kind: BlockKind,
    pub dist: f64,
    /// Id of the object this block belongs to (`0` = ungrouped).
    pub object: u32,
}



/// One column of the surface map: the topmost block the probe found, how far
/// above or below the feet it sits, and whether the eye actually reached it.
///
/// `seen: false` renders `?` — terrain we could not look at, which is the only
/// honest answer and the one thing that makes exploring rational.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cell {
    pub kind: Option<BlockKind>,
    /// Height of that block relative to the feet.
    pub dy: i32,
    /// Did the eye reach it? `false` = unknown, not empty.
    pub seen: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Surface {
    pub half: i32,
    pub origin: BlockPos,
    /// Row-major, `z` ascending (north at the top), `x` ascending (east right).
    pub cells: Vec<Cell>,
}

impl Surface {
    pub fn get(&self, dx: i32, dz: i32) -> Option<Cell> {
        if dx.abs() > self.half || dz.abs() > self.half {
            return None;
        }
        let w = 2 * self.half + 1;
        let i = (dz + self.half) * w + (dx + self.half);
        self.cells.get(i as usize).copied()
    }

    /// The grid as text rows, north at the top. `remembered` answers "was this
    /// column seen on an earlier turn" for cells the eye cannot reach now.
    pub fn rows(&self, remembered: impl Fn(i32, i32) -> Option<BlockKind>) -> Vec<String> {
        let mut rows = Vec::new();
        for dz in -self.half..=self.half {
            let mut row = String::new();
            for dx in -self.half..=self.half {
                if dx == 0 && dz == 0 {
                    row.push('@');
                    row.push(' ');
                    continue;
                }
                let g = match self.get(dx, dz) {
                    Some(c) if c.seen => glyph(c),
                    _ => match remembered(dx, dz) {
                        // Memory tier: shown, and marked as remembered.
                        Some(_) => '·',
                        None => '?',
                    },
                };
                row.push(g);
                row.push(' ');
            }
            rows.push(row.trim_end().to_string());
        }
        rows
    }
}

/// One char per column. Material wins for the things worth walking to (trees,
/// water, lava, ore, stations); ordinary ground gives way to `^`/`v` when the
/// terrain steps, because for plain dirt the SHAPE is the information.
pub fn glyph(c: Cell) -> char {
    let Some(kind) = c.kind else { return '?' };
    let name = format!("{kind:?}");
    if name.contains("Lava") {
        return '!';
    }
    if name.contains("Water") || name.contains("Ice") {
        return '~';
    }
    if is_tree(kind) {
        return 'T';
    }
    if name.ends_with("Leaves") {
        return 'f';
    }
    if is_ore_kind(kind) {
        return '*';
    }
    if crate::activity::is_station_kind(kind) {
        return '=';
    }
    if c.dy >= 2 {
        return '^';
    }
    if c.dy <= -2 {
        return 'v';
    }
    if name.contains("Sand") || name.contains("Gravel") {
        return 's';
    }
    if is_rock(kind) {
        return '#';
    }
    '.'
}

/// Legend for the surface grid — one line, emitted next to the map.
pub const SURFACE_LEGEND: &str =
    "@ you  . ground  ^ up2+  v down2+  ~ water  ! lava  T tree  f leaves  \
     s sand  # rock  * ore  = station  ? unseen  · remembered";

// ---------------------------------------------------------------------------
// Disproof: when memory meets the eye again
// ---------------------------------------------------------------------------

/// Which remembered sightings this pass DISPROVED (P4): the eye resolved the
/// position again and the remembered kind is no longer there — a visible
/// block of a different kind sits exactly on it, or the position lies in the
/// surface grid, its column was seen, and the remembered voxel turned out
/// empty on the way down.
///
/// Everything else — occluded, out of range, above the probe band — is
/// UNRESOLVED and keeps its memory: absence of evidence is not disproof. The
/// caller applies the verdicts through `Shared::remove_block_sighting`; this
/// function only decides (the perception pass owns the disproof decision,
/// docs/INTERFACES.md §4).
pub fn disproven_sightings(
    set: &VisibleSet,
    sightings: &[(BlockKind, BlockPos)],
) -> Vec<(BlockKind, BlockPos)> {
    sightings
        .iter()
        .copied()
        .filter(|&(kind, pos)| match set.blocks.iter().find(|b| b.pos == pos) {
            // Seen again: the same kind reconfirms, a different one disproves.
            Some(b) => b.kind != kind,
            None => surface_disproves(&set.surface, kind, pos),
        })
        .collect()
}

/// Did the surface probe resolve `pos` and find `kind` gone?
fn surface_disproves(surface: &Surface, kind: BlockKind, pos: BlockPos) -> bool {
    let (dx, dz) = (pos.x - surface.origin.x, pos.z - surface.origin.z);
    let Some(cell) = surface.get(dx, dz) else { return false };
    if !cell.seen || cell.kind.is_none() {
        return false;
    }
    let top_y = surface.origin.y + cell.dy;
    if pos.y == top_y {
        // The eye saw this column's top block and it is something else.
        return cell.kind != Some(kind);
    }
    // The probe walked down from the band top and found nothing above
    // `top_y`, so a remembered block strictly inside (top_y, band top] held
    // air. Exact: `column()` stops at unloaded voxels (P9), so a seen cell's
    // walk really probed every voxel above its top.
    pos.y > top_y && pos.y <= surface.origin.y + SURFACE_UP
}

// ---------------------------------------------------------------------------
// Objects: connected components of the visible set
// ---------------------------------------------------------------------------

/// A grouped percept the model can refer to by id: `mine_block{target:"#3"}`.
#[derive(Clone, Debug)]
pub struct Object {
    pub id: u32,
    /// Family label, e.g. `"SpruceTree"`, `"IronOre"`, `"CraftingTable"`.
    pub label: String,
    /// The block a tool should act on first — nearest member to the eye.
    pub nearest: BlockPos,
    pub kind: BlockKind,
    /// Visible member blocks. NOT the true size of the thing — the far side of
    /// a trunk is not perceived, and the observation must not pretend it is.
    pub count: u32,
    /// Vertical extent of the visible members.
    pub height: i32,
    pub dist: f64,
    pub dir: String,
}

impl Object {
    pub fn render(&self) -> String {
        let (x, y, z) = (self.nearest.x, self.nearest.y, self.nearest.z);
        let mut s = format!(
            "#{} {} ({x},{y},{z}) {}m {}",
            self.id,
            self.label,
            self.dist.round() as i32,
            self.dir
        );
        if self.count > 1 {
            s.push_str(&format!(" — {} visible", self.count));
            if self.height > 1 {
                s.push_str(&format!(", {} tall", self.height));
            }
        }
        s
    }
}

/// Group the visible blocks into connected components of the same family.
///
/// Connectivity is 26-neighbour (Chebyshev ≤ 1) over the VISIBLE set only, so a
/// trunk whose far side is hidden groups as the logs Emil can actually see.
/// `ids` numbers all of one pass's components in a single call, matching them
/// to the previous pass by member overlap (P2).
pub fn group(blocks: &mut [VisibleBlock], feet: Vec3, ids: &mut dyn IdRegistry) -> Vec<Object> {
    let n = blocks.len();
    let mut seen = vec![false; n];
    let index: HashMap<BlockPos, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.pos, i)).collect();
    // (family, member indices) per component, in discovery order.
    let mut comps: Vec<(String, Vec<usize>)> = Vec::new();

    for start in 0..n {
        if seen[start] {
            continue;
        }
        let fam = family(blocks[start].kind);
        let mut members: Vec<usize> = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            members.push(i);
            let p = blocks[i].pos;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let q = BlockPos::new(p.x + dx, p.y + dy, p.z + dz);
                        let Some(&j) = index.get(&q) else { continue };
                        if seen[j] || family(blocks[j].kind) != fam {
                            continue;
                        }
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        comps.push((fam, members));
    }

    let inputs: Vec<(String, Vec<BlockPos>)> = comps
        .iter()
        .map(|(fam, members)| (fam.clone(), members.iter().map(|&i| blocks[i].pos).collect()))
        .collect();
    let assigned = ids.assign(&inputs);

    let feet_bp: BlockPos = feet.into();
    let mut objects: Vec<Object> = Vec::new();
    for ((fam, members), id) in comps.into_iter().zip(assigned) {
        let nearest_i = *members
            .iter()
            .min_by(|&&a, &&b| blocks[a].dist.total_cmp(&blocks[b].dist))
            .expect("a component has at least one member");
        let nearest = blocks[nearest_i].pos;
        let (ymin, ymax) = members.iter().fold((i32::MAX, i32::MIN), |(lo, hi), &i| {
            (lo.min(blocks[i].pos.y), hi.max(blocks[i].pos.y))
        });
        for &i in &members {
            blocks[i].object = id;
        }
        objects.push(Object {
            id,
            label: fam,
            nearest,
            kind: blocks[nearest_i].kind,
            count: members.len() as u32,
            height: ymax - ymin + 1,
            dist: blocks[nearest_i].dist,
            dir: crate::activity::compass(
                nearest.x - feet_bp.x,
                nearest.y - feet_bp.y,
                nearest.z - feet_bp.z,
            ),
        });
    }
    // Total order (P7): two objects at the same distance sort by label then
    // anchor position, never by discovery accident.
    objects.sort_by(|a, b| {
        a.dist
            .total_cmp(&b.dist)
            .then_with(|| a.label.cmp(&b.label))
            .then_with(|| pos_key(a.nearest).cmp(&pos_key(b.nearest)))
    });
    objects
}

/// Stable object numbering across turns. A tree must keep being `#3` while it
/// is still there, or a reference the model wrote down last turn is a lie.
///
/// Identity is the OBJECT, not any single coordinate: components are matched
/// to the previous pass by member-set overlap. Keying on the lowest visible
/// member renumbered a tree the moment anything hid its trunk base (P2) —
/// partial occlusion changes which members are visible, not which thing it is.
pub trait IdRegistry {
    /// Number one pass's components, each given as (family label, visible
    /// member positions). Called exactly once per pass with ALL components, so
    /// matching is against the previous pass and never against a half-updated
    /// one.
    fn assign(&mut self, components: &[(String, Vec<BlockPos>)]) -> Vec<u32>;
}

/// In-memory id registry, pruned by the caller.
#[derive(Debug, Default)]
pub struct Ids {
    /// id → (family, member set) as of the last pass that saw the object.
    members: HashMap<u32, (String, HashSet<BlockPos>)>,
    next: u32,
    /// Ids assigned since the last prune — the live set.
    touched: HashSet<u32>,
}

impl IdRegistry for Ids {
    fn assign(&mut self, components: &[(String, Vec<BlockPos>)]) -> Vec<u32> {
        // Score every (remembered object, new component) pair of the same
        // family by member overlap, then match greedily, biggest overlap
        // first — a component that splits in two keeps its number on the
        // larger remnant. Fully ordered sort keys make the assignment
        // deterministic regardless of map iteration order.
        let mut pairs: Vec<(usize, u32, usize)> = Vec::new();
        for (ci, (fam, mem)) in components.iter().enumerate() {
            for (&id, (ofam, oset)) in &self.members {
                if ofam != fam {
                    continue;
                }
                let overlap = mem.iter().filter(|p| oset.contains(p)).count();
                if overlap > 0 {
                    pairs.push((overlap, id, ci));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut out: Vec<Option<u32>> = vec![None; components.len()];
        let mut claimed: HashSet<u32> = HashSet::new();
        for (_, id, ci) in pairs {
            if out[ci].is_some() || claimed.contains(&id) {
                continue;
            }
            out[ci] = Some(id);
            claimed.insert(id);
        }
        let out: Vec<u32> = out
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    self.next += 1;
                    self.next
                })
            })
            .collect();

        // Fold this pass in: each assigned id now remembers its CURRENT
        // members (an unseen object keeps its last-seen set until pruned, so
        // it re-matches when it comes back into view).
        for ((fam, mem), &id) in components.iter().zip(&out) {
            self.members.insert(id, (fam.clone(), mem.iter().copied().collect()));
            self.touched.insert(id);
        }
        out
    }
}

impl Ids {
    /// Forget objects not seen since the last prune. Bounds the map without
    /// renumbering anything still on screen.
    pub fn prune(&mut self, keep: usize) {
        if self.members.len() <= keep {
            self.touched.clear();
            return;
        }
        let touched = std::mem::take(&mut self.touched);
        self.members.retain(|id, _| touched.contains(id));
    }
}

/// Family label used both for grouping and for the rendered object name.
/// Species is preserved (`SpruceTree`, not `Tree`) — it decides which planks
/// you get, and the model already reasons in species names.
pub fn family(kind: BlockKind) -> String {
    let name = format!("{kind:?}");
    for suffix in ["Log", "Wood", "Stem", "Hyphae"] {
        if let Some(species) = name.strip_suffix(suffix) {
            let species = species.strip_prefix("Stripped").unwrap_or(species);
            if !species.is_empty() {
                return format!("{species}Tree");
            }
        }
    }
    name
}

fn is_tree(kind: BlockKind) -> bool {
    let name = format!("{kind:?}");
    ["Log", "Wood", "Stem", "Hyphae"].iter().any(|s| name.ends_with(s))
}

fn is_rock(kind: BlockKind) -> bool {
    let name = format!("{kind:?}");
    [
        "Stone", "Deepslate", "Cobblestone", "Andesite", "Diorite", "Granite", "Tuff", "Basalt",
        "Blackstone", "Netherrack", "EndStone", "Obsidian", "Bedrock", "Calcite",
    ]
    .iter()
    .any(|s| name.contains(s))
}

fn is_ore_kind(kind: BlockKind) -> bool {
    let name = format!("{kind:?}");
    name.ends_with("Ore") || name == "AncientDebris"
}

/// Ordinary ground the `underfoot` probe may report through. Anything else is a
/// *discovery* and stops the probe: air (a cave), fluid, ore, a structure.
fn is_plain_ground(kind: BlockKind) -> bool {
    let name = format!("{kind:?}");
    if is_ore_kind(kind) {
        return false;
    }
    matches!(
        name.as_str(),
        "Dirt"
            | "CoarseDirt"
            | "RootedDirt"
            | "GrassBlock"
            | "Podzol"
            | "Mycelium"
            | "Mud"
            | "Clay"
            | "Farmland"
            | "DirtPath"
            | "Sand"
            | "RedSand"
            | "Sandstone"
            | "RedSandstone"
            | "Gravel"
            | "Stone"
            | "Deepslate"
            | "Cobblestone"
            | "Andesite"
            | "Diorite"
            | "Granite"
            | "Tuff"
            | "Calcite"
            | "Basalt"
            | "Blackstone"
            | "Netherrack"
            | "EndStone"
            | "Bedrock"
            | "SnowBlock"
            | "PackedIce"
            | "Terracotta"
    ) || name.ends_with("Terracotta")
}

// ---------------------------------------------------------------------------
// Tests — a fake world, so every rule above is checkable without a server.
// ---------------------------------------------------------------------------

#[cfg(test)]
pub mod fake {
    use super::*;

    /// A hand-built voxel world. Anything not inserted is AIR; positions listed
    /// in `unloaded` answer `None` (unknown terrain, occludes).
    #[derive(Default)]
    pub struct FakeWorld {
        pub blocks: HashMap<BlockPos, BlockKind>,
        pub unloaded: HashSet<BlockPos>,
        pub notable: HashSet<BlockKind>,
    }

    impl FakeWorld {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn set(&mut self, bp: BlockPos, kind: BlockKind) -> &mut Self {
            self.blocks.insert(bp, kind);
            self.notable.insert(kind);
            self
        }
        /// Fill a solid ground plane at `y` over the square `±half`.
        pub fn ground(&mut self, y: i32, half: i32, kind: BlockKind) -> &mut Self {
            for x in -half..=half {
                for z in -half..=half {
                    self.blocks.insert(BlockPos::new(x, y, z), kind);
                }
            }
            self
        }
        pub fn wall_x(&mut self, x: i32, y0: i32, y1: i32, z0: i32, z1: i32) -> &mut Self {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    self.blocks.insert(BlockPos::new(x, y, z), BlockKind::Stone);
                }
            }
            self
        }
    }

    fn opaque(kind: BlockKind) -> bool {
        let name = format!("{kind:?}");
        !(kind == BlockKind::Air
            || name.contains("Leaves")
            || name.contains("Glass")
            || name.contains("Water")
            || name.contains("Torch"))
    }

    impl WorldView for FakeWorld {
        fn kind_at(&self, bp: BlockPos) -> Option<BlockKind> {
            if self.unloaded.contains(&bp) {
                return None;
            }
            Some(self.blocks.get(&bp).copied().unwrap_or(BlockKind::Air))
        }
        fn occludes_at(&self, bp: BlockPos) -> bool {
            match self.kind_at(bp) {
                None => true,
                Some(k) => opaque(k),
            }
        }
        fn find_kind(&self, origin: BlockPos, kind: BlockKind, budget: usize) -> Vec<BlockPos> {
            let mut v: Vec<BlockPos> = self
                .blocks
                .iter()
                .filter(|&(_, &k)| k == kind)
                .map(|(&p, _)| p)
                .collect();
            // Total order under the budget cut too (P7): a tie at the budget
            // boundary must not let map order pick which candidate survives.
            v.sort_by_key(|p| {
                let (dx, dy, dz) = (p.x - origin.x, p.y - origin.y, p.z - origin.z);
                (dx * dx + dy * dy + dz * dz, p.x, p.y, p.z)
            });
            v.truncate(budget);
            v
        }
        fn find_notable(&self, origin: BlockPos, budget: usize) -> Vec<BlockPos> {
            // Solids only, per the trait contract — fluids go through find_kind.
            let mut v: Vec<BlockPos> = self
                .blocks
                .iter()
                .filter(|&(_, &k)| is_tree(k) || is_ore_kind(k))
                .map(|(&p, _)| p)
                .collect();
            v.sort_by_key(|p| {
                let (dx, dy, dz) = (p.x - origin.x, p.y - origin.y, p.z - origin.z);
                (dx * dx + dy * dy + dz * dz, p.x, p.y, p.z)
            });
            v.truncate(budget);
            v
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::FakeWorld;
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3 { x, y, z }
    }

    /// A little spruce trunk five blocks east of the bot, on a grass plane.
    fn forest() -> (FakeWorld, Vec3) {
        let mut w = FakeWorld::new();
        w.ground(63, 20, BlockKind::GrassBlock);
        for dy in 0..5 {
            w.set(BlockPos::new(5, 64 + dy, 0), BlockKind::SpruceLog);
        }
        (w, v(0.5, 64.0, 0.5))
    }

    // -- P0/controls: there is only ONE path now ---------------------------

    /// The two-paths invariant this section used to guard is now structural
    /// rather than tested: nothing resolves a target by KIND any more.
    /// `VisiblePass::resolve_kind` is gone with `mine_block{kind,radius}`, and
    /// every tool addresses blocks through `VisibleSet::blocks` — the very list
    /// the renderer prints. A tool and the observation cannot disagree about
    /// what is visible because they read the same vector
    /// (CONTROLS_OVERHAUL.md §8).
    ///
    /// What is still worth pinning is the sight gate itself, which both used to
    /// share and the survivor still applies.
    #[test]
    fn only_what_the_eye_reaches_is_in_the_set() {
        let (w, feet) = forest();
        let mut pass = VisiblePass::new(&w, feet);
        let seen: Vec<BlockPos> = pass
            .notable(VIS_RADIUS)
            .into_iter()
            .filter(|b| b.kind == BlockKind::SpruceLog)
            .map(|b| b.pos)
            .collect();
        assert!(!seen.is_empty(), "the trunk is in plain sight");

        // Drop a wall in front of it: the trunk leaves the set entirely. There
        // is nowhere else for a tool to have found it.
        let (mut w, feet) = forest();
        w.wall_x(3, 64, 70, -3, 3);
        let mut pass = VisiblePass::new(&w, feet);
        assert!(pass.notable(VIS_RADIUS).is_empty(), "a wall hides the trunk");
    }

    /// P1 fixture: a pond of more water blocks than the whole notable budget
    /// sits between the bot and a tree. Fluids draw on their own budget, so
    /// the tree still reaches the sight gate — and the pond itself is still
    /// perceived through the fluid channel.
    #[test]
    fn a_pond_cannot_starve_the_forest_out_of_the_notable_budget() {
        let mut w = FakeWorld::new();
        w.ground(63, 24, BlockKind::GrassBlock);
        // 17×17 = 289 water blocks (> NOTABLE_BUDGET = 256), every one of them
        // nearer than the trunk at x=19.
        for x in 1..=17 {
            for z in -8..=8 {
                w.set(BlockPos::new(x, 63, z), BlockKind::Water);
            }
        }
        for dy in 0..5 {
            w.set(BlockPos::new(19, 64 + dy, 0), BlockKind::SpruceLog);
        }
        let feet = v(0.5, 64.0, 0.5);
        let mut pass = VisiblePass::new(&w, feet);
        let mut blocks = pass.notable(VIS_RADIUS);
        assert!(
            blocks.iter().any(|b| b.kind == BlockKind::SpruceLog),
            "the tree across the pond must render"
        );
        assert!(
            blocks.iter().any(|b| b.kind == BlockKind::Water),
            "the pond is still perceived through the fluid channel"
        );
        let mut ids = Ids::default();
        let objs = group(&mut blocks, feet, &mut ids);
        assert!(objs.iter().any(|o| o.label == "SpruceTree"), "{objs:?}");
    }

    /// P3 fixture: standing in a cave, ore embedded in the ceiling a few blocks
    /// away. Its only exposed face is the BOTTOM one — before the downward
    /// graze mirror, every ceiling block but the one overhead rendered unseen.
    #[test]
    fn ceiling_ore_is_perceived_from_below() {
        let mut w = FakeWorld::new();
        w.ground(63, 8, BlockKind::GrassBlock);
        for x in -8..=8 {
            for z in -8..=8 {
                w.set(BlockPos::new(x, 67, z), BlockKind::Stone);
            }
        }
        w.set(BlockPos::new(4, 67, 0), BlockKind::IronOre);
        // One layer higher, covered from below by the ceiling itself: the
        // mirror must not x-ray through it.
        w.set(BlockPos::new(4, 68, 0), BlockKind::DiamondOre);
        let mut pass = VisiblePass::new(&w, v(0.5, 64.0, 0.5));
        let seen = pass.notable(VIS_RADIUS);
        assert!(
            seen.iter().any(|b| b.kind == BlockKind::IronOre),
            "ceiling ore is exposed on its bottom face: {seen:?}"
        );
        assert!(
            !seen.iter().any(|b| b.kind == BlockKind::DiamondOre),
            "ore buried above the ceiling stays unperceived"
        );
    }

    #[test]
    fn buried_ore_is_not_perceived() {
        let mut w = FakeWorld::new();
        w.ground(63, 8, BlockKind::GrassBlock);
        for y in 55..63 {
            w.ground(y, 8, BlockKind::Stone);
        }
        w.set(BlockPos::new(1, 58, 1), BlockKind::IronOre);
        let mut pass = VisiblePass::new(&w, v(0.5, 64.0, 0.5));
        let seen = pass.notable(VIS_RADIUS);
        assert!(
            !seen.iter().any(|b| b.kind == BlockKind::IronOre),
            "buried ore must not be perceived — digging is how Emil learns it is down there"
        );
    }

    // -- surface -----------------------------------------------------------

    #[test]
    fn surface_marks_what_the_eye_cannot_reach() {
        let (mut w, feet) = forest();
        w.wall_x(2, 64, 70, -7, 7);
        let surf = VisiblePass::new(&w, feet).surface(SURFACE_HALF);
        let rows = surf.rows(|_, _| None);
        assert_eq!(rows.len(), (2 * SURFACE_HALF + 1) as usize);
        let map = rows.join("\n");
        assert!(map.contains('@'), "the bot is on its own map:\n{map}");
        assert!(map.contains('?'), "behind the wall is unseen:\n{map}");
        // Everything beyond the wall (dx > 2) must be unknown.
        for dz in -SURFACE_HALF..=SURFACE_HALF {
            for dx in 3..=SURFACE_HALF {
                let c = surf.get(dx, dz).unwrap();
                assert!(!c.seen, "({dx},{dz}) is behind a wall but marked seen");
            }
        }
    }

    /// P9: the surface probe obeys the module's occlusion rule — an unloaded
    /// voxel makes the column UNKNOWN instead of being skipped so the probe
    /// could report the loaded block underneath it.
    #[test]
    fn a_column_with_an_unloaded_voxel_is_unknown_not_probed_through() {
        let (mut w, feet) = forest();
        // Ground at y=63 is loaded, but a voxel above it in this column is not.
        w.unloaded.insert(BlockPos::new(3, 66, 2));
        let surf = VisiblePass::new(&w, feet).surface(SURFACE_HALF);
        let c = surf.get(3, 2).unwrap();
        assert_eq!(c.kind, None, "unknown terrain, not the grass under the gap");
        assert!(!c.seen, "an unprobed column is never 'seen'");
        // A neighbouring fully-loaded column still probes normally.
        assert_eq!(surf.get(2, 2).unwrap().kind, Some(BlockKind::GrassBlock));
    }

    #[test]
    fn surface_remembers_when_memory_has_the_column() {
        let (mut w, feet) = forest();
        w.wall_x(2, 64, 70, -7, 7);
        let surf = VisiblePass::new(&w, feet).surface(SURFACE_HALF);
        let rows = surf.rows(|dx, _| (dx > 2).then_some(BlockKind::GrassBlock));
        let map = rows.join("\n");
        assert!(map.contains('·'), "remembered columns are shown dimmed:\n{map}");
    }

    #[test]
    fn surface_shows_the_tree_as_a_tree() {
        let (w, feet) = forest();
        let surf = VisiblePass::new(&w, feet).surface(SURFACE_HALF);
        assert_eq!(glyph(surf.get(5, 0).unwrap()), 'T', "the trunk column reads T");
        assert_eq!(glyph(surf.get(1, 0).unwrap()), '.', "flat grass reads .");
    }

    // -- objects -----------------------------------------------------------

    /// The live 2026-07-26 absurdity: the model copied the whole rendered line
    /// back as the target and got "#1 CraftingTable isn't in view any more …
    /// In view now: #1 CraftingTable". Copying what you were just shown is the
    /// most natural reference a model can make, so it has to resolve.
    #[test]
    fn an_object_reference_tolerates_the_whole_rendered_line() {
        let (w, feet) = forest();
        let mut ids = Ids::default();
        let set = build(&w, feet, &mut ids, |_, _, _, _| {});
        let first = set.objects.first().expect("the trunk is an object");
        let id = first.id;
        let rendered = first.render();

        for form in [format!("#{id}"), format!("{id}"), format!(" #{id} "), rendered.clone()] {
            assert_eq!(
                set.object_by_ref(&form).map(|o| o.id),
                Some(id),
                "should resolve {form:?}"
            );
        }
        // An id glued to more word characters is prose, not a reference.
        assert!(set.object_by_ref(&format!("{id}rd tree")).is_none());
        assert!(set.object_by_ref("SpruceTree").is_none());
        // An id that names no object is still a miss.
        assert!(set.object_by_ref("#999").is_none());
    }

    #[test]
    fn a_trunk_groups_into_one_referenceable_object() {
        let (w, feet) = forest();
        let mut pass = VisiblePass::new(&w, feet);
        let mut blocks = pass.notable(VIS_RADIUS);
        let mut ids = Ids::default();
        let objs = group(&mut blocks, feet, &mut ids);
        assert_eq!(objs.len(), 1, "five stacked logs are one tree: {objs:?}");
        let o = &objs[0];
        assert_eq!(o.label, "SpruceTree");
        assert_eq!(o.count, 5);
        assert_eq!(o.height, 5);
        assert_eq!(o.dir, "E");
        assert!(o.render().starts_with("#1 SpruceTree"), "{}", o.render());
        assert!(blocks.iter().all(|b| b.object == o.id), "members carry the id");
    }

    #[test]
    fn object_ids_are_stable_while_the_object_is_still_there() {
        let (w, feet) = forest();
        let mut ids = Ids::default();
        let first = {
            let mut blocks = VisiblePass::new(&w, feet).notable(VIS_RADIUS);
            group(&mut blocks, feet, &mut ids)[0].id
        };
        // A different vantage point, a later turn: same tree, same number.
        let feet2 = v(2.5, 64.0, 2.5);
        let mut blocks = VisiblePass::new(&w, feet2).notable(VIS_RADIUS);
        let again = group(&mut blocks, feet2, &mut ids)[0].id;
        assert_eq!(first, again, "a reference the model wrote down must survive");
    }

    /// P2 fixture: partial occlusion. A wall goes up that hides the trunk
    /// base — the component's lowest member, which the old registry keyed on —
    /// while the top of the trunk stays visible. The number the model wrote
    /// down last turn must survive: occlusion changes which members are
    /// visible, not which tree it is.
    #[test]
    fn object_id_survives_hiding_the_trunk_base() {
        let (w, feet) = forest();
        let mut ids = Ids::default();
        let first = {
            let mut blocks = VisiblePass::new(&w, feet).notable(VIS_RADIUS);
            group(&mut blocks, feet, &mut ids)[0].id
        };
        let (mut w, feet) = forest();
        w.wall_x(3, 64, 66, -2, 2);
        let mut blocks = VisiblePass::new(&w, feet).notable(VIS_RADIUS);
        let objs = group(&mut blocks, feet, &mut ids);
        assert_eq!(objs.len(), 1, "{objs:?}");
        assert!(
            !blocks.iter().any(|b| b.pos == BlockPos::new(5, 64, 0)),
            "the fixture must actually hide the base: {blocks:?}"
        );
        assert!(objs[0].count < 5, "…and shrink the visible member set: {objs:?}");
        assert_eq!(objs[0].id, first, "partial occlusion renumbered the tree");
    }

    /// The overlap rule's negative half: a tree with no member in common with
    /// anything remembered gets a fresh number, never an inherited one.
    #[test]
    fn a_disjoint_newcomer_never_inherits_an_id() {
        let (w, feet) = forest();
        let mut ids = Ids::default();
        let first = {
            let mut blocks = VisiblePass::new(&w, feet).notable(VIS_RADIUS);
            group(&mut blocks, feet, &mut ids)[0].id
        };
        // The spruce is gone next pass; a different spruce stands elsewhere.
        let mut w2 = FakeWorld::new();
        w2.ground(63, 20, BlockKind::GrassBlock);
        for dy in 0..5 {
            w2.set(BlockPos::new(-7, 64 + dy, 3), BlockKind::SpruceLog);
        }
        let mut blocks = VisiblePass::new(&w2, feet).notable(VIS_RADIUS);
        let objs = group(&mut blocks, feet, &mut ids);
        assert_eq!(objs.len(), 1, "{objs:?}");
        assert_ne!(objs[0].id, first, "no shared member, no inheritance");
    }

    #[test]
    fn two_separate_trees_are_two_objects() {
        let mut w = FakeWorld::new();
        w.ground(63, 20, BlockKind::GrassBlock);
        for dy in 0..4 {
            w.set(BlockPos::new(5, 64 + dy, 0), BlockKind::SpruceLog);
            w.set(BlockPos::new(-6, 64 + dy, 2), BlockKind::BirchLog);
        }
        let feet = v(0.5, 64.0, 0.5);
        let mut blocks = VisiblePass::new(&w, feet).notable(VIS_RADIUS);
        let mut ids = Ids::default();
        let objs = group(&mut blocks, feet, &mut ids);
        assert_eq!(objs.len(), 2);
        assert_eq!(objs[0].label, "SpruceTree", "nearest first: {objs:?}");
        assert_eq!(objs[1].label, "BirchTree");
        assert_ne!(objs[0].id, objs[1].id);
    }

    // -- disproof ----------------------------------------------------------

    /// P4: the decision rule. Disproof requires the eye to RESOLVE the
    /// position — a seen column whose top is below the remembered block (the
    /// voxel held air), a seen top of a different kind exactly there, or a
    /// different visible block on the position. Occluded, out-of-grid and
    /// above-band positions stay unresolved and keep their memory.
    #[test]
    fn disproof_requires_the_eye_to_resolve_the_position() {
        let mut w = FakeWorld::new();
        w.ground(63, 20, BlockKind::GrassBlock);
        w.set(BlockPos::new(-3, 64, 1), BlockKind::IronOre);
        w.wall_x(4, 64, 70, -3, 3);
        let feet = v(0.5, 64.0, 0.5);
        let mut ids = Ids::default();
        let set = build(&w, feet, &mut ids, |_, _, _, _| {});

        let gone_in_grid = (BlockKind::BirchLog, BlockPos::new(2, 64, 1));
        let swapped_for_ground = (BlockKind::BirchLog, BlockPos::new(2, 63, -1));
        let replaced = (BlockKind::CoalOre, BlockPos::new(-3, 64, 1));
        let reconfirmed = (BlockKind::IronOre, BlockPos::new(-3, 64, 1));
        let occluded = (BlockKind::BirchLog, BlockPos::new(6, 64, 0));
        let out_of_grid = (BlockKind::BirchLog, BlockPos::new(30, 64, 0));
        let above_band = (BlockKind::BirchLog, BlockPos::new(1, 72, 0));
        let verdicts = disproven_sightings(
            &set,
            &[gone_in_grid, swapped_for_ground, replaced, reconfirmed, occluded, out_of_grid, above_band],
        );
        assert_eq!(
            verdicts,
            vec![gone_in_grid, swapped_for_ground, replaced],
            "resolved-and-gone only — unresolved memories survive"
        );
    }

    // -- audio -------------------------------------------------------------

    #[test]
    fn hidden_lava_is_heard_but_not_located() {
        let mut w = FakeWorld::new();
        for y in 55..64 {
            w.ground(y, 8, BlockKind::Stone);
        }
        w.set(BlockPos::new(4, 58, 0), BlockKind::Lava);
        let sounds = VisiblePass::new(&w, v(0.5, 64.0, 0.5)).sounds();
        assert_eq!(sounds.len(), 1, "{sounds:?}");
        assert!(sounds[0].starts_with("lava crackling"), "{sounds:?}");
        assert!(!sounds[0].contains('4'), "no coordinates in a sound: {sounds:?}");
    }

    #[test]
    fn visible_water_is_not_also_narrated() {
        let mut w = FakeWorld::new();
        w.ground(63, 8, BlockKind::GrassBlock);
        // A pond at feet level, in plain sight three blocks east.
        w.set(BlockPos::new(3, 64, 0), BlockKind::Water);
        let sounds = VisiblePass::new(&w, v(0.5, 64.0, 0.5)).sounds();
        assert!(sounds.is_empty(), "sight already covers it: {sounds:?}");
    }

    /// P6: the candidate is the nearest UNSEEN instance of the kind. Before,
    /// the nearest instance being visible skipped the whole kind — a pond in
    /// plain sight silenced the water running behind the hill.
    #[test]
    fn a_visible_pond_does_not_silence_hidden_water() {
        let mut w = FakeWorld::new();
        w.ground(63, 20, BlockKind::GrassBlock);
        // Water in plain sight, three blocks east.
        w.set(BlockPos::new(3, 64, 0), BlockKind::Water);
        // A stone hill west, with water behind it.
        for x in -8..=-6 {
            for y in 64..=68 {
                for z in -4..=4 {
                    w.set(BlockPos::new(x, y, z), BlockKind::Stone);
                }
            }
        }
        w.set(BlockPos::new(-10, 64, 0), BlockKind::Water);
        let mut pass = VisiblePass::new(&w, v(0.5, 64.0, 0.5));
        assert!(pass.sees(BlockPos::new(3, 64, 0)), "fixture: the pond is visible");
        assert!(!pass.sees(BlockPos::new(-10, 64, 0)), "fixture: the far water is hidden");
        let sounds = pass.sounds();
        assert!(
            sounds.iter().any(|s| s.starts_with("running water") && s.contains("to the W")),
            "the hidden instance is narrated: {sounds:?}"
        );
        assert!(
            sounds.iter().all(|s| !s.contains(|c: char| c.is_ascii_digit())),
            "no coordinates in a sound: {sounds:?}"
        );
    }

    // -- determinism ---------------------------------------------------------

    /// P7: the same world renders the same bytes, every time. Each call builds
    /// the world FRESH, so every backing HashMap gets its own iteration order —
    /// and the fixture is deliberately full of exact distance ties (mirrored
    /// trunks, mirrored ore, mirrored hidden water) so any ordering that leans
    /// on map order instead of the (dist, pos) total order fails here.
    #[test]
    fn identical_worlds_render_identical_bytes() {
        fn build_render() -> String {
            let mut w = FakeWorld::new();
            w.ground(63, 20, BlockKind::GrassBlock);
            for dy in 0..4 {
                w.set(BlockPos::new(5, 64 + dy, 0), BlockKind::SpruceLog);
                w.set(BlockPos::new(-5, 64 + dy, 0), BlockKind::SpruceLog);
            }
            w.set(BlockPos::new(0, 64, 7), BlockKind::IronOre);
            w.set(BlockPos::new(0, 64, -7), BlockKind::IronOre);
            // Buried (unseen) water, mirrored north/south — sounds ties.
            w.set(BlockPos::new(2, 62, 3), BlockKind::Water);
            w.set(BlockPos::new(2, 62, -3), BlockKind::Water);
            let feet = v(0.5, 64.0, 0.5);
            let mut ids = Ids::default();
            let set = build(&w, feet, &mut ids, |_, _, _, _| {});
            let mut s = String::new();
            for b in &set.blocks {
                s.push_str(&format!("{:?}@{:?}#{} ", b.kind, b.pos, b.object));
            }
            for o in &set.objects {
                s.push_str(&o.render());
                s.push('|');
            }
            s.push_str(&set.surface.rows(|_, _| None).join("\n"));
            s.push_str(&set.sounds.join(";"));
            s
        }
        let first = build_render();
        assert!(first.contains("SpruceTree"), "fixture renders something: {first}");
        for _ in 0..12 {
            assert_eq!(build_render(), first, "same world, different bytes");
        }
    }

    // -- the pass is cheap enough to run every observation -----------------

    #[test]
    fn one_pass_memoizes_its_rays() {
        let (w, feet) = forest();
        let mut pass = VisiblePass::new(&w, feet);
        pass.notable(VIS_RADIUS);
        let after_first = pass.rays;
        // Every later consumer (surface, underfoot, a second notable sweep) asks
        // the same memo. A block has one sight verdict per pass, which is what
        // makes "one source of truth" a property rather than a convention.
        pass.notable(VIS_RADIUS);
        assert_eq!(pass.rays, after_first, "the second consumer re-uses the verdicts");
    }
}

#[cfg(test)]
mod perf {
    use super::fake::FakeWorld;
    use super::*;

    /// The pass runs on the 20 Hz tick thread (throttled to ~2/s and on
    /// movement), so its cost is a real budget, not a detail. ~225 surface
    /// columns plus the notable sweep — the plan's estimate was "cheaper than
    /// the LOS sweep activity.rs already runs per plan".
    #[test]
    fn one_pass_is_cheap_enough_for_the_tick_thread() {
        let mut w = FakeWorld::new();
        // Rolling terrain with a forest on it — a realistic worst case.
        for x in -40..=40 {
            for z in -40..=40 {
                let h = 63 + i32::abs((x * 7 + z * 13) % 5);
                for y in 40..=h {
                    w.blocks.insert(BlockPos::new(x, y, z), BlockKind::Stone);
                }
                w.blocks.insert(BlockPos::new(x, h, z), BlockKind::GrassBlock);
                if (x * 31 + z * 17) % 23 == 0 {
                    for dy in 1..=5 {
                        w.set(BlockPos::new(x, h + dy, z), BlockKind::SpruceLog);
                    }
                }
            }
        }
        let feet = Vec3::new(0.5, 68.0, 0.5);
        let mut ids = Ids::default();
        let t = std::time::Instant::now();
        let n = 20;
        let mut rays = 0u32;
        for _ in 0..n {
            let mut pass = VisiblePass::new(&w, feet);
            pass.notable(VIS_RADIUS);
            pass.surface(SURFACE_HALF);
            pass.sounds();
            rays = pass.rays;
        }
        let per = t.elapsed() / n;
        let mut blocks = VisiblePass::new(&w, feet).notable(VIS_RADIUS);
        let objects = group(&mut blocks, feet, &mut ids);
        println!(
            "one pass: {per:?}, {rays} rays, {} visible blocks, {} objects",
            blocks.len(),
            objects.len()
        );
        // Generous: a tick is 50 ms and this runs at most a couple of times a
        // second. Anything approaching a tick budget is a regression. Only
        // meaningful optimized — `cargo test --release perf::` — since the bot
        // ships release and a debug build is ~20× slower here.
        if !cfg!(debug_assertions) {
            assert!(per < std::time::Duration::from_millis(25), "one pass took {per:?}");
        }
    }
}
