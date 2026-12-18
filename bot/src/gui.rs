//! The screen Emil sees while a container menu is open — his inventory (E), a
//! crafting table, a furnace, a chest, any menu the game has — drawn over the
//! darkened world frame the way the game draws it: the panel, every slot, the
//! items in them with their counts, the empty-slot silhouettes, the labels, the
//! highlight under the mouse, the stack he is carrying, the tooltip, and the
//! mouse pointer itself (a picture without the pointer cannot be aimed with).
//!
//! Nothing here knows a particular screen. Slot positions come from the game's
//! own menus (tools/eye/DumpMenus.java reads them off the server jar), item
//! icons, names and the font from the client jar (tools/eye/bake_gui.py); every
//! menu is drawn by the same code from its slot list. What the game draws that
//! is not a slot (furnace flame and arrow, trade list, enchanting buttons, the
//! player model) is not drawn.
//!
//! With no screen open the frame is the world with the HUD and the debug overlay
//! (hud.rs) on it, at the same size; an open screen dims all of that behind the
//! panel, as the game does.
//!
//! The same layout answers "which slot is under the mouse" (`slot_at`) — the
//! client's job, so clicks land exactly where the picture says they do.

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use serde_json::Value;

/// Frame size: twice the world render (GUI scale 2), so a slot is about one
/// vision token (32 px) and the counts, the tooltip and the overlay text are legible.
pub const WIDTH: usize = crate::eye::WIDTH * 2;
pub const HEIGHT: usize = crate::eye::HEIGHT * 2;

/// One menu as the game builds it: slot positions in GUI pixels from the
/// panel's top-left corner (the item's 16x16 square), protocol slot order.
pub struct Menu {
    pub slots: Vec<SlotDef>,
    pub width: i32,
    pub height: i32,
}

pub struct SlotDef {
    pub x: i32,
    pub y: i32,
    /// Part of the player's own inventory (the lower half of a container screen).
    pub own: bool,
    /// Sprite an empty slot shows (armor silhouettes, the brewing fuel, ...).
    pub icon: Option<usize>,
}

pub struct Gui {
    menus: HashMap<String, Menu>,
    items: HashMap<String, (usize, String)>,
    icons: Vec<u8>,
    icon: usize,
    icons_per_row: usize,
    icons_w: usize,
    font: HashMap<char, [i32; 6]>,
    font_atlas: Vec<u8>,
    font_w: usize,
    /// HUD sprites by name: x, y, w, h in `hud_atlas`.
    pub(crate) hud: HashMap<String, [i32; 4]>,
    pub(crate) hud_atlas: Vec<u8>,
    pub(crate) hud_w: usize,
}

static GUI: OnceLock<Option<Gui>> = OnceLock::new();

/// Load the baked GUI bundle once; `None` (logged) when it is missing.
pub fn assets(dir: &str) -> Option<&'static Gui> {
    GUI.get_or_init(|| match Gui::load(Path::new(dir)) {
        Ok(g) => {
            tracing::info!("gui: {} menus, {} items from {dir}", g.menus.len(), g.items.len());
            Some(g)
        }
        Err(e) => {
            tracing::error!("gui: no assets in {dir} ({e}) — run tools/eye/bake_gui.py");
            None
        }
    })
    .as_ref()
}

impl Gui {
    fn load(dir: &Path) -> eyre::Result<Self> {
        let j: Value = serde_json::from_slice(&std::fs::read(dir.join("gui.json"))?)?;
        let sprites: HashMap<String, usize> = j["sprites"]
            .as_object()
            .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_u64()? as usize))).collect())
            .unwrap_or_default();
        let mut menus = HashMap::new();
        for (id, m) in j["menus"].as_object().into_iter().flatten() {
            let slots: Vec<SlotDef> = m["slots"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|s| SlotDef {
                    x: s[0].as_i64().unwrap_or(0) as i32,
                    y: s[1].as_i64().unwrap_or(0) as i32,
                    own: s[2].as_i64() == Some(1),
                    icon: s[3].as_str().and_then(|k| sprites.get(k).copied()),
                })
                .collect();
            // The game's panels are 176 wide unless a slot sits further out, and end
            // 8 px below the lowest slot (the hotbar): the same rule gives every
            // vanilla container its size, so no size is listed per screen.
            let width = slots.iter().map(|s| s.x + 16 + 8).max().unwrap_or(176).max(176);
            let height = slots.iter().map(|s| s.y + 16 + 8).max().unwrap_or(166);
            menus.insert(id.clone(), Menu { slots, width, height });
        }
        let items = j["items"]
            .as_object()
            .map(|o| {
                o.iter()
                    .filter_map(|(k, v)| Some((k.clone(), (v[0].as_u64()? as usize, v[1].as_str()?.to_string()))))
                    .collect()
            })
            .unwrap_or_default();
        let font = j["font"]
            .as_object()
            .map(|o| {
                o.iter()
                    .filter_map(|(k, v)| {
                        let c = k.chars().next()?;
                        let a = v.as_array()?;
                        let g = |i: usize| a.get(i).and_then(Value::as_i64).unwrap_or(0) as i32;
                        Some((c, [g(0), g(1), g(2), g(3), g(4), g(5)]))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let h: Value = serde_json::from_slice(&std::fs::read(dir.join("hud.json"))?)?;
        let hud = h["sprites"]
            .as_object()
            .map(|o| {
                o.iter()
                    .filter_map(|(k, v)| {
                        let g = |i: usize| v[i].as_i64().map(|n| n as i32);
                        Some((k.clone(), [g(0)?, g(1)?, g(2)?, g(3)?]))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let icon = j["icon"].as_u64().unwrap_or(32) as usize;
        let icons_per_row = j["icons_per_row"].as_u64().unwrap_or(64) as usize;
        Ok(Gui {
            menus,
            items,
            icons: std::fs::read(dir.join("icons.rgba"))?,
            icon,
            icons_per_row,
            icons_w: icons_per_row * icon,
            font,
            font_atlas: std::fs::read(dir.join("font.rgba"))?,
            font_w: j["font_atlas"][0].as_u64().unwrap_or(512) as usize,
            hud,
            hud_atlas: std::fs::read(dir.join("hud.rgba"))?,
            hud_w: h["atlas"][0].as_u64().unwrap_or(0) as usize,
        })
    }

    pub fn menu(&self, id: &str) -> Option<&Menu> {
        self.menus.get(id)
    }

    /// The item's English name, as its tooltip shows it.
    pub fn item_name(&self, id: &str) -> Option<&str> {
        self.items.get(id).map(|(_, n)| n.as_str())
    }
}

/// What is in one slot.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    /// Item id without namespace (`oak_planks`).
    pub item: String,
    pub count: i32,
    /// Durability left, 0..1, for items that wear out and are worn.
    pub durability: Option<f32>,
}

/// An open screen: which menu, what is in it, where the mouse is.
#[derive(Clone, Debug, Default)]
pub struct Screen {
    /// Menu id as the dump names it: `player` for his own inventory, else the
    /// registry id (`minecraft:crafting`).
    pub menu: String,
    /// The title the server sent with the menu; none on his own inventory.
    pub title: Option<String>,
    /// Contents by protocol slot index.
    pub slots: Vec<Option<Stack>>,
    /// The stack held on the mouse.
    pub carried: Option<Stack>,
    /// Mouse position in frame pixels (WIDTH x HEIGHT).
    pub mouse: (f32, f32),
}

/// Where the panel sits in the frame: top-left corner and GUI scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub left: i32,
    pub top: i32,
    pub scale: i32,
}

/// The game's rule: the largest whole GUI scale that fits, panel centred.
pub fn layout(menu: &Menu) -> Layout {
    let scale = (WIDTH as i32 / menu.width).min(HEIGHT as i32 / menu.height).max(1);
    Layout {
        left: (WIDTH as i32 - menu.width * scale) / 2,
        top: (HEIGHT as i32 - menu.height * scale) / 2,
        scale,
    }
}

/// The slot under a point of the frame, as the game decides it (the 16x16
/// square plus its one-pixel frame).
pub fn slot_at(menu: &Menu, x: f32, y: f32) -> Option<usize> {
    let l = layout(menu);
    let gx = ((x - l.left as f32) / l.scale as f32).floor() as i32;
    let gy = ((y - l.top as f32) / l.scale as f32).floor() as i32;
    menu.slots.iter().position(|s| gx >= s.x - 1 && gx < s.x + 17 && gy >= s.y - 1 && gy < s.y + 17)
}

/// Whether a point of the frame is on the panel (a click outside it throws the
/// carried stack, in the game).
pub fn on_panel(menu: &Menu, x: f32, y: f32) -> bool {
    let l = layout(menu);
    let (gx, gy) = ((x - l.left as f32) / l.scale as f32, (y - l.top as f32) / l.scale as f32);
    gx >= 0.0 && gy >= 0.0 && gx < menu.width as f32 && gy < menu.height as f32
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

const PANEL: [u8; 3] = [0xC6, 0xC6, 0xC6];
const PANEL_LIGHT: [u8; 3] = [0xFF, 0xFF, 0xFF];
const PANEL_DARK: [u8; 3] = [0x55, 0x55, 0x55];
const SLOT: [u8; 3] = [0x8B, 0x8B, 0x8B];
const SLOT_DARK: [u8; 3] = [0x37, 0x37, 0x37];
const LABEL: [u8; 3] = [0x40, 0x40, 0x40];
const WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];
const SHADOW: [u8; 3] = [0x3F, 0x3F, 0x3F];
const TOOLTIP_BG: [u8; 3] = [0x10, 0x00, 0x10];
const TOOLTIP_EDGE: [u8; 3] = [0x50, 0x00, 0xFF];

/// The mouse pointer, 1 = outline, 2 = fill.
const POINTER: [&str; 17] = [
    "1", "11", "121", "1221", "12221", "122221", "1222221", "12222221", "122222221", "1222222221", "12222211111",
    "1221221", "121 1221", "11  1221", "1    1221", "     1221", "      11",
];

pub(crate) struct Canvas {
    pub(crate) px: Vec<u8>,
}

impl Canvas {
    #[inline]
    pub(crate) fn put(&mut self, x: i32, y: i32, c: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= WIDTH as i32 || y >= HEIGHT as i32 {
            return;
        }
        let i = (y as usize * WIDTH + x as usize) * 3;
        if alpha >= 1.0 {
            self.px[i] = c[0];
            self.px[i + 1] = c[1];
            self.px[i + 2] = c[2];
        } else {
            for k in 0..3 {
                let d = self.px[i + k] as f32;
                self.px[i + k] = (d + (c[k] as f32 - d) * alpha).round() as u8;
            }
        }
    }

    pub(crate) fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: [u8; 3], alpha: f32) {
        let x0 = x.max(0).min(WIDTH as i32) as usize;
        let x1 = (x + w).max(0).min(WIDTH as i32) as usize;
        let y0 = y.max(0).min(HEIGHT as i32) as usize;
        let y1 = (y + h).max(0).min(HEIGHT as i32) as usize;
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        if alpha >= 1.0 {
            for yy in y0..y1 {
                let row = &mut self.px[(yy * WIDTH + x0) * 3..(yy * WIDTH + x1) * 3];
                for px in row.chunks_exact_mut(3) {
                    px[0] = c[0];
                    px[1] = c[1];
                    px[2] = c[2];
                }
            }
        } else {
            let (c0, c1, c2) = (c[0] as f32, c[1] as f32, c[2] as f32);
            for yy in y0..y1 {
                let row = &mut self.px[(yy * WIDTH + x0) * 3..(yy * WIDTH + x1) * 3];
                for px in row.chunks_exact_mut(3) {
                    let d0 = px[0] as f32;
                    let d1 = px[1] as f32;
                    let d2 = px[2] as f32;
                    px[0] = (d0 + (c0 - d0) * alpha).round() as u8;
                    px[1] = (d1 + (c1 - d1) * alpha).round() as u8;
                    px[2] = (d2 + (c2 - d2) * alpha).round() as u8;
                }
            }
        }
    }
}

/// One frame as he sees it: the world (`world` is eye::WIDTH x eye::HEIGHT RGB)
/// scaled up, the HUD and debug overlay on it, and — when a screen is open —
/// all of that dimmed behind the screen. Returns WIDTH x HEIGHT RGB. An unknown
/// menu draws the dimmed frame and the pointer, nothing invented.
pub fn render(g: &Gui, world: &[u8], hud: &crate::hud::Hud, screen: Option<&Screen>) -> Vec<u8> {
    let mut cv = Canvas { px: vec![0; WIDTH * HEIGHT * 3] };
    let (ww, wh) = (crate::eye::WIDTH, crate::eye::HEIGHT);
    if WIDTH == ww * 2 && HEIGHT == wh * 2 && world.len() >= ww * wh * 3 {
        let row_bytes = WIDTH * 3;
        for sy in 0..wh {
            let src_row = &world[sy * ww * 3..(sy + 1) * ww * 3];
            let dst_y = sy * 2;
            let dst_row = &mut cv.px[dst_y * row_bytes..(dst_y + 1) * row_bytes];
            for (sx, px) in src_row.chunks_exact(3).enumerate() {
                let d = sx * 6;
                dst_row[d] = px[0];
                dst_row[d + 1] = px[1];
                dst_row[d + 2] = px[2];
                dst_row[d + 3] = px[0];
                dst_row[d + 4] = px[1];
                dst_row[d + 5] = px[2];
            }
            cv.px.copy_within(dst_y * row_bytes..(dst_y + 1) * row_bytes, (dst_y + 1) * row_bytes);
        }
    } else {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let s = ((y * wh / HEIGHT) * ww + x * ww / WIDTH) * 3;
                let d = (y * WIDTH + x) * 3;
                for k in 0..3 {
                    cv.px[d + k] = world.get(s + k).copied().unwrap_or(0);
                }
            }
        }
    }
    crate::hud::draw(g, &mut cv, hud);
    let Some(screen) = screen else { return cv.px };
    // The game dims everything behind an open screen.
    for p in cv.px.iter_mut() {
        *p = (*p as f32 * 0.25) as u8;
    }
    if let Some(menu) = g.menu(&screen.menu) {
        draw_menu(g, &mut cv, menu, screen);
    }
    if let Some(st) = &screen.carried {
        let (mx, my) = (screen.mouse.0 as i32, screen.mouse.1 as i32);
        let s = g.menu(&screen.menu).map(|m| layout(m).scale).unwrap_or(2);
        draw_stack(g, &mut cv, mx - 8 * s, my - 8 * s, s, st);
    }
    let s = g.menu(&screen.menu).map(|m| layout(m).scale).unwrap_or(2);
    draw_pointer(&mut cv, screen.mouse.0 as i32, screen.mouse.1 as i32, s);
    cv.px
}

fn draw_menu(g: &Gui, cv: &mut Canvas, menu: &Menu, screen: &Screen) {
    let l = layout(menu);
    let s = l.scale;
    let (x0, y0, w, h) = (l.left, l.top, menu.width * s, menu.height * s);
    // Panel: dark outline, light top-left bevel, dark bottom-right bevel.
    cv.rect(x0, y0, w, h, [0, 0, 0], 1.0);
    cv.rect(x0 + s, y0 + s, w - 2 * s, h - 2 * s, PANEL_LIGHT, 1.0);
    cv.rect(x0 + 3 * s, y0 + 3 * s, w - 4 * s, h - 4 * s, PANEL_DARK, 1.0);
    cv.rect(x0 + 3 * s, y0 + 3 * s, w - 6 * s, h - 6 * s, PANEL, 1.0);
    if let Some(t) = &screen.title {
        draw_text(g, cv, x0 + 8 * s, y0 + 6 * s, s, t, LABEL, false);
    }
    if let Some(first_own) = menu.slots.iter().filter(|sl| sl.own).map(|sl| sl.y).filter(|&y| y > 30).min() {
        // The game's "Inventory" label sits 11 px above his own slots (only on
        // container screens, where his inventory is the lower half).
        if screen.menu != "player" {
            draw_text(g, cv, x0 + 8 * s, y0 + (first_own - 11) * s, s, "Inventory", LABEL, false);
        }
    }
    let hovered = slot_at(menu, screen.mouse.0, screen.mouse.1);
    for (i, sl) in menu.slots.iter().enumerate() {
        let (sx, sy) = (x0 + sl.x * s, y0 + sl.y * s);
        // The slot well: dark top-left edge, light bottom-right edge.
        cv.rect(sx - s, sy - s, 18 * s, 18 * s, PANEL_LIGHT, 1.0);
        cv.rect(sx - s, sy - s, 17 * s, 17 * s, SLOT_DARK, 1.0);
        cv.rect(sx, sy, 16 * s, 16 * s, SLOT, 1.0);
        if hovered == Some(i) {
            cv.rect(sx, sy, 16 * s, 16 * s, WHITE, 0.5);
        }
        match screen.slots.get(i).cloned().flatten() {
            Some(st) => draw_stack(g, cv, sx, sy, s, &st),
            None => {
                if let Some(icon) = sl.icon {
                    draw_icon(g, cv, icon, sx, sy, 16 * s);
                }
            }
        }
    }
    // The tooltip: the hovered item's name, when the mouse is not carrying.
    if screen.carried.is_none() {
        if let Some(st) = hovered.and_then(|i| screen.slots.get(i).cloned().flatten()) {
            let name = g.item_name(&st.item).unwrap_or(&st.item).to_string();
            let (mx, my) = (screen.mouse.0 as i32, screen.mouse.1 as i32);
            let tw = text_width(g, &name) * s;
            let (mut tx, mut ty) = (mx + 12 * s, my - 12 * s);
            if tx + tw + 4 * s > WIDTH as i32 {
                tx = mx - 16 * s - tw;
            }
            ty = ty.max(4 * s);
            cv.rect(tx - 4 * s, ty - 4 * s, tw + 8 * s, 16 * s, TOOLTIP_BG, 0.94);
            for (dx, dy, ww, hh) in [(-3, -3, 0, 1), (-3, 10, 0, 1), (-3, -3, 1, 0), (3, -3, 1, 0)] {
                let (x, y) = (tx + dx * s + if ww == 1 && dx > 0 { tw } else { 0 }, ty + dy * s);
                let (w, h) = if ww == 0 { (tw + 6 * s, s) } else { (s, 14 * s) };
                let _ = hh;
                cv.rect(x, y, w, h, TOOLTIP_EDGE, 0.6);
            }
            draw_text(g, cv, tx, ty, s, &name, WHITE, true);
        }
    }
}

/// An item in a 16x16 GUI square at (x, y), with its count and wear bar.
pub(crate) fn draw_stack(g: &Gui, cv: &mut Canvas, x: i32, y: i32, s: i32, st: &Stack) {
    match g.items.get(&st.item) {
        Some((icon, _)) => draw_icon(g, cv, *icon, x, y, 16 * s),
        // An item the bundle does not know: a magenta square, never nothing.
        None => cv.rect(x + 2 * s, y + 2 * s, 12 * s, 12 * s, [0xF8, 0x00, 0xF8], 1.0),
    }
    if let Some(d) = st.durability.filter(|d| *d < 1.0) {
        let d = d.clamp(0.0, 1.0);
        cv.rect(x + 2 * s, y + 13 * s, 13 * s, 2 * s, [0, 0, 0], 1.0);
        let c = [((1.0 - d) * 255.0) as u8, (d * 255.0) as u8, 0];
        cv.rect(x + 2 * s, y + 13 * s, ((13.0 * d).round() as i32).max(1) * s, s, c, 1.0);
    }
    if st.count != 1 {
        let t = st.count.to_string();
        let w = text_width(g, &t) - 1;
        draw_text(g, cv, x + (17 - w) * s, y + 9 * s, s, &t, WHITE, true);
    }
}

fn draw_icon(g: &Gui, cv: &mut Canvas, icon: usize, x: i32, y: i32, size: i32) {
    let (ox, oy) = ((icon % g.icons_per_row) * g.icon, (icon / g.icons_per_row) * g.icon);
    for py in 0..size {
        for px in 0..size {
            let (u, v) = (ox + px as usize * g.icon / size as usize, oy + py as usize * g.icon / size as usize);
            let i = (v * g.icons_w + u) * 4;
            let Some(p) = g.icons.get(i..i + 4) else { continue };
            if p[3] > 0 {
                cv.put(x + px, y + py, [p[0], p[1], p[2]], p[3] as f32 / 255.0);
            }
        }
    }
}

pub(crate) fn text_width(g: &Gui, t: &str) -> i32 {
    t.chars().map(|c| g.font.get(&c).map(|f| f[4]).unwrap_or(6)).sum()
}

/// Text in the game's bitmap font, top-left at (x, y), at GUI scale `s`.
pub(crate) fn draw_text(g: &Gui, cv: &mut Canvas, x: i32, y: i32, s: i32, t: &str, c: [u8; 3], shadow: bool) {
    draw_text_alpha(g, cv, x, y, s, t, c, shadow, 1.0);
}

/// `draw_text` at an opacity, for text that fades.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text_alpha(g: &Gui, cv: &mut Canvas, x: i32, y: i32, s: i32, t: &str, c: [u8; 3], shadow: bool, alpha: f32) {
    if shadow {
        draw_text_alpha(g, cv, x + s, y + s, s, t, SHADOW, false, alpha);
    }
    let mut cx = x;
    for ch in t.chars() {
        let Some(&[fx, fy, fw, fh, adv, ascent]) = g.font.get(&ch) else {
            cx += 6 * s;
            continue;
        };
        let top = y + (7 - ascent) * s;
        for py in 0..fh {
            for px in 0..fw {
                let i = (((fy + py) as usize) * g.font_w + (fx + px) as usize) * 4;
                if g.font_atlas.get(i + 3).copied().unwrap_or(0) > 0 {
                    cv.rect(cx + px * s, top + py * s, s, s, c, alpha);
                }
            }
        }
        cx += adv * s;
    }
}

/// The pointer at GUI scale `s`, its tip exactly on (x, y).
fn draw_pointer(cv: &mut Canvas, x: i32, y: i32, s: i32) {
    for (row, line) in POINTER.iter().enumerate() {
        for (col, ch) in line.chars().enumerate() {
            let c = match ch {
                '1' => [0, 0, 0],
                '2' => WHITE,
                _ => continue,
            };
            cv.rect(x + col as i32 * s, y + row as i32 * s, s, s, c, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu(slots: &[(i32, i32)]) -> Menu {
        let slots: Vec<SlotDef> = slots.iter().map(|&(x, y)| SlotDef { x, y, own: false, icon: None }).collect();
        let width = slots.iter().map(|s| s.x + 24).max().unwrap_or(176).max(176);
        let height = slots.iter().map(|s| s.y + 24).max().unwrap_or(166);
        Menu { slots, width, height }
    }

    #[test]
    fn the_panel_takes_the_largest_whole_scale_that_fits_centred() {
        let m = menu(&[(8, 142)]); // 176 x 166, the standard container
        let l = layout(&m);
        assert_eq!(l.scale, 2);
        assert_eq!((l.left, l.top), ((WIDTH as i32 - 352) / 2, (HEIGHT as i32 - 332) / 2));
        let tall = menu(&[(8, 198)]); // the large chest, 222 high, still fits at 2
        assert_eq!(layout(&tall).scale, 2);
    }

    /// Draws real menus from the baked bundle (skipped when it is not baked).
    /// GUI_PREVIEW_DIR=<dir> also writes the frames as PNG to look at.
    #[test]
    fn real_menus_draw_their_items_where_the_mouse_finds_them() {
        let Some(g) = assets("../data/mc/eye") else { return };
        let world = vec![90u8; crate::eye::WIDTH * crate::eye::HEIGHT * 3];
        let st = |item: &str, count: i32| Some(Stack { item: item.into(), count, durability: None });
        for (menu, title, fill) in [
            ("player", None, vec![(9, st("oak_log", 12)), (36, st("wooden_pickaxe", 1)), (37, st("oak_planks", 64)), (1, st("oak_planks", 1))]),
            ("minecraft:crafting", Some("Crafting"), vec![(1, st("cobblestone", 1)), (2, st("cobblestone", 1)), (3, st("cobblestone", 1)), (5, st("stick", 1)), (8, st("stick", 1)), (0, st("stone_pickaxe", 1)), (37, st("torch", 23))]),
            ("minecraft:furnace", Some("Furnace"), vec![(0, st("raw_iron", 7)), (1, st("coal", 3)), (2, st("iron_ingot", 2))]),
            ("minecraft:generic_9x6", Some("Large Chest"), vec![(0, st("diamond", 5)), (53, st("chest", 1)), (80, st("bread", 16))]),
        ] {
            let m = g.menu(menu).unwrap_or_else(|| panic!("{menu} not baked"));
            let mut slots = vec![None; m.slots.len()];
            for (i, s) in fill.iter().cloned() {
                slots[i] = s;
            }
            // Mouse over the first filled slot: highlight + tooltip.
            let l = layout(m);
            let (i0, _) = fill[0].clone();
            let mouse = ((l.left + (m.slots[i0].x + 8) * l.scale) as f32, (l.top + (m.slots[i0].y + 8) * l.scale) as f32);
            assert_eq!(slot_at(m, mouse.0, mouse.1), Some(i0), "{menu}");
            let screen = Screen { menu: menu.into(), title: title.map(String::from), slots, carried: None, mouse };
            let hud = crate::hud::Hud::default();
            let rgb = render(g, &world, &hud, Some(&screen));
            assert_eq!(rgb.len(), WIDTH * HEIGHT * 3);
            if let Ok(dir) = std::env::var("GUI_PREVIEW_DIR") {
                let name = menu.trim_start_matches("minecraft:");
                std::fs::write(format!("{dir}/{name}.png"), crate::eye::png(&rgb, WIDTH, HEIGHT)).unwrap();
                let carrying = Screen { carried: st("oak_planks", 32), ..screen.clone() };
                std::fs::write(format!("{dir}/{name}-carry.png"), crate::eye::png(&render(g, &world, &hud, Some(&carrying)), WIDTH, HEIGHT)).unwrap();
            }
        }
    }

    #[test]
    fn a_point_maps_to_the_slot_drawn_under_it() {
        let m = menu(&[(8, 84), (26, 84), (8, 142)]);
        let l = layout(&m);
        let at = |gx: i32, gy: i32| slot_at(&m, (l.left + gx * l.scale) as f32 + 0.5, (l.top + gy * l.scale) as f32 + 0.5);
        assert_eq!(at(8, 84), Some(0));
        assert_eq!(at(23, 99), Some(0), "the far corner of the square");
        assert_eq!(at(25, 84), Some(1), "the frame pixel between two slots goes to the right one");
        assert_eq!(at(8, 120), None);
        assert!(on_panel(&m, (l.left + 1) as f32, (l.top + 1) as f32));
        assert!(!on_panel(&m, (l.left - 1) as f32, l.top as f32));
    }
}
