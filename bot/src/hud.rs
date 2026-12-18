//! What the game draws over the world while he plays, drawn the way the game
//! draws it at GUI scale 2: the HUD (hotbar with its items, counts and the
//! selection frame, hearts, food, air bubbles under water, the held item's
//! name) and the debug overlay a player gets from F3 — position, block,
//! facing, biome, dimension, the day and time, the targeted block with its
//! state properties or the targeted entity, and the three-axis gizmo that
//! takes the crosshair's place at the centre of the screen. Chat lines sit
//! bottom-left above the hotbar, newest lowest, and fade out — what others
//! said and what he said himself.
//!
//! Only lines whose facts the bot holds are drawn: no light levels (the client
//! library keeps none), no local difficulty (the server does not send it), and
//! none of the game's renderer and memory statistics. Three departures from the
//! game: a chat line stays for a minute where the game keeps it ten seconds (he
//! looks at the screen once a second or two, not sixty times); the held item's name stays up instead of fading after a hotbar switch
//! — a still picture cannot show something that was on screen two seconds ago —
//! and the day line also gives the clock time, where the game gives the day only.

use azalea::Vec3;

use crate::gui::{Canvas, Gui, HEIGHT, Stack, WIDTH, draw_stack, draw_text, draw_text_alpha, text_width};

/// GUI scale: one GUI pixel is S frame pixels.
const S: i32 = 2;
const W: i32 = WIDTH as i32 / S;
const H: i32 = HEIGHT as i32 / S;

const DEBUG_TEXT: [u8; 3] = [0xE0, 0xE0, 0xE0];
const DEBUG_BG: [u8; 3] = [0x50, 0x50, 0x50];

/// How long a chat line stays on screen, and the last stretch over which it fades.
pub const CHAT_SECS: f32 = 60.0;
const CHAT_FADE_SECS: f32 = 6.0;
/// The game's chat box: 320 GUI pixels wide, ten lines while chat is closed.
const CHAT_WIDTH: i32 = 320;
const CHAT_LINES: usize = 10;

/// What the crosshair is on.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// `props` are the block state's properties as the overlay lists them (`lit: false`).
    Block { id: String, pos: [i32; 3], props: Vec<(String, String)> },
    Entity { id: String },
}

/// Everything the overlay shows, as the game holds it.
#[derive(Clone, Debug, Default)]
pub struct Hud {
    pub health: f32,
    pub food: u32,
    /// Air ticks left (300 = full); bubbles show only below that.
    pub air: Option<i32>,
    pub hotbar: Vec<Option<Stack>>,
    pub selected: u8,
    pub feet: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub target: Option<Target>,
    /// Registry ids, as the overlay prints them (`minecraft:plains`).
    pub biome: Option<String>,
    pub dimension: Option<String>,
    /// The day clock in ticks since day 0 began.
    pub clock: Option<u64>,
    /// Chat lines, oldest first: seconds since each arrived, and its text.
    pub chat: Vec<(f32, String)>,
}

/// "Day 3, 14:30": tick 0 of a day is 06:00, 1000 ticks an hour.
pub fn day_and_time(clock: u64) -> String {
    let t = clock % 24000;
    format!("Day {}, {:02}:{:02}", clock / 24000, (t / 1000 + 6) % 24, t % 1000 * 60 / 1000)
}

pub(crate) fn draw(g: &Gui, cv: &mut Canvas, hud: &Hud) {
    gizmo(cv, hud.yaw, hud.pitch);
    debug_lines(g, cv, hud);
    chat(g, cv, hud);
    status(g, cv, hud);
}

/// Break a line at spaces so each piece fits `width` GUI pixels (a single word
/// wider than that stays whole).
fn wrap_text(g: &Gui, t: &str, width: i32) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for word in t.split(' ') {
        match out.last_mut() {
            Some(last) if text_width(g, last) + text_width(g, " ") + text_width(g, word) <= width => {
                last.push(' ');
                last.push_str(word);
            }
            _ => out.push(word.to_string()),
        }
    }
    out
}

/// Chat as the game shows it with chat closed: bottom-left, newest lowest,
/// each line on a translucent strip, fading at the end of its time.
fn chat(g: &Gui, cv: &mut Canvas, hud: &Hud) {
    let mut rows: Vec<(f32, String)> = vec![];
    for (age, text) in hud.chat.iter().filter(|(age, _)| *age < CHAT_SECS) {
        let alpha = ((CHAT_SECS - age) / CHAT_FADE_SECS).clamp(0.0, 1.0);
        rows.extend(wrap_text(g, text, CHAT_WIDTH - 4).into_iter().map(|l| (alpha, l)));
    }
    let skip = rows.len().saturating_sub(CHAT_LINES);
    let n = rows.len() - skip;
    for (i, (alpha, text)) in rows.iter().skip(skip).enumerate() {
        // Above the held item's name and the air row, so neither is drawn through it.
        let y = H - 62 - (n - i) as i32 * 9;
        cv.rect(0, y * S, (CHAT_WIDTH + 4) * S, 9 * S, [0, 0, 0], 0.5 * alpha);
        draw_text_alpha(g, cv, 4 * S, (y + 1) * S, S, text, [0xFF, 0xFF, 0xFF], true, *alpha);
    }
}

fn sprite(g: &Gui, cv: &mut Canvas, name: &str, x: i32, y: i32) {
    let Some(&[sx, sy, w, h]) = g.hud.get(name) else { return };
    for py in 0..h {
        for px in 0..w {
            let i = ((sy + py) as usize * g.hud_w + (sx + px) as usize) * 4;
            let Some(p) = g.hud_atlas.get(i..i + 4) else { continue };
            if p[3] > 0 {
                cv.rect((x + px) * S, (y + py) * S, S, S, [p[0], p[1], p[2]], p[3] as f32 / 255.0);
            }
        }
    }
}

/// Hotbar, hearts, food, air, the held item's name: the bottom of the screen.
fn status(g: &Gui, cv: &mut Canvas, hud: &Hud) {
    let (left, top) = (W / 2 - 91, H - 22);
    sprite(g, cv, "hotbar", left, top);
    sprite(g, cv, "hotbar_selection", left - 1 + hud.selected as i32 * 20, top - 1);
    for (i, st) in hud.hotbar.iter().enumerate() {
        if let Some(st) = st {
            draw_stack(g, cv, (left + 3 + i as i32 * 20) * S, (top + 3) * S, S, st);
        }
    }
    let row = H - 39;
    let (hp, food) = (hud.health.ceil() as i32, hud.food as i32);
    for i in 0..10 {
        let x = left + i * 8;
        sprite(g, cv, "heart/container", x, row);
        match hp - i * 2 {
            n if n >= 2 => sprite(g, cv, "heart/full", x, row),
            1 => sprite(g, cv, "heart/half", x, row),
            _ => {}
        }
        let x = W / 2 + 91 - i * 8 - 9;
        sprite(g, cv, "food_empty", x, row);
        match food - i * 2 {
            n if n >= 2 => sprite(g, cv, "food_full", x, row),
            1 => sprite(g, cv, "food_half", x, row),
            _ => {}
        }
    }
    if let Some(air) = hud.air.filter(|a| *a < 300) {
        let full = ((air.max(0) - 2) as f32 * 10.0 / 300.0).ceil() as i32;
        for i in 0..10 {
            sprite(g, cv, if i < full { "air" } else { "air_empty" }, W / 2 + 91 - i * 8 - 9, row - 10);
        }
    }
    let held = hud.hotbar.get(hud.selected as usize).and_then(|s| s.as_ref());
    if let Some(name) = held.and_then(|st| g.item_name(&st.item)) {
        draw_text(g, cv, (W - text_width(g, name)) / 2 * S, (H - 59) * S, S, name, [0xFF, 0xFF, 0xFF], true);
    }
}

/// The name the debug overlay gives a horizontal facing, with its axis.
pub(crate) fn facing(yaw: f32) -> (&'static str, &'static str) {
    match ((yaw.rem_euclid(360.0) + 45.0) / 90.0) as i32 % 4 {
        0 => ("south", "Towards positive Z"),
        1 => ("west", "Towards negative X"),
        2 => ("north", "Towards negative Z"),
        _ => ("east", "Towards positive X"),
    }
}

/// Yaw the way the overlay prints it, in -180..180.
pub(crate) fn wrap(yaw: f32) -> f32 {
    (yaw + 180.0).rem_euclid(360.0) - 180.0
}

fn debug_lines(g: &Gui, cv: &mut Canvas, hud: &Hud) {
    let p = hud.feet;
    let (dir, axis) = facing(hud.yaw);
    let mut left = vec![
        format!("XYZ: {:.3} / {:.5} / {:.3}", p.x, p.y, p.z),
        format!("Block: {} {} {}", p.x.floor(), p.y.floor(), p.z.floor()),
        format!("Facing: {dir} ({axis}) ({:.1} / {:.1})", wrap(hud.yaw), hud.pitch),
    ];
    left.extend(hud.biome.iter().map(|b| format!("Biome: {b}")));
    left.extend(hud.dimension.iter().map(|d| format!("Dimension: {d}")));
    left.extend(hud.clock.iter().map(|c| day_and_time(*c)));
    let right = match &hud.target {
        Some(Target::Block { id, pos, props }) => {
            let mut lines = vec![format!("Targeted Block: {}, {}, {}", pos[0], pos[1], pos[2]), id.clone()];
            lines.extend(props.iter().map(|(k, v)| format!("{k}: {v}")));
            lines
        }
        Some(Target::Entity { id }) => vec!["Targeted Entity".to_string(), id.clone()],
        None => vec![],
    };
    let line = |cv: &mut Canvas, x: i32, row: usize, t: &str| {
        let y = 2 + row as i32 * 9;
        cv.rect((x - 1) * S, (y - 1) * S, (text_width(g, t) + 1) * S, 9 * S, DEBUG_BG, 0.56);
        draw_text(g, cv, x * S, y * S, S, t, DEBUG_TEXT, false);
    };
    for (i, t) in left.iter().enumerate() {
        line(cv, 2, i, t);
    }
    for (i, t) in right.iter().enumerate() {
        line(cv, W - 2 - text_width(g, t), i, t);
    }
}

/// The debug crosshair: the world's three axes from the centre of the screen,
/// X red, Y green, Z blue, each drawn as far as it points across the view.
fn gizmo(cv: &mut Canvas, yaw: f32, pitch: f32) {
    let (fwd, right, up) = crate::eye::camera(yaw, pitch);
    let mut axes: Vec<(f64, f64, f64, [u8; 3])> = [([1.0, 0.0, 0.0], [0xFF, 0x00, 0x00]), ([0.0, 1.0, 0.0], [0x00, 0xFF, 0x00]), ([0.0, 0.0, 1.0], [0x7F, 0x7F, 0xFF])]
        .iter()
        .map(|(a, c): &([f64; 3], [u8; 3])| {
            let dot = |v: [f64; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
            (dot(fwd), dot(right), dot(up), *c)
        })
        .collect();
    // Farthest first, so the axis pointing at him is drawn over the others.
    axes.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (cx, cy) = (WIDTH as f64 / 2.0, HEIGHT as f64 / 2.0);
    let len = (10 * S) as f64;
    for pass in [([0, 0, 0], S + 2), ([1, 1, 1], S)] {
        for (_, x, y, c) in &axes {
            let c = if pass.0 == [0, 0, 0] { [0, 0, 0] } else { *c };
            for t in 0..=(len as i32 * 2) {
                let f = t as f64 / 2.0;
                let (px, py) = (cx + x * f, cy - y * f);
                cv.rect(px.round() as i32 - pass.1 / 2, py.round() as i32 - pass.1 / 2, pass.1, pass.1, c, 1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facing_names_follow_the_games_yaw() {
        assert_eq!(facing(0.0).0, "south");
        assert_eq!(facing(90.0).0, "west");
        assert_eq!(facing(-180.0).0, "north");
        assert_eq!(facing(-90.0), ("east", "Towards positive X"));
        assert_eq!(facing(44.0).0, "south");
        assert_eq!(wrap(270.0), -90.0);
    }

    #[test]
    fn the_clock_reads_as_day_and_time() {
        assert_eq!(day_and_time(0), "Day 0, 06:00");
        assert_eq!(day_and_time(24000 * 3 + 6500), "Day 3, 12:30");
        assert_eq!(day_and_time(18000), "Day 0, 00:00");
    }

    /// Draws the overlay from the baked bundle (skipped when it is not baked).
    /// GUI_PREVIEW_DIR=<dir> also writes the frame as PNG to look at.
    #[test]
    fn the_overlay_draws_inside_the_frame() {
        let Some(g) = crate::gui::assets("../data/mc/eye") else { return };
        let world = vec![90u8; crate::eye::WIDTH * crate::eye::HEIGHT * 3];
        let st = |item: &str, count: i32| Some(Stack { item: item.into(), count, durability: None });
        let mut hotbar = vec![None; 9];
        hotbar[0] = st("gravel", 8);
        hotbar[1] = st("flint", 2);
        hotbar[4] = Some(Stack { item: "wooden_pickaxe".into(), count: 1, durability: Some(0.4) });
        let hud = Hud {
            health: 13.0,
            food: 17,
            air: Some(140),
            hotbar,
            selected: 4,
            feet: Vec3::new(-1234.5, 64.0, 211.3),
            yaw: 130.0,
            pitch: 25.0,
            target: Some(Target::Block {
                id: "minecraft:furnace".into(),
                pos: [-1236, 64, 209],
                props: vec![("facing".into(), "north".into()), ("lit".into(), "false".into())],
            }),
            biome: Some("minecraft:windswept_gravelly_hills".into()),
            dimension: Some("minecraft:overworld".into()),
            clock: Some(24000 * 3 + 13250),
            chat: vec![
                (70.0, "<Simon> this one is too old to show".into()),
                (57.0, "<Simon> this one is fading".into()),
                (12.0, "<Simon> hey Emil, can you bring me some cobblestone to the house by the river when you are done down there?".into()),
                (3.0, "<EmilC> On my way!".into()),
            ],
        };
        let lines = wrap_text(g, &hud.chat[2].1, CHAT_WIDTH - 4);
        assert!(lines.len() > 1 && lines.iter().all(|l| text_width(g, l) <= CHAT_WIDTH - 4), "{lines:?}");
        assert_eq!(lines.join(" "), hud.chat[2].1);
        let plain = crate::gui::render(g, &world, &Hud::default(), None);
        let rgb = crate::gui::render(g, &world, &hud, None);
        assert_eq!(rgb.len(), WIDTH * HEIGHT * 3);
        assert_ne!(rgb, plain);
        if let Ok(dir) = std::env::var("GUI_PREVIEW_DIR") {
            std::fs::write(format!("{dir}/hud.png"), crate::eye::png(&rgb, WIDTH, HEIGHT)).unwrap();
        }
    }
}
