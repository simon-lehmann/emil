//! Emil's hands on an open screen: a mouse and the keys a player uses there.
//!
//! While a container screen is open (his inventory after E, or a crafting
//! table, furnace, chest, ... the server opened) the world controls are gone,
//! as in the game, and every decision is three answers Clef gives in one pass:
//! where the mouse goes (a column and a row of the frame) and which button or
//! key he presses there. Nothing names a slot or an item: what is under the
//! mouse is whatever the picture (gui.rs) shows there, and the click becomes
//! the same packet the game's own client sends for that button on that spot.
//!
//! Buttons and keys, as the game defines them on a container screen:
//! left / right click, shift-click, double-click, holding a button down and
//! letting go (dragging a carried stack across slots spreads it), the number
//! keys 1-9 over a slot (swap with that hotbar slot), Q / Ctrl+Q over a slot
//! (drop one / the stack), E and Esc (close).

use azalea::Client;
use azalea::entity::inventory::Inventory;
use azalea::inventory::operations::{
    ClickOperation, PickupAllClick, PickupClick, QuickCraftClick, QuickCraftKind, QuickCraftStatus, QuickMoveClick,
    SwapClick, ThrowClick,
};
use azalea::inventory::{ItemStack, Menu};
use azalea::registry::Registry;
use azalea::registry::builtin::MenuKind;
use serde_json::{Map, Value, json};

use crate::gui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
}

/// One button or key on an open screen, pressed where the mouse is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Move,
    Click(Button),
    ShiftClick,
    DoubleClick,
    Press(Button),
    Release(Button),
    /// Number key 1-9 (0-based hotbar index).
    Key(u8),
    Drop,
    DropAll,
    /// E or Esc.
    Close,
    Wait,
}

/// The screen menu: (option id, what it does, act). Like the world menu, each
/// line names a key or a button and what the game does with it.
pub fn options() -> Vec<(String, String, Act)> {
    let mut m: Vec<(String, String, Act)> = vec![
        ("move".into(), "only move the mouse there".into(), Act::Move),
        (
            "left_click".into(),
            "left-click there: pick up the whole stack, put the carried stack down, or swap the two".into(),
            Act::Click(Button::Left),
        ),
        (
            "right_click".into(),
            "right-click there: pick up half the stack, or put down one carried item".into(),
            Act::Click(Button::Right),
        ),
        (
            "shift_click".into(),
            "shift + left-click there: move that stack to the other part of the screen".into(),
            Act::ShiftClick,
        ),
        (
            "double_click".into(),
            "double-click there: gather every stack of the carried item onto the mouse".into(),
            Act::DoubleClick,
        ),
        (
            "left_press".into(),
            "press and hold the left button there (moving while held spreads a carried stack evenly)".into(),
            Act::Press(Button::Left),
        ),
        ("left_release".into(), "let go of the left button there".into(), Act::Release(Button::Left)),
        (
            "right_press".into(),
            "press and hold the right button there (moving while held puts one carried item in each slot)".into(),
            Act::Press(Button::Right),
        ),
        ("right_release".into(), "let go of the right button there".into(), Act::Release(Button::Right)),
    ];
    for n in 1..=9u8 {
        m.push((format!("key_{n}"), format!("press {n} there: swap that slot with hotbar slot {n}"), Act::Key(n - 1)));
    }
    m.push(("key_q".into(), "press Q there: drop one item from that slot".into(), Act::Drop));
    m.push(("ctrl_q".into(), "press Ctrl+Q there: drop that whole stack".into(), Act::DropAll));
    m.push(("key_e".into(), "press E: close the screen".into(), Act::Close));
    m.push(("wait".into(), "do nothing for a second".into(), Act::Wait));
    m
}

/// The frame is pointed at in a grid of COLS x ROWS cells, one vision token
/// each (32 px); every slot (36 px at the 2x GUI scale) contains a cell centre.
pub const COLS: usize = gui::WIDTH / 32;
pub const ROWS: usize = gui::HEIGHT / 32;

pub fn x_options() -> Map<String, Value> {
    (0..COLS)
        .map(|i| (format!("x{:02}", i + 1), json!(format!("{}% from the left edge of the screen", pct(i, COLS)))))
        .collect()
}

pub fn y_options() -> Map<String, Value> {
    (0..ROWS)
        .map(|i| (format!("y{:02}", i + 1), json!(format!("{}% down from the top edge of the screen", pct(i, ROWS)))))
        .collect()
}

fn pct(i: usize, n: usize) -> usize {
    ((i as f32 + 0.5) / n as f32 * 100.0).round() as usize
}

/// "x07" -> the centre of column 7, in frame pixels.
pub fn cell_centre(id: &str, n: usize, size: usize) -> Option<f32> {
    let k: usize = id.get(1..)?.parse().ok()?;
    (1..=n).contains(&k).then(|| (k as f32 - 0.5) * size as f32 / n as f32)
}

/// What the hands hold between decisions (not the game's state — his).
#[derive(Clone, Debug, Default)]
pub struct Hand {
    /// His own inventory screen is open (E). The game opens it client-side;
    /// the server is told only when it closes.
    pub inventory_open: bool,
    pub mouse: (f32, f32),
    /// A button held down, and the slots it has passed over while carrying.
    pub held: Option<(Button, Vec<u16>)>,
}

/// The registry id the gui bundle names a menu by: `player` for his own
/// inventory, else e.g. `minecraft:crafting`. Found by building each menu kind
/// and comparing, so no kind is listed by hand.
pub fn menu_key(menu: &Menu) -> String {
    if matches!(menu, Menu::Player(_)) {
        return "player".into();
    }
    let want = std::mem::discriminant(menu);
    (0..)
        .map_while(MenuKind::from_u32)
        .find(|k| std::mem::discriminant(&Menu::from_kind(*k)) == want)
        .map(|k| k.to_string())
        .unwrap_or_default()
}

pub fn stack(s: &ItemStack) -> Option<gui::Stack> {
    let ItemStack::Present(d) = s else { return None };
    let item = d.kind.to_string();
    let durability = match (
        s.get_component::<azalea::inventory::components::MaxDamage>(),
        s.get_component::<azalea::inventory::components::Damage>(),
    ) {
        (Some(max), Some(dmg)) if max.amount > 0 && dmg.amount > 0 => {
            Some(1.0 - dmg.amount as f32 / max.amount as f32)
        }
        _ => None,
    };
    Some(gui::Stack { item: item.trim_start_matches("minecraft:").to_string(), count: d.count, durability })
}

/// The open screen as the eye should draw it, or None when none is open.
pub fn read(bot: &Client, hand: &Hand) -> Option<gui::Screen> {
    let inv = bot.component::<Inventory>().ok()?;
    if inv.id == 0 && !hand.inventory_open {
        return None;
    }
    let menu = inv.menu();
    Some(gui::Screen {
        menu: menu_key(menu),
        title: inv.container_menu_title.as_ref().map(|t| t.to_string()),
        slots: menu.slots().iter().map(stack).collect(),
        carried: stack(&inv.carried),
        mouse: hand.mouse,
    })
}

/// Before a press: what was on the mouse and in the slot under it.
#[derive(Clone, Debug)]
pub struct Before {
    slot: Option<usize>,
    in_slot: Option<gui::Stack>,
    carried: Option<gui::Stack>,
}

fn slot_under(screen: &gui::Screen, x: f32, y: f32) -> (Option<usize>, bool) {
    let cfg = crate::config::Config::global();
    match gui::assets(&cfg.eye_assets).and_then(|g| g.menu(&screen.menu)) {
        Some(m) => (gui::slot_at(m, x, y), gui::on_panel(m, x, y)),
        None => (None, true),
    }
}

/// Press `act` with the mouse at (x, y): the click goes to the server exactly
/// as the game's client would send it. Returns the state to compare with once
/// the click has landed (`outcome`).
pub fn press(bot: &Client, hand: &mut Hand, act: Act, x: f32, y: f32) -> Before {
    hand.mouse = (x, y);
    let screen = read(bot, hand);
    let (slot, on_panel) = screen.as_ref().map(|s| slot_under(s, x, y)).unwrap_or((None, true));
    let before = Before {
        slot,
        in_slot: slot.and_then(|i| screen.as_ref()?.slots.get(i).cloned().flatten()),
        carried: screen.as_ref().and_then(|s| s.carried.clone()),
    };
    let Ok(handle) = bot.get_inventory() else { return before };
    let s = slot.map(|i| i as u16);
    let carrying = before.carried.is_some();
    let pickup = |b: Button| -> Option<ClickOperation> {
        Some(match (b, s, on_panel) {
            (Button::Left, Some(_), _) => PickupClick::Left { slot: s }.into(),
            (Button::Right, Some(_), _) => PickupClick::Right { slot: s }.into(),
            (Button::Left, None, false) => PickupClick::LeftOutside.into(),
            (Button::Right, None, false) => PickupClick::RightOutside.into(),
            _ => return None,
        })
    };
    match act {
        Act::Move => {
            if let (Some((_, passed)), Some(i)) = (hand.held.as_mut(), s) {
                if !passed.contains(&i) {
                    passed.push(i);
                }
            }
        }
        Act::Click(b) => {
            hand.held = None;
            if let Some(op) = pickup(b) {
                handle.click(op);
            }
        }
        Act::ShiftClick => {
            if let Some(i) = s {
                handle.click(QuickMoveClick::Left { slot: i });
            }
        }
        Act::DoubleClick => {
            if let Some(i) = s {
                handle.click(PickupClick::Left { slot: s });
                handle.click(PickupAllClick { slot: i, reversed: false });
            }
        }
        Act::Press(b) => {
            // Pressing on a slot with nothing carried picks up at once (the game
            // acts on the press); carrying, it starts a drag that the release ends.
            if carrying {
                hand.held = Some((b, s.into_iter().collect()));
            } else {
                hand.held = None;
                if let Some(op) = pickup(b) {
                    handle.click(op);
                }
            }
        }
        Act::Release(b) => {
            if let Some((held_b, mut passed)) = hand.held.take() {
                if held_b == b {
                    if let Some(i) = s {
                        if !passed.contains(&i) {
                            passed.push(i);
                        }
                    }
                    if passed.len() > 1 {
                        let kind = if b == Button::Left { QuickCraftKind::Left } else { QuickCraftKind::Right };
                        handle.click(ClickOperation::QuickCraft(QuickCraftClick { kind: kind.clone(), status: QuickCraftStatus::Start }));
                        for i in passed {
                            handle.click(ClickOperation::QuickCraft(QuickCraftClick { kind: kind.clone(), status: QuickCraftStatus::Add { slot: i } }));
                        }
                        handle.click(ClickOperation::QuickCraft(QuickCraftClick { kind, status: QuickCraftStatus::End }));
                    } else if let Some(op) = pickup(b) {
                        handle.click(op);
                    }
                }
            }
        }
        Act::Key(n) => {
            if let Some(i) = s {
                handle.click(SwapClick { source_slot: i, target_slot: n });
            }
        }
        Act::Drop | Act::DropAll => {
            if let Some(i) = s {
                handle.click(if act == Act::Drop { ThrowClick::Single { slot: i } } else { ThrowClick::All { slot: i } });
            }
        }
        Act::Close => {
            hand.held = None;
            hand.inventory_open = false;
            handle.close();
        }
        Act::Wait => {}
    }
    before
}

fn name(s: &Option<gui::Stack>) -> String {
    let cfg = crate::config::Config::global();
    match s {
        None => "nothing".into(),
        Some(st) => {
            let n = gui::assets(&cfg.eye_assets).and_then(|g| g.item_name(&st.item)).unwrap_or(&st.item).to_string();
            if st.count == 1 { n } else { format!("{n} x{}", st.count) }
        }
    }
}

/// What the press did, as facts read back off the screen.
pub fn outcome(bot: &Client, hand: &Hand, act: Act, before: &Before) -> String {
    let Some(screen) = read(bot, hand) else { return "the screen is closed".into() };
    if act == Act::Close {
        return "the screen is still open".into();
    }
    let where_ = match before.slot {
        Some(_) => "over a slot",
        None => "not over a slot",
    };
    let now_slot = before.slot.and_then(|i| screen.slots.get(i).cloned().flatten());
    let mut facts = Vec::new();
    if now_slot != before.in_slot {
        facts.push(format!("slot: {} -> {}", name(&before.in_slot), name(&now_slot)));
    }
    if screen.carried != before.carried {
        facts.push(format!("on the mouse: {} -> {}", name(&before.carried), name(&screen.carried)));
    }
    if let Some((b, passed)) = &hand.held {
        facts.push(format!("{} button held, over {} slot(s)", if *b == Button::Left { "left" } else { "right" }, passed.len()));
    }
    if facts.is_empty() {
        format!("mouse {where_}; nothing changed")
    } else {
        format!("mouse {where_}; {}", facts.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_menu_kind_maps_to_a_registry_id_the_bundle_uses() {
        assert_eq!(menu_key(&Menu::from_kind(MenuKind::Crafting)), "minecraft:crafting");
        assert_eq!(menu_key(&Menu::from_kind(MenuKind::Generic9x3)), "minecraft:generic_9x3");
        let mut n = 0;
        for k in (0..).map_while(MenuKind::from_u32) {
            assert_eq!(menu_key(&Menu::from_kind(k)), k.to_string());
            n += 1;
        }
        assert!(n >= 20, "{n} menu kinds");
    }

    #[test]
    fn the_grid_cells_are_vision_tokens_and_reach_every_slot() {
        assert_eq!((COLS, ROWS), (24, 14));
        assert_eq!(cell_centre("x01", COLS, gui::WIDTH), Some(16.0));
        assert_eq!(cell_centre("y14", ROWS, gui::HEIGHT), Some(gui::HEIGHT as f32 - 16.0));
        assert_eq!(cell_centre("x25", COLS, gui::WIDTH), None);
        let Some(g) = gui::assets("../data/mc/eye") else { return };
        for menu in ["player", "minecraft:crafting", "minecraft:furnace", "minecraft:generic_9x6"] {
            let m = g.menu(menu).unwrap();
            let mut reached = vec![false; m.slots.len()];
            for cx in 1..=COLS {
                for cy in 1..=ROWS {
                    let x = cell_centre(&format!("x{cx:02}"), COLS, gui::WIDTH).unwrap();
                    let y = cell_centre(&format!("y{cy:02}"), ROWS, gui::HEIGHT).unwrap();
                    if let Some(i) = gui::slot_at(m, x, y) {
                        reached[i] = true;
                    }
                }
            }
            let missed: Vec<usize> = reached.iter().enumerate().filter(|(_, r)| !**r).map(|(i, _)| i).collect();
            assert!(missed.is_empty(), "{menu}: slots no cell centre lands on: {missed:?}");
        }
    }
}
