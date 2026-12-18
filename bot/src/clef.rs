//! The decision model drives the body.
//!
//! Clef (serve/clef.sh) is the driver. Every step the harness renders ONE
//! first-person picture of what Emil sees (eye.rs — the real block and entity
//! shapes, from the world the bot already holds) and hands it over with a short
//! text state (hotbar, health, his goal, his last controls); Clef picks one control from a fixed menu of player-sized, body-relative
//! options: turn the view 30° right, walk forward one block, jump and place a
//! block below, left-click, right-click, hotbar slot 3, ... Targeting is done the
//! way a player does it — by turning until the thing is under the crosshair —
//! so no option ever names an id or a coordinate.
//!
//! The LLM is not in the loop. It runs beside it (the thought lane), reads the
//! text observation, and keeps Emil's current goal in plain words; it goes
//! into Clef's context, age-stamped, and steer the choice only indirectly.
//!
//! Chat is a ping wheel (2026-10-03, Simon): Clef reads the chat, and its
//! "chat" option opens a second choice over a few message kinds (answer, greet,
//! warn, ... or cancel). The kind it picks, with the context it picked it in,
//! goes to the LLM, which writes the one line that is sent.
//!
//! Threading: controls execute on the tick thread (`tick`), the only place
//! allowed to touch the ECS for writes; the driver task hands a `Run` over
//! through `Shared::clef_run` and awaits its outcome on a oneshot.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use azalea::core::hit_result::HitResult;
use azalea::ecs::prelude::*;
use azalea::entity::inventory::Inventory;
use azalea::entity::{EntityKindComponent, LocalEntity, LookDirection, Position};
use azalea::inventory::ItemStack;
use azalea::{BlockPos, Client, Vec3, WalkDirection};
use base64::Engine;
use parking_lot::Mutex;
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::config::Config;
use crate::types::GameEvent;
use crate::episode::EpisodeLog;
use crate::types::Shared;

/// One control on the menu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Control {
    /// Yaw delta in degrees, + = right.
    Turn(f32),
    /// Pitch delta in degrees, + = down.
    Look(f32),
    Step(WalkDirection),
    Jump,
    JumpForward,
    Pillar,
    Attack,
    Use,
    Hotbar(u8),
    Sneak,
    /// Press a key down and keep it down across decisions, until `Release`.
    Hold(Key),
    Release(Key),
    Wait,
    /// Opens the chat wheel; handled by the driver, never reaches the tick.
    Chat,
    /// E: open his own inventory screen.
    OpenInventory,
    /// A button or key on an open screen, with the mouse at (x, y) frame px.
    Screen(crate::screen::Act, f32, f32),
}

/// A key that can stay held between decisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Key {
    /// W.
    Forward,
    /// The spacebar.
    Jump,
}

/// Whether the menu offers this option right now: a key can only be pressed
/// while it is up, and only let go while it is down.
fn offered(id: &str, pose: &Pose) -> bool {
    match id {
        "hold_forward" => !pose.walking,
        "release_forward" => pose.walking,
        "hold_jump" => !pose.jumping,
        "release_jump" => pose.jumping,
        _ => true,
    }
}

/// The menu: (option id, what it does, control). The id and the sentence are
/// both what Clef reads; neither teaches the game, both name a key or a click.
pub fn menu() -> Vec<(String, String, Control)> {
    let mut m: Vec<(String, String, Control)> = vec![
        // Camera: six options (2026-10-03, Simon). The 90°/180° turns, the 45°
        // tilts and look_level were a third of the menu saying nearly the same
        // thing, and an untrained Clef pooled its guesses there.
        ("turn_left_30".into(), "turn your view 30° to the left".into(), Control::Turn(-30.0)),
        ("turn_left_10".into(), "turn your view 10° to the left".into(), Control::Turn(-10.0)),
        ("turn_right_10".into(), "turn your view 10° to the right".into(), Control::Turn(10.0)),
        ("turn_right_30".into(), "turn your view 30° to the right".into(), Control::Turn(30.0)),
        ("look_up_15".into(), "tilt your view 15° up".into(), Control::Look(-15.0)),
        ("look_down_15".into(), "tilt your view 15° down".into(), Control::Look(15.0)),
        ("forward".into(), "walk forward 1 block".into(), Control::Step(WalkDirection::Forward)),
        ("back".into(), "step back 1 block".into(), Control::Step(WalkDirection::Backward)),
        ("left".into(), "step left 1 block".into(), Control::Step(WalkDirection::Left)),
        ("right".into(), "step right 1 block".into(), Control::Step(WalkDirection::Right)),
        ("jump".into(), "jump in place".into(), Control::Jump),
        ("jump_forward".into(), "jump forward 1 block".into(), Control::JumpForward),
        ("pillar_up".into(), "jump and place the held block below your feet".into(), Control::Pillar),
        (
            "attack".into(),
            "left-click what the crosshair is on: hold to break the block, or hit the creature".into(),
            Control::Attack,
        ),
        (
            "use".into(),
            "right-click: use the held item, or the block or creature under the crosshair".into(),
            Control::Use,
        ),
    ];
    for n in 1..=9u8 {
        m.push((format!("hotbar_{n}"), format!("select hotbar slot {n}"), Control::Hotbar(n - 1)));
    }
    m.push(("sneak".into(), "toggle sneaking (shift)".into(), Control::Sneak));
    m.push((
        "hold_forward".into(),
        "press W and keep it held: walk forward until you let go".into(),
        Control::Hold(Key::Forward),
    ));
    m.push(("release_forward".into(), "let go of W: stop walking forward".into(), Control::Release(Key::Forward)));
    m.push((
        "hold_jump".into(),
        "press the spacebar and keep it held: keep jumping until you let go".into(),
        Control::Hold(Key::Jump),
    ));
    m.push(("release_jump".into(), "let go of the spacebar: stop jumping".into(), Control::Release(Key::Jump)));
    m.push(("inventory".into(), "press E: open your inventory".into(), Control::OpenInventory));
    m.push(("wait".into(), "do nothing for a second".into(), Control::Wait));
    m.push(("chat".into(), "open chat to send a message".into(), Control::Chat));
    m
}

/// What the eye camera and the context need about the body, refreshed every tick.
#[derive(Clone, Default, Debug)]
pub struct Pose {
    pub feet: Option<Vec3>,
    pub yaw: f32,
    pub pitch: f32,
    pub hotbar: Vec<Option<String>>,
    pub selected: u8,
    pub sneaking: bool,
    /// W is held.
    pub walking: bool,
    /// The spacebar is held.
    pub jumping: bool,
    pub crosshair: String,
    /// The same hotbar and crosshair as the eye draws them (item ids, block position).
    pub stacks: Vec<Option<crate::gui::Stack>>,
    pub target: Option<crate::hud::Target>,
    /// Entities near enough to draw, for the eye.
    pub seen: Vec<crate::eye::Seen>,
    /// The open screen (refreshed every tick), None in the world.
    pub screen: Option<crate::gui::Screen>,
    /// Mouse, held button, inventory-open: kept between decisions.
    pub hand: crate::screen::Hand,
}

/// A control in flight on the tick thread.
pub struct Run {
    control: Control,
    started: Option<Instant>,
    start_pos: Vec3,
    start_yaw: f32,
    start_pitch: f32,
    target: Option<BlockPos>,
    held_before: Option<(String, i32)>,
    /// Highest point reached so far, blocks above the start (pillar_up).
    peak: f64,
    phase: u8,
    /// What the mouse carried and the slot under it held, before a screen press.
    screen_before: Option<crate::screen::Before>,
    done: Option<oneshot::Sender<String>>,
}

/// The menu id of a control ("turn_right_30"), for records that name what
/// the body was doing.
pub(crate) fn control_id(c: Control) -> Option<String> {
    menu().into_iter().find(|(_, _, m)| *m == c).map(|(id, _, _)| id)
}

impl Run {
    pub(crate) fn control(&self) -> Control {
        self.control
    }

    pub fn new(control: Control, done: oneshot::Sender<String>) -> Self {
        Run {
            control,
            started: None,
            start_pos: Vec3::default(),
            start_yaw: 0.0,
            start_pitch: 0.0,
            target: None,
            held_before: None,
            peak: 0.0,
            phase: 0,
            screen_before: None,
            done: Some(done),
        }
    }
}

/// "OakLog" -> "Oak Log".
fn spaced(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, c) in name.chars().enumerate() {
        if i > 0 && c.is_uppercase() {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

fn block_at(bot: &Client, pos: BlockPos) -> azalea::block::BlockState {
    bot.world()
        .ok()
        .and_then(|w| w.read().get_block_state(pos))
        .unwrap_or(azalea::block::BlockState::AIR)
}

fn block_name(bot: &Client, pos: BlockPos) -> String {
    let kind: azalea::registry::builtin::BlockKind = block_at(bot, pos).into();
    spaced(&format!("{kind:?}"))
}

fn held(bot: &Client) -> Option<(String, i32)> {
    let inv = bot.component::<Inventory>().ok()?;
    let menu = &inv.inventory_menu;
    let start = *menu.hotbar_slots_range().start();
    match menu.slot(start + inv.selected_hotbar_slot as usize) {
        Some(ItemStack::Present(d)) => Some((spaced(&format!("{:?}", d.kind)), d.count)),
        _ => None,
    }
}

/// What the crosshair is on, as a player would read it off the screen.
fn crosshair(bot: &Client) -> String {
    let Ok(hit) = bot.hit_result() else { return "nothing".into() };
    let eye = bot.position().map(|p| p + Vec3::new(0.0, 1.62, 0.0)).unwrap_or_default();
    match hit {
        HitResult::Block(r) if !r.miss => {
            format!("{} ({:.1} m)", block_name(bot, r.block_pos), r.location.distance_to(eye))
        }
        HitResult::Entity(r) => {
            let kind = bot
                .ecs
                .read()
                .get::<EntityKindComponent>(r.entity)
                .map(|k| spaced(&format!("{:?}", **k)))
                .unwrap_or_else(|| "a creature".into());
            format!("{kind} ({:.1} m)", r.location.distance_to(eye))
        }
        _ => "nothing within reach".into(),
    }
}

/// What the crosshair is on, as the debug overlay names it.
fn target(bot: &Client) -> Option<crate::hud::Target> {
    match bot.hit_result().ok()? {
        HitResult::Block(r) if !r.miss => {
            let state = block_at(bot, r.block_pos);
            let kind: azalea::registry::builtin::BlockKind = state.into();
            let block: &'static dyn azalea::block::BlockTrait = state.into();
            let mut props: Vec<(String, String)> =
                block.property_map().into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            props.sort();
            Some(crate::hud::Target::Block { id: kind.to_string(), pos: [r.block_pos.x, r.block_pos.y, r.block_pos.z], props })
        }
        HitResult::Entity(r) => {
            let id = bot.ecs.read().get::<EntityKindComponent>(r.entity).map(|k| (**k).to_string())?;
            Some(crate::hud::Target::Entity { id })
        }
        _ => None,
    }
}

/// "ZombieVillager" -> "zombie_villager": the model ids in the eye's bundle.
fn snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, c) in name.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

fn nearby_entities(bot: &Client, at: Vec3) -> Vec<crate::eye::Seen> {
    let mut ecs = bot.ecs.write();
    let mut q = ecs.query_filtered::<(&Position, &EntityKindComponent, Option<&LookDirection>), Without<LocalEntity>>();
    q.iter(&ecs)
        .filter(|(p, _, _)| p.distance_to(at) < 48.0)
        .map(|(p, k, look)| crate::eye::Seen {
            kind: snake(&format!("{:?}", **k)),
            pos: **p,
            yaw: look.map(|l| l.y_rot()).unwrap_or(0.0),
        })
        .collect()
}

/// What is in line of sight around him, for the episode log only — never part of
/// what he is shown. The nearest three of each notable block kind and every
/// creature in reach of the eye, each with its position; whoever reads the log
/// works out what was on screen from his position and facing.
fn sees(bot: &Client, pose: &Pose) -> Value {
    let (Some(feet), Ok(world)) = (pose.feet, bot.world()) else { return Value::Null };
    let world = world.read();
    let view = crate::percept::LiveWorld(&world);
    let mut per_kind: std::collections::HashMap<String, u8> = std::collections::HashMap::new();
    let mut blocks = Vec::new();
    for b in crate::percept::VisiblePass::new(&view, feet).notable(crate::percept::VIS_RADIUS) {
        let kind = format!("{:?}", b.kind);
        let n = per_kind.entry(kind.clone()).or_insert(0);
        if *n < 3 {
            *n += 1;
            blocks.push(json!([kind, [b.pos.x, b.pos.y, b.pos.z]]));
        }
    }
    let eye = crate::visibility::eye(feet);
    let creatures: Vec<Value> = pose
        .seen
        .iter()
        .filter(|e| crate::visibility::sees_entity(&world, eye, e.pos))
        .map(|e| json!([e.kind, [e.pos.x, e.pos.y, e.pos.z]]))
        .collect();
    json!({"blocks": blocks, "creatures": creatures})
}

fn hdist(a: Vec3, b: Vec3) -> f64 {
    ((a.x - b.x).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

/// The tick-thread half: refresh the pose, advance the control in flight.
pub fn tick(bot: &Client, shared: &Shared) {
    let Ok(pos) = bot.position() else { return };
    let (yaw, pitch) = bot.direction().map(|d| (d.y_rot(), d.x_rot())).unwrap_or((0.0, 0.0));
    {
        let mut p = shared.clef_pose.lock();
        p.feet = Some(pos);
        p.yaw = yaw;
        p.pitch = pitch;
        if let Ok(inv) = bot.component::<Inventory>() {
            let menu = &inv.inventory_menu;
            p.hotbar = menu
                .hotbar_slots_range()
                .map(|i| match menu.slot(i) {
                    Some(ItemStack::Present(d)) if d.count > 1 => {
                        Some(format!("{} x{}", spaced(&format!("{:?}", d.kind)), d.count))
                    }
                    Some(ItemStack::Present(d)) => Some(spaced(&format!("{:?}", d.kind))),
                    _ => None,
                })
                .collect();
            p.stacks = menu.hotbar_slots_range().map(|i| menu.slot(i).and_then(crate::screen::stack)).collect();
            p.selected = inv.selected_hotbar_slot;
        }
        p.crosshair = crosshair(bot);
        p.target = target(bot);
        p.seen = nearby_entities(bot, pos);
        let was_open = p.screen.is_some();
        let p: &mut Pose = &mut p;
        p.screen = crate::screen::read(bot, &p.hand);
        match (&mut p.screen, was_open) {
            // The game puts the mouse in the middle of a screen that opens...
            // ...and takes the keyboard: held movement keys stop moving him.
            (Some(s), false) => {
                p.hand.mouse = (crate::gui::WIDTH as f32 / 2.0, crate::gui::HEIGHT as f32 / 2.0);
                s.mouse = p.hand.mouse;
                if std::mem::take(&mut p.walking) {
                    bot.walk(WalkDirection::None);
                }
                if std::mem::take(&mut p.jumping) {
                    let _ = bot.set_jumping(false);
                }
            }
            // ...and a screen that closes lets go of whatever button was held.
            (None, true) => {
                p.hand.held = None;
                p.hand.inventory_open = false;
            }
            _ => {}
        }
    }
    let mut slot = shared.clef_run.lock();
    let Some(run) = slot.as_mut() else { return };
    if let Some(outcome) = step(bot, shared, run, pos, yaw, pitch) {
        if let Some(tx) = run.done.take() {
            let _ = tx.send(outcome);
        }
        *slot = None;
    }
}

/// Advance one control by one tick; `Some(outcome)` when it is finished. The
/// outcome is a plain fact about what the body did — never advice.
fn step(bot: &Client, shared: &Shared, run: &mut Run, pos: Vec3, yaw: f32, pitch: f32) -> Option<String> {
    let first = run.started.is_none();
    if first {
        run.started = Some(Instant::now());
        run.start_pos = pos;
        run.start_yaw = yaw;
        run.start_pitch = pitch;
        run.held_before = held(bot);
    }
    let t = run.started.unwrap().elapsed();
    // What a control that borrows W or the spacebar gives back when it ends.
    let (rest, space) = {
        let p = shared.clef_pose.lock();
        (if p.walking { WalkDirection::Forward } else { WalkDirection::None }, p.jumping)
    };
    match run.control {
        Control::Turn(_) | Control::Look(_) if first => {
            let (y, p) = match run.control {
                Control::Turn(d) => ((yaw + d).rem_euclid(360.0), pitch),
                Control::Look(d) => (yaw, (pitch + d).clamp(-90.0, 90.0)),
                _ => (yaw, pitch),
            };
            let _ = bot.set_direction(y, p);
            None
        }
        Control::Turn(_) | Control::Look(_) => {
            Some(format!("crosshair on {}", crosshair(bot)))
        }
        Control::Step(dir) => {
            if first {
                bot.walk(dir);
                return None;
            }
            let moved = hdist(pos, run.start_pos);
            if moved >= 0.85 || t > Duration::from_millis(1000) {
                bot.walk(rest);
                return Some(if moved >= 0.85 {
                    "moved 1 block".into()
                } else {
                    format!("blocked, moved {moved:.1} blocks")
                });
            }
            None
        }
        Control::Jump => {
            if first {
                let _ = bot.set_jumping(true);
                return None;
            }
            if t > Duration::from_millis(100) {
                let _ = bot.set_jumping(space);
            }
            (t > Duration::from_millis(600)).then(|| format!("jumped, now {:+.1} blocks up", pos.y - run.start_pos.y))
        }
        Control::JumpForward => {
            if first {
                bot.walk(WalkDirection::Forward);
                let _ = bot.set_jumping(true);
                return None;
            }
            if t > Duration::from_millis(150) {
                let _ = bot.set_jumping(space);
            }
            let moved = hdist(pos, run.start_pos);
            if moved >= 0.9 || t > Duration::from_millis(1000) {
                bot.walk(rest);
                return Some(format!("moved {moved:.1} blocks, {:+.1} up", pos.y - run.start_pos.y));
            }
            None
        }
        Control::Pillar => {
            // Jump straight up looking down, and place the held block into the
            // cell he just left — at the TOP of the jump. Placing the moment his
            // feet clear the cell (+1.0) loses: the server still has his last,
            // lower position, the block would overlap him, and it is refused.
            let dy = pos.y - run.start_pos.y;
            tracing::debug!("pillar phase {} t={}ms dy={dy:.3}", run.phase, t.as_millis());
            match run.phase {
                0 => {
                    let _ = bot.set_direction(yaw, 90.0);
                    let _ = bot.set_jumping(true);
                    run.phase = 1;
                    None
                }
                1 => {
                    let falling = dy < run.peak;
                    run.peak = run.peak.max(dy);
                    if dy >= 1.17 || (falling && run.peak >= 1.0) {
                        bot.start_use_item();
                        let _ = bot.set_jumping(space);
                        run.phase = 2;
                        None
                    } else if falling || t > Duration::from_millis(900) {
                        let _ = bot.set_jumping(space);
                        let _ = bot.set_direction(run.start_yaw, run.start_pitch);
                        Some(format!("jumped but rose only {:+.1} blocks; nothing placed", run.peak))
                    } else {
                        None
                    }
                }
                2 if t > Duration::from_millis(700) => {
                    let _ = bot.set_direction(run.start_yaw, run.start_pitch);
                    // Placed = the held stack shrank. A cell that merely holds
                    // something (a snow layer, grass) is not a placement.
                    let placed = match (&run.held_before, held(bot)) {
                        (Some((a, n)), Some((b, m))) if *a == b => m < *n,
                        (Some(_), None) => true,
                        _ => false,
                    };
                    Some(match (&run.held_before, placed) {
                        (Some((name, _)), true) => format!("placed {name} below you, now {dy:+.1} blocks up"),
                        _ => format!("nothing placed below you, now {dy:+.1} blocks up"),
                    })
                }
                _ => None,
            }
        }
        Control::Attack => {
            if first {
                match bot.hit_result() {
                    Ok(HitResult::Entity(r)) => {
                        bot.attack(r.entity);
                        run.phase = 1;
                    }
                    Ok(HitResult::Block(r)) if !r.miss => {
                        run.target = Some(r.block_pos);
                        bot.left_click_mine(true);
                        run.phase = 2;
                    }
                    _ => return Some("swung at nothing within reach".into()),
                }
                return None;
            }
            match run.phase {
                1 => (t > Duration::from_millis(150)).then(|| format!("hit; crosshair on {}", crosshair(bot))),
                _ => {
                    let target = run.target.unwrap();
                    let name = block_name(bot, target);
                    if block_at(bot, target).is_air() {
                        bot.left_click_mine(false);
                        return Some(format!("broke the block; crosshair on {}", crosshair(bot)));
                    }
                    let still_on = matches!(bot.hit_result(), Ok(HitResult::Block(r)) if !r.miss && r.block_pos == target);
                    if !still_on {
                        bot.left_click_mine(false);
                        return Some(format!("crosshair left the {name} before it broke"));
                    }
                    if t > Duration::from_secs(8) {
                        bot.left_click_mine(false);
                        return Some(format!("{name} still not broken after 8 s"));
                    }
                    None
                }
            }
        }
        Control::Use => {
            if first {
                bot.start_use_item();
                return None;
            }
            // The held stack changing (placed, eaten, filled) ends it at once;
            // eating holds the click until the item is consumed (~1.6 s).
            let now = held(bot);
            if now != run.held_before {
                return Some(describe_held_change(&run.held_before, &now));
            }
            (t > Duration::from_millis(1800)).then(|| format!("right-clicked; crosshair on {}", crosshair(bot)))
        }
        Control::Hotbar(n) => {
            bot.set_selected_hotbar_slot(n);
            if first {
                return None;
            }
            Some(match held(bot) {
                Some((name, c)) => format!("holding {name} x{c}"),
                None => "empty hand".into(),
            })
        }
        Control::Sneak => {
            let on = !shared.clef_pose.lock().sneaking;
            let _ = bot.set_crouching(on);
            shared.clef_pose.lock().sneaking = on;
            Some(if on { "sneaking".into() } else { "stopped sneaking".into() })
        }
        Control::Hold(Key::Forward) => {
            bot.walk(WalkDirection::Forward);
            shared.clef_pose.lock().walking = true;
            Some("holding W".into())
        }
        Control::Release(Key::Forward) => {
            bot.walk(WalkDirection::None);
            shared.clef_pose.lock().walking = false;
            Some("let go of W".into())
        }
        Control::Hold(Key::Jump) => {
            let _ = bot.set_jumping(true);
            shared.clef_pose.lock().jumping = true;
            Some("holding the spacebar".into())
        }
        Control::Release(Key::Jump) => {
            let _ = bot.set_jumping(false);
            shared.clef_pose.lock().jumping = false;
            Some("let go of the spacebar".into())
        }
        Control::Wait => (t > Duration::from_secs(1)).then(|| "waited".into()),
        Control::Chat => Some("chat is handled by the driver".into()),
        Control::OpenInventory => {
            shared.clef_pose.lock().hand.inventory_open = true;
            Some("opened your inventory".into())
        }
        Control::Screen(act, x, y) => {
            if first {
                let mut pose = shared.clef_pose.lock();
                run.screen_before = Some(crate::screen::press(bot, &mut pose.hand, act, x, y));
                return None;
            }
            // One tick for the click to land; a wait holds the second.
            if act == crate::screen::Act::Wait && t < Duration::from_secs(1) {
                return None;
            }
            let hand = shared.clef_pose.lock().hand.clone();
            Some(crate::screen::outcome(bot, &hand, act, run.screen_before.as_ref()?))
        }
    }
}

fn describe_held_change(before: &Option<(String, i32)>, now: &Option<(String, i32)>) -> String {
    match (before, now) {
        (Some((a, n)), Some((b, m))) if a == b => format!("{a}: {n} -> {m}"),
        (Some((a, _)), None) => format!("used up the {a}"),
        (_, Some((b, m))) => format!("now holding {b} x{m}"),
        (None, None) => "nothing changed".into(),
    }
}

// ---------------------------------------------------------------------------
// The driver task
// ---------------------------------------------------------------------------

const CONTROL_QUESTION: &str = "Which control does Emil press next?";
const WHEEL_QUESTION: &str = "Which message does Emil send?";
/// The chat wheel: (option id, what the message is). The LLM writes the words.
const WHEEL: &[(&str, &str)] = &[
    ("answer", "answer what was just said"),
    ("greet", "greet someone"),
    ("ask_help", "ask for help"),
    ("warn", "warn about danger"),
    ("ask_item", "ask for an item"),
    ("thanks", "say thanks"),
    ("where", "say where you are or what you are doing"),
    ("cancel", "close chat without sending"),
];
const SKILL_QUESTION: &str = "Which of Emil's skills fits this moment?";
const SCREEN_QUESTION: &str = "Which mouse button or key does Emil press next, with the mouse where he puts it?";
const MOUSE_X_QUESTION: &str = "Where across the screen does Emil put the mouse?";
const MOUSE_Y_QUESTION: &str = "Where down the screen does Emil put the mouse?";
/// Hand-written markdown, one skill per file (`name` + `description` front
/// matter, then the body). Not his memories: we write these, he only reads them.
const SKILLS_DIR: &str = "../data/skills";
/// Frames kept per episode (~60 KB each); older ones are deleted as new ones land.
const FRAMES_KEPT: u64 = 3000;

/// `ep-…-Emil.jsonl` -> `ep-…-Emil.frames/`: the exact pictures Clef was shown,
/// one PNG per decision, named by the step in the episode's `clef` rows.
fn frames_dir(episode: &std::path::Path) -> std::path::PathBuf {
    let dir = episode.with_extension("frames");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn save_frame(dir: &std::path::Path, name: &str, png: &[u8]) {
    let _ = std::fs::write(dir.join(format!("{name}.png")), png);
}

fn prune_frames(dir: &std::path::Path, step: u64) {
    if step > FRAMES_KEPT {
        let old = step - FRAMES_KEPT;
        let _ = std::fs::remove_file(dir.join(format!("{old:06}.png")));
    }
}

/// Dedicated background thread for writing/pruning frame PNGs off the step critical path.
fn spawn_frame_writer(dir: std::path::PathBuf) -> std::sync::mpsc::SyncSender<(String, u64, Vec<u8>)> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<(String, u64, Vec<u8>)>(16);
    let _ = std::thread::Builder::new()
        .name("clef-frame-writer".into())
        .spawn(move || {
            while let Ok((name, step, png)) = rx.recv() {
                save_frame(&dir, &name, &png);
                prune_frames(&dir, step);
            }
        });
    tx
}

struct Ctx {
    /// The LLM's current goal and when it was set (kept until the LLM changes it).
    goal: Mutex<Option<(Instant, String)>>,
    recent: Mutex<VecDeque<String>>,
    heard: Mutex<VecDeque<(Instant, String)>>,
    events: Mutex<VecDeque<(Instant, String)>>,
    /// The skill Clef picked last step: (name, body). Shown until another wins.
    skill: Mutex<Option<(String, String)>>,
    /// His last pictures, oldest first, each with what he then did; sent to
    /// Clef before the current one (2026-10-03, Simon).
    past: Mutex<VecDeque<Past>>,
    /// The block he is to reach, shown as exact coordinates (2026-10-03, Simon).
    /// Set by the navigation drill for now; nothing sets it on the real server yet.
    target: Mutex<Option<[i32; 3]>>,
}

/// One earlier picture: base64 image, its frame name, when, and the control
/// he pressed on it with its outcome.
struct Past {
    b64: String,
    frame: String,
    at: Instant,
    did: String,
}

/// How many earlier pictures go with the current one (Clef serves 3 images).
const PAST_PICTURES: usize = 2;

/// One skill file: (name, description, body).
type Skill = (String, String, String);

/// Every `*.md` in `dir`, sorted by name. A file without front matter is
/// named after its stem and described by its first line.
fn load_skills(dir: &str) -> Vec<Skill> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) != Some("md") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("skill").to_string();
        out.push(parse_skill(&stem, &text));
    }
    out.sort();
    out
}

fn parse_skill(stem: &str, text: &str) -> Skill {
    let (mut name, mut desc, mut body) = (stem.to_string(), String::new(), text.trim().to_string());
    if let Some(rest) = text.strip_prefix("---\n") {
        if let Some((head, tail)) = rest.split_once("\n---\n") {
            for line in head.lines() {
                match line.split_once(':') {
                    Some(("name", v)) => name = v.trim().to_string(),
                    Some(("description", v)) => desc = v.trim().to_string(),
                    _ => {}
                }
            }
            body = tail.trim().to_string();
        }
    }
    if desc.is_empty() {
        desc = body.lines().next().unwrap_or("").to_string();
    }
    (name, desc, body)
}

fn ago(t: Instant) -> String {
    let s = t.elapsed().as_secs();
    if s < 60 { format!("{s}s ago") } else { format!("{}m ago", s / 60) }
}

fn push_cap<T>(q: &mut VecDeque<T>, v: T, cap: usize) {
    q.push_back(v);
    while q.len() > cap {
        q.pop_front();
    }
}

/// The text half of Clef's state; the image is the other half. What the screen
/// itself shows — health, food, hotbar, position, facing, what the crosshair is
/// on — is in the picture (hud.rs), not here.
fn context_text(ctx: &Ctx, pose: &Pose) -> String {
    let past = ctx.past.lock();
    let mut s = String::from(if past.is_empty() {
        "You are Emil, a player in Minecraft survival. The image is your screen right now.\n"
    } else {
        "You are Emil, a player in Minecraft survival. The pictures are your screen, oldest first; the last one is your screen right now.\n"
    });
    if let Some((name, body)) = ctx.skill.lock().as_ref() {
        s.push_str(&format!("Your skill \"{name}\":\n{body}\n"));
    }
    if let Some((t, g)) = ctx.goal.lock().as_ref() {
        s.push_str(&format!("Your goal (set {}): {g}\n", ago(*t)));
    }
    // Where he is and where he is to go, as the game's own numbers.
    if let Some(f) = pose.feet {
        let [x, y, z] = block_of(f);
        s.push_str(&format!(
            "You are at ({x}, {y}, {z}), facing {} ({:.0} / {:.0}).\n",
            crate::hud::facing(pose.yaw).0,
            crate::hud::wrap(pose.yaw),
            pose.pitch
        ));
    }
    if let Some([x, y, z]) = *ctx.target.lock() {
        s.push_str(&format!("Target: ({x}, {y}, {z})\n"));
    }
    if !past.is_empty() {
        s.push_str("Pictures:\n");
        for (i, p) in past.iter().enumerate() {
            s.push_str(&format!("- Picture {} ({}): then you pressed {}\n", i + 1, ago(p.at), p.did));
        }
        s.push_str(&format!("- Picture {}: now\n", past.len() + 1));
    }
    drop(past);
    let heard = ctx.heard.lock();
    if !heard.is_empty() {
        s.push_str("Chat:\n");
        for (t, x) in heard.iter() {
            s.push_str(&format!("- ({}) {x}\n", ago(*t)));
        }
    }
    drop(heard);
    let ev = ctx.events.lock();
    if !ev.is_empty() {
        s.push_str("What happened:\n");
        for (t, x) in ev.iter() {
            s.push_str(&format!("- ({}) {x}\n", ago(*t)));
        }
    }
    let recent = ctx.recent.lock();
    if !recent.is_empty() {
        s.push_str("Your last controls, oldest first:\n");
        for x in recent.iter() {
            s.push_str(&format!("- {x}\n"));
        }
    }
    if let Some(sc) = &pose.screen {
        s.push_str(&format!("Open screen: {}\n", sc.title.as_deref().unwrap_or("Inventory")));
    }
    s
}

/// "Plains" or "the_nether" -> "minecraft:plains", "minecraft:the_nether".
fn registry_id(name: &str) -> String {
    if name.contains(':') { name.to_string() } else { format!("minecraft:{}", snake(name)) }
}

/// What the picture's HUD showed, in words — for the episode log only (evals
/// read it; Clef reads the picture).
fn hud_facts(pose: &Pose, shared: &Shared) -> String {
    let (health, hunger, air, biome) = {
        let s = shared.snapshot.lock();
        (s.health, s.hunger, s.air, s.biome.clone())
    };
    let place = format!(
        "Biome: {}\n{}",
        biome.as_deref().map(registry_id).unwrap_or_else(|| "?".into()),
        shared.clock_now().map(|c| crate::hud::day_and_time(c) + "\n").unwrap_or_default()
    );
    let slots: Vec<String> = pose
        .hotbar
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let item = s.clone().unwrap_or_else(|| "empty".into());
            if i as u8 == pose.selected { format!("[{} {item}]", i + 1) } else { format!("{} {item}", i + 1) }
        })
        .collect();
    let air = match air {
        Some(a) if a < 300 => format!(", air {}/10", (a.max(0) as f32 / 30.0).round()),
        _ => String::new(),
    };
    format!(
        "Crosshair: {}\nHealth {:.0}/20, food {hunger}/20{air}\nHotbar (selected in brackets): {}\n{place}",
        pose.crosshair,
        health,
        slots.join(", ")
    )
}

/// Render what he sees right now (eye.rs) as PNG, off the async workers.
async fn see(bot: &Client, pose: &Pose, shared: &Shared, ctx: &Ctx) -> eyre::Result<Vec<u8>> {
    let cfg = Config::global();
    let feet = pose.feet.ok_or_else(|| eyre::eyre!("no position yet"))?;
    let assets = crate::eye::assets(&cfg.eye_assets).ok_or_else(|| eyre::eyre!("no eye assets"))?;
    let gui = crate::gui::assets(&cfg.eye_assets).ok_or_else(|| eyre::eyre!("no gui assets"))?;
    let world = bot.world().map_err(|e| eyre::eyre!("no world: {e:?}"))?;
    let eye_h = if pose.sneaking { 1.27 } else { 1.62 };
    let view = crate::eye::View {
        eye: feet + Vec3::new(0.0, eye_h, 0.0),
        yaw: pose.yaw,
        pitch: pose.pitch,
        day_time: shared.snapshot.lock().day_time,
        entities: pose.seen.clone(),
    };
    let screen = pose.screen.clone();
    let hud = {
        let s = shared.snapshot.lock();
        crate::hud::Hud {
            health: s.health,
            food: s.hunger,
            air: s.air,
            hotbar: pose.stacks.clone(),
            selected: pose.selected,
            feet,
            yaw: pose.yaw,
            pitch: pose.pitch,
            target: pose.target.clone(),
            biome: s.biome.as_deref().map(registry_id),
            dimension: s.dimension.as_deref().map(registry_id),
            clock: shared.clock_now(),
            chat: ctx.heard.lock().iter().map(|(t, x)| (t.elapsed().as_secs_f32(), x.clone())).collect(),
        }
    };
    tokio::task::spawn_blocking(move || {
        // Grab only the ~49 chunk Arcs around the eye, then drop world.read() immediately
        // so the tick thread is never blocked during raycasting.
        let grid = {
            let w = world.read();
            crate::eye::ChunkGrid::snapshot(&w.chunks, view.eye)
        };
        let rgb = grid.render(assets, &view);
        crate::eye::png(&crate::gui::render(gui, &rgb, &hud, screen.as_ref()), crate::gui::WIDTH, crate::gui::HEIGHT)
    })
    .await
    .map_err(|e| eyre::eyre!("render task: {e}"))
}

/// One Clef choice: returns (chosen id, probabilities, latency ms, skill
/// answer). With `skills` non-empty the same pass also answers which skill fits
/// the moment — (name, probabilities) — at no extra round trip.
async fn choose(
    http: &reqwest::Client,
    url: &str,
    state: &str,
    images: &[String],
    instructions: &str,
    criteria: &serde_json::Map<String, Value>,
    skills: &serde_json::Map<String, Value>,
) -> eyre::Result<(String, Value, f64, Option<(String, Value)>)> {
    let mut questions = json!({"pick": {"type": "choice", "instructions": instructions, "criteria": criteria}});
    if !skills.is_empty() {
        questions["skill"] = json!({"type": "choice", "instructions": SKILL_QUESTION, "criteria": skills});
    }
    let (r, ms) = ask(http, url, state, images, questions).await?;
    let a = &r["pick"];
    let choice = a["choice"].as_str().ok_or_else(|| eyre::eyre!("clef: {r}"))?.to_string();
    let skill = r["skill"]["choice"].as_str().map(|c| (c.to_string(), r["skill"]["probabilities"].clone()));
    Ok((choice, a["probabilities"].clone(), ms, skill))
}

/// One Clef pass over any questions: (answers, latency ms).
async fn ask(http: &reqwest::Client, url: &str, state: &str, images: &[String], questions: Value) -> eyre::Result<(Value, f64)> {
    let body = json!({
        "model": "clef",
        "state": state,
        "images": images,
        "questions": questions,
    });
    let r: Value = http
        .post(format!("{url}/v1/systemone"))
        .json(&body)
        .timeout(Duration::from_secs(30))
        .send()
        .await?
        .json()
        .await?;
    if !r["answers"].is_object() {
        eyre::bail!("clef: {r}");
    }
    Ok((r["answers"].clone(), r["latency_ms"].as_f64().unwrap_or(0.0)))
}

/// One decision on an open screen: which button or key, and where the mouse
/// goes — three answers from one pass, plus the skill. Returns (choice id,
/// probabilities, latency, skill, control, pointer record for the log).
async fn choose_on_screen(
    http: &reqwest::Client,
    url: &str,
    state: &str,
    images: &[String],
    options: &[(String, String, crate::screen::Act)],
    skills: &serde_json::Map<String, Value>,
) -> eyre::Result<(String, Value, f64, Option<(String, Value)>, Control, Value)> {
    use crate::screen::{COLS, ROWS, cell_centre, x_options, y_options};
    let criteria: serde_json::Map<String, Value> =
        options.iter().map(|(id, d, _)| (id.clone(), Value::String(d.clone()))).collect();
    let mut questions = json!({
        "pick": {"type": "choice", "instructions": SCREEN_QUESTION, "criteria": criteria},
        "x": {"type": "choice", "instructions": MOUSE_X_QUESTION, "criteria": x_options()},
        "y": {"type": "choice", "instructions": MOUSE_Y_QUESTION, "criteria": y_options()},
    });
    if !skills.is_empty() {
        questions["skill"] = json!({"type": "choice", "instructions": SKILL_QUESTION, "criteria": skills});
    }
    let (r, ms) = ask(http, url, state, images, questions).await?;
    let pick = |q: &str| r[q]["choice"].as_str().map(String::from).ok_or_else(|| eyre::eyre!("clef: {r}"));
    let (choice, xs, ys) = (pick("pick")?, pick("x")?, pick("y")?);
    let act = options.iter().find(|(id, _, _)| *id == choice).map(|(_, _, a)| *a).unwrap_or(crate::screen::Act::Wait);
    let x = cell_centre(&xs, COLS, crate::gui::WIDTH).unwrap_or(0.0);
    let y = cell_centre(&ys, ROWS, crate::gui::HEIGHT).unwrap_or(0.0);
    let skill = r["skill"]["choice"].as_str().map(|c| (c.to_string(), r["skill"]["probabilities"].clone()));
    let pointer = json!({"mouse": [x, y], "x": xs, "y": ys, "x_top": top(&r["x"]["probabilities"], 3), "y_top": top(&r["y"]["probabilities"], 3)});
    Ok((choice, r["pick"]["probabilities"].clone(), ms, skill, Control::Screen(act, x, y), pointer))
}

fn top(probs: &Value, n: usize) -> Value {
    let mut v: Vec<(String, f64)> = probs
        .as_object()
        .map(|o| o.iter().map(|(k, p)| (k.clone(), p.as_f64().unwrap_or(0.0))).collect())
        .unwrap_or_default();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    json!(v.into_iter().take(n).collect::<Vec<_>>())
}

pub async fn run(bot: Client, shared: Shared, log: Arc<EpisodeLog>) {
    let cfg = Config::global();
    let http = reqwest::Client::builder()
        .tcp_nodelay(true)
        .pool_max_idle_per_host(4)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let ctx = Arc::new(Ctx {
        goal: Mutex::new(None),
        recent: Mutex::new(VecDeque::new()),
        heard: Mutex::new(VecDeque::new()),
        events: Mutex::new(VecDeque::new()),
        skill: Mutex::new(None),
        past: Mutex::new(VecDeque::new()),
        target: Mutex::new(None),
    });
    // A navigation drill has one fixed goal and no thinking beside it.
    if cfg.nav_drill.is_some() {
        *ctx.goal.lock() = Some((Instant::now(), "Walk to the target.".into()));
    } else if let Some(goal) = &cfg.drill_goal {
        // A drill names his purpose; nothing rewrites it while the drill runs.
        *ctx.goal.lock() = Some((Instant::now(), goal.clone()));
    } else {
        tokio::spawn(thought_lane(http.clone(), shared.clone(), ctx.clone(), log.clone()));
    }
    let mut nav = NavDrill { steps: 0, rng: now_nanos() | 1 };
    let menu = menu();
    let criteria: serde_json::Map<String, Value> =
        menu.iter().map(|(id, desc, _)| (id.clone(), Value::String(desc.clone()))).collect();
    tracing::info!("clef driver: {} options, eye assets {}, clef {}", menu.len(), cfg.eye_assets, cfg.clef_url);
    // The menu is logged once, whole. A step is sent the options `offered`
    // leaves in — the hold or the let-go of each key, never both — and its
    // "probs" keys are exactly the options it was sent.
    log.row("clef_menu", json!({"instructions": CONTROL_QUESTION, "criteria": criteria}));
    let skills = load_skills(SKILLS_DIR);
    let skill_criteria: serde_json::Map<String, Value> =
        skills.iter().map(|(n, d, _)| (n.clone(), Value::String(d.clone()))).collect();
    tracing::info!("clef driver: {} skills from {SKILLS_DIR}", skills.len());
    // Like the menu, the skills are read once per episode and logged exactly as loaded.
    log.row("clef_skills", json!({"instructions": SKILL_QUESTION, "skills": skills}));
    let screen_options = crate::screen::options();
    log.row(
        "clef_screen_menu",
        json!({
            "instructions": SCREEN_QUESTION,
            "criteria": screen_options.iter().map(|(id, d, _)| (id.clone(), json!(d))).collect::<serde_json::Map<_, _>>(),
            "x": {"instructions": MOUSE_X_QUESTION, "criteria": crate::screen::x_options()},
            "y": {"instructions": MOUSE_Y_QUESTION, "criteria": crate::screen::y_options()},
        }),
    );
    let frames = frames_dir(&log.path);
    let frame_writer = spawn_frame_writer(frames);
    let mut step_n: u64 = 0;
    loop {
        drain_world(&shared, &ctx, &log);
        let pose = shared.clef_pose.lock().clone();
        if pose.feet.is_none() {
            tokio::time::sleep(Duration::from_millis(250)).await;
            continue;
        }
        if let (Some((lo, hi)), Some(feet)) = (cfg.nav_drill, pose.feet) {
            nav_drill(&bot, &ctx, &log, feet, lo, hi, &mut nav);
        }
        let t0 = Instant::now();
        let jpeg = match see(&bot, &pose, &shared, &ctx).await {
            Ok(j) => j,
            Err(e) => {
                tracing::warn!("clef driver: eye failed: {e}");
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
        };
        let snap_ms = t0.elapsed().as_millis();
        let state = context_text(&ctx, &pose);
        let hud = hud_facts(&pose, &shared);
        // His last pictures, oldest first, then the one he sees now.
        let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg);
        let (mut images, past_frames): (Vec<String>, Vec<String>) =
            ctx.past.lock().iter().map(|p| (p.b64.clone(), p.frame.clone())).unzip();
        images.push(b64.clone());
        let decided = if pose.screen.is_some() {
            choose_on_screen(&http, &cfg.clef_url, &state, &images, &screen_options, &skill_criteria)
                .await
                .map(|(c, p, ms, sk, control, pointer)| (c, p, ms, sk, control, Some(pointer)))
        } else {
            let mut criteria = criteria.clone();
            criteria.retain(|id, _| offered(id, &pose));
            choose(&http, &cfg.clef_url, &state, &images, CONTROL_QUESTION, &criteria, &skill_criteria).await.map(
                |(c, p, ms, sk)| {
                    let control = menu.iter().find(|(id, _, _)| *id == c).map(|(_, _, m)| *m).unwrap_or(Control::Wait);
                    (c, p, ms, sk, control, None)
                },
            )
        };
        let (choice, probs, clef_ms, skill, control, pointer) = match decided {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("clef driver: clef failed: {e}");
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
        };
        step_n += 1;
        let frame = format!("{step_n:06}");
        let _ = frame_writer.try_send((frame.clone(), step_n, jpeg));
        // The skill this pass picked is what he knows from the next state on.
        let skill_top = skill.as_ref().map(|(_, p)| top(p, 3));
        if let Some((name, _)) = &skill {
            *ctx.skill.lock() = skills.iter().find(|(n, _, _)| n == name).map(|(n, _, b)| (n.clone(), b.clone()));
        }
        let outcome = if control == Control::Chat {
            chat_wheel(&bot, &http, &shared, &ctx, &log, &state, &images, step_n).await
        } else {
            let (tx, rx) = oneshot::channel();
            *shared.clef_run.lock() = Some(Run::new(control, tx));
            match tokio::time::timeout(Duration::from_secs(12), rx).await {
                Ok(Ok(o)) => o,
                _ => {
                    shared.clef_run.lock().take();
                    "the body did not finish".into()
                }
            }
        };
        log.row(
            "clef",
            json!({
                "step": step_n, "choice": choice, "top": top(&probs, 5), "probs": probs,
                "skill": skill.as_ref().map(|(n, _)| n), "skill_top": skill_top,
                "screen": pose.screen.as_ref().map(|s| &s.menu), "pointer": pointer,
                "outcome": outcome, "state": state, "hud": hud, "frame": frame, "past_frames": past_frames,
                "pos": pose.feet.map(|f| [f.x, f.y, f.z]), "yaw": pose.yaw, "pitch": pose.pitch,
                "target": *ctx.target.lock(),
                "sees": sees(&bot, &pose),
                "snap_ms": snap_ms, "clef_ms": clef_ms,
                "step_ms": t0.elapsed().as_millis(),
            }),
        );
        tracing::info!("clef #{step_n}: {choice} -> {outcome} (snap {snap_ms} ms, clef {clef_ms:.0} ms)");
        let at = match control {
            Control::Screen(_, x, y) => format!(
                " at {:.0}% across, {:.0}% down",
                x / crate::gui::WIDTH as f32 * 100.0,
                y / crate::gui::HEIGHT as f32 * 100.0
            ),
            _ => String::new(),
        };
        push_cap(&mut ctx.recent.lock(), format!("{choice}{at} -> {outcome}"), 8);
        let did = format!("{choice}{at} -> {outcome}");
        push_cap(&mut ctx.past.lock(), Past { b64, frame, at: t0, did }, PAST_PICTURES);
    }
}

/// The navigation drill's own state: steps spent on the current target, and its dice.
struct NavDrill {
    steps: u32,
    rng: u64,
}

/// Steps he gets per target before the drill moves on.
const NAV_STEP_BUDGET: u32 = 30;

fn now_nanos() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
}

fn block_of(p: Vec3) -> [i32; 3] {
    [p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32]
}

/// The navigation drill (`EMIL_NAV_DRILL`): keep a target `lo..=hi` blocks from
/// where he stands, on his level, somewhere he can stand. A new one when he is
/// on it or his steps are used up; each change is a `nav_target` row.
fn nav_drill(bot: &Client, ctx: &Ctx, log: &EpisodeLog, feet: Vec3, lo: u32, hi: u32, d: &mut NavDrill) {
    let here = block_of(feet);
    let cur = *ctx.target.lock();
    let why = match cur {
        None => "first",
        Some(t) if t[0] == here[0] && t[2] == here[2] && (t[1] - here[1]).abs() <= 1 => "reached",
        Some(_) if d.steps >= NAV_STEP_BUDGET => "timeout",
        Some(_) => {
            d.steps += 1;
            return;
        }
    };
    let mut roll = |n: i32| {
        d.rng ^= d.rng << 13;
        d.rng ^= d.rng >> 7;
        d.rng ^= d.rng << 17;
        (d.rng % (2 * n as u64 + 1)) as i32 - n
    };
    let air = |x: i32, y: i32, z: i32| block_at(bot, BlockPos::new(x, y, z)).is_air();
    let mut next = None;
    for _ in 0..200 {
        let (dx, dz) = (roll(hi as i32), roll(hi as i32));
        let dist = ((dx * dx + dz * dz) as f32).sqrt();
        let t = [here[0] + dx, here[1], here[2] + dz];
        if dist >= lo as f32 && dist <= hi as f32 && air(t[0], t[1], t[2]) && air(t[0], t[1] + 1, t[2]) && !air(t[0], t[1] - 1, t[2]) {
            next = Some(t);
            break;
        }
    }
    let spent = d.steps;
    d.steps = 0;
    log.row("nav_target", json!({"why": why, "steps": spent, "was": cur, "at": here, "target": next}));
    if why == "reached" {
        push_cap(&mut ctx.events.lock(), (Instant::now(), "you reached the target".to_string()), 4);
    }
    *ctx.target.lock() = next;
}

/// A driver that ended leaves a bot logged in and doing nothing; this exit
/// code tells run/live.sh to restart it.
pub const DRIVER_DEAD_EXIT_CODE: i32 = 43;

fn fmt_pos(pos: &Option<Vec3>) -> String {
    match pos {
        Some(p) => format!(" at ({:.0}, {:.0}, {:.0})", p.x, p.y, p.z),
        None => String::new(),
    }
}

/// An event as one line of Clef's "What happened" context.
fn describe(ev: &GameEvent) -> String {
    match ev {
        GameEvent::Spawned => "you spawned into the world".into(),
        // Already labeled by `main::label_system_line` — verbatim.
        GameEvent::Server { line } => line.clone(),
        GameEvent::Damaged { health } => format!("you took damage, health now {health:.1}"),
        GameEvent::Died { cause, pos, .. } => match cause {
            Some(c) => format!("you died: {c}{}", fmt_pos(pos)),
            None => format!("you died{}", fmt_pos(pos)),
        },
        GameEvent::Respawned { pos } => format!("you respawned{}", fmt_pos(pos)),
        GameEvent::LostSight { what, dir, dist } => {
            format!("lost sight of {what} — slipped behind cover {dir}{dist}")
        }
        // Onset-tense: by the time the line is read the mob has moved.
        GameEvent::Threat { what, dir, dist } => {
            format!("the {what} {dir}{dist} started closing in on you")
        }
    }
}

/// Deaths and respawns are kept by the harness: the episode row, the death
/// site the observation points at, and the durable death ledger.
fn log_life_event(log: &EpisodeLog, shared: &Shared, ev: &GameEvent) {
    match ev {
        GameEvent::Died { cause, pos, doing } => {
            log.event("died", &describe(ev));
            if let Some(p) = pos {
                shared.set_death_site(*p, cause.clone());
            }
            shared.note_death_record(*pos, cause.clone(), doing.clone());
        }
        GameEvent::Respawned { .. } => log.event("respawned", &describe(ev)),
        _ => {}
    }
}

/// Events accumulate in Shared and flow into Clef's context; chat flows to the thought lane.
fn drain_world(shared: &Shared, ctx: &Ctx, log: &EpisodeLog) {
    for ev in shared.drain_events() {
        log_life_event(log, shared, &ev);
        let line = describe(&ev);
        if !line.is_empty() {
            push_cap(&mut ctx.events.lock(), (Instant::now(), line), 4);
        }
    }
    let msgs: Vec<_> = shared.chat_inbox.lock().drain(..).collect();
    for m in msgs {
        push_cap(&mut ctx.heard.lock(), (Instant::now(), m.line), 5);
    }
}

/// The chat wheel: a second Clef pass over the same picture picks the kind of
/// message; the LLM writes it from that kind and the same context.
#[allow(clippy::too_many_arguments)]
async fn chat_wheel(
    bot: &Client,
    http: &reqwest::Client,
    shared: &Shared,
    ctx: &Ctx,
    log: &EpisodeLog,
    state: &str,
    images: &[String],
    step: u64,
) -> String {
    let cfg = Config::global();
    let criteria: serde_json::Map<String, Value> =
        WHEEL.iter().map(|(id, d)| (id.to_string(), Value::String(d.to_string()))).collect();
    let Ok((pick, probs, _, _)) =
        choose(http, &cfg.clef_url, state, images, WHEEL_QUESTION, &criteria, &serde_json::Map::new()).await
    else {
        return "chat closed: no decision".into();
    };
    log.row("clef_wheel", json!({"step": step, "pick": pick, "top": top(&probs, 5), "probs": probs}));
    let Some((_, kind)) = WHEEL.iter().find(|(id, _)| *id == pick).filter(|(id, _)| *id != "cancel") else {
        return "closed chat without sending".into();
    };
    let system = "You are playing Minecraft survival as Emil. Write the one chat message Emil sends now. \
        Reply with the message only.";
    let user = format!("{}\n\nMessage: {kind}", llm_context(shared, ctx));
    let msg = match llm(http, &system, &user, 60, None).await {
        Ok(t) => t,
        Err(e) => {
            tracing::warn!("chat wheel: {e}");
            return "chat closed: no words".into();
        }
    };
    let msg: String = msg.lines().next().unwrap_or("").trim().trim_matches('"').chars().take(256).collect();
    // A leading slash would run a server command, not say anything.
    if msg.is_empty() || msg.starts_with('/') {
        log.row("said", json!({"step": step, "pick": pick, "text": msg, "sent": false}));
        return "closed chat without sending".into();
    }
    bot.chat(&msg);
    log.row("said", json!({"step": step, "pick": pick, "text": msg}));
    push_cap(&mut ctx.heard.lock(), (Instant::now(), format!("<{}> {msg}", cfg.mc_username)), 5);
    format!("said \"{msg}\"")
}

/// What the LLM is shown: the text observation, the chat, his current goal.
fn llm_context(shared: &Shared, ctx: &Ctx) -> String {
    let mut obs = crate::observe::observation(shared);
    // Chat comes from the transcript below (the driver drains the inbox).
    if let Some(o) = obs.as_object_mut() {
        o.remove("chat");
    }
    let chat: Vec<String> = ctx.heard.lock().iter().map(|(t, x)| format!("({}) {x}", ago(*t))).collect();
    let goal = match ctx.goal.lock().as_ref() {
        Some((t, g)) => format!("{g} (set {})", ago(*t)),
        None => "(none yet)".to_string(),
    };
    format!(
        "What you know:\n{obs}\n\nChat, oldest first:\n{}\n\nYour current goal: {goal}",
        if chat.is_empty() { "(nothing said)".to_string() } else { chat.join("\n") },
    )
}

/// One completion from the LLM (no thinking); the message content, trimmed.
async fn llm(http: &reqwest::Client, system: &str, user: &str, max_tokens: u32, format: Option<&Value>) -> eyre::Result<String> {
    let cfg = Config::global();
    let mut body = json!({
        "model": cfg.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.8,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if let Some(f) = format {
        body["response_format"] = f.clone();
    }
    let mut req = http.post(format!("{}/chat/completions", cfg.llm_base_url.trim_end_matches('/'))).json(&body);
    if !cfg.llm_api_key.is_empty() {
        req = req.bearer_auth(&cfg.llm_api_key);
    }
    let v: Value = req.timeout(Duration::from_secs(60)).send().await?.json().await?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(|t| t.trim().to_string())
        .ok_or_else(|| eyre::eyre!("llm: {v}"))
}

/// The LLM beside the loop: reads the text observation and the chat and keeps
/// Emil's current goal. It never picks a control and never names an id, a
/// coordinate or a control — the goal reaches Clef only as context. It cannot
/// see (no panorama) and is not shown what the body just did (2026-10-03,
/// Simon): it holds intent, it does not narrate. Chat is the wheel's.
async fn thought_lane(http: reqwest::Client, shared: Shared, ctx: Arc<Ctx>, log: Arc<EpisodeLog>) {
    let system = "You are playing Minecraft survival as Emil. It is a game: death only means respawning. \
        Your aim is to beat the Ender Dragon. Set the next intermediate goal on the way there and keep \
        it until it is done or no longer makes sense.";
    let format = json!({
        "type": "json_schema",
        "json_schema": {"name": "player", "schema": {
            "type": "object",
            "properties": {"goal": {"type": "string"}},
            "required": ["goal"],
        }},
    });
    loop {
        let user = llm_context(&shared, &ctx);
        match llm(&http, system, &user, 120, Some(&format)).await {
            Ok(c) => {
                let goal = serde_json::from_str::<Value>(&c)
                    .ok()
                    .and_then(|v| v["goal"].as_str().map(|g| g.trim().to_string()))
                    .unwrap_or_default();
                if goal.is_empty() {
                    tracing::warn!("thought lane: unusable answer: {c}");
                } else {
                    let mut g = ctx.goal.lock();
                    let changed = g.as_ref().is_none_or(|(_, old)| *old != goal);
                    log.row("thought", json!({"text": goal, "changed": changed}));
                    if changed {
                        *g = Some((Instant::now(), goal));
                    }
                }
            }
            Err(e) => tracing::warn!("thought lane: {e}"),
        }
        tokio::time::sleep(Duration::from_secs(8)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_offered_as_a_press_while_up_and_a_let_go_while_down() {
        let ids = |pose: &Pose| -> Vec<String> {
            menu().into_iter().map(|(id, _, _)| id).filter(|id| offered(id, pose)).collect()
        };
        let up = ids(&Pose::default());
        assert!(up.contains(&"hold_forward".to_string()) && up.contains(&"hold_jump".to_string()));
        assert!(!up.iter().any(|id| id.starts_with("release_")));
        let down = ids(&Pose { walking: true, jumping: true, ..Pose::default() });
        assert!(down.contains(&"release_forward".to_string()) && down.contains(&"release_jump".to_string()));
        assert!(!down.iter().any(|id| id.starts_with("hold_")));
        assert_eq!(up.len(), down.len());
    }

    #[test]
    fn a_skill_file_splits_into_name_description_and_body() {
        let (n, d, b) = parse_skill("x", "---\nname: goal\ndescription: what to do next\n---\nStay alive.\n");
        assert_eq!((n.as_str(), d.as_str(), b.as_str()), ("goal", "what to do next", "Stay alive."));
        let (n, d, b) = parse_skill("night", "Find shelter.\nThen sleep.");
        assert_eq!((n.as_str(), d.as_str(), b.as_str()), ("night", "Find shelter.", "Find shelter.\nThen sleep."));
    }

    #[test]
    fn the_shipped_skills_all_load_with_a_description() {
        let skills = load_skills(SKILLS_DIR);
        assert!(skills.len() >= 3, "{skills:?}");
        for (n, d, b) in &skills {
            assert!(!d.is_empty() && !b.is_empty() && !b.starts_with("---"), "{n}");
        }
    }
}
