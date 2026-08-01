// Live spectator cam: same chain as speccam.js, but instead of recording a
// webm it writes a rolling JPEG frame that the dashboard displays. Toggleable,
// because filming costs a headless Chromium and a proxy container and you only
// want it when you actually want to watch.
//
// Chain: mineflayer (1.21.4) -> ViaProxy -> real server. prismarine-viewer
// renders SpecCam's first-person view; headless Chromium (SwiftShader WebGL)
// screenshots the canvas on an interval. The cam shadows the target with rcon
// teleports, picking line-of-sight positions (same logic as speccam.js).
//
// Two placement modes, chosen by CAM_DIR/control.json (written by the dashboard):
//   auto  — the original: fan out around the target and take the first angle
//           with an unobstructed line of sight. Good unattended.
//   orbit — a Fusion-360-style orbit: you name the azimuth, elevation and
//           radius, and the cam sits exactly there. It STAYS there. Terrain is
//           never consulted: the camera clips into the hillside if that is where
//           the angle you named lands, because the whole point of asking for an
//           angle is to get that angle, and an orbit that dodges obstacles is an
//           orbit that moves on its own.
//
// Clipping in is watchable because of two things. Chunk meshes carry only the
// faces that touch air, so from inside rock you look straight out at the cave
// system. And the control file's `xray` flag (default on) makes the viewer draw
// chunk terrain translucent and draw entities with depth testing off, so the
// target reads through whatever is in front of him. Switch it off for a crisp
// opaque world; leave it on to see where he is and what is around him.
//
// Usage: node livecam.js
// Env:   CAM_DIR      where to write frame.jpg / status.json (required)
//        PROXY_PORT   ViaProxy bind port (default 25570)
//        RCON_CONTAINER  docker container for rcon-cli (default minecraft)
//        TARGET       player to shadow (default Emil)
//        FPS          frames per second (default 1 — SwiftShader is CPU-bound,
//                     and this box has a bot and an LLM to run)
//        WIDTH/HEIGHT viewport (default 854x480)
const fs = require('fs')
const path = require('path')
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const { mineflayer: viewer } = require('prismarine-viewer')
const { chromium } = require('playwright')
const { execFile } = require('child_process')

const CAM_DIR = process.env.CAM_DIR || '/tmp/emil-cam'
const PROXY_PORT = Number(process.env.PROXY_PORT || 25570)
const RCON_CONTAINER = process.env.RCON_CONTAINER || 'minecraft'
const TARGET = process.env.TARGET || 'Emil'
const FPS = Number(process.env.FPS || 1)
const WIDTH = Number(process.env.WIDTH || 854)
const HEIGHT = Number(process.env.HEIGHT || 480)
const VIEW_PORT = Number(process.env.VIEW_PORT || 3008) // not 3007: don't collide with speccam.js

fs.mkdirSync(CAM_DIR, { recursive: true })
const FRAME = path.join(CAM_DIR, 'frame.jpg')
const TMP = path.join(CAM_DIR, '.frame.tmp.jpg')
const STATUS = path.join(CAM_DIR, 'status.json')
const CONTROL = path.join(CAM_DIR, 'control.json')

const DEG = Math.PI / 180

// The view the dashboard has asked for. Azimuth is a compass BEARING of the
// camera relative to the target — 0 = the cam stands due north of him, 90 = due
// east — so the framing stays put in the world while he turns, which is what an
// orbit camera is for. `anchor: 'behind'` is the one exception: a one-shot snap
// to over-the-shoulder, resolved from his yaw the moment the control lands and
// then reported back as a plain bearing, so it does not swing with his head.
let ctl = { rev: 0, mode: 'auto', az: 180, el: 30, dist: 8, anchor: 'world', xray: true }
let ctlMtime = 0
let effAz = null // the bearing actually in use (differs from ctl.az after a snap)
let appliedRev = -1 // the last control we have actually placed the camera for

function readControl() {
  // Change is signalled by mtime, not by the rev counter: the dashboard may be
  // restarted (and its rev reset) without the camera having to be restarted too.
  let st
  try { st = fs.statSync(CONTROL) } catch { return false }
  if (st.mtimeMs === ctlMtime) return false
  let c
  try { c = JSON.parse(fs.readFileSync(CONTROL, 'utf8')) } catch { return false } // torn write
  ctlMtime = st.mtimeMs
  ctl = {
    // Echoed back in status.json so the dashboard can tell whether the view it
    // is reading is the one it asked for, and only continue nudges from a view
    // we have actually applied.
    rev: Number.isFinite(c.rev) ? c.rev : 0,
    mode: c.mode === 'orbit' ? 'orbit' : 'auto',
    az: Number.isFinite(c.az) ? ((c.az % 360) + 360) % 360 : ctl.az,
    el: Number.isFinite(c.el) ? Math.max(-30, Math.min(89, c.el)) : ctl.el,
    dist: Number.isFinite(c.dist) ? Math.max(1.5, Math.min(48, c.dist)) : ctl.dist,
    anchor: c.anchor === 'behind' ? 'behind' : 'world',
    // Absent means on: a control file written by an older dashboard should get
    // the wallhack, not a camera that quietly parks itself inside a wall.
    xray: c.xray === undefined ? ctl.xray : !!c.xray,
  }
  effAz = ctl.anchor === 'behind' ? null : ctl.az // null = resolve on next placement
  return true
}
readControl() // a view chosen while the camera was off still applies when it starts

let frames = 0
let curState = 'starting'
const started = Date.now()
function status(state, extra = {}) {
  // Written atomically-ish; the dashboard treats a torn read as "no status".
  curState = state
  let pos
  try {
    const e = bot.players[TARGET] && bot.players[TARGET].entity
    if (e) pos = [Math.round(e.position.x), Math.round(e.position.y), Math.round(e.position.z)]
  } catch {} // before the bot exists, and whenever the target is out of range
  const view = { rev: appliedRev, mode: ctl.mode, az: Math.round(effAz == null ? ctl.az : effAz), el: ctl.el, dist: ctl.dist, anchor: ctl.anchor, xray: ctl.xray }
  const s = { state, target: TARGET, frames, started, updated: Date.now(), pos, view, ...extra }
  try { fs.writeFileSync(STATUS, JSON.stringify(s)) } catch {}
}

function rcon(cmd) {
  return new Promise((resolve) => {
    execFile('docker', ['exec', RCON_CONTAINER, 'rcon-cli', cmd], { timeout: 10000 },
      (err, stdout) => resolve(err ? '' : stdout.trim()))
  })
}

const bot = mineflayer.createBot({
  host: '127.0.0.1', port: PROXY_PORT, username: 'SpecCam', version: '1.21.4', auth: 'offline',
})
status('starting') // after createBot: status() reads bot.players for the target's position

let shutdown = null
bot.on('kicked', (r) => {
  console.error('kicked:', JSON.stringify(r))
  status('error', { error: 'kicked: ' + JSON.stringify(r) })
  if (shutdown) shutdown(); else process.exit(1)
})
bot.on('error', (e) => {
  console.error('bot error:', e.message)
  status('error', { error: e.message })
})

bot.once('spawn', async () => {
  console.log('SpecCam spawned; shadowing', TARGET)
  await rcon('gamemode spectator SpecCam')
  await rcon(`tp SpecCam ${TARGET}`)
  await new Promise((r) => setTimeout(r, 3000)) // let chunks arrive

  viewer(bot, { port: VIEW_PORT, firstPerson: true, viewDistance: 6 })
  status('warming-up')

  // Line-of-sight camera placement, lifted from speccam.js: try angles,
  // distances and heights around the target and take the first unobstructed
  // one, so a forest canopy walks the cam down instead of parking above it.
  const clearLOS = (from, to) => {
    const d = to.minus(from)
    const steps = Math.ceil(d.norm() / 0.5)
    for (let i = 1; i < steps; i++) {
      const q = from.plus(d.scaled(i / steps))
      const b = bot.blockAt(new Vec3(Math.floor(q.x), Math.floor(q.y), Math.floor(q.z)))
      if (b && b.boundingBox === 'block') return false
    }
    return true
  }
  const solid = (v) => {
    const b = bot.blockAt(new Vec3(Math.floor(v.x), Math.floor(v.y), Math.floor(v.z)))
    return b && b.boundingBox === 'block'
  }

  const autoPos = (p, yaw) => {
    const head = p.offset(0, 1.6, 0)
    for (const dy of [4, 2.5, 6, 1.5]) {
      for (const dist of [6, 4.5, 8]) {
        for (let a = 0; a < 8; a++) {
          const ang = yaw + Math.PI + (a % 2 ? -1 : 1) * Math.ceil(a / 2) * (Math.PI / 4)
          const cand = new Vec3(p.x + Math.sin(ang) * dist, p.y + dy, p.z + Math.cos(ang) * dist)
          if (solid(cand)) continue
          if (clearLOS(cand, head)) return cand
        }
      }
    }
    return new Vec3(p.x, p.y + 12, p.z)
  }

  // Spherical placement around the target's head, as an OFFSET rather than a
  // world position: the orbit you asked for is the same vector wherever he is,
  // so the server can do the anchoring (`execute at <target>`) and the shot
  // survives him walking out of mineflayer's entity-tracking range — where the
  // old fallback teleported the camera into his head and threw the angle away.
  //
  // mineflayer's entity.yaw is PI minus the notchian yaw (lib/conversions.js),
  // so the bearing of the target's BACK — where an over-the-shoulder cam
  // belongs — is exactly PI-yaw.
  const orbitOffset = (yaw) => {
    if (effAz == null && yaw != null) effAz = ((((Math.PI - yaw) / DEG) % 360) + 360) % 360
    const az = (effAz == null ? ctl.az : effAz) * DEG
    const el = ctl.el * DEG
    const horiz = Math.cos(el) * ctl.dist
    // Bearing 0 is north, and north is -Z. Head height, not feet.
    return new Vec3(Math.sin(az) * horiz, 1.6 + Math.sin(el) * ctl.dist, -Math.cos(az) * horiz)
  }

  let last = null
  let placing = false
  const place = async (force) => {
    if (placing) return // an rcon round-trip must not pile up behind itself
    const e = bot.players[TARGET] && bot.players[TARGET].entity
    if (ctl.mode === 'orbit') {
      // A pending `behind` snap is the one thing that needs him tracked: it is
      // resolved from his yaw. Wait for him rather than placing a placeholder
      // bearing we would then report as real.
      if (effAz == null && !e) return
      const off = orbitOffset(e ? e.yaw : null)
      // Exactly where you asked, terrain or no terrain: nothing here consults a
      // block. Note this is not only for the wallhack — a camera embedded in
      // rock still films the cave system, because chunk meshes carry only the
      // faces that touch air and those face away from you.
      const cmd = `execute at ${TARGET} run tp SpecCam ~${off.x.toFixed(1)} ~${off.y.toFixed(1)} ~${off.z.toFixed(1)}`
      placing = true
      try {
        appliedRev = ctl.rev // effAz is resolved, so the view we report is real
        await rcon(cmd)
        status(curState) // publish the effective view; the dashboard nudges from it
      } finally {
        placing = false
      }
      return
    }
    if (!e) {
      // He is not in mineflayer's entity table (it drops him now and then, and
      // for good after he has moved far from where we last parked), so there is
      // nothing to run a line-of-sight search against. Re-acquire him with a
      // plain offset instead of the old `tp SpecCam <target>`: that landed the
      // camera inside his head, which films the inside of his skin.
      placing = true
      try { await rcon(`execute at ${TARGET} run tp SpecCam ~ ~4 ~-6`) } finally { placing = false }
      return
    }
    const p = e.position
    if (!force && last && p.distanceTo(last) < 2) return
    placing = true
    try {
      const v = autoPos(p, e.yaw)
      appliedRev = ctl.rev
      last = p.clone()
      await rcon(`tp SpecCam ${v.x.toFixed(1)} ${v.y.toFixed(1)} ${v.z.toFixed(1)}`)
      status(curState)
    } finally {
      placing = false
    }
  }

  const follow = setInterval(() => place(false), 1500)
  // Faster than the follow tick, because this one is a person waiting for the
  // button they just pressed to do something.
  const control = setInterval(() => {
    // Retry until the placement has actually happened, not just until the
    // control has been read: place() bails while an rcon teleport is in flight,
    // and readControl() reports a given change exactly once. Without the
    // appliedRev test, a click landing in that window (the follow tick holds it
    // for a few hundred ms out of every 1500) would be dropped for good, and
    // the dashboard would sit on "pending" forever with the old angle on screen.
    const changed = readControl()
    if (changed || appliedRev !== ctl.rev) place(true)
  }, 300)
  const aim = setInterval(() => {
    const e = bot.players[TARGET] && bot.players[TARGET].entity
    if (e) bot.lookAt(e.position.offset(0, 1.2, 0)).catch(() => {})
  }, 400)

  await new Promise((r) => setTimeout(r, 4000)) // viewer warm-up
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT } })
  await page.goto(`http://127.0.0.1:${VIEW_PORT}`, { waitUntil: 'load' })
  await page.waitForSelector('canvas', { timeout: 30000 })
  console.log('canvas ready; streaming at', FPS, 'fps ->', FRAME)

  // The wallhack, installed once into the viewer page.
  //
  // prismarine-viewer exposes no handle on its scene, but lib/index.js does
  // `global.THREE = require('three')`, and three's renderer calls
  // `scene.onBeforeRender(...)` once a frame (build/three.js: "if
  // (scene.isScene === true)") on a method that is an empty no-op on
  // Object3D.prototype — so overriding it there hands us the live scene without
  // reaching into the bundle. Note the renderer's own `render` is NOT on the
  // prototype (three assigns `this.render = function` per instance), so there is
  // nothing to patch there. From there it is
  // two material tweaks, re-applied on a timer because chunk sections and
  // entities keep arriving:
  //   terrain (the one shared vertex-coloured chunk material) -> translucent,
  //     depthWrite off, so you see into the hill and through the wall;
  //   everything else (entity models, nameplates) -> depthTest off and drawn
  //     last, so the target is never hidden behind the terrain in front of him.
  // Materials are only touched when their state actually has to change: a
  // needsUpdate on `transparent` recompiles the shader program, and doing that
  // twice a second on SwiftShader would cost more than the render.
  await page.evaluate(() => {
    const T = window.THREE
    if (!T || window.__xray) return
    const state = { on: false, scene: null }
    window.__xray = state
    const orig = T.Object3D.prototype.onBeforeRender
    T.Object3D.prototype.onBeforeRender = function (...a) {
      if (this.isScene) state.scene = this // per rendered object: keep it this cheap
      return orig.apply(this, a)
    }
    const apply = () => {
      if (!state.scene) return
      state.scene.traverse((o) => {
        if (!o.material) return
        for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
          if (m.__xrayOn === state.on) continue
          if (m.__xrayWas === undefined) {
            m.__xrayWas = { transparent: m.transparent, opacity: m.opacity, depthWrite: m.depthWrite, depthTest: m.depthTest, color: m.color && m.color.clone() }
          }
          const terrain = m.isMeshLambertMaterial && m.vertexColors === true
          if (!state.on) {
            Object.assign(m, m.__xrayWas)
            if (m.__xrayWas.color) m.color.copy(m.__xrayWas.color)
            o.renderOrder = 0
          } else if (terrain) {
            m.transparent = true
            // Low, because alpha accumulates: with depth writing off you are
            // looking through every face in the view, and anything over ~0.2
            // saturates a cave system into white soup by the tenth layer. The
            // tint darkens what it does saturate to (multiplicative, so ore and
            // biome colours survive it) — the point of the shot is the bright
            // full-lit player against the haze, not the haze.
            m.opacity = 0.2
            m.depthWrite = false
            m.color.setScalar(0.3)
          } else {
            m.depthTest = false
            o.renderOrder = 999
          }
          m.__xrayOn = state.on
          m.needsUpdate = true
        }
      })
    }
    state.set = (on) => { state.on = !!on; apply() }
    setInterval(apply, 500) // new chunks and new entities arrive continuously
  })
  // Sync the page to whatever the control file currently says, and keep syncing:
  // the toggle can be pressed at any time.
  let xrayOn = null
  const xray = setInterval(async () => {
    if (ctl.xray === xrayOn) return
    const want = ctl.xray
    xrayOn = want // claim it first: this callback must not overlap itself
    try {
      await page.evaluate((on) => window.__xray && window.__xray.set(on), want)
    } catch (err) {
      console.error('xray failed:', err.message)
      if (xrayOn === want) xrayOn = null // retry on the next tick
    }
  }, 500)

  let capturing = false
  const shoot = setInterval(async () => {
    if (capturing) return // a slow frame must not pile up behind itself
    capturing = true
    try {
      await page.screenshot({ path: TMP, type: 'jpeg', quality: 70 })
      fs.renameSync(TMP, FRAME) // atomic swap: readers never see a half-written frame
      frames++
      status('live')
    } catch (err) {
      console.error('frame failed:', err.message)
    } finally {
      capturing = false
    }
  }, Math.max(200, 1000 / FPS))

  shutdown = async () => {
    clearInterval(shoot); clearInterval(follow); clearInterval(aim); clearInterval(control); clearInterval(xray)
    status('stopping')
    try { await browser.close() } catch {}
    try { bot.quit() } catch {}
    try { fs.unlinkSync(FRAME) } catch {} // don't leave a stale frame looking live
    status('stopped')
    process.exit(0)
  }
  process.on('SIGTERM', shutdown)
  process.on('SIGINT', shutdown)
})
