// Live spectator cam: same chain as speccam.js, but instead of recording a
// webm it writes a rolling JPEG frame that the dashboard displays. Toggleable,
// because filming costs a headless Chromium and a proxy container and you only
// want it when you actually want to watch.
//
// Chain: mineflayer (1.21.4) -> ViaProxy -> live server. prismarine-viewer
// renders SpecCam's first-person view; headless Chromium (SwiftShader WebGL)
// screenshots the canvas on an interval. The cam shadows the target with rcon
// teleports, picking line-of-sight positions (same logic as speccam.js).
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

let frames = 0
const started = Date.now()
function status(state, extra = {}) {
  // Written atomically-ish; the dashboard treats a torn read as "no status".
  const s = { state, target: TARGET, frames, started, updated: Date.now(), ...extra }
  try { fs.writeFileSync(STATUS, JSON.stringify(s)) } catch {}
}
status('starting')

function rcon(cmd) {
  return new Promise((resolve) => {
    execFile('docker', ['exec', RCON_CONTAINER, 'rcon-cli', cmd], { timeout: 10000 },
      (err, stdout) => resolve(err ? '' : stdout.trim()))
  })
}

const bot = mineflayer.createBot({
  host: '127.0.0.1', port: PROXY_PORT, username: 'SpecCam', version: '1.21.4', auth: 'offline',
})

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
  let last = null
  const follow = setInterval(async () => {
    const e = bot.players[TARGET] && bot.players[TARGET].entity
    if (!e) { await rcon(`tp SpecCam ${TARGET}`); return }
    const p = e.position
    if (last && p.distanceTo(last) < 2) return
    const head = p.offset(0, 1.6, 0)
    let best = null
    outer:
    for (const dy of [4, 2.5, 6, 1.5]) {
      for (const dist of [6, 4.5, 8]) {
        for (let a = 0; a < 8; a++) {
          const ang = e.yaw + Math.PI + (a % 2 ? -1 : 1) * Math.ceil(a / 2) * (Math.PI / 4)
          const cand = new Vec3(p.x + Math.sin(ang) * dist, p.y + dy, p.z + Math.cos(ang) * dist)
          const cb = bot.blockAt(new Vec3(Math.floor(cand.x), Math.floor(cand.y), Math.floor(cand.z)))
          if (cb && cb.boundingBox === 'block') continue
          if (clearLOS(cand, head)) { best = cand; break outer }
        }
      }
    }
    if (!best) best = new Vec3(p.x, p.y + 12, p.z)
    last = p.clone()
    await rcon(`tp SpecCam ${best.x.toFixed(1)} ${best.y.toFixed(1)} ${best.z.toFixed(1)}`)
  }, 1500)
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

  let capturing = false
  const shoot = setInterval(async () => {
    if (capturing) return // a slow frame must not pile up behind itself
    capturing = true
    try {
      await page.screenshot({ path: TMP, type: 'jpeg', quality: 70 })
      fs.renameSync(TMP, FRAME) // atomic swap: readers never see a half-written frame
      frames++
      const e = bot.players[TARGET] && bot.players[TARGET].entity
      status('live', e ? { pos: [Math.round(e.position.x), Math.round(e.position.y), Math.round(e.position.z)] } : {})
    } catch (err) {
      console.error('frame failed:', err.message)
    } finally {
      capturing = false
    }
  }, Math.max(200, 1000 / FPS))

  shutdown = async () => {
    clearInterval(shoot); clearInterval(follow); clearInterval(aim)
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
