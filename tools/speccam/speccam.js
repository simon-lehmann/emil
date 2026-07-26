// Headless spectator cam: records video of Emil (or any player) headlessly.
//
// Chain: mineflayer (1.21.4) -> ViaProxy -> target server. prismarine-viewer
// renders SpecCam's first-person view; headless Chromium (SwiftShader WebGL)
// records the page to webm via Playwright. The cam shadows the target with
// rcon teleports; aiming is client-side bot.lookAt (mineflayer ignores tp
// rotation for its own entity). SpecCam must be whitelisted on the target
// server; see README.
//
// Usage: node speccam.js <output-dir> <seconds>
// Env:   PROXY_PORT (default 25570)   — ViaProxy bind port to connect through
//        RCON_CONTAINER (default minecraft) — docker container for rcon-cli
//        TARGET (default Emil)        — player to shadow
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const { mineflayer: viewer } = require('prismarine-viewer')
const { chromium } = require('playwright')
const { execFile } = require('child_process')

const OUT_DIR = process.argv[2] || './rec'
const SECONDS = Number(process.argv[3] || 60)
const PROXY_PORT = Number(process.env.PROXY_PORT || 25570)
const RCON_CONTAINER = process.env.RCON_CONTAINER || 'minecraft'
const TARGET = process.env.TARGET || 'Emil'
const VIEW_PORT = 3007

function rcon(cmd) {
  return new Promise((resolve) => {
    execFile('docker', ['exec', RCON_CONTAINER, 'rcon-cli', cmd], { timeout: 10000 },
      (err, stdout) => resolve(err ? '' : stdout.trim()))
  })
}

let finishing = false
let finishEarly = null // set once recording runs; called on kick to flush video

const bot = mineflayer.createBot({
  host: '127.0.0.1', port: PROXY_PORT, username: 'SpecCam', version: '1.21.4', auth: 'offline',
})

bot.on('kicked', r => {
  console.error('kicked:', JSON.stringify(r))
  if (finishEarly) finishEarly()
  else process.exit(1)
})
bot.on('error', e => { console.error('bot error:', e.message) })

bot.once('spawn', async () => {
  console.log('SpecCam spawned; going spectator + first tp to', TARGET)
  await rcon('gamemode spectator SpecCam')
  await rcon(`tp SpecCam ${TARGET}`)
  await new Promise(r => setTimeout(r, 3000)) // let chunks around the target arrive

  viewer(bot, { port: VIEW_PORT, firstPerson: true, viewDistance: 6 })
  console.log(`viewer on :${VIEW_PORT}`)

  // Shadow the target with a line-of-sight camera: try candidate positions
  // around them (several angles, distances, heights) and take the first one
  // whose sightline to their head is unobstructed. Under a forest canopy
  // this walks the cam down below the leaves instead of parking on top.
  const clearLOS = (from, to) => {
    const d = to.minus(from); const steps = Math.ceil(d.norm() / 0.5)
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
    for (const dy of [4, 2.5, 6, 1.5]) {          // prefer slightly elevated
      for (const dist of [6, 4.5, 8]) {
        for (let a = 0; a < 8; a++) {
          const ang = e.yaw + Math.PI + (a % 2 ? -1 : 1) * Math.ceil(a / 2) * (Math.PI / 4)
          const cand = new Vec3(p.x + Math.sin(ang) * dist, p.y + dy, p.z + Math.cos(ang) * dist)
          const cb = bot.blockAt(new Vec3(Math.floor(cand.x), Math.floor(cand.y), Math.floor(cand.z)))
          if (cb && cb.boundingBox === 'block') continue // cam inside a block
          if (clearLOS(cand, head)) { best = cand; break outer }
        }
      }
    }
    if (!best) best = new Vec3(p.x, p.y + 12, p.z) // nothing clear: top-down
    last = p.clone()
    await rcon(`tp SpecCam ${best.x.toFixed(1)} ${best.y.toFixed(1)} ${best.z.toFixed(1)}`)
  }, 1500)
  const aim = setInterval(() => {
    const e = bot.players[TARGET] && bot.players[TARGET].entity
    if (e) bot.lookAt(e.position.offset(0, 1.2, 0)).catch(() => {})
  }, 400)

  await new Promise(r => setTimeout(r, 4000)) // viewer warm-up
  console.log('starting recording:', SECONDS, 's ->', OUT_DIR)
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  const ctx = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    recordVideo: { dir: OUT_DIR, size: { width: 1280, height: 720 } },
  })
  const page = await ctx.newPage()
  console.log('VIDEO_EPOCH_MS', Date.now()) // video t=0 anchor for log sync
  await page.goto(`http://127.0.0.1:${VIEW_PORT}`, { waitUntil: 'load' })
  await page.waitForSelector('canvas', { timeout: 30000 })
  console.log('CANVAS_READY_MS', Date.now())

  const finish = async () => {
    if (finishing) return
    finishing = true
    clearInterval(follow); clearInterval(aim)
    await ctx.close() // flushes the webm
    await browser.close()
    console.log('VIDEO_END_MS', Date.now())
    console.log('recording done')
    try { bot.quit() } catch {}
    setTimeout(() => process.exit(0), 2000)
  }
  finishEarly = finish
  setTimeout(finish, SECONDS * 1000)
})
