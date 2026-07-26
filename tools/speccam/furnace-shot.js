// One-shot still: build a wall of furnaces on a flat world and capture it.
// Reuses the speccam chain: mineflayer -> ViaProxy -> server; prismarine-viewer
// renders the bot's first-person view. WebGL canvases come out blank in static
// headless screenshots (no preserveDrawingBuffer), so like speccam we RECORD
// the page for a few seconds, then screenshot a frame of the webm played back
// in a plain video element.
//
// Usage: node furnace-shot.js <out.png>
// Env:   PROXY_PORT (default 25572), RCON_CONTAINER (default mc-flatshot)
const fs = require('fs')
const path = require('path')
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const { mineflayer: viewer } = require('prismarine-viewer')
const { chromium } = require('playwright')
const { execFile } = require('child_process')

const OUT = process.argv[2] || './furnace-wall.png'
const PROXY_PORT = Number(process.env.PROXY_PORT || 25572)
const RCON_CONTAINER = process.env.RCON_CONTAINER || 'mc-flatshot'
const VIEW_PORT = 3009
const W = 1920, H = 640

// Wall: 21 wide x 5 high, centered on x=0 in the z=0 plane, fronts facing +Z
const HALF_W = 20
// Everything below y=0 never gets meshed by this prismarine-viewer build, so
// stage the scene high above the superflat ground on a grass platform.
const BASE_Y = 80
const HEIGHT = 5

function rcon(cmd) {
  return new Promise((resolve) => {
    execFile('docker', ['exec', RCON_CONTAINER, 'rcon-cli', cmd], { timeout: 10000 },
      (err, stdout) => {
        console.log('rcon:', cmd, '->', err ? `ERR ${err.message}` : stdout.trim())
        resolve(err ? '' : stdout.trim())
      })
  })
}

const bot = mineflayer.createBot({
  host: '127.0.0.1', port: PROXY_PORT, username: 'SpecCam', version: '1.21.4', auth: 'offline',
})
bot.on('kicked', r => { console.error('kicked:', JSON.stringify(r)); process.exit(1) })
bot.on('error', e => { console.error('bot error:', e.message) })

bot.once('spawn', async () => {
  console.log('spawned; preparing scene')
  await new Promise(r => setTimeout(r, 2000))
  for (let i = 0; i < 5; i++) {
    const r = await rcon('gamemode spectator SpecCam')
    if (/spectator/i.test(r)) break
    await new Promise(r2 => setTimeout(r2, 1500))
  }
  await rcon('time set noon')
  await rcon('weather clear')

  // wipe any leftovers from earlier runs, then build the wall
  await rcon(`fill -26 ${BASE_Y - 1} -6 26 ${BASE_Y + 14} 12 minecraft:air`)
  await rcon(`fill -26 ${BASE_Y - 1} -6 26 ${BASE_Y - 1} 12 minecraft:grass_block`)
  if (!process.env.SKIP_WALL) {
    await rcon(`fill ${-HALF_W} ${BASE_Y} 0 ${HALF_W} ${BASE_Y + HEIGHT - 1} 0 minecraft:furnace[facing=south]`)
    const lit = [[-18, 1], [-15, 3], [-12, 0], [-8, 2], [-5, 4], [-3, 1], [0, 2], [2, 0], [4, 3], [7, 1], [9, 4], [12, 2], [15, 0], [18, 3], [-10, 0], [6, 2], [-20, 2], [20, 1]]
    for (const [x, dy] of lit) {
      await rcon(`setblock ${x} ${BASE_Y + dy} 0 minecraft:furnace[facing=south,lit=true]`)
    }
  }

  // camera: centered on the wall, a touch above eye line, looking straight north
  const eye = { x: 0.5, y: BASE_Y + 2.2, z: 7 }
  await rcon(`tp SpecCam ${eye.x} ${eye.y} ${eye.z}`)
  await new Promise(r => setTimeout(r, 2000))
  const aimAt = new Vec3(0.5, BASE_Y + 2.2, 0.5)
  await bot.lookAt(aimAt)
  console.log('bot at', bot.entity.position, 'pitch', bot.entity.pitch.toFixed(2))

  viewer(bot, { port: VIEW_PORT, firstPerson: true, viewDistance: 6 })
  await new Promise(r => setTimeout(r, 8000))
  await bot.lookAt(aimAt)

  const recDir = path.join(path.dirname(OUT), 'rec-frames')
  fs.rmSync(recDir, { recursive: true, force: true })
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  const ctx = await browser.newContext({
    viewport: { width: W, height: H },
    recordVideo: { dir: recDir, size: { width: W, height: H } },
  })
  const page = await ctx.newPage()
  page.on('pageerror', e => console.log('pageerror:', String(e).slice(0, 300)))
  page.on('console', m => console.log('page:', m.type(), m.text().slice(0, 300)))
  page.on('request', r => console.log('req:', r.url().slice(-70)))
  page.on('response', r => { if (r.status() >= 400) console.log('http', r.status(), r.url().slice(-70)) })
  await page.goto(`http://127.0.0.1:${VIEW_PORT}`, { waitUntil: 'load' })
  await page.waitForSelector('canvas', { timeout: 30000 })
  await new Promise(r => setTimeout(r, 12000)) // let chunk meshes appear on camera
  await ctx.close() // flush webm
  const webm = fs.readdirSync(recDir).find(f => f.endsWith('.webm'))
  console.log('recorded', webm)

  // screenshot a late frame of the recording (plain video element, no WebGL)
  const fpage = await browser.newPage({ viewport: { width: W, height: H } })
  await fpage.goto('file://' + path.join(recDir, webm))
  await fpage.evaluate(() => new Promise((res) => {
    const v = document.querySelector('video')
    v.controls = false
    v.muted = true
    const seek = () => { v.currentTime = Math.max(0, v.duration - 0.5); v.pause() }
    if (v.readyState >= 1) seek(); else v.onloadedmetadata = seek
    v.onseeked = () => res()
    setTimeout(res, 5000)
  }))
  await new Promise(r => setTimeout(r, 1000))
  await fpage.screenshot({ path: OUT })
  console.log('screenshot ->', OUT)
  await browser.close()
  try { bot.quit() } catch {}
  setTimeout(() => process.exit(0), 1500)
})
