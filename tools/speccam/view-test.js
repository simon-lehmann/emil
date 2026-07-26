// Read-only render test: connect to a server, start prismarine-viewer,
// screenshot whatever the bot sees. No rcon, no world changes.
const mineflayer = require('mineflayer')
const { mineflayer: viewer } = require('prismarine-viewer')
const { chromium } = require('playwright')

const OUT = process.argv[2] || './view-test.png'
const PROXY_PORT = Number(process.env.PROXY_PORT || 25571)
const VIEW_PORT = 3011

const bot = mineflayer.createBot({
  host: '127.0.0.1', port: PROXY_PORT, username: 'SpecCam', version: '1.21.4', auth: 'offline',
})
bot.on('kicked', r => { console.error('kicked:', JSON.stringify(r)); process.exit(1) })
bot.on('error', e => { console.error('bot error:', e.message) })

bot.once('spawn', async () => {
  console.log('spawned at', bot.entity.position)
  await new Promise(r => setTimeout(r, 4000))
  viewer(bot, { port: VIEW_PORT, firstPerson: true, viewDistance: 6 })
  await new Promise(r => setTimeout(r, 8000))

  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } })
  page.on('console', m => console.log('page:', m.type(), m.text().slice(0, 200)))
  page.on('pageerror', e => console.log('pageerror:', String(e).slice(0, 300)))
  await page.goto(`http://127.0.0.1:${VIEW_PORT}`, { waitUntil: 'load' })
  await page.waitForSelector('canvas', { timeout: 30000 })
  await new Promise(r => setTimeout(r, 10000))
  await page.screenshot({ path: OUT })
  console.log('screenshot ->', OUT)
  await browser.close()
  try { bot.quit() } catch {}
  setTimeout(() => process.exit(0), 1500)
})
