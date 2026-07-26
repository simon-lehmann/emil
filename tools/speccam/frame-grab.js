// Screenshot a frame of a webm: node frame-grab.js <video> <out.png> [t]
const { chromium } = require('playwright')
const path = require('path')
;(async () => {
  const [vid, out, t] = process.argv.slice(2)
  const browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } })
  await page.goto('file://' + path.resolve(vid))
  await page.evaluate((tt) => new Promise((res) => {
    const v = document.querySelector('video')
    v.controls = false; v.muted = true
    const seek = () => { v.currentTime = tt ? Number(tt) : Math.max(0, v.duration / 2); v.pause() }
    if (v.readyState >= 1) seek(); else v.onloadedmetadata = seek
    v.onseeked = () => res()
    setTimeout(res, 5000)
  }), t)
  await new Promise(r => setTimeout(r, 800))
  await page.screenshot({ path: out })
  console.log('->', out)
  await browser.close()
})()
