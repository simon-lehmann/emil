# speccam — headless spectator cam for Emil

Records video of Emil on the real server, entirely headless on the Spark.

Chain: mineflayer (speaks 1.21.4) → ViaProxy on :25570 (translates to MC 26.2)
→ real server :25565. prismarine-viewer renders SpecCam's first-person view on
:3007; headless Chromium (Playwright, SwiftShader WebGL) records the page to
webm. The cam shadows Emil via rcon teleports; rotation is client-side
`bot.lookAt` (mineflayer ignores tp rotation for its own entity).

## Run

```sh
# 1. proxy (needed because mineflayer/prismarine-viewer top out at 1.21.x)
docker run -d --name viaproxy --network host -v "$PWD/viaproxy":/app -w /app \
  eclipse-temurin:21-jre java -jar ViaProxy.jar cli \
  --bind-address 127.0.0.1:25570 --target-address 127.0.0.1:25565 \
  --target-version "26.2" --auth-method NONE

# 2. SpecCam is already whitelisted; record N seconds
node speccam.js ./rec 180

# 3. cleanup
docker rm -f viaproxy
```

Encode a clip for the site (static ffmpeg, no system install):

```sh
ffmpeg -ss <start> -t <len> -i rec/*.webm -c:v libvpx-vp9 -crf 36 -b:v 0 -r 25 -an -cues_to_front 1 out.webm   # cues_to_front: seekable before fully buffered
```

Notes: headless-gl doesn't build on this box (no GL dev headers) — the
Playwright/SwiftShader route is the working one. `minecraft-data` from npm
lags the server version; the proxy sidesteps that entirely.

## Bench recording (video + synced transcript)

`bench-record.sh` runs `BENCH_ONLY=<scenario> eval/bench.sh` against
mc-training (:25566 via viaproxy2 on :25571), films Emil with speccam, and
retries until the stage passes (env: SCENARIO, ATTEMPTS, REC_SECONDS).
speccam env: PROXY_PORT, RCON_CONTAINER, TARGET. The camera picks
line-of-sight positions around the target (drops below forest canopy).
`speccam.log` prints `VIDEO_EPOCH_MS` — the video's t=0 as wall-clock ms.

For the blog embed:

```sh
python3 episode_to_transcript.py <episode.jsonl> <VIDEO_EPOCH_MS> [end_s] > tr.json
python3 gen_embed.py tr.json > block.html   # goes between the BENCH-PLAYER markers in meet-emil.md
```

