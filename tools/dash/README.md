# emil-dash — the live dashboard, behind a Cloudflare tunnel

A read-only view of the real-server run — Emil's state, the box, the serve, the bench
ladder, and the raw transcript streaming at ~2s lag — served on loopback and
reached from anywhere through a Cloudflare tunnel with an Access policy in
front. **No inbound port is opened and no router rule changes.**

```
DGX Spark                                Cloudflare edge          you
┌─────────────────────────────┐
│ emil-dash   127.0.0.1:8787  │◄── cloudflared ──outbound──► emil.<domain>
│  read-only, no privilege    │      (dials out; nothing        + Access policy
├─────────────────────────────┤       listens for it)
│ vLLM   :8000     never      │
│ MC     :25565    never      │
│ sshd   :22       never      │
└─────────────────────────────┘
```

## Why this is safe

1. **Nothing listens for the internet.** cloudflared makes an *outbound* QUIC
   connection to the edge and multiplexes requests back over it. There is no
   port-forward, no dynamic DNS, no NAT rule, and your public IP is never the
   destination.
2. **The ingress list is an allowlist.** `~/.cloudflared/config.yml` maps one
   hostname to one loopback port and ends in a `http_status:404` catch-all.
   cloudflared physically will not proxy to anything else on the box — the LLM
   server, the Minecraft server and ssh are unreachable through the tunnel
   regardless of what the edge sends.
3. **The origin can almost nothing.** `server.py` serves GETs that read files
   and run a fixed set of read-only probes. There is no endpoint that writes,
   execs, or takes a path from the client (episode ids are regex-validated and
   resolved against a directory listing, never joined onto a path). The regex
   is anchored on this NPC's name and also accepts the stage runner's tagged
   episodes — `ep-<ts>-<npc>_<tag>` with a 1–8 char alphanumeric tag, the
   common shape now that stage runs tag their lanes — without letting a
   different NPC whose name merely extends ours slip in.

   The exceptions are the camera and the chat box, and they are worth being
   precise about. All of them work the same way, and the shape is the point:
   **the dashboard writes data into `%t` and asks systemd to start a unit; the
   unit decides what to do about it.** The dashboard process is **not** given
   the docker socket — that would be root-equivalent reach from a web endpoint.
   `emil-cam.service` and `emil-chat.service` hold that reach instead, and each
   runs one fixed script. The sandbox grants `ReadWritePaths=%t` (the runtime
   dir: the D-Bus socket, the frames, the camera's `control.json`, the chat
   outbox) and nothing else.

   * `POST /api/cam/start|stop` — matched against two string literals in the
     URL path; no request body is read at all.
   * `POST /api/cam/view` — carries a parameter, but it is a **name**, not a
     value: rejected unless it is one of fourteen literal actions, and every
     number that reaches `control.json` is computed server-side from the fixed
     stops in `CAM_DIST` / `CAM_EL`. There is no angle a caller can type.
   * `POST /api/obsaudit/rate|unrate` — the observation facts audit
     (LOOP_PLAN P1). Same discipline as dataset flags: the observation is
     identified by (episode, row index, row sha1) and re-read server-side —
     the client never supplies observation content, the episode id is
     regex-validated and resolved against a directory listing, the verdict
     and src are matched against fixed sets, and the sha1 must still match
     the row or the rating is refused (409). The note is free text: capped,
     stored as a JSON string in `data/review/obs_audit.jsonl`, never
     interpreted.
   * `POST /api/dojo/comment|uncomment`, `/api/dojo/idea[/status|/delete]` —
     dojo review stores. On create the stage id is validated against the
     registry the server itself reads (uncomment skips that check, so a
     comment on a since-removed stage stays deletable), idea status against a
     fixed set, and delete/status only reference server-issued ids; title and
     note are free text, capped, stored as JSON strings in
     `data/review/dojo_{comments,ideas}.jsonl`, never interpreted.
     Append-only with tombstones, like dataset flags.
   * `POST /api/chat/send` — the one genuinely free-form string in this
     service. It is stripped of control characters and `§` codes, collapsed to
     one line, capped at 256 chars, and written as a JSON *string* into the
     outbox. `chatctl.py` sanitizes it again, builds the `tellraw` itself, and
     passes it to `rcon-cli` as a single argv element. It is never a command,
     never interpolated, and never reaches a shell. The sender name is taken
     from the server's own environment, never the client — otherwise the
     dashboard could impersonate any player on the server.

   `POST` additionally requires an `X-Emil-Dash: 1` header. A cross-origin form
   post cannot set a custom header without a CORS preflight, and this server
   answers no preflight, so a malicious page cannot ride your Access cookie to
   switch the camera on or put words in your mouth.
4. **Access authenticates at the edge.** With a policy attached, an
   unauthenticated request is rejected by Cloudflare and never reaches your
   line at all.

The residual risks, stated plainly: the dashboard *discloses* a lot (system
prompt, chat with other players, GPU/serve internals, file paths), so the
Access policy is what stands between that and the world; and Cloudflare
terminates TLS, so they can see the traffic. Both are the normal trade for a
tunnel.

## Setup

Nothing here needs root. cloudflared lives in `~/.local/bin` (extracted from
Cloudflare's official arm64 `.deb`) and both services are user units — the
connector dials out to a loopback port, so there is no privileged bind and
nothing for root to do.

Already done on this box:

- `~/.local/bin/cloudflared` — 2026.7.3
- `emil-dash.service` enabled and running on 127.0.0.1:8787
- `loginctl enable-linger simon` — user services start at boot
- `emil-cam.service` and `emil-chat.service` symlinked into
  `~/.config/systemd/user/` — **not** enabled, both are started on demand:

  ```bash
  ln -sf /home/simon/repo/emil/tools/dash/emil-{cam,chat}.service ~/.config/systemd/user/
  systemctl --user daemon-reload
  ```

What's left:

```bash
# 1. authenticate cloudflared (opens a browser — only you can do this).
#    Pick the example.com zone on the page that opens; it writes
#    ~/.cloudflared/cert.pem.
cloudflared tunnel login

# 2. create the Access application FIRST — see below — then:
tools/dash/setup-tunnel.sh emil.example.com
```

The Access application, once, in the Zero Trust dashboard
(`one.dash.cloudflare.com`):

**Access → Applications → Add an application → Self-hosted**
- Application domain: `emil.example.com`
- Session duration: whatever the Pi's `localhost.` app uses (24h is comfortable)
- Policy: `Allow` / include `Emails` → your address (or reuse the existing
  policy or group from the Pi)

Create it **before** `setup-tunnel.sh` routes DNS. If you route first, the
hostname is publicly readable for the minutes in between — and the dashboard
shows the system prompt, player chat and box internals.

## Verify

```bash
tools/dash/check-exposure.sh emil.<your-domain>
```

Checks that the dashboard is loopback-bound, lists every non-loopback listener
on the box, confirms the hostname redirects to Access rather than serving, and
fingerprints whatever answers on your public IP. Note the caveat it prints for
that last part: probing your own public IP from inside the LAN usually
hairpins to the *router*, so it fingerprints banners to tell router services
apart from this box's. The conclusive test is from a phone on mobile data.

Re-run it after any ingress change.

## Pages

`nav.js` holds the page list; adding a page is one entry there plus an entry in
the server's `PAGES` allowlist.

* **`/` live** (`/clef` is the same page) — the Clef-driven harness turn by
  turn, for any NPC's decision-model episode (newest live one followed by
  default). Top: the LLM's current goal (when set, when last re-affirmed), Emil
  now (health/food/hotbar/crosshair read off the last row's `hud` — the words
  for what the picture's HUD shows — or the text state on older rows, deaths), and
  collapsed box / talk-to-Emil / camera cards. **Turns** tab: a timeline
  (decisions — ▣ marks a container-screen turn — goal changes, chat wheel +
  what was said, events; filterable,
  searchable) beside an inspector for one decision — the exact picture Clef saw,
  the earlier pictures sent with it, the HUD facts in words, the text state and question, every
  option's probability, the body's outcome
  and timings, the chat wheel, the raw row. `j`/`k` or arrows step, `g` jumps
  to the latest and re-follows, `/` searches; `#ep=…&step=…` deep-links a turn.
  **Raw log** tab: every row of the episode as written, filter by kind, expand
  to the full JSON (and frame). Stacks to one column under 960px.
* **`/training` training data** — the SFT dataset: MANIFEST lineage (dataset_id,
  builder rev, curation verdicts, per-split source mix), every `train/data/*.jsonl`
  with row counts, and a paged/searchable row browser that renders a row as the
  conversation it is, with the raw record one click away.
  Rows are a **list first** — one line each: what the row teaches (the last
  assistant turn's tool chain, e.g. `goto → mine_block → craft`), its source,
  its curation score, its size. Open one and the detail view formats the parts
  instead of dumping them: the system prompt collapsed (it is identical across
  rows), the observation rendered as fact chips + plan + chat with the full
  JSON behind a toggle, tool-call arguments pretty-printed. The first version
  put a 3 KB system prompt and a 4 KB observation blob on screen 25 times over,
  which is why it was unreadable.

  **Training-eligible only** (on by default). A dataset file outlives the harness
  that produced it, so what is in `train/data` is not the same thing as what a
  rebuild would pick up. The page applies the builder's own gate — imported from
  `train/episode_gate.py`, never restated here — and defaults to showing only the
  rows that survive it: the MANIFEST's splits (not the thinks sidecars, spike
  subsets, or curation log that share the directory), minus episode-sourced rows
  whose episode is now below the era floor, the harness floor, or is simply gone
  from `data/episodes`. The "what would train" card states the rule, the count,
  and the per-episode verdict; untick the box to see the excluded rows, each
  badged with the gate that caught it. Filtering happens server-side so the page
  counts describe the set you are paging through. Flagged-only is exempt: a row
  you flagged is worth seeing whether or not it would train.

  **Flagging.** ⚐ on any row opens a dialog: a reason from a fixed set plus a
  free-text note — the note is the point, it is what the analysis pass reads.
  Flags append to `data/review/dataset_flags.jsonl`, and "flagged only" filters
  the view to them. Resolve them back to rows with:

  ```sh
  tools/dash/flagged.py            # one line per flagged row
  tools/dash/flagged.py --full     # + the whole row, for analysis
  tools/dash/flagged.py --json     # for piping
  ```

  The log is **append-only**: an unflag is a record, not a deletion, so a later
  pass can see that a row was flagged and then cleared. Each flag stores the
  sha1 of the row it was raised against; after a dataset rebuild, a flag whose
  hash no longer matches is reported as STALE rather than silently pointing at
  whatever row landed on that index.

* **`/memory` memory** — the two stores the RAG recalls from: his diary
  (searchable, newest first) and the knowledge corpus with per-document chunk
  counts and a viewer that marks the heading boundaries the retriever chunks on.

* **`/dojo` dojo** — the drill registry (`train/stages/stages.json`) grouped by
  family, one card per family, one row per stage: world/kit/actors, completion
  milestone vs telemetry, guards, budgets, and what actually happened — rollout
  tallies folded from `train/stages/results/` and the current MANIFEST's drill
  selection block. The registry's own `comment` (the evidence log) is behind a
  toggle. Two operator stores ride along, both append-only JSONL under
  `data/review/` in the dataset-flags discipline: per-stage comments
  (`dojo_comments.jsonl`) and a scenario-idea scratchpad (`dojo_ideas.jsonl`,
  ideas cycle open → built/dropped). The page never writes the registry —
  stage design changes happen in git, where they bump `registry_version`.

Paging a 33 MB jsonl is O(1): line offsets are indexed once per file and
invalidated on (size, mtime). Search is a substring scan of the whole file,
capped at the page size and honest in the UI when it caps — worst case (a term
with no matches) is ~250 ms over train.jsonl.

The knowledge list mirrors `KnowledgeStore::open` exactly — a flat `read_dir`
over top-level `*.md`. Files in subdirectories are **not** in the RAG, so the
page lists them separately as unloaded rather than implying they are
retrievable.

## Layout

The pages are checked at 390 / 430 / 768 / 1280 / 1920 / 2560 px. The rules that
matter, and why they exist:

* **Nothing scrolls the page sideways.** Wide tables scroll inside their own
  container; long unbroken strings (a 3 KB single-token 400-error blob, paths,
  hashes) wrap via `overflow-wrap: anywhere` instead of setting the page width.
* **The header stacks below 760px.** Title, status and nav cannot share a phone
  line — the nav used to run off the right edge and the `<h1>` wrapped around
  the status text.
* **Key/value rows stack below 560px**, where a 104px label column left only
  ~200px for values. The transcript's timestamp and source tag shrink there too.
* **Cards size to their content** (`align-items: start` on the grid). Without
  it every card in a row stretched to the tallest, leaving slabs of empty panel.
* **Measures are capped**: the page at 1800px, data tables at 1400px, dataset
  row lines at 1500px. On a 2560px monitor a short label like `set_plan` was
  otherwise sitting 900px away from its own size column.
* **Secondary columns hide on phones** — "modified" in the file table, the
  headings preview in the corpus table — rather than forcing a scroll.

Re-run the sweep after layout changes; the audit script pattern is in the
session notes, but the check is simply: for each page and width, assert
`documentElement.scrollWidth === clientWidth` and no page errors.

## Reading the transcript

Every line carries a source tag, because the four are easy to confuse and the
confusion changes what you conclude. `↳ you have no standing plan — set one
with set_plan` looks like the game refusing something; it is the harness's own
coaching text, written in `bot/src/skills.rs`.

| tag | who | what appears under it |
|---|---|---|
| `EMIL` | the model, and only the model | its thinking, and the tool calls it emitted |
| `HARNESS` | the bot + lc-agent | the observation it assembles, RAG recall, **tool results** (the prose is authored by `skills.rs`, not the server), name repairs, speculation, the compression ladder's notices, `turn_mode`, `salience` |
| `WORLD` | the Minecraft server | `died`, `respawned`. Other players' chat arrives *inside* the observation, not as its own line |
| `SERVE` | vLLM | `model_error` — e.g. the 400 on an oversized prompt |

So a failing loop reads: EMIL proposed the call, HARNESS judged it and wrote
the refusal. Both lines are "the system", but only the first is the model, and
only the first is evidence about the weights.

Two things that are *not* separate lines and catch people out: Emil's own chat
is an `EMIL` tool call (`chat`), and everyone else's chat is part of the
`HARNESS` observation blob — open a `turn` row to see it.

## Context window panel

`GET /api/context` reports what the model is carrying and how hard the harness
is working to keep it under the window:

* **carrying** — a floor estimate of the live context, computed with the same
  formula the harness uses (`lc_core::Context::token_estimate`, chars / 4) over
  the system prompt plus the persisted session history. It does **not** include
  tool specs or the turn's recall snippets, which the real prompt does carry,
  so treat it as a lower bound.
* **guard line** at `window_guard_pct` (90%) of `LLM_CONTEXT_WINDOW` — where
  `lc_agent::enforce_window` starts cutting.
* **the ladder**, counted for the session by scanning `notice` events out of
  the episode: tool outputs evicted → context compacted → oldest messages
  trimmed → recall snippets shed → hard resets. Later rungs are more
  destructive; a hard reset means he lost his conversation and says so in his
  diary.
* **last real prompt** — the only measured token count available anywhere.
  Nothing logs usage, so this is scraped from the serve's 400 when a prompt
  overflows. Each one is also a dead turn, which is why they are counted.

The episode is append-only, so each poll parses only the bytes added since the
last one; a full re-read of a multi-megabyte episode every few seconds would be
the single most expensive thing this service does.

## The camera

Same chain the bench recordings use (`tools/speccam/`): mineflayer speaks
1.21.4 → ViaProxy on loopback :25570 translates to 26.2 → the real server.
prismarine-viewer renders SpecCam's view, headless Chromium (SwiftShader)
screenshots it. Instead of `speccam.js`'s webm, `livecam.js` writes a rolling
`frame.jpg` into `$XDG_RUNTIME_DIR/emil-cam/` (tmpfs — no disk churn) and the
dashboard polls it at 1 fps.

It is **off by default and switches itself off after 15 minutes**
(`RuntimeMaxSec`), because it is not free:

| | while filming |
|---|---|
| livecam (node + Chromium) | ~14% of one core, ~340 MB |
| ViaProxy JVM | ~3% cpu, ~780 MB |
| GPU | untouched — SwiftShader renders on CPU |

Warm-up is ~12s from toggle to first frame (proxy start, spectator join, chunk
load, canvas render). Pressing "switch on" again while it is running restarts
the clock.

```sh
systemctl --user start emil-cam     # same thing without the dashboard
journalctl --user -u emil-cam -f
FPS=2 systemctl --user start emil-cam   # via an override; 1 fps is the default
```

### Pointing it

The controls under the frame are a CAD viewcube, not a flight stick: quick
selects plus nudges, no dragging. SpecCam is a spectator body, so "moving the
camera" is an rcon teleport — an angle you can name is worth far more than an
angle you have to fly to.

| | |
|---|---|
| `auto` | the default. livecam fans out around him and takes the first angle with a clear line of sight, so a forest canopy walks the cam down instead of parking it above the leaves. Unattended, this is the one you want. |
| `N` `E` `S` `W` | the camera's own compass bearing — `N` stands north of him and looks south. **World-anchored**: the shot holds still while he turns, which is the whole reason to pick an angle. |
| `behind` | a one-shot snap to over his shoulder, resolved from his facing at the moment you click and then held as a plain bearing. Deliberately not continuous — a camera that swings every time he looks around is unwatchable at 1 fps. Click it again after he turns. |
| `top` | straight down. |
| `⟲ ⟳` | orbit 45°. |
| `▲ ▼` | elevation, through `0° 15° 30° 50° 75° 89°` above his eye line. |
| `＋ −` | zoom, through `3 5 8 12 18 26` blocks. |
| `xray` | the wallhack: see-through terrain. On by default, and **not a view** — it changes no angle, and no angle changes it. |

**Once you have named an angle, nothing moves the camera off it but you.** An
orbit consults no block: it clips straight into the hillside if that is where
your angle lands, because a camera that dodges obstacles is a camera that
re-frames your shot on its own. Only `auto` still hunts for a clear line of
sight, which is its whole job.

Clipping in is watchable for two separate reasons, and they stack:

* chunk meshes carry only the faces that touch air, and those face away from
  you — so from inside rock you are looking straight out at the cave system,
  in full colour, lava and ore and all.
* `xray` draws chunk terrain translucent (20%, darkened so the haze it
  saturates to stays out of the way) and draws entities with depth testing off
  and last, so Emil and the mobs around him read through anything in front of
  them. It is a `page.evaluate` into the viewer page, re-applied twice a second
  because chunk sections and entities keep arriving.

Two more things that used to move the shot on their own, both fixed: a
world-anchored orbit is a fixed **offset**, so livecam places it with `execute at
<target> run tp SpecCam ~dx ~dy ~dz` and the framing survives him walking out of
mineflayer's entity-tracking range — where the old fallback teleported the camera
into his head. And the orbit follow tick re-places every 1.5 s rather than
waiting for two blocks of movement, so he no longer drifts across the frame
between jumps.

Above ground `xray` is worth turning off: a couple of translucent layers over a
bright sky is haze without information, and the crisp view is the better one.
Transparency also costs fill rate on SwiftShader — at 1 fps and view distance 6
that is nowhere near mattering, but if you raise `FPS` it is the first thing to
turn off.

The transport is a file, for the same reason the toggle is a unit: the
dashboard writes `control.json` into `$XDG_RUNTIME_DIR/emil-cam/`, livecam
polls its mtime every 300 ms and re-places on change. livecam echoes back the
rev it actually placed the shot for, which is what lets the dashboard nudge
from where the camera *is* rather than from what it last asked for — without
that, two quick clicks both compute from the pre-first-click angle and the
second silently undoes the first.

A view chosen while the camera is off is remembered and applied when it starts.

Teardown is belt-and-braces on purpose: `camctl.sh` traps EXIT to remove the
proxy container, and `emil-cam.service` has an `ExecStopPost` that removes it
again in case the script is SIGKILLed. An earlier version used `exec node`,
which replaced the shell and skipped the trap entirely — the camera stopped but
left the 780 MB JVM running forever. If you ever refactor this, don't `exec`.

## Talking to him

The chat box on the overview sends a line to the **Minecraft server**, not to
the bot process. It arrives at Emil as ordinary player chat and travels the
ordinary chat path: it wakes the brain, gets ranked for salience, lands in
`recent_chat`, and can be injected mid-turn as a `[meanwhile]` line. Anyone
else logged in sees it too, because it is chat.

That it needs no bot code at all is a happy accident of azalea's chat parsing.
`tellraw` produces a *system* message, and azalea runs a regex over system
messages to recover a sender (`^<(\w{1,16})> (.+)$` in `split_sender_and_content`),
because that is what vanilla chat looks like on the wire. So

```sh
docker exec minecraft rcon-cli 'tellraw @a {"text":"<Simon> come back up"}'
```

reaches the bot as a genuine chat message from `Simon` — indistinguishable, by
design, from a person typing it. The dashboard's chat box is that one command
with the escaping done properly.

The delivery split mirrors the camera exactly. `server.py` sanitizes the line
and appends it to `outbox.jsonl` in `$XDG_RUNTIME_DIR/emil-chat/`, then starts
`emil-chat.service`; `chatctl.py` is what holds the rcon reach. It renames the
outbox before draining it (atomic, so a message written mid-drain lands in a
fresh file rather than being truncated away), delivers each line, and appends
the outcome to `sent.jsonl` — which is the "sent" half of what the page shows.
It keeps draining until a pass comes back empty twice, because systemd merges a
start request into an already-running job and a second request cannot be relied
on to come back for a straggler. Nothing idles between messages.

His side of the conversation is not in `sent.jsonl` and never will be: a reply
is a `chat` action in the transcript, which the page is already tailing, so it
merges the two by timestamp.

**Who you are** is `DASH_OPERATOR` in the dashboard's environment, default
`Simon`, validated against `\w{1,16}`. It is never client-settable, and it must
not be Emil's own name — the bot drops chat from itself (the self-chat loop
guard), so a message sent under his name would vanish silently.

Chat is delivered whether or not the bot is running. The page says so rather
than letting a message look accepted and unanswered.

```sh
systemctl --user start emil-chat        # drain the outbox by hand
journalctl --user -u emil-chat -n 20
```

## Coupled to the real-server run

You never start these by hand. `run/live.sh` calls `ensure_dash` on start and
again on every restart-loop iteration, so the dashboard and the tunnel come up
with the run and heal themselves if either dies overnight. `run/live.sh status`
prints their state and the URL.

- `EMIL_NO_DASH=1 run/live.sh` — start the run without touching the dashboard.
- `run/live.sh stop` leaves the dashboard **up** on purpose: when the run dies,
  the page telling you it died is the thing you want. Take it down with
  `systemctl --user stop emil-dash cloudflared`.
- Both units are `enabled` with linger on, so they also survive a reboot on
  their own, whether or not a run is going.

## Operating it

```bash
systemctl --user status emil-dash          # the dashboard
systemctl --user status cloudflared        # the tunnel (user unit, not root)
cloudflared tunnel info emil-spark         # which edge colos it's connected to
journalctl --user -u emil-dash -f
journalctl --user -u cloudflared -f
```

## Adding a panel or a service

Panels are cheap: add a `GET /api/<thing>` to `server.py` and render it in
`static/app.js`. Prefer that over widening the tunnel.

**Do not** add a second `ingress` rule to reach some other local service unless
you have thought about what that service lets a caller do. The tunnel's safety
is entirely in the narrowness of that list — `service: http://127.0.0.1:8000`
would put an unauthenticated LLM endpoint on the internet behind nothing but
the Access cookie.
