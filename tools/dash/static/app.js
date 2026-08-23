/* emil-dash client. Polls the read-only API; renders four panels and a live
 * transcript tail. No writes anywhere — there is no endpoint to write to. */

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const clock = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString([], { hour12: false }) : "--:--:--");
const ago = (s) => (s == null ? "?" : s < 90 ? `${Math.round(s)}s ago` : `${Math.round(s / 60)}m ago`);
const gib = (mib) => (mib == null ? "?" : (mib / 1024).toFixed(1) + " GiB");

const KINDS = [
  ["turn", "→ observations", true],
  ["recall", "→ memory", true],
  ["injection", "→ [meanwhile]", true],
  ["result", "→ results", true],
  ["context", "⇢ served", true],
  ["round", "rounds", true],
  ["reasoning", "← thinking", true],
  ["text", "← speech", true],
  ["action", "← tool calls", true],
  ["event", "harness events", true],
  ["window", "window ops", true],
  ["repair", "repairs", false],
  ["speculation", "speculation", false],
];
const enabled = new Set(KINDS.filter((k) => k[2]).map((k) => k[0]));
let tailPos = 0;
let streamEpisode = null;

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

/* ------------------------------------------------------------ panels */

function renderEmil(s) {
  const y = s.you || {};
  const [x, yy, z] = y.pos || [];
  const hp = y.health ?? 0;
  const hunger = y.hunger ?? 0;
  const hpClass = hp > 14 ? "" : hp > 7 ? "warn" : "bad";
  $("emil-body").innerHTML = `
    <dl class="kv">
      <dt>state</dt><dd class="${s.running ? "ok" : "bad"}">${
        s.running ? "alive in-world" : "no writes — bot down?"
      } <span class="dim">· ${ago(s.seconds_since_write)}</span></dd>
      <dt>health</dt><dd>${hp.toFixed(1)} / 20 · hunger ${hunger}/20
        <div class="bar ${hpClass}"><i style="width:${(hp / 20) * 100}%"></i></div></dd>
      <dt>position</dt><dd>${x != null ? `(${x}, ${yy}, ${z})` : "?"} · ${esc(y.biome)} · ${esc(
        y.dimension,
      )}</dd>
      <dt>time</dt><dd>${esc((y.time || "").split(" (")[0])}</dd>
      <dt>holding</dt><dd>${esc(y.holding || "nothing")}</dd>
      <dt>inventory</dt><dd>${
        (y.inventory || []).length
          ? `<div class="chips">${y.inventory.map((i) => `<span class="chip">${esc(i)}</span>`).join("")}</div>`
          : "<span class='dim'>empty</span>"
      }</dd>
      <dt>last 400 rec</dt><dd>${s.turns_in_window} turns · ${s.calls_in_window} calls · err ${
        s.error_rate == null ? "—" : (s.error_rate * 100).toFixed(0) + "%"
      }</dd>
      <dt>supervisor</dt><dd class="${s.supervisor ? "ok" : "warn"}">${
        s.supervisor ? "run/live.sh running" : "not running"
      }</dd>
    </dl>`;
}

// Mirrors the CURRENT obs shape only (Simon, 2026-08-10): every row here is a
// channel Emil actually receives this era — plan, body state, hearing, the
// death pointer, the chat inbox. Dead channels (progression, craftable_now,
// players_nearby, hostile_mobs) are gone; sight is the `see` panel below.
function renderPlan(s) {
  const asText = (v) => (Array.isArray(v) ? v.join("\n") : v || "");
  const body = s.body || {};
  const queued = (body.queued || []).length ? ` · queued: ${body.queued.join(", ")}` : "";
  const sounds = (s.sounds || [])
    .map((x) => `<span class="chip">${esc(x)}</span>`)
    .join("");
  $("plan-body").innerHTML = `
    <dl class="kv">
      <dt>plan</dt><dd><pre>${esc(asText(s.plan) || "—")}</pre></dd>
      <dt>body</dt><dd>${esc(body.doing || "idle")}${esc(queued)}</dd>
      <dt>sounds</dt><dd>${sounds ? `<div class="chips">${sounds}</div>` : "<span class='dim'>quiet</span>"}</dd>
      <dt>death</dt><dd>${s.death ? `<span class="chip bad">${esc(s.death)}</span>` : "<span class='dim'>—</span>"}</dd>
      <dt>chat</dt><dd><pre>${esc((s.chat || []).slice(-8).join("\n") || "—")}</pre></dd>
    </dl>`;
  $("plan-age").textContent = s.last_turn_ts ? `last turn ${clock(s.last_turn_ts)}` : "";
}

// The `see` panorama, exactly the lines the obs carries, monospace so the
// matrix reads as a matrix. Nothing derived, nothing decorated.
function renderSee(s) {
  const lines = s.see || [];
  $("see-body").innerHTML = lines.length
    ? `<div class="pano"><pre>${esc(lines.join("\n"))}</pre></div>`
    : "<span class='dim'>no panorama in the newest observation</span>";
}

function renderBox(h) {
  const usedMib = (h.mem_total_mib || 0) - (h.mem_available_mib || 0);
  const memPct = h.mem_total_mib ? (usedMib / h.mem_total_mib) * 100 : 0;
  // 121 GiB unified: past ~85% the OOM killer starts taking out NetworkManager.
  const memClass = memPct > 85 ? "bad" : memPct > 70 ? "warn" : "";
  const v = h.vllm || {};
  $("box-body").innerHTML = `
    <dl class="kv">
      <dt>gpu</dt><dd>${esc(h.gpu?.util_pct || "?")}% util · ${esc(h.gpu?.temp_c || "?")}°C · ${esc(
        h.gpu?.power_w || "?",
      )} W</dd>
      <dt>memory</dt><dd>${gib(usedMib)} / ${gib(h.mem_total_mib)} unified
        <div class="bar ${memClass}"><i style="width:${memPct}%"></i></div></dd>
      <dt>disk</dt><dd>${(h.disk || []).join(" / ") || "?"}</dd>
      <dt>vllm</dt><dd class="${v.up ? "ok" : "bad"}">${
        v.up ? `${esc(v.model)} · ctx ${v.max_model_len}` : `down — ${esc(v.error)}`
      }</dd>
      <dt>throughput</dt><dd>${h.tokens_per_s != null ? h.tokens_per_s + " tok/s" : "<span class='dim'>idle</span>"}</dd>
      <dt>containers</dt><dd><div class="chips">${(h.containers || [])
        .map((c) => `<span class="chip">${esc(c.name)} · ${esc(c.status)}</span>`)
        .join("")}</div></dd>
      <dt>uptime</dt><dd class="dim">${esc(h.uptime)}</dd>
    </dl>`;
}

function renderBench(b) {
  const runs = (b.runs || []).slice(0, 8);
  if (!runs.length) return ($("bench-body").innerHTML = "<span class='dim'>no runs recorded</span>");
  $("bench-body").innerHTML = `
    <table>
      <thead><tr><th>run</th><th>suite</th><th>score</th><th>stages</th><th>err</th><th>model</th></tr></thead>
      <tbody>${runs
        .map((r) => {
          const cls = r.suite_score >= 0.8 ? "ok" : r.suite_score >= 0.4 ? "warn" : "bad";
          return `<tr>
            <td>${esc((r.run_id || "").replace("bench-", ""))}</td>
            <td>v${esc(r.suite_version)}</td>
            <td class="${cls}">${r.suite_score?.toFixed?.(2) ?? "—"}</td>
            <td>${r.stages_passed}/${r.stages_total}</td>
            <td>${r.error_rate != null ? (r.error_rate * 100).toFixed(0) + "%" : "—"}</td>
            <td class="dim">${esc(r.model)}${r.bot_dirty ? " ·dirty" : ""}</td>
          </tr>`;
        })
        .join("")}</tbody>
    </table>`;
}

/* ------------------------------------------------------------ context */

// Matches every rung of lc-agent's enforce_window ladder as it appears in the
// notice text, so the transcript flags them the same way the panel counts them.
const CTX_NOTICE = /evicted \d+ tool output|compacted context|trimmed \d+ oldest|dropped recall snippets|context hard reset/;

// The ladder in the order lc-agent escalates through it. Later rungs are more
// destructive, so they get louder colours: an eviction is routine
// housekeeping, a hard reset means he lost his conversation.
const LADDER = [
  ["evictions", "tool outputs evicted", ""],
  ["compactions", "context compacted", ""],
  ["trims", "oldest messages trimmed", "warn"],
  ["snippet_drops", "recall snippets shed", "warn"],
  ["hard_resets", "hard resets", "bad"],
  ["overruns", "context overruns (dead turns)", "bad"],
];

function renderContext(c) {
  const w = c.window || {};
  const est = c.estimate || {};
  const counts = (c.compression || {}).counts || {};
  const last = (c.compression || {}).last || {};
  const pct = c.fill_pct;
  const guardPct = w.guard_pct ?? 90;
  // The bar is scaled to the agent budget; the guard line is where the
  // backstop starts cutting, which is the number that actually matters.
  const fillClass = pct == null ? "" : pct >= guardPct ? "bad" : pct >= guardPct - 20 ? "warn" : "";

  const rungs = LADDER.map(([key, label, cls]) => {
    const n = counts[key] || 0;
    const l = last[key];
    const when = l?.ts ? ` <span class="dim">last ${clock(l.ts)}</span>` : "";
    return `<tr><td class="${n ? cls : "dim"}">${n.toLocaleString()}</td><td class="${
      n ? "" : "dim"
    }">${label}${n ? when : ""}</td></tr>`;
  }).join("");

  const real = c.last_real_prompt;
  const lastCompact = last.compactions
    ? `${last.compactions.before.toLocaleString()} → ${last.compactions.after.toLocaleString()} tok at ${clock(
        last.compactions.ts,
      )}`
    : "—";

  $("context-body").innerHTML = `
    <dl class="kv">
      <dt>carrying</dt><dd>${
        est.tokens == null ? "?" : "~" + est.tokens.toLocaleString() + " tok"
      } of ${(w.agent_budget || 0).toLocaleString()} budget${pct == null ? "" : ` · ${pct}%`}
        <div class="bar ${fillClass}"><i style="width:${Math.min(100, pct || 0)}%"></i></div>
        <div class="guard"><span style="left:${guardPct}%"></span></div>
        <span class="dim">guard at ${guardPct}% (~${(w.guard_tokens || 0).toLocaleString()} tok) — compression starts here</span>
      </dd>
      <dt>history</dt><dd>${est.messages ?? "?"} messages · ${(est.chars ?? 0).toLocaleString()} chars
        <span class="dim">(estimate excludes tool specs — the harness sees slightly more)</span></dd>
      <dt>serve window</dt><dd>${(w.serve_max_model_len || 0).toLocaleString()} tok hard limit · ${(
        w.max_output || 0
      ).toLocaleString()} reserved for output</dd>
      <dt>last compaction</dt><dd>${lastCompact}</dd>
      <dt>last real prompt</dt><dd>${
        real
          ? `<span class="bad">${real.input_tokens.toLocaleString()} tok</span> + ${real.output_reserved.toLocaleString()} output
             &gt; ${real.limit.toLocaleString()} hard limit at ${clock(real.ts)}
             <div class="bar bad"><i style="width:${Math.min(100, (100 * (real.input_tokens + real.output_reserved)) / real.limit)}%"></i></div>
             <span class="dim">measured, not estimated — the serve only reveals it by refusing the turn</span>`
          : "<span class='dim'>none — no turn has overflowed the serve window</span>"
      }</dd>
    </dl>
    <table style="margin-top:10px">${rungs}</table>
    <p class="dim" style="margin-top:8px">~${(
      (c.compression || {}).saved_tokens_est || 0
    ).toLocaleString()} tokens reclaimed this session</p>`;
}

async function pollContext() {
  try {
    renderContext(await getJSON("/api/context"));
  } catch {}
}

/* ------------------------------------------------------------ camera */

let camOn = false;
let camTimer = null;

function renderCam(c) {
  camOn = c.unit === "active";
  const btn = $("cam-toggle");
  const img = $("cam-frame");
  btn.disabled = false;
  btn.textContent = camOn ? "switch off" : "switch on";
  btn.classList.toggle("on", camOn);

  let label = c.state;
  if (camOn && c.auto_stop_in_s != null) label += ` · auto-off in ${Math.ceil(c.auto_stop_in_s / 60)}m`;
  if (c.frames) label += ` · ${c.frames} frames`;
  if (c.pos) label += ` · (${c.pos.join(", ")})`;
  if (c.error) label += ` · ${c.error}`;
  $("cam-state").textContent = label;

  const hasFrame = camOn && c.frame_age_s != null && c.frame_age_s < 30;
  img.hidden = !hasFrame;
  $("cam-hint").hidden = hasFrame;
  if (!hasFrame && camOn) {
    $("cam-hint").textContent =
      c.state === "error"
        ? `camera error: ${c.error || "see journalctl --user -u emil-cam"}`
        : "warming up — proxy, spectator join and the first render take ~20s…";
  } else if (!camOn) {
    $("cam-hint").textContent =
      "Off by default — filming costs a headless browser and a proxy container. " +
      "Switches itself off after 15 minutes.";
  }

  renderCamView(c.view, camOn);

  // Frame refresh runs only while the camera is on.
  if (hasFrame && !camTimer) {
    camTimer = setInterval(() => {
      $("cam-frame").src = `/cam/frame.jpg?t=${Date.now()}`;
    }, 1000);
    $("cam-frame").src = `/cam/frame.jpg?t=${Date.now()}`;
  } else if (!hasFrame && camTimer) {
    clearInterval(camTimer);
    camTimer = null;
  }
}

// Which quick-select, if any, describes the view we are actually in. The camera
// reports a bearing, so "N" lights up whether you got there by pressing N or by
// orbiting round to it — the buttons read as state, not as a log of clicks.
const CAM_COMPASS = { 0: "n", 90: "e", 180: "s", 270: "w" };

function camActive(v) {
  if (!v || v.mode !== "orbit") return "auto";
  if (v.anchor === "behind") return "behind"; // still snapping; the bearing isn't real yet
  if (v.el >= 89) return "top";
  return CAM_COMPASS[Math.round(v.az) % 360] || null;
}

function renderCamView(v, on) {
  $("cam-ctl").hidden = !on;
  if (!on) return;
  const act = camActive(v);
  for (const b of document.querySelectorAll(".cam-act")) {
    // xray is a setting, not one of the mutually-exclusive quick selects, so it
    // lights up on its own state and never goes dark because you picked a view.
    if (b.dataset.act !== "xray") b.classList.toggle("on", b.dataset.act === act);
    b.disabled = false;
  }
  $("cam-xray").classList.toggle("on", !!(v && v.xray));
  // A view we asked for but the camera has not placed yet is shown greyed: the
  // frame on screen is still the old angle, and saying otherwise would read as
  // the controls having no effect.
  const pending = v && !v.applied;
  $("cam-view").classList.toggle("pending", !!pending);
  $("cam-view").textContent =
    (!v || v.mode !== "orbit"
      ? "auto — follows him from whichever angle is unobstructed"
      : v.anchor === "behind" && !v.applied
        ? "swinging round behind him…"
        : `from ${compassName(v.az)} ${Math.round(v.az)}° · ${Math.round(v.el)}° up · ${Math.round(v.dist)}m` +
          (pending ? " …" : "")) + (v && v.xray ? " · xray" : "");
}

function compassName(az) {
  const names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return names[Math.round((((az % 360) + 360) % 360) / 45) % 8];
}

async function camAct(action) {
  const btns = [...document.querySelectorAll(".cam-act")];
  btns.forEach((b) => (b.disabled = true));
  try {
    const r = await fetch("/api/cam/view", {
      method: "POST",
      headers: { "X-Emil-Dash": "1", "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    });
    const d = await r.json();
    // An error body parses just as well as a good one, and feeding it to
    // renderCam would read as `unit: undefined` — the whole panel would vanish
    // and claim the camera is off while it is plainly still filming.
    if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
    renderCam(d);
  } catch (e) {
    $("cam-view").textContent = `view failed: ${e.message}`;
    btns.forEach((b) => (b.disabled = false));
  }
}

async function toggleCam() {
  const btn = $("cam-toggle");
  btn.disabled = true;
  btn.textContent = camOn ? "stopping…" : "starting…";
  try {
    const r = await fetch(`/api/cam/${camOn ? "stop" : "start"}`, {
      method: "POST",
      headers: { "X-Emil-Dash": "1" }, // CSRF guard; see server.py do_POST
    });
    renderCam(await r.json());
  } catch (e) {
    $("cam-state").textContent = `toggle failed: ${e.message}`;
    btn.disabled = false;
  }
}

async function pollCam() {
  try {
    renderCam(await getJSON("/api/cam"));
  } catch {}
}

/* ------------------------------------------------------------ transcript */

// Provenance. Every line in the stream comes from one of four places, and
// confusing them is the main way this log misleads — "not executed — place_block
// with Torch has now failed 4 times" reads like the game talking, but it is the
// harness's own coaching text. Verified against the emitters:
//   emil    — the model, and only the model: its reasoning and its tool calls
//             (bot/src/brain.rs NpcSink::reasoning / tool_started)
//   harness — the bot + lc-agent: the observation it assembles, the RAG recall
//             it injects, tool RESULTS (the prose is written by bot/src/skills.rs,
//             not the server), name repairs, speculation, the compression
//             ladder's notices, turn_mode and salience
//   world   — the Minecraft server: deaths and respawns (bot/src/observe.rs
//             GameEvent). Other players' chat arrives inside the observation.
//   serve   — vLLM itself: model_error, e.g. the 400 on an oversized prompt
const WORLD_EVENTS = new Set(["died", "respawned"]);
const SERVE_EVENTS = new Set(["model_error"]);

function sourceOf(r) {
  if (r.kind === "reasoning" || r.kind === "action") return "emil";
  if (r.kind === "event") {
    if (WORLD_EVENTS.has(r.event)) return "world";
    if (SERVE_EVENTS.has(r.event)) return "serve";
  }
  return "harness";
}

const SOURCES = {
  emil: "the model — its thinking and the tool calls it emitted",
  harness: "the bot + lc-agent — observations, recall, tool results, repairs, compression",
  world: "the Minecraft server — deaths, respawns",
  serve: "vLLM — model/transport errors",
};

function fmtArgs(a) {
  if (!a || typeof a !== "object") return "";
  return Object.entries(a)
    .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
    .join(", ");
}

// The live feed is a RAW LLM I/O log (Simon, 2026-08-09): every row is the
// exact bytes crossing the model boundary, marked by direction — `→ llm` is
// input (observation, memory, [meanwhile], tool results), `← llm` is output
// (thinking, speech, tool calls), `⇢` marks the request going out. Nothing
// collapsed, nothing paraphrased, no interpreting labels.
function renderRecord(r) {
  const src = sourceOf(r);
  const t =
    `<span class="ts">${clock(r.ts)}</span>` +
    `<span class="src src-${src}" title="${SOURCES[src]}">${src}</span>`;
  switch (r.kind) {
    case "turn": {
      let obs = r.obs;
      try {
        obs = JSON.stringify(JSON.parse(r.obs), null, 1);
      } catch {}
      const label = r.nudge ? "→ llm · retry nudge" : "→ llm · observation";
      return `<div class="r-turn r-io">${t}<span class="dir">${label}</span><pre>${esc(
        obs,
      )}</pre></div>`;
    }
    case "recall":
      return `<div class="r-io">${t}<span class="dir">→ llm · memory (${
        (r.snippets || []).length
      })</span><pre>${esc(
        (r.snippets || []).map((s) => `[${s.source}]\n${s.text}`).join("\n\n"),
      )}</pre></div>`;
    case "injection":
      return `<div class="r-io">${t}<span class="dir">→ llm · [meanwhile]</span><pre>${esc(
        (r.text || "").trim(),
      )}</pre></div>`;
    case "result":
      return `<div class="row r-result${r.is_error ? " err" : ""}">${t}<span>→ llm ↳ ${esc(
        r.content,
      )}</span></div>`;
    case "context":
      return `<div class="row r-meta">${t}<span>⇢ request sent — ~${esc(
        r.est_tokens,
      )} est tokens (${esc(String(r.hash || "").slice(0, 8))})</span></div>`;
    case "round":
      return `<div class="row r-meta">${t}<span>── round ${esc(r.n)}</span></div>`;
    case "reasoning":
      return `<div class="r-io r-think">${t}<span class="dir">← llm · think</span><pre>${esc(
        (r.text || "").trim(),
      )}</pre></div>`;
    case "text":
      return `<div class="row r-action">${t}<span>← llm · say: ${esc(r.text)}</span></div>`;
    case "action":
      return `<div class="row r-action">${t}<span>← llm ▸ ${esc(r.name)} ${esc(
        JSON.stringify(r.arguments ?? {}),
      )}</span></div>`;
    case "event": {
      // Compression-ladder notices are the load-bearing ones — they explain why
      // he suddenly forgot something. Mark them out from ordinary notices.
      const ctx = r.event === "notice" && CTX_NOTICE.test(r.detail || "");
      const hard = /hard reset/.test(r.detail || "");
      return `<div class="row ${ctx ? (hard ? "r-context hard" : "r-context") : "r-event"}">${t}<span>${
        ctx ? "[ctx]" : "•"
      } ${esc(r.event)}${r.detail ? ": " + esc(r.detail) : ""}</span></div>`;
    }
    case "window":
      return `<div class="row r-meta">${t}<span>· window ${esc(
        JSON.stringify(Object.fromEntries(Object.entries(r).filter(([k]) => !["kind", "ts", "ts_ms"].includes(k)))),
      )}</span></div>`;
    case "repair":
      return `<div class="row r-meta">${t}<span>↻ repair ${esc(r.tool)}: ${esc(r.raw)} → ${esc(
        r.canonical,
      )} (${esc(r.repair)}${r.applied ? ", applied" : ""})</span></div>`;
    case "speculation":
      return `<div class="row r-meta">${t}<span>⤳ speculated ${esc(r.tool)} ${esc(
        r.resolved ?? r.raw_mention ?? "",
      )} — ${r.matched ? "hit" : "miss"}, ${esc(r.headstart_ms)}ms head start</span></div>`;
    default:
      return "";
  }
}

function appendRecords(records) {
  const el = $("stream");
  const html = records
    .filter((r) => enabled.has(r.kind))
    .map(renderRecord)
    .join("");
  if (!html) return;
  el.insertAdjacentHTML("beforeend", html);
  // Keep the DOM bounded on a long-running session.
  while (el.childElementCount > 4000) el.removeChild(el.firstElementChild);
  if ($("follow").checked) el.scrollTop = el.scrollHeight;
}

/* ------------------------------------------------------------ chat */

// Both halves of the conversation, merged by timestamp. Ours comes from
// /api/chat (what the delivery unit actually managed to send); his comes from
// the transcript we are already tailing — a `chat` action IS him speaking, and
// there is no second place to read it from.
let chatSent = [];
let chatHeard = [];
let chatMeta = { from: "you", npc_running: true };

// An `action` row is written when a call STARTS, so it is also there for the
// chat lines that never left his mouth: the ones the repeat-chat guard refused
// ("not sent — nearly identical to something you just said") and the ones a
// round abort cancelled. Printing those would put exactly the spam that guard
// exists to suppress back on screen, so pair each call with its result and keep
// only what the world actually heard.
let pendingSaid = null;

function noteHisChat(records) {
  let added = false;
  for (const r of records) {
    if (r.kind === "action" && r.name === "chat" && r.arguments && r.arguments.message) {
      pendingSaid = { ts: r.ts, text: r.arguments.message };
    } else if (r.kind === "result" && r.name === "chat" && pendingSaid) {
      if (!r.is_error) {
        chatHeard.push(pendingSaid);
        added = true;
      }
      pendingSaid = null;
    }
  }
  if (!added) return;
  chatHeard = chatHeard.slice(-100);
  renderChat();
}

function renderChat() {
  const rows = [
    ...chatSent.map((m) => ({ ts: m.ts, who: chatMeta.from, text: m.text, mine: true, ok: m.ok })),
    ...chatHeard.map((m) => ({ ts: m.ts, who: "Emil", text: m.text, mine: false, ok: true })),
  ].sort((a, b) => a.ts - b.ts);

  const el = $("chat-log");
  const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  el.innerHTML = rows.length
    ? rows
        .map(
          (r) =>
            `<div class="${r.mine ? "mine" : ""} ${r.ok ? "" : "failed"}">` +
            `<span class="who">&lt;${esc(r.who)}&gt;</span> ${esc(r.text)}` +
            (r.ok ? "" : " <span class='dim'>— not delivered</span>") +
            `</div>`,
        )
        .join("")
    : `<div class="empty">nothing said yet</div>`;
  if (atBottom) el.scrollTop = el.scrollHeight;

  $("chat-state").textContent = chatMeta.npc_running
    ? `as ${chatMeta.from}`
    : `as ${chatMeta.from} · he is not running — nobody will answer`;
}

async function pollChat() {
  try {
    const d = await getJSON("/api/chat");
    chatMeta = d;
    chatSent = d.sent || [];
    renderChat();
  } catch {}
}

async function sendChat(e) {
  e.preventDefault();
  const input = $("chat-text");
  const text = input.value.trim();
  if (!text) return;
  const btn = $("chat-send");
  btn.disabled = true;
  input.disabled = true;
  try {
    const r = await fetch("/api/chat/send", {
      method: "POST",
      headers: { "X-Emil-Dash": "1", "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    chatMeta = d;
    chatSent = d.sent || [];
    input.value = "";
    renderChat();
  } catch (err) {
    $("chat-state").textContent = `send failed: ${err.message}`;
  } finally {
    btn.disabled = false;
    input.disabled = false;
    input.focus();
  }
}

function renderLegend() {
  $("legend").innerHTML = Object.entries(SOURCES)
    .map(([k, desc]) => `<span><b class="src-${k}">${k}</b> — ${desc}</span>`)
    .join("");
}

function renderFilters() {
  $("filters").innerHTML = KINDS.map(
    ([k, label]) =>
      `<label><input type="checkbox" data-kind="${k}" ${enabled.has(k) ? "checked" : ""}/> ${label}</label>`,
  ).join("");
  $("filters")
    .querySelectorAll("input")
    .forEach((el) =>
      el.addEventListener("change", () => {
        el.checked ? enabled.add(el.dataset.kind) : enabled.delete(el.dataset.kind);
        // Filters apply to what arrives next; reload to re-render history.
        $("stream").innerHTML = "";
        tailPos = 0;
        pollTail();
      }),
    );
}

/* ------------------------------------------------------------ polling */

let failures = 0;
function pulse(state, text) {
  const el = $("pulse");
  el.className = `pulse ${state}`;
  el.textContent = text;
}

async function pollStatus() {
  try {
    const s = await getJSON("/api/status");
    renderEmil(s);
    renderPlan(s);
    renderSee(s);
    failures = 0;
    pulse(s.running ? "live" : "stale", `${s.episode} · ${ago(s.seconds_since_write)}`);
  } catch (e) {
    pulse("down", `api unreachable (${++failures})`);
  }
}

async function pollHealth() {
  try {
    renderBox(await getJSON("/api/health"));
  } catch {}
}

async function pollBench() {
  try {
    renderBench(await getJSON("/api/bench"));
  } catch {}
}

async function pollTail() {
  try {
    // On the first poll of a session, start near the end rather than replaying
    // megabytes of history into the DOM.
    const d = await getJSON(`/api/tail?pos=${tailPos}`);
    if (streamEpisode && d.episode !== streamEpisode) {
      // A restart opened a new episode — start the pane fresh.
      $("stream").innerHTML = `<div class="row r-meta"><span>— new session ${esc(
        d.episode,
      )} —</span></div>`;
      tailPos = 0;
    }
    streamEpisode = d.episode;
    $("stream-ep").textContent = d.episode || "";
    const records = tailPos === 0 ? d.records.slice(-600) : d.records;
    tailPos = d.pos;
    appendRecords(records);
    noteHisChat(records);
  } catch {}
}

(async function main() {
  mountNav("/");
  renderLegend();
  renderFilters();
  $("cam-toggle").addEventListener("click", toggleCam);
  for (const b of document.querySelectorAll(".cam-act")) {
    b.addEventListener("click", () => camAct(b.dataset.act));
  }
  $("chat-form").addEventListener("submit", sendChat);
  await Promise.all([
    pollStatus(), pollHealth(), pollBench(), pollTail(), pollCam(), pollContext(), pollChat(),
  ]);
  setInterval(pollTail, 2000);
  setInterval(pollStatus, 4000);
  setInterval(pollHealth, 5000);
  setInterval(pollCam, 3000);
  setInterval(pollChat, 5000);
  setInterval(pollContext, 6000);
  setInterval(pollBench, 60000);
})();
