/* emil-dash client. Polls the read-only API; renders four panels and a live
 * transcript tail. No writes anywhere — there is no endpoint to write to. */

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const clock = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString([], { hour12: false }) : "--:--:--");
const ago = (s) => (s == null ? "?" : s < 90 ? `${Math.round(s)}s ago` : `${Math.round(s / 60)}m ago`);
const gib = (mib) => (mib == null ? "?" : (mib / 1024).toFixed(1) + " GiB");

const KINDS = [
  ["turn", "turns", true],
  ["reasoning", "thinking", true],
  ["action", "tool calls", true],
  ["result", "results", true],
  ["event", "events", true],
  ["recall", "recall", false],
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

function renderPlan(s) {
  const players = (s.players_nearby || [])
    .map((p) => `<span class="chip">${esc(p.name)} ${p.dist}m ${esc(p.facing || "")}</span>`)
    .join("");
  const mobs = (s.hostile_mobs || [])
    .map((m) => `<span class="chip bad">${esc(typeof m === "string" ? m : m.name)}</span>`)
    .join("");
  $("plan-body").innerHTML = `
    <dl class="kv">
      <dt>plan</dt><dd><pre>${esc(s.plan || "—")}</pre></dd>
      <dt>next up</dt><dd><pre>${esc(s.progression || "—")}</pre></dd>
      <dt>craftable</dt><dd>${
        (s.craftable_now || []).length
          ? `<div class="chips">${(s.craftable_now || [])
              .map((c) => `<span class="chip">${esc(c)}</span>`)
              .join("")}</div>`
          : "<span class='dim'>nothing right now</span>"
      }</dd>
      <dt>players</dt><dd>${players ? `<div class="chips">${players}</div>` : "<span class='dim'>alone</span>"}</dd>
      <dt>hostiles</dt><dd>${mobs ? `<div class="chips">${mobs}</div>` : "<span class='dim'>none in sight</span>"}</dd>
      <dt>chat</dt><dd><pre>${esc((s.recent_chat || []).slice(-8).join("\n"))}</pre></dd>
    </dl>`;
  $("plan-age").textContent = s.last_turn_ts ? `last turn ${clock(s.last_turn_ts)}` : "";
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
      return `<div class="r-turn"><details><summary>${t} turn — what he sees</summary><pre>${esc(
        obs,
      )}</pre></details></div>`;
    }
    case "reasoning":
      return `<div class="row r-reasoning">${t}<span>${esc((r.text || "").trim())}</span></div>`;
    case "action":
      return `<div class="row r-action">${t}<span>▸ ${esc(r.name)}<span class="args">(${esc(
        fmtArgs(r.arguments),
      )})</span></span></div>`;
    case "result":
      return `<div class="row r-result${r.is_error ? " err" : ""}">${t}<span>&nbsp;&nbsp;↳ ${esc(
        r.content,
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
    case "recall":
      return `<div class="r-recall"><details><summary>${t} recall — ${
        (r.snippets || []).length
      } snippet(s)</summary><pre>${esc(
        (r.snippets || []).map((s) => `[${s.source}]\n${s.text}`).join("\n\n"),
      )}</pre></details></div>`;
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
  } catch {}
}

(async function main() {
  mountNav("/");
  renderLegend();
  renderFilters();
  $("cam-toggle").addEventListener("click", toggleCam);
  await Promise.all([pollStatus(), pollHealth(), pollBench(), pollTail(), pollCam(), pollContext()]);
  setInterval(pollTail, 2000);
  setInterval(pollStatus, 4000);
  setInterval(pollHealth, 5000);
  setInterval(pollCam, 3000);
  setInterval(pollContext, 6000);
  setInterval(pollBench, 60000);
})();
