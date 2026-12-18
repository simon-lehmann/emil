/* emil-dash live page: the harness turn by turn.
 *
 * One episode's rows (every kind) are loaded from /api/clef and kept in
 * memory. Two views over them:
 *   turns   — a timeline (decisions, goal changes, chat, events) and an
 *             inspector for one decision: the picture Clef was shown, the text
 *             state and question, every option's probability, what the body
 *             did, the chat wheel and what was said, the raw row.
 *   raw log — every row as written, filterable by kind and text.
 * Plus the cards on top: the LLM's goal, Emil now, box, chat, camera. */
mountNav("/");

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const clock = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString([], { hour12: false }) : "--:--:--");
const ago = (s) => (s == null ? "?" : s < 90 ? `${Math.round(s)}s ago` : s < 5400 ? `${Math.round(s / 60)}m ago` : `${(s / 3600).toFixed(1)}h ago`);
const gib = (mib) => (mib == null ? "?" : (mib / 1024).toFixed(1) + " GiB");
const now = () => Date.now() / 1000;

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

/* ------------------------------------------------------------ state */

const S = {
  ep: null, pos: null, start: null, menu: null,
  rows: [],                // every row of the loaded window, oldest first
  steps: new Map(),        // step -> clef row
  rel: new Map(),          // step -> rows of other kinds carrying that step
  sel: null,               // selected step
  q: "",
  tab: "turns",
  episodes: [],
};

const TL_FILTERS = [
  ["step", "decisions", true],
  ["goal", "goal changes", true],
  ["goalsame", "goal repeats", false],
  ["chat", "chat", true],
  ["event", "events", true],
  ["other", "other", false],
];
const tlOn = new Set(TL_FILTERS.filter((f) => f[2]).map((f) => f[0]));
const rawOff = new Set();
const TL_MAX = 1500;
const RAW_MAX = 1500;

function tlClass(r) {
  switch (r.kind) {
    case "clef": return "step";
    case "thought": return r.changed === false ? "goalsame" : "goal";
    case "said": case "clef_wheel": case "clef_type": return "chat";
    case "event": return "event";
    default: return "other";
  }
}

function probsOf(p) {
  if (!p) return {};
  if (typeof p === "object") return p;
  try { return JSON.parse(String(p).replace(/'/g, '"')); } catch { return {}; }
}

function ingest(records) {
  for (const r of records) {
    if (r.kind === "clef_menu") S.menu = r;
    if (r.kind === "clef_screen_menu") S.screenMenu = r;
    if (r.kind === "clef" && r.step != null) S.steps.set(r.step, r);
    else if (r.step != null) {
      if (!S.rel.has(r.step)) S.rel.set(r.step, []);
      S.rel.get(r.step).push(r);
    }
  }
}

function matches(r) {
  if (!S.q) return true;
  return JSON.stringify(r).toLowerCase().includes(S.q);
}

/* ------------------------------------------------------------ cards on top */

function renderGoal() {
  let last = null, set = null;
  for (let i = S.rows.length - 1; i >= 0; i--) {
    const r = S.rows[i];
    if (r.kind !== "thought") continue;
    if (!last) last = r;
    if (r.changed !== false && (!set || r.text === last.text)) { set = r; if (r.text === last.text) break; }
  }
  if (!last) { $("goal").innerHTML = `<span class="dim">no goal yet</span>`; return; }
  const since = set && set.text === last.text ? set.ts : last.ts;
  $("goal").innerHTML = `${esc(last.text)}<span class="dim">set ${ago(now() - since)} · re-affirmed ${ago(now() - last.ts)}</span>`;
}

function parseState(state) {
  const out = {};
  for (const line of String(state || "").split("\n")) {
    let m;
    if ((m = line.match(/^Health (\S+)\/20, food (\S+)\/20(?:, air (\S+))?/))) Object.assign(out, { hp: m[1], food: m[2], air: m[3] });
    else if ((m = line.match(/^Hotbar \(selected in brackets\): (.*)$/))) out.hotbar = m[1];
    else if ((m = line.match(/^Crosshair: (.*)$/))) out.crosshair = m[1];
  }
  return out;
}

function hotbarHtml(h) {
  if (!h) return "";
  return `<div class="hotbar">${h.split(", ").map((s) => {
    const sel = s.startsWith("[");
    return `<span class="${sel ? "sel" : ""}">${esc(s.replace(/[[\]]/g, ""))}</span>`;
  }).join("")}</div>`;
}

function renderEmil() {
  const last = [...S.steps.values()].pop();
  if (!last) { $("emil").innerHTML = `<span class="dim">no decisions yet</span>`; return; }
  // Health, food, hotbar and crosshair are drawn in the picture; the row logs them in words as `hud`.
  const st = parseState(`${last.state}\n${last.hud || ""}`);
  const deaths = S.rows.filter((r) => r.kind === "event" && r.event === "died");
  const hp = parseFloat(st.hp);
  const hpClass = hp > 14 ? "" : hp > 7 ? "warn" : "bad";
  $("now-age").textContent = `turn #${last.step} · ${ago(now() - last.ts)}`;
  $("emil").innerHTML = `<dl class="kv">
    <dt>health</dt><dd>${esc(st.hp ?? "?")} / 20 · food ${esc(st.food ?? "?")}/20${st.air ? ` · air ${esc(st.air)}/10` : ""}
      <div class="bar ${hpClass}"><i style="width:${(hp / 20) * 100 || 0}%"></i></div></dd>
    <dt>hotbar</dt><dd>${hotbarHtml(st.hotbar) || "?"}</dd>
    <dt>crosshair</dt><dd>${esc(st.crosshair ?? "?")}</dd>
    <dt>last</dt><dd><b class="ok">${esc(last.choice)}</b> → ${esc(last.outcome)}</dd>
    ${last.skill ? `<dt>skill</dt><dd>${esc(last.skill)}</dd>` : ""}
    <dt>deaths</dt><dd>${deaths.length}${deaths.length ? ` <span class="dim">· last ${ago(now() - deaths[deaths.length - 1].ts)}: ${esc(deaths[deaths.length - 1].detail)}</span>` : ""}</dd>
  </dl>`;
}

function renderLive() {
  const e = S.episodes.find((x) => x.id === S.ep);
  const lastTs = S.rows.length ? S.rows[S.rows.length - 1].ts : null;
  const age = lastTs ? now() - lastTs : null;
  const recent = [...S.steps.values()].filter((r) => now() - r.ts < 60).length;
  const live = age != null && age < 30;
  $("dot").className = `live-dot ${live ? "on" : e && e.live ? "stale" : ""}`;
  $("liveinfo").textContent = `${e ? e.npc : "?"} · ${live ? "live" : "idle"} · last row ${ago(age)} · ${recent} turns/min`;
}

/* ------------------------------------------------------------ timeline */

function tlLine(r) {
  const c = tlClass(r);
  const t = `<span class="t">${clock(r.ts)}</span>`;
  switch (r.kind) {
    case "clef":
      return `<div class="e step ${r.step === S.sel ? "sel" : ""}" data-step="${r.step}">${t}<span><span class="c">#${r.step} ${r.screen ? `▣ ${esc(r.screen)} ` : ""}${esc(r.choice)}</span> <span class="o">→ ${esc(r.outcome)}</span></span></div>`;
    case "thought":
      return `<div class="e goal ${c === "goalsame" ? "same" : ""}">${t}<span>◆ ${c === "goalsame" ? "goal kept" : "goal"}: ${esc(r.text)}</span></div>`;
    case "said":
      return `<div class="e said" data-step="${r.step ?? ""}">${t}<span>💬 ${r.sent === false ? "NOT SENT " : ""}${r.pick ? `[${esc(r.pick)}] ` : ""}${esc(r.text)}</span></div>`;
    case "clef_wheel":
      return `<div class="e said">${t}<span>⊙ wheel #${r.step}: ${esc(r.pick)}</span></div>`;
    case "clef_type":
      return `<div class="e said">${t}<span>⌨ #${r.step} typed ${esc(r.pick)}</span></div>`;
    case "event":
      return `<div class="e ev">${t}<span>✖ ${esc(r.event)}: ${esc(r.detail)}</span></div>`;
    default:
      return `<div class="e other">${t}<span>${esc(r.kind)}</span></div>`;
  }
}

function renderTimeline() {
  const tl = $("tl");
  const oldTop = tl.scrollTop, oldH = tl.scrollHeight;
  const out = [];
  for (let i = S.rows.length - 1; i >= 0 && out.length < TL_MAX; i--) {
    const r = S.rows[i];
    if (!tlOn.has(tlClass(r)) || !matches(r)) continue;
    out.push(tlLine(r));
  }
  tl.innerHTML = out.join("") + (S.start ? `<div class="more"><button class="btn" id="older">load older</button></div>` : "");
  if ($("older")) $("older").onclick = loadOlder;
  // Keep the reader's place when rows arrive above it.
  if (oldTop > 0) tl.scrollTop = oldTop + (tl.scrollHeight - oldH);
}

/* ------------------------------------------------------------ inspector */

function bars(probs, pick) {
  return Object.entries(probsOf(probs)).sort((a, b) => b[1] - a[1]).map(([id, p]) =>
    `<div class="pb ${id === pick ? "pick" : ""}"><span>${esc(id)}</span><span class="track"><span class="fill" style="width:${(p * 100).toFixed(1)}%"></span></span><span class="n">${(p * 100).toFixed(1)}%</span></div>`).join("");
}

function frameUrl(name) {
  return `/api/clef/frame?ep=${encodeURIComponent(S.ep)}&name=${encodeURIComponent(name)}`;
}

function renderInspector() {
  const el = $("insp");
  const r = S.steps.get(S.sel);
  if (!r) { el.innerHTML = `<div class="dim">${S.steps.size ? "pick a decision in the timeline" : "waiting for the first turn…"}</div>`; return; }
  const rel = S.rel.get(r.step) || [];
  const wheel = rel.find((x) => x.kind === "clef_wheel");
  const said = rel.filter((x) => x.kind === "said");
  const typed = rel.filter((x) => x.kind === "clef_type");
  const img = r.frame
    ? `<img src="${frameUrl(r.frame)}" alt="what Clef saw at #${r.step}" onerror="this.outerHTML='<div class=&quot;none dim&quot;>frame not kept</div>'">`
    : `<div class="none dim">no frame recorded</div>`;
  const raw = { ...r };
  el.innerHTML = `
    <div class="insp-head">
      <span class="big">#${r.step}</span><span class="dim">${clock(r.ts)}</span>
      <span>picked <span class="choice">${esc(r.choice)}</span></span>
      ${r.skill ? `<span class="chip">skill ${esc(r.skill)}</span>` : ""}
      ${r.screen ? `<span class="chip">screen ${esc(r.screen)}</span>` : ""}
      ${r.pointer ? `<span class="chip" title="${esc(JSON.stringify(r.pointer))}">mouse ${esc(r.pointer.mouse ?? "")} @ ${esc(r.pointer.x)},${esc(r.pointer.y)}</span>` : ""}
      <span class="insp-nav">
        <button class="btn" data-go="-1" title="older (k / ←)">◀</button>
        <button class="btn" data-go="1" title="newer (j / →)">▶</button>
        <button class="btn" data-go="latest" title="latest + follow (g)">latest</button>
      </span>
    </div>
    <div class="insp-grid">
      <div>
        ${(r.past_frames || []).length ? `<div class="past">${r.past_frames.map((f, i) => {
          const pr = S.steps.get(Number(f));
          return `<figure><img loading="lazy" src="${frameUrl(f)}" alt="picture ${i + 1}"><figcaption>Picture ${i + 1} · #${Number(f)}${pr ? ` → ${esc(pr.choice)}` : ""}</figcaption></figure>`;
        }).join("")}<figure class="cur-note"><figcaption>Picture ${r.past_frames.length + 1} · now ↓</figcaption></figure></div>` : ""}
        <div class="frame">${img}</div>
        <div class="sect"><h3>body</h3><div class="outcome"><b>${esc(r.choice)}</b> → ${esc(r.outcome)}</div>
          <div class="timing">picture ${r.snap_ms ?? "?"} ms · clef ${Math.round(r.clef_ms ?? 0)} ms · whole step ${r.step_ms ?? "?"} ms</div></div>
        ${wheel || said.length || typed.length ? `<div class="sect"><h3>chat</h3>
          ${wheel ? `<div class="q">${esc("Which message does Emil send?")} → <b>${esc(wheel.pick)}</b></div><div class="bars">${bars(wheel.probs, wheel.pick)}</div>` : ""}
          ${said.map((s) => `<div class="rel">${s.sent === false ? "<b class='bad'>not sent</b> " : "said "}“${esc(s.text)}”</div>`).join("")}
          ${typed.map((t) => `<div class="rel">typed “${esc(t.draft)}” + <b>${esc(t.pick)}</b></div>`).join("")}
        </div>` : ""}
        ${r.hud ? `<div class="sect"><h3>harness → clef · drawn in the picture (HUD + F3), in words</h3><pre>${esc(r.hud)}</pre></div>` : ""}
        <div class="sect"><h3>harness → clef · text state</h3><pre>${esc(r.state)}</pre></div>
      </div>
      <div>
        <div class="sect" style="margin-top:0"><h3>clef → harness · every option</h3>
          <div class="q">${esc(r.instructions || (r.screen && S.screenMenu ? S.screenMenu.instructions : S.menu && S.menu.instructions) || "Which control does Emil press next?")}</div>
          <div class="bars">${bars(r.probs || Object.fromEntries(r.top || []), r.choice)}</div>
          ${r.skill_top ? `<div class="q" style="margin-top:10px">skill: ${r.skill_top.map(([k, p]) => `${esc(k)} ${(p * 100).toFixed(0)}%`).join(" · ")}</div>` : ""}
        </div>
        <details class="sect"><summary class="dim">raw row</summary><pre>${esc(JSON.stringify(raw, null, 2))}</pre></details>
        ${rel.length ? `<details class="sect"><summary class="dim">${rel.length} related rows</summary><pre>${esc(rel.map((x) => JSON.stringify(x)).join("\n"))}</pre></details>` : ""}
      </div>
    </div>`;
  el.querySelectorAll("[data-go]").forEach((b) => (b.onclick = () => go(b.dataset.go)));
}

function select(step, { scroll = true, fromUser = true } = {}) {
  if (!S.steps.has(step)) return;
  S.sel = step;
  if (fromUser) $("follow").checked = step === lastStep();
  document.querySelectorAll("#tl .e.sel").forEach((e) => e.classList.remove("sel"));
  const line = document.querySelector(`#tl .e.step[data-step="${step}"]`);
  if (line) { line.classList.add("sel"); if (scroll) line.scrollIntoView({ block: "nearest" }); }
  renderInspector();
  history.replaceState(null, "", `#ep=${encodeURIComponent(S.ep)}&step=${step}`);
}

function lastStep() {
  let m = null;
  for (const k of S.steps.keys()) if (m == null || k > m) m = k;
  return m;
}

function go(d) {
  if (d === "latest") { $("follow").checked = true; select(lastStep(), { fromUser: false }); return; }
  const keys = [...S.steps.keys()].sort((a, b) => a - b);
  const i = keys.indexOf(S.sel);
  const j = Math.max(0, Math.min(keys.length - 1, (i < 0 ? keys.length - 1 : i) + Number(d)));
  select(keys[j]);
}

/* ------------------------------------------------------------ raw log */

function rawSummary(r) {
  switch (r.kind) {
    case "clef": return `#${r.step} ${r.choice} → ${r.outcome}`;
    case "thought": return `${r.changed === false ? "(kept) " : ""}${r.text}`;
    case "said": return `${r.sent === false ? "NOT SENT " : ""}${r.text}`;
    case "clef_wheel": return `#${r.step} ${r.pick}`;
    case "event": return `${r.event}: ${r.detail}`;
    default: return Object.keys(r).filter((k) => !["kind", "ts", "ts_ms"].includes(k)).slice(0, 6).join(", ");
  }
}

function renderRawFilters() {
  const kinds = [...new Set(S.rows.map((r) => r.kind))].sort();
  $("rawfilters").innerHTML = kinds.map((k) => {
    const n = S.rows.filter((r) => r.kind === k).length;
    return `<label><input type="checkbox" data-k="${esc(k)}" ${rawOff.has(k) ? "" : "checked"}/> ${esc(k)} <span class="dim">${n}</span></label>`;
  }).join("") + (S.start ? ` <button class="btn" id="older2">load older</button>` : "");
  $("rawfilters").querySelectorAll("input").forEach((i) => (i.onchange = () => {
    i.checked ? rawOff.delete(i.dataset.k) : rawOff.add(i.dataset.k);
    renderRaw();
  }));
  if ($("older2")) $("older2").onclick = loadOlder;
}

function renderRaw() {
  if (S.tab !== "raw") return;
  renderRawFilters();
  const out = [];
  for (let i = S.rows.length - 1; i >= 0 && out.length < RAW_MAX; i--) {
    const r = S.rows[i];
    if (rawOff.has(r.kind) || !matches(r)) continue;
    out.push(`<details class="k-${esc(r.kind)}" data-i="${i}"><summary>${clock(r.ts)} <b>${esc(r.kind)}</b> ${esc(rawSummary(r)).slice(0, 300)}</summary></details>`);
  }
  $("rawrows").innerHTML = out.join("") || `<div class="dim" style="padding:10px">no rows match</div>`;
}

// Pretty-print a row only when it is opened: thousands of <pre>s up front is slow.
$("rawrows").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.open && !d.querySelector("pre")) {
    const r = S.rows[Number(d.dataset.i)];
    d.insertAdjacentHTML("beforeend", `<pre>${esc(JSON.stringify(r, null, 2))}</pre>`);
    if (r.frame) d.insertAdjacentHTML("beforeend", `<img loading="lazy" style="max-width:384px;display:block;margin-bottom:8px" src="${frameUrl(r.frame)}">`);
  }
}, true);

/* ------------------------------------------------------------ loading */

function renderAll() {
  renderLive();
  renderGoal();
  renderEmil();
  renderTimeline();
  if (S.sel == null || !S.steps.has(S.sel)) S.sel = lastStep();
  renderInspector();
  renderRaw();
  renderHisChat();
}

async function load(id, step) {
  S.ep = id; S.pos = null; S.start = null; S.rows = []; S.steps = new Map(); S.rel = new Map(); S.sel = step ?? null; S.menu = null; S.screenMenu = null;
  $("ep").value = id;
  const r = await getJSON(`/api/clef?ep=${encodeURIComponent(id)}`);
  S.pos = r.pos; S.start = r.start; S.menu = r.menu;
  S.rows = r.records;
  ingest(r.records);
  if (step == null) S.sel = lastStep();
  renderAll();
  if (S.sel != null) select(S.sel, { fromUser: false });
}

async function loadOlder() {
  if (!S.start) return;
  const r = await getJSON(`/api/clef?ep=${encodeURIComponent(S.ep)}&before=${S.start}`);
  S.start = r.start;
  S.rows = r.records.concat(S.rows);
  ingest(r.records);
  renderTimeline();
  renderRaw();
}

async function poll() {
  if (!S.ep || S.pos == null) return;
  try {
    const r = await getJSON(`/api/clef?ep=${encodeURIComponent(S.ep)}&pos=${S.pos}`);
    S.pos = r.pos;
    $("pulse").className = "pulse live";
    $("pulse").textContent = `updated ${new Date().toLocaleTimeString([], { hour12: false })}`;
    if (r.records.length) {
      S.rows.push(...r.records);
      ingest(r.records);
      renderGoal(); renderEmil(); renderTimeline(); renderRaw(); renderHisChat();
      if ($("follow").checked) select(lastStep(), { fromUser: false, scroll: false });
    }
    renderLive();
  } catch {
    $("pulse").className = "pulse down";
    $("pulse").textContent = "api unreachable";
  }
}

async function pollEpisodes() {
  try {
    const { episodes } = await getJSON("/api/clef/episodes");
    S.episodes = episodes;
    const sel = $("ep");
    const cur = sel.value;
    sel.innerHTML = episodes.map((e) => `<option value="${esc(e.id)}">${e.live ? "● " : ""}${esc(e.npc)} · ${new Date(e.mtime * 1000).toLocaleString([], { hour12: false })} · ${esc(e.id)}</option>`).join("");
    if (cur) sel.value = cur;
    // Following live and the bot restarted into a new episode: go with it.
    const newest = episodes[0];
    if ($("follow").checked && newest && newest.live && newest.id !== S.ep) await load(newest.id);
    renderLive();
  } catch {}
}

/* ------------------------------------------------------------ box */

async function pollHealth() {
  try {
    const h = await getJSON("/api/health");
    const usedMib = (h.mem_total_mib || 0) - (h.mem_available_mib || 0);
    const memPct = h.mem_total_mib ? (usedMib / h.mem_total_mib) * 100 : 0;
    // 121 GiB unified: past ~85% the OOM killer starts taking out NetworkManager.
    const memClass = memPct > 85 ? "bad" : memPct > 70 ? "warn" : "";
    const v = h.vllm || {};
    $("box-sum").innerHTML = `<span class="${memClass}">${memPct.toFixed(0)}% mem</span> · ${esc(h.gpu?.temp_c || "?")}°C · llm <span class="${v.up ? "ok" : "bad"}">${v.up ? "up" : "down"}</span>`;
    $("box-body").innerHTML = `<dl class="kv">
      <dt>gpu</dt><dd>${esc(h.gpu?.util_pct || "?")}% util · ${esc(h.gpu?.temp_c || "?")}°C · ${esc(h.gpu?.power_w || "?")} W</dd>
      <dt>memory</dt><dd>${gib(usedMib)} / ${gib(h.mem_total_mib)} unified<div class="bar ${memClass}"><i style="width:${memPct}%"></i></div></dd>
      <dt>disk</dt><dd>${(h.disk || []).join(" / ") || "?"}</dd>
      <dt>llm</dt><dd class="${v.up ? "ok" : "bad"}">${v.up ? `${esc(v.model)} · ctx ${v.max_model_len}` : `down — ${esc(v.error)}`}</dd>
      <dt>containers</dt><dd><div class="chips">${(h.containers || []).map((c) => `<span class="chip">${esc(c.name)} · ${esc(c.status)}</span>`).join("")}</div></dd>
      <dt>uptime</dt><dd class="dim">${esc(h.uptime)}</dd>
    </dl>`;
  } catch {}
}

/* ------------------------------------------------------------ chat */

let chatMeta = { from: "Simon" };
let chatSent = [];

function renderHisChat() {
  const his = S.rows.filter((r) => r.kind === "said").map((r) => ({ ts: r.ts, who: S.episodes.find((e) => e.id === S.ep)?.npc || "Emil", text: r.text, mine: false, ok: r.sent !== false }));
  const rows = [...chatSent.map((m) => ({ ts: m.ts, who: chatMeta.from, text: m.text, mine: true, ok: m.ok !== false })), ...his].sort((a, b) => a.ts - b.ts).slice(-100);
  const el = $("chat-log");
  const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  el.innerHTML = rows.length
    ? rows.map((r) => `<div class="${r.mine ? "mine" : ""} ${r.ok ? "" : "failed"}"><span class="who">&lt;${esc(r.who)}&gt;</span> ${esc(r.text)}${r.ok ? "" : " <span class='dim'>— not sent</span>"}</div>`).join("")
    : `<div class="empty">nothing said yet</div>`;
  if (atBottom) el.scrollTop = el.scrollHeight;
  $("chat-state").textContent = `as ${chatMeta.from}`;
}

async function pollChat() {
  try {
    const d = await getJSON("/api/chat");
    chatMeta = d;
    chatSent = d.sent || [];
    renderHisChat();
  } catch {}
}

$("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = $("chat-text");
  const text = input.value.trim();
  if (!text) return;
  $("chat-send").disabled = input.disabled = true;
  try {
    const r = await fetch("/api/chat/send", {
      method: "POST",
      headers: { "X-Emil-Dash": "1", "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    input.value = "";
    await pollChat();
  } catch (err) {
    $("chat-state").textContent = `send failed: ${err.message}`;
  } finally {
    $("chat-send").disabled = input.disabled = false;
    input.focus();
  }
});

/* ------------------------------------------------------------ camera */

let camOn = false;
let camTimer = null;
const CAM_COMPASS = { 0: "n", 90: "e", 180: "s", 270: "w" };

function renderCam(c) {
  camOn = c.unit === "active";
  const btn = $("cam-toggle");
  btn.disabled = false;
  btn.textContent = camOn ? "switch off" : "switch on";
  btn.classList.toggle("on", camOn);
  let label = c.state;
  if (camOn && c.auto_stop_in_s != null) label += ` · auto-off in ${Math.ceil(c.auto_stop_in_s / 60)}m`;
  if (c.error) label += ` · ${c.error}`;
  $("cam-state").textContent = label;
  const hasFrame = camOn && c.frame_age_s != null && c.frame_age_s < 30;
  $("cam-frame").hidden = !hasFrame;
  $("cam-hint").hidden = hasFrame;
  if (!hasFrame && camOn) $("cam-hint").textContent = c.state === "error" ? `camera error: ${c.error || "see journalctl --user -u emil-cam"}` : "warming up — ~20s…";
  const v = c.view;
  $("cam-ctl").hidden = !camOn;
  if (camOn) {
    const act = !v || v.mode !== "orbit" ? "auto" : v.anchor === "behind" ? "behind" : v.el >= 89 ? "top" : CAM_COMPASS[Math.round(v.az) % 360] || null;
    for (const b of document.querySelectorAll(".cam-act")) { if (b.dataset.act !== "xray") b.classList.toggle("on", b.dataset.act === act); b.disabled = false; }
    $("cam-xray").classList.toggle("on", !!(v && v.xray));
    $("cam-view").textContent = !v || v.mode !== "orbit" ? "auto" : `${Math.round(v.az)}° · ${Math.round(v.el)}° up · ${Math.round(v.dist)}m${v.xray ? " · xray" : ""}`;
  }
  if (hasFrame && !camTimer) {
    camTimer = setInterval(() => ($("cam-frame").src = `/cam/frame.jpg?t=${Date.now()}`), 1000);
  } else if (!hasFrame && camTimer) {
    clearInterval(camTimer);
    camTimer = null;
  }
}

async function camPost(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "X-Emil-Dash": "1", "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
  renderCam(d);
}

$("cam-toggle").onclick = async () => {
  $("cam-toggle").disabled = true;
  try { await camPost(`/api/cam/${camOn ? "stop" : "start"}`); } catch (e) { $("cam-state").textContent = `toggle failed: ${e.message}`; $("cam-toggle").disabled = false; }
};
document.querySelectorAll(".cam-act").forEach((b) => (b.onclick = async () => {
  try { await camPost("/api/cam/view", { action: b.dataset.act }); } catch (e) { $("cam-view").textContent = `view failed: ${e.message}`; }
}));

async function pollCam() {
  try { renderCam(await getJSON("/api/cam")); } catch {}
}

/* ------------------------------------------------------------ wiring */

$("filters").innerHTML = TL_FILTERS.map(([k, label]) => `<label><input type="checkbox" data-f="${k}" ${tlOn.has(k) ? "checked" : ""}/> ${label}</label>`).join("");
$("filters").querySelectorAll("input").forEach((i) => (i.onchange = () => {
  i.checked ? tlOn.add(i.dataset.f) : tlOn.delete(i.dataset.f);
  renderTimeline();
}));

$("tl").addEventListener("click", (e) => {
  const line = e.target.closest(".e[data-step]");
  if (line && line.dataset.step !== "") select(Number(line.dataset.step), { scroll: false });
  if (window.innerWidth <= 960) $("insp").scrollIntoView({ behavior: "smooth", block: "start" });
});

document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  S.tab = b.dataset.tab;
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  $("tab-turns").hidden = S.tab !== "turns";
  $("tab-raw").hidden = S.tab !== "raw";
  renderRaw();
}));

let qTimer = null;
$("q").addEventListener("input", () => {
  clearTimeout(qTimer);
  qTimer = setTimeout(() => { S.q = $("q").value.trim().toLowerCase(); renderTimeline(); renderRaw(); }, 200);
});

$("ep").onchange = () => { $("follow").checked = false; load($("ep").value); };
$("follow").onchange = () => { if ($("follow").checked) go("latest"); };

document.addEventListener("keydown", (e) => {
  if (e.target.matches?.("input, textarea, select")) { if (e.key === "Escape") e.target.blur(); return; }
  if (e.key === "j" || e.key === "ArrowLeft") { e.preventDefault(); go(-1); }
  else if (e.key === "k" || e.key === "ArrowRight") { e.preventDefault(); go(1); }
  else if (e.key === "g") go("latest");
  else if (e.key === "/") { e.preventDefault(); $("q").focus(); }
});

(async function main() {
  // A deep link (#ep=…&step=…) opens that turn; read it before any load rewrites the hash.
  const h = new URLSearchParams(location.hash.slice(1));
  const want = h.get("ep");
  const step = h.get("step") ? Number(h.get("step")) : null;
  if (want) $("follow").checked = false;
  await pollEpisodes();
  if (want && S.episodes.some((e) => e.id === want)) {
    $("follow").checked = false;
    await load(want, step);
  } else if (S.episodes.length) {
    await load(S.episodes[0].id);
  } else {
    $("insp").innerHTML = `<div class="dim">no decision-model episodes yet</div>`;
  }
  pollHealth(); pollChat(); pollCam();
  setInterval(poll, 2000);
  setInterval(pollEpisodes, 10000);
  setInterval(pollHealth, 10000);
  setInterval(pollChat, 5000);
  setInterval(pollCam, 5000);
})();
