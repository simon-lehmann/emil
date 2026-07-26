/* Training-data explorer.
 *
 * The first version rendered every row as its full conversation, which meant a
 * 3 KB system prompt and a 4 KB observation blob on screen for each of 25 rows
 * — technically complete, unreadable in practice. This one is a list first:
 * one scannable line per row (what it teaches, where it came from), expanded
 * on demand into a detail view that formats the parts instead of dumping them.
 */
mountNav("/training");

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const num = (n) => (n == null ? "?" : n.toLocaleString());
const mb = (b) => (b == null ? "?" : b > 1e6 ? (b / 1e6).toFixed(1) + " MB" : Math.round(b / 1024) + " KB");
const when = (t) => (t ? new Date(t * 1000).toLocaleString() : "?");
const clip = (s, n) => (s.length > n ? s.slice(0, n) + "…" : s);

const PAGE = 25;
let file = null;
let offset = 0;
let query = "";
let flaggedOnly = false;
let flags = {}; // "file:i" -> flag record
let reasons = ["other"];
let rowCache = {}; // i -> row, so the detail view needs no refetch

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

async function post(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "X-Emil-Dash": "1", "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.status);
  return r.json();
}

/* ---------------------------------------------------------- manifest */

function renderManifest(m) {
  if (!m) return ($("manifest").innerHTML = "<span class='dim'>no MANIFEST.json</span>");
  $("ds-id").textContent = m.dataset_id || "";
  const cur = m.curation || {};
  const dropped = cur.examples_dropped || {};
  $("manifest").innerHTML = `
    <dl class="kv">
      <dt>built</dt><dd>${esc(m.built_at)} · builder ${esc(m.builder_rev)}${
        m.builder_dirty ? " <span class='warn'>·dirty</span>" : ""
      }</dd>
      <dt>examples</dt><dd>${Object.entries(m.files || {})
        .map(([split, f]) => `${split} <b>${num(f.examples)}</b>`)
        .join(" · ")}</dd>
      <dt>mix</dt><dd>${Object.entries(m.mix || {})
        .map(
          ([split, srcs]) =>
            `<div><span class="dim">${esc(split)}</span> ${Object.entries(srcs)
              .sort((a, b) => b[1] - a[1])
              .map(([k, v]) => `<span class="chip src-${esc(k)}">${esc(k)} ${num(v)}</span>`)
              .join(" ")}</div>`,
        )
        .join("")}</dd>
      <dt>curation</dt><dd>${num(cur.verdicts)} verdicts · dropped ${
        Object.entries(dropped).map(([k, v]) => `${v} ${k}`).join(", ") || "none"
      }</dd>
      <dt>build args</dt><dd><details><summary class="dim">${
        Object.keys(m.args || {}).length
      } arguments</summary><pre>${esc(
        Object.entries(m.args || {})
          .map(([k, v]) => `${k} = ${JSON.stringify(v)}`)
          .join("\n"),
      )}</pre></details></dd>
    </dl>`;
}

/* ---------------------------------------------------------- files */

function renderFiles(files) {
  $("files").innerHTML = `
    <table>
      <thead><tr><th>file</th><th>rows</th><th>flags</th><th>size</th><th>modified</th><th>sources</th></tr></thead>
      <tbody>${files
        .map((f) => {
          const n = (window._flagCounts || {})[f.name] || 0;
          return `<tr>
            <td><a href="#" data-file="${esc(f.name)}" class="${f.name === file ? "on" : ""}">${esc(
              f.name,
            )}</a></td>
            <td>${num(f.rows)}</td>
            <td>${n ? `<span class="bad">${n}</span>` : "<span class='dim'>—</span>"}</td>
            <td>${mb(f.bytes)}</td>
            <td class="dim">${when(f.mtime)}</td>
            <td class="dim" id="mix-${esc(f.name)}"></td>
          </tr>`;
        })
        .join("")}</tbody>
    </table>`;
  $("files")
    .querySelectorAll("a[data-file]")
    .forEach((a) =>
      a.addEventListener("click", (e) => {
        e.preventDefault();
        selectFile(a.dataset.file);
      }),
    );
}

async function renderMix(name) {
  try {
    const s = await getJSON(`/api/train/stats?file=${encodeURIComponent(name)}`);
    const cell = $(`mix-${name}`);
    if (!cell) return;
    cell.innerHTML = Object.entries(s.sources || {})
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => `<span class="chip src-${esc(k)}">${esc(k)} ${num(v)}</span>`)
      .join(" ");
  } catch {}
}

/* ---------------------------------------------------------- row shaping */

function metaOf(r) {
  let meta = r.meta;
  if (typeof meta === "string") {
    try {
      meta = JSON.parse(meta);
    } catch {
      meta = null;
    }
  }
  return meta || {};
}

// What is this row actually teaching? The label is the last assistant turn —
// its tool calls if it has them, else its text. That is the one line worth
// showing before you open anything.
function teaches(r) {
  const msgs = r.messages || [];
  const asst = [...msgs].reverse().find((m) => m.role === "assistant");
  if (!asst) return { kind: "—", text: "" };
  const calls = asst.tool_calls || [];
  if (calls.length) {
    const names = calls.map((c) => (c.function || c).name).filter(Boolean);
    return { kind: "tools", text: names.join(" → ") };
  }
  return { kind: "text", text: clip((asst.content || "").replace(/\s+/g, " ").trim(), 120) };
}

function rowChars(r) {
  return (r.messages || []).reduce((n, m) => n + (m.content || "").length, 0);
}

// A user turn is usually the observation JSON, sometimes a retrieved-context
// block. Rendering either as one long line is what made this unreadable, so
// pick the shape apart.
function renderUserContent(text) {
  const t = (text || "").trim();
  if (t.startsWith("{")) {
    try {
      const o = JSON.parse(t);
      const you = o.you || {};
      const facts = [
        you.pos ? `pos (${you.pos.join(", ")})` : null,
        you.health != null ? `hp ${Math.round(you.health)}/20` : null,
        you.hunger != null ? `hunger ${you.hunger}` : null,
        you.biome,
        you.holding ? `holding ${you.holding}` : null,
        (you.inventory || []).length ? `${you.inventory.length} inv slots` : null,
      ].filter(Boolean);
      return `
        <div class="facts">${facts.map((f) => `<span class="chip">${esc(f)}</span>`).join("")}</div>
        ${o.plan ? `<div class="field"><b>plan</b><pre>${esc(o.plan)}</pre></div>` : ""}
        ${o.progression ? `<div class="field"><b>next up</b><pre>${esc(o.progression)}</pre></div>` : ""}
        ${
          (o.recent_chat || []).length
            ? `<div class="field"><b>chat</b><pre>${esc(o.recent_chat.slice(-5).join("\n"))}</pre></div>`
            : ""
        }
        <details><summary class="dim">full observation (${num(t.length)} chars)</summary><pre>${esc(
          JSON.stringify(o, null, 1),
        )}</pre></details>`;
    } catch {
      /* fall through to plain text */
    }
  }
  if (t.startsWith("## Retrieved context")) {
    return `<details><summary class="dim">retrieved context (${num(
      t.length,
    )} chars)</summary><pre>${esc(t)}</pre></details>`;
  }
  return `<pre>${esc(clip(t, 4000))}</pre>`;
}

function renderDetail(i, r) {
  const msgs = r.messages || [];
  return msgs
    .map((m) => {
      const content = (m.content || "").trim();
      let bodyHtml;
      if (m.role === "system") {
        // Identical across ~every row; never worth showing by default.
        bodyHtml = `<details><summary class="dim">system prompt (${num(
          content.length,
        )} chars)</summary><pre>${esc(content)}</pre></details>`;
      } else if (m.role === "user") {
        bodyHtml = renderUserContent(content);
      } else {
        bodyHtml = content ? `<pre>${esc(content)}</pre>` : "";
      }
      const calls = (m.tool_calls || [])
        .map((c) => {
          const fn = c.function || c;
          let args = fn.arguments;
          if (typeof args === "string") {
            try {
              args = JSON.parse(args);
            } catch {}
          }
          const pretty =
            typeof args === "object"
              ? Object.entries(args)
                  .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
                  .join(", ")
              : String(args ?? "");
          return `<div class="msg-call">▸ ${esc(fn.name)}<span class="args">(${esc(
            clip(pretty, 400),
          )})</span></div>`;
        })
        .join("");
      return `<div class="msg msg-${esc(m.role)}">
          <span class="msg-role">${esc(m.role)}</span>
          <div class="msg-body">${bodyHtml || "<span class='dim'>—</span>"}${calls}</div>
        </div>`;
    })
    .join("");
}

function flagKey(i) {
  return `${file}:${i}`;
}

function renderRow(entry) {
  const r = entry.row || {};
  const i = entry.i;
  const meta = metaOf(r);
  const t = teaches(r);
  const flag = flags[flagKey(i)];
  const src = meta.source || "—";
  return `<div class="dsrow ${flag ? "flagged" : ""}" data-i="${i}">
      <div class="dsrow-line">
        <button class="flagbtn ${flag ? "on" : ""}" data-flag="${i}" title="${
          flag ? "flagged — click to edit" : "flag this row for analysis"
        }">${flag ? "⚑" : "⚐"}</button>
        <span class="dsrow-i">#${i}</span>
        <span class="chip src-${esc(src)}">${esc(src)}</span>
        ${meta.score != null ? `<span class="chip">score ${esc(meta.score)}</span>` : ""}
        <span class="dsrow-teach ${t.kind === "tools" ? "act" : ""}">${esc(t.text) || "<span class='dim'>—</span>"}</span>
        <span class="dsrow-size dim">${(r.messages || []).length} msg · ${num(rowChars(r))} ch</span>
        <button class="btn open" data-open="${i}">open</button>
      </div>
      ${
        flag
          ? `<div class="flagnote"><b>${esc(flag.reason)}</b>${
              flag.note ? " — " + esc(flag.note) : ""
            }<span class="dim"> · flagged ${when(flag.ts)}</span>${
              flag.stale ? ' <span class="bad">· row changed since flagging</span>' : ""
            }</div>`
          : ""
      }
      <div class="dsrow-detail" id="detail-${i}" hidden></div>
    </div>`;
}

/* ---------------------------------------------------------- flagging */

function openFlagDialog(i) {
  const existing = flags[flagKey(i)];
  const d = $("flagdlg");
  d.innerHTML = `
    <form method="dialog">
      <h3>${existing ? "Edit flag" : "Flag row"} <span class="dim">#${i} · ${esc(file)}</span></h3>
      <label>reason
        <select id="fr">${reasons
          .map((x) => `<option ${existing && existing.reason === x ? "selected" : ""}>${esc(x)}</option>`)
          .join("")}</select>
      </label>
      <label>note <span class="dim">— what looks wrong? this is what the analysis pass reads</span>
        <textarea id="fn" rows="4" placeholder="e.g. assistant crafts a pickaxe with no planks in inventory">${esc(
          existing?.note || "",
        )}</textarea>
      </label>
      <menu>
        ${existing ? '<button value="unflag" class="btn">remove flag</button>' : ""}
        <button value="cancel" class="btn">cancel</button>
        <button value="save" class="btn on">save</button>
      </menu>
    </form>`;
  d.showModal();
  d.onclose = async () => {
    if (d.returnValue === "cancel" || !d.returnValue) return;
    const unflag = d.returnValue === "unflag";
    try {
      const res = await post(`/api/train/${unflag ? "unflag" : "flag"}`, {
        file,
        i,
        reason: d.querySelector("#fr")?.value,
        note: d.querySelector("#fn")?.value || "",
      });
      applyFlags(res);
      loadRows();
    } catch (e) {
      alert(`could not save flag: ${e.message}`);
    }
  };
}

function applyFlags(res) {
  flags = {};
  (res.flags || []).forEach((f) => (flags[`${f.file}:${f.i}`] = f));
  reasons = res.reasons || reasons;
  window._flagCounts = res.by_file || {};
  $("flag-summary").innerHTML = res.total
    ? `<b>${res.total}</b> flagged row(s) → <code>${esc(res.path)}</code>${
        res.stale ? ` · <span class="bad">${res.stale} now point at changed rows</span>` : ""
      }`
    : `<span class="dim">no flags yet — mark a row with ⚐ and it lands in <code>${esc(
        res.path,
      )}</code> for analysis</span>`;
}

/* ---------------------------------------------------------- rows */

async function loadRows() {
  if (!file) return;
  if (flaggedOnly) {
    const mine = Object.values(flags).filter((f) => f.file === file);
    $("rows").innerHTML =
      mine.length
        ? (
            await Promise.all(
              mine.map(async (f) => {
                const d = await getJSON(
                  `/api/train/rows?file=${encodeURIComponent(file)}&offset=${f.i}&limit=1`,
                );
                const entry = d.rows[0];
                if (entry) rowCache[entry.i] = entry.row;
                return entry ? renderRow(entry) : "";
              }),
            )
          ).join("")
        : "<span class='dim'>no flagged rows in this file</span>";
    $("page").textContent = `${mine.length} flagged row(s)`;
    $("prev").disabled = $("next").disabled = true;
    bindRowButtons();
    return;
  }
  const params = query
    ? `file=${encodeURIComponent(file)}&q=${encodeURIComponent(query)}&limit=${PAGE}`
    : `file=${encodeURIComponent(file)}&offset=${offset}&limit=${PAGE}`;
  const d = await getJSON(`/api/train/rows?${params}`);
  d.rows.forEach((e) => (rowCache[e.i] = e.row));
  $("rows").innerHTML = d.rows.map(renderRow).join("") || "<span class='dim'>no rows</span>";
  $("row-info").textContent = file;
  $("page").textContent = query
    ? `${d.rows.length} match(es)${d.capped ? " — capped, refine the search" : ""} of ${num(d.total)} rows`
    : `${offset + 1}–${Math.min(offset + PAGE, d.total)} of ${num(d.total)}`;
  $("prev").disabled = !!query || offset === 0;
  $("next").disabled = !!query || offset + PAGE >= d.total;
  bindRowButtons();
}

function bindRowButtons() {
  $("rows")
    .querySelectorAll("[data-open]")
    .forEach((b) =>
      b.addEventListener("click", () => {
        const i = b.dataset.open;
        const el = $(`detail-${i}`);
        if (el.hidden) {
          if (!el.innerHTML) el.innerHTML = renderDetail(i, rowCache[i] || {});
          el.hidden = false;
          b.textContent = "close";
        } else {
          el.hidden = true;
          b.textContent = "open";
        }
      }),
    );
  $("rows")
    .querySelectorAll("[data-flag]")
    .forEach((b) => b.addEventListener("click", () => openFlagDialog(Number(b.dataset.flag))));
}

function selectFile(name) {
  file = name;
  offset = 0;
  query = "";
  rowCache = {};
  $("search").value = "";
  document.querySelectorAll("#files a").forEach((a) => a.classList.toggle("on", a.dataset.file === name));
  loadRows();
}

(async function main() {
  $("prev").addEventListener("click", () => {
    offset = Math.max(0, offset - PAGE);
    loadRows();
  });
  $("next").addEventListener("click", () => {
    offset += PAGE;
    loadRows();
  });
  $("flagged-only").addEventListener("change", (e) => {
    flaggedOnly = e.target.checked;
    loadRows();
  });
  let timer = null;
  $("search").addEventListener("input", (e) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      query = e.target.value.trim();
      offset = 0;
      loadRows();
    }, 350);
  });

  try {
    applyFlags(await getJSON("/api/train/flags"));
    const d = await getJSON("/api/train");
    renderManifest(d.manifest);
    renderFiles(d.files);
    d.files.forEach((f) => renderMix(f.name));
    const first = d.files.find((f) => f.name === "train.jsonl") || d.files[0];
    if (first) selectFile(first.name);
  } catch (e) {
    $("manifest").textContent = `could not load: ${e.message}`;
  }
})();
