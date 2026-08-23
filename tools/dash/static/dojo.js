/* Dojo: the drill registry (train/stages/stages.json) grouped by family, with
 * what actually happened (rollout tallies, dataset selection) and two operator
 * stores — per-stage comments and a scenario-idea scratchpad. */
mountNav("/dojo");

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}
const HDRS = { "Content-Type": "application/json", "X-Emil-Dash": "1" };
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: HDRS, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || `${url} → ${r.status}`);
  return d;
}

/* Family cards, in curriculum order. Titles and descriptions come from the
 * API's `families` block — taxonomy.json's own entries, the one authority —
 * so this file carries only the ORDER (bootstrap → settled → underground →
 * economy → nether → late game). A family the taxonomy grows that isn't
 * listed here still renders, at the end, with its bare key. */
const FAMILY_ORDER = [
  "wood", "shelter", "focus", "social", "build", "recovery",
  "farm", "husbandry", "mine", "caves",
  "combat", "enemies", "structures_ow", "villager", "water_ocean",
  "brew_enchant", "redstone",
  "prep_nether", "portal", "nether_travel", "nether_structures",
  "elytra", "end",
];

let DATA = null;

const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString() : "?");
// run dirs are stages-YYYYMMDD-HHMMSS-<suffix> (suffix varies — stage id,
// runner pid); only the leading timestamp is parsed, the rest passes through
const runStamp = (run) => {
  const m = /^stages-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/.exec(run || "");
  return m ? `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}` : run || "?";
};

function kitLine(kit) {
  const inv = (v) => (v && v.length ? v.join(" + ").replaceAll(":", "×") : "empty-handed");
  const base = inv(kit?.inventory);
  const vars = (kit?.variants || []).map(
    (v, i) => `v${i + 1}: ${inv(v.inventory)}${v.scaffold?.length ? " (+scaffold)" : ""}`,
  );
  return vars.length ? `v0: ${base} · ${vars.join(" · ")}` : base;
}

function actorLine(s) {
  const a = (s.actors || []).map((x) => {
    const d = x.distance || [];
    const at = x.site_anchor ? `in ${x.site_anchor}` : d[0] === d[1] ? `@${d[0]}m` : `@${d[0]}–${d[1]}m`;
    return `${x.count}× ${x.summon} ${at}${x.placement ? ` ${x.placement}` : ""}${x.nbt ? " (nbt)" : ""}`;
  });
  if (s.companion) {
    const c = s.companion;
    a.push(`companion @${c.place_distance ?? 14}m front (${(c.names || []).length}-name pool, ` +
      `${c.walk?.waypoints ?? "?"} waypoints)`);
  }
  if (s.chat_script) {
    a.push(`injected chat at turn ${s.chat_script.at_turn ?? 1} (${(s.chat_script.from || []).length}-name pool, ` +
      `${(s.chat_script.lines || []).length} phrasings)`);
  }
  if (!a.length) return "none";
  return a.join(", ") + (s.actors_when === "after_first_turn" ? " · warm-start" : "");
}

function milestoneLines(s) {
  const done = [], tele = [];
  for (const m of s.milestones || []) (m.completion ? done : tele).push(m);
  const fmt = (m) => `<b title="${esc(m.desc)}">${esc(m.id)}</b> ≥${esc(m.target)}`;
  return {
    completion: done.map(fmt).join(", ") || "<span class='bad'>none?!</span>",
    telemetry: tele.map(fmt).join(", ") || "—",
  };
}

function guardLine(s) {
  return (s.guards || []).map((g) => `${esc(g.id)} ≤${esc(g.max)}`).join(" · ") || "none";
}

function resultLine(s) {
  // s.results is a LIST of populations, one per spec_hash (server.py
  // groups this way to agree with build_dataset.select_drills, which
  // refuses to mix rows across spec_hash — folding them into one number
  // here would show a total the selector could never build a batch from).
  // A stage with one spec still renders as a one-line list.
  const pops = s.results;
  if (!pops || !pops.length) return `<span class="warn">never rolled out</span>`;
  return pops
    .map((r) => {
      const trips = r.guard_trips ? ` · <span class="warn">${r.guard_trips} guard-tripped</span>` : "";
      const vers = (r.registry_versions || []).map((v) => `v${v}`).join(",");
      const spec = esc(String(r.spec_hash ?? "?").slice(0, 8));
      return `<div class="result-pop"><code title="spec_hash ${esc(r.spec_hash)} — one population, per build_dataset.select_drills">${spec}</code> ` +
        `<span class="dim">(${esc(vers)})</span>: ${r.runs} run${r.runs === 1 ? "" : "s"} · ${r.rollouts} rollouts · ` +
        `${r.completions} completions (<span class="${r.clean ? "ok" : "dim"}">${r.clean} clean</span>)` +
        `${trips} · last ${esc(runStamp(r.last_run))}</div>`;
    })
    .join("");
}

function datasetLine(s) {
  const d = s.dataset;
  if (!d) return `<span class="dim">not in ${esc(DATA.dataset_id || "the current dataset")}</span>`;
  const drops = Object.entries(d.dropped_by_reason || {})
    .filter(([, n]) => n > 0)
    .map(([k, n]) => `${n} ${k}`)
    .join(", ");
  return `<span class="ok">${d.selected} selected</span> of ${d.rollouts_seen} seen → ` +
    `${esc(DATA.dataset_id || "?")}${drops ? ` <span class="dim">(dropped: ${esc(drops)})</span>` : ""}`;
}

function stageCard(s) {
  const enabled = s.enabled !== false;
  const chips = [
    enabled ? `<span class="chip on">enabled</span>` : `<span class="chip bad">disabled</span>`,
    `<span class="chip">${esc(s.world?.difficulty)}</span>`,
    `<span class="chip">${esc(s.world?.site)}</span>`,
    `<span class="chip" title="world time at go">t=${esc(s.world?.time)}</span>`,
    `<span class="chip ${(s.lanes_max ?? 4) >= 8 ? "on" : ""}"
           title="lanes_max — widest run_parallel.sh lane split this stage profits from (v13: wall-clock-bound stages scale with width, fast stages plateau at 4)">${esc(s.lanes_max ?? 4)} lanes</span>`,
    s.budgets?.par_turns == null ? `<span class="chip warn" title="par_turns is null — selection runs uncalibrated">uncalibrated</span>` : "",
    !(s.results && s.results.length) && enabled ? `<span class="chip warn">never run</span>` : "",
  ].join(" ");
  const ms = milestoneLines(s);
  const cmts = (s.comments || [])
    .map(
      (c) => `<div class="cmt">
        <span class="when">${when(c.ts)}</span>
        <span class="txt">${esc(c.note)}</span>
        <button class="x" data-act="cmt-del" data-stage="${esc(s.id)}" data-id="${esc(c.id)}"
                title="delete this comment">✕</button>
      </div>`,
    )
    .join("");
  return `<div class="stage ${enabled ? "" : "off"}" data-sid="${esc(s.id)}">
    <div class="stage-head">
      <b>${esc(s.title)}</b>
      <code>${esc(s.id)}</code>
      ${chips}
    </div>
    <dl class="kv">
      <dt>kit</dt><dd>${esc(kitLine(s.kit))}</dd>
      <dt>actors</dt><dd>${esc(actorLine(s))}</dd>
      ${s.seeds ? `<dt>seeds</dt><dd>${esc(s.seeds.map((x) => `L${x.level}${x.plan ? "" : " (bare)"}`).join(" · "))} — round-robin by rollout</dd>` : ""}
      <dt>budget</dt><dd>${esc(s.budgets?.max_turns)} turns · ${esc(s.budgets?.timeout_s)}s timeout</dd>
      <dt>completion</dt><dd>${ms.completion}</dd>
      <dt>telemetry</dt><dd>${ms.telemetry}</dd>
      <dt>guards</dt><dd>${guardLine(s)}</dd>
      <dt>rollouts</dt><dd>${resultLine(s)}</dd>
      <dt>dataset</dt><dd>${datasetLine(s)}</dd>
    </dl>
    <details data-sid="${esc(s.id)}">
      <summary>registry evidence log</summary>
      <pre>${esc(s.comment || "")}</pre>
    </details>
    <div class="cmts">${cmts}</div>
    <div class="cmt-form">
      <input type="text" id="cmt-in-${esc(s.id)}" maxlength="2000"
             placeholder="comment on ${esc(s.id)}…" data-enter="${esc(s.id)}" />
      <button class="btn" data-act="cmt-add" data-stage="${esc(s.id)}">add</button>
    </div>
  </div>`;
}

function render() {
  // keep evidence-log <details> open across re-renders
  const open = new Set(
    [...document.querySelectorAll("details[data-sid][open]")].map((d) => d.dataset.sid),
  );

  const byFam = new Map();
  for (const s of DATA.stages) {
    if (!byFam.has(s.family)) byFam.set(s.family, []);
    byFam.get(s.family).push(s);
  }
  const order = [...FAMILY_ORDER, ...[...byFam.keys()].filter((f) => !FAMILY_ORDER.includes(f))];
  $("families").innerHTML = order
    .filter((f) => byFam.has(f))
    .map((f) => {
      const fam = (DATA.families || {})[f] || {};
      const title = f;
      const desc = fam.def || "";
      const stages = byFam.get(f);
      const on = stages.filter((s) => s.enabled !== false).length;
      return `<section class="card wide">
        <h2>${esc(title)}
          <span class="dim">${on}/${stages.length} enabled</span>
          <span class="pulse">registry v${esc(DATA.registry_version)}</span>
        </h2>
        <p class="lede">${esc(desc)}</p>
        ${stages.map(stageCard).join("")}
      </section>`;
    })
    .join("");

  for (const sid of open) {
    const d = document.querySelector(`details[data-sid="${CSS.escape(sid)}"]`);
    if (d) d.open = true;
  }

  const ideas = DATA.ideas || [];
  $("ideas-info").textContent =
    `${ideas.filter((i) => i.status === "open").length} open · ${DATA.ideas_path}`;
  $("ideas").innerHTML =
    ideas
      .map((i) => {
        const btns = DATA.idea_statuses
          .map(
            (st) => `<button class="btn ${i.status === st ? "on" : ""}"
                       data-act="idea-status" data-id="${esc(i.id)}" data-status="${esc(st)}">${esc(st)}</button>`,
          )
          .join("");
        return `<div class="rowcard idea ${i.status === "open" ? "" : "done"}">
          <div class="rowcard-head">
            <b>${esc(i.title)}</b>
            <span class="dim">${when(i.ts)}</span>
            <span class="btns">${btns}
              <button class="btn" data-act="idea-del" data-id="${esc(i.id)}" title="delete">✕</button>
            </span>
          </div>
          ${i.note ? `<pre>${esc(i.note)}</pre>` : ""}
        </div>`;
      })
      .join("") || "<span class='dim'>no ideas yet — write the first one above</span>";
}

/* One POST at a time: the triggering button is disabled while it's in flight
 * (and inflight guards the Enter-key path, which has no button), so a
 * double-click can't mint two comments/ideas or tombstone twice. A success
 * re-render replaces the button anyway; re-enabling matters on error. */
let inflight = false;
async function act(url, body, btn) {
  if (inflight) return false;
  inflight = true;
  if (btn) btn.disabled = true;
  try {
    DATA = await post(url, body);
    render();
    return true;
  } catch (e) {
    alert(e.message);
    return false;
  } finally {
    inflight = false;
    if (btn) btn.disabled = false;
  }
}

function addComment(stage, btn) {
  const inp = $(`cmt-in-${stage}`);
  const note = inp.value.trim();
  if (note) act("/api/dojo/comment", { stage, note }, btn); // re-render rebuilds the input empty
}

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const { act: a, stage, id, status } = b.dataset;
  if (a === "cmt-add") addComment(stage, b);
  else if (a === "cmt-del") {
    if (confirm("Delete this comment?")) act("/api/dojo/uncomment", { stage, id: Number(id) }, b);
  } else if (a === "idea-add") {
    const title = $("idea-title").value.trim();
    if (!title) return;
    act("/api/dojo/idea", { title, note: $("idea-note").value.trim() }, b).then((ok) => {
      if (!ok) return;
      $("idea-title").value = "";
      $("idea-note").value = "";
    });
  } else if (a === "idea-status") act("/api/dojo/idea/status", { id: Number(id), status }, b);
  else if (a === "idea-del") {
    if (confirm("Delete this idea?")) act("/api/dojo/idea/delete", { id: Number(id) }, b);
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.dataset?.enter) addComment(e.target.dataset.enter);
});

(async function main() {
  try {
    DATA = await getJSON("/api/dojo");
    render();
  } catch (e) {
    $("families").textContent = `could not load: ${e.message}`;
  }
})();
