/* Observation facts audit (LOOP_PLAN P1 leg 1).
 *
 * Two modes, one honest distinction:
 *   follow-live — the pane tracks the live episode's newest observation.
 *   walk — prev/next (or picking an episode) steps through a transcript's
 *     turn rows. The unit of judgment in walk mode is the TRANSITION, not
 *     the snapshot: a lone obs from a transcript can only be checked for
 *     internal consistency, which produces empty "faithful" clicks. So the
 *     page shows the previous obs, what the body reported doing since, and
 *     a per-key diff — the falsifiable question becomes "did THIS
 *     observation update honestly?" (stale pos, phantom counts, objects
 *     that should have (dis)appeared — the frozen-clock family of lies).
 * src:"live" is claimed ONLY when the server said live:true — being in
 * follow-live mode is not enough, because the "live" episode can be a
 * day-old transcript when the bot is down. Everything else records
 * src:"walk" so the memo never treats a transcript rating as
 * camera-grounded.
 *
 * A rating carries (episode, row, sha1) — never the observation text. The
 * server re-reads the row and refuses if the sha changed (409), so a rating
 * cannot attach to a row that moved under it.
 *
 * Rendering discipline learned the hard way: the 3-second poller used to
 * write into the same element that load errors landed in, so a failed load
 * looked like nothing happened. Now the poller owns #live-banner and
 * #obs-meta, and action outcomes own #obs-status — neither writes into the
 * other's element.
 */
mountNav("/obsaudit");

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const when = (t) => (t ? new Date(t * 1000).toLocaleTimeString() : "?");
const whenFull = (t) =>
  t
    ? new Date(t * 1000).toLocaleString(undefined, {
        month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
      })
    : "?";
const mb = (b) => (b >= 1024 * 1024 ? `${(b / 1024 / 1024).toFixed(1)} MB` : `${Math.round(b / 1024)} KB`);
const HDRS = { "Content-Type": "application/json", "X-Emil-Dash": "1" };

const getJSON = async (u) => (await fetch(u)).json();
const post = async (u, body) =>
  (await fetch(u, { method: "POST", headers: HDRS, body: JSON.stringify(body) })).json();

let cur = null; // {episode, i, sha1, ts, obs, followup, rated, live?, n_turns?}
let prevRow = null; // the previous turn's row payload while walking — the cause side of the transition
let mode = "live"; // "live" | "walk"
let walk = { ep: null, turns: [], pos: -1 };
let showRaw = false;
let audit = null; // last /api/obsaudit payload — for per-episode rated counts
let botLive = false; // the server's live flag — the only honest gate for src:"live"

// Action outcomes only. The pollers never write here, so an error stays on
// screen until the next user action clears it.
const setStatus = (msg) => { $("obs-status").textContent = msg || ""; };

function setBanner(live, ts) {
  const el = $("live-banner");
  el.className = live ? "banner live" : "banner stale";
  el.textContent = live
    ? 'LIVE — the bot is running; the camera below is ground truth (ratings record src "live").'
    : `The bot is NOT live right now — newest observation is from ${whenFull(ts)}. ` +
      'You are rating from the transcript (ratings record src "walk").';
}

// The one rule the server enforces semantically: a rating is camera-grounded
// only if the row being rated is the live episode's newest turn while the bot
// is actually running.
const srcNow = () => (mode === "live" && botLive ? "live" : "walk");

// ------------------------------------------------------------- observation

function ratedInEpisode(ep) {
  return audit ? (audit.ratings || []).filter((r) => r.episode === ep).length : 0;
}

const parseObs = (s) => {
  try {
    const p = JSON.parse(s);
    return p && typeof p === "object" && !Array.isArray(p) ? p : null;
  } catch {
    return null;
  }
};

function renderPretty(host, obsStr, changedKeys) {
  const parsed = parseObs(obsStr);
  if (!parsed) {
    host.innerHTML = `<pre class="mono">${esc(obsStr)}</pre>`;
    return;
  }
  // One section per top-level key: "you", "objects", "plan", … — the shape
  // the judge thinks in, instead of a wall of escaped JSON. Keys that
  // changed since the previous obs get an amber edge so the eye lands on
  // exactly the parts the transition is about.
  host.innerHTML = Object.entries(parsed)
    .map(([k, v]) => {
      const scalar = v === null || typeof v !== "object";
      const val = scalar
        ? `<span class="obsval">${esc(String(v))}</span>`
        : `<pre>${esc(JSON.stringify(v, null, 2))}</pre>`;
      const chg = changedKeys && changedKeys.has(k) ? " chg" : "";
      return `<div class="obsec${chg}"><b>${esc(k)}</b>${val}</div>`;
    })
    .join("");
}

function renderFollowup(host, list, emptyMsg) {
  if (!list || !list.length) {
    host.innerHTML = `<span class="dim">${esc(emptyMsg)}</span>`;
    return;
  }
  host.innerHTML = list
    .map((f) => {
      const cls =
        f.kind === "action" ? "r-action" :
        f.kind === "event" ? "r-event" :
        f.err ? "r-result err" : "r-result";
      const tag = f.kind === "action" ? "→" : f.kind === "event" ? "⚡" : f.err ? "✗" : "←";
      return `<div class="fu-line ${cls}">${tag} <b>${esc(f.name || f.kind)}</b> ${esc(f.content || "")}</div>`;
    })
    .join("");
}

// ----------------------------------------------------------- transition diff

// "WoodenPickaxe [dur 43%] x1" → ("WoodenPickaxe", 1). Durability is
// deliberately dropped: count deltas are the honest signal, dur wiggles on
// every swing and would make each transition scream "inventory changed".
function invCounts(list) {
  const m = new Map();
  for (const s of list || []) {
    const mm = /^(.*?)(?:\s*\[dur[^\]]*\])?\s*x(\d+)$/.exec(String(s));
    const [name, n] = mm ? [mm[1].trim(), Number(mm[2])] : [String(s), 1];
    m.set(name, (m.get(name) || 0) + n);
  }
  return m;
}

const invSame = (a, b) => {
  if (a.size !== b.size) return false;
  for (const [k, v] of a) if (b.get(k) !== v) return false;
  return true;
};

const norm = (v) => JSON.stringify(v);
const short = (v, n = 130) => {
  const s = typeof v === "string" ? v : JSON.stringify(v);
  return s === undefined ? "(absent)" : s.length > n ? s.slice(0, n) + "…" : s;
};

// Per-top-level-key diff between two parsed observations. "you" is opened one
// level because pos and inventory deserve typed rendering (numeric delta,
// item count delta) — everything else is prev → cur, truncated.
function diffObs(p, c) {
  const out = { rows: [], changedKeys: new Set() };
  for (const k of [...new Set([...Object.keys(p), ...Object.keys(c)])].sort()) {
    if (norm(p[k]) === norm(c[k])) continue;
    out.changedKeys.add(k);
    if (k === "you" && p.you && c.you && typeof p.you === "object" && typeof c.you === "object") {
      for (const sk of [...new Set([...Object.keys(p.you), ...Object.keys(c.you)])].sort()) {
        if (norm(p.you[sk]) === norm(c.you[sk])) continue;
        if (sk === "pos" && Array.isArray(p.you.pos) && Array.isArray(c.you.pos)) {
          const [a, b] = [p.you.pos, c.you.pos];
          const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
          out.rows.push({ k: "you.pos", one: `moved ${d.toFixed(1)}m — (${a.join(",")}) → (${b.join(",")})` });
        } else if (sk === "inventory") {
          const [pi, ci] = [invCounts(p.you.inventory), invCounts(c.you.inventory)];
          const deltas = [];
          for (const name of [...new Set([...pi.keys(), ...ci.keys()])].sort()) {
            const d = (ci.get(name) || 0) - (pi.get(name) || 0);
            if (d) deltas.push(`${d > 0 ? "+" : "−"}${name} x${Math.abs(d)}`);
          }
          out.rows.push({
            k: "you.inventory",
            one: deltas.length ? deltas.join(" · ") : "same items and counts (only durability moved)",
          });
        } else {
          out.rows.push({ k: `you.${sk}`, prev: short(p.you[sk]), cur: short(c.you[sk]) });
        }
      }
    } else {
      out.rows.push({ k, prev: short(p[k]), cur: short(c[k]) });
    }
  }
  return out;
}

// Best-effort cross-check of the body's claims against the obs update. Only
// unambiguous signals ("got":N, non-empty "broke":[…], ok:true) are read, and
// only from result contents that still parse — the server truncates content
// at 300 chars, and a truncated blob is not evidence. Where we can't tell, we
// say nothing rather than fabricate a warning.
function crossCheck(between, p, c, diff) {
  const warns = [];
  let got = 0;
  let okResults = 0;
  for (const f of between || []) {
    if (f.kind !== "result" || !f.content) continue;
    let r;
    try {
      r = JSON.parse(f.content);
    } catch {
      continue;
    }
    if (!r || typeof r !== "object") continue;
    if (r.ok === true) okResults += 1;
    if (typeof r.got === "number" && r.got > 0) got += r.got;
  }
  if (got > 0 && p.you && c.you && invSame(invCounts(p.you.inventory), invCounts(c.you.inventory))) {
    warns.push(`results reported ${got} item(s) collected ("got") but you.inventory did not change`);
  }
  if (diff.changedKeys.size === 0 && okResults > 0) {
    warns.push(
      `${okResults} result(s) reported ok:true but the observation is byte-identical to the previous one — the frozen-obs smell`,
    );
  }
  return warns;
}

// The cause→effect strip above the current obs in walk mode. Returns the set
// of changed top-level keys so the current obs can highlight them.
function renderTransition() {
  $("walk-flow").hidden = mode !== "walk";
  $("fu-pane").hidden = mode === "walk";
  $("cur-title").textContent =
    mode === "walk"
      ? "current observation — given the actions above, did it update honestly?"
      : "the observation — what the model was told";
  if (mode !== "walk") return null;
  if (!prevRow) {
    $("prev-summary").textContent =
      walk.pos === 0
        ? "first turn of the episode — nothing earlier to compare against"
        : "previous observation — could not be loaded";
    $("prev-view").innerHTML = "";
    $("between-list").innerHTML = '<span class="dim">—</span>';
    $("diff-strip").innerHTML =
      '<span class="dim">no previous observation, so no transition to judge — internal consistency only</span>';
    return null;
  }
  $("prev-summary").textContent =
    `previous observation — turn ${walk.pos}/${walk.turns.length} · row ${prevRow.i} · ${when(prevRow.ts)} — click to expand`;
  renderPretty($("prev-view"), prevRow.obs);
  renderFollowup($("between-list"), prevRow.followup, "nothing recorded between the two observations");
  const [p, c] = [parseObs(prevRow.obs), parseObs(cur.obs)];
  if (!p || !c) {
    $("diff-strip").innerHTML = '<span class="dim">could not parse one side as JSON — no diff</span>';
    return null;
  }
  const diff = diffObs(p, c);
  const warns = crossCheck(prevRow.followup, p, c, diff);
  const rows = diff.rows
    .map((r) => {
      const val = r.one
        ? `<span class="dv">${esc(r.one)}</span>`
        : `<span class="dv"><span class="prev">${esc(r.prev)}</span> → ${esc(r.cur)}</span>`;
      return `<div class="diff-row"><b>${esc(r.k)}</b>${val}</div>`;
    })
    .join("");
  $("diff-strip").innerHTML =
    warns.map((w) => `<div class="diff-warn">⚠ ${esc(w)}</div>`).join("") +
    (rows || '<div class="dim">nothing changed since the previous observation</div>');
  return diff.changedKeys;
}

function renderObs() {
  if (!cur || cur.obs == null) {
    $("obs-meta").textContent = "no observation to show — pick an episode from the dropdown";
    $("obs-view").innerHTML = "";
    $("obs-text").textContent = "";
    $("fu-list").innerHTML = "";
    $("walk-flow").hidden = true;
    $("rate-state").textContent = "";
    return;
  }
  const pos =
    mode === "walk"
      ? `turn ${walk.pos + 1}/${walk.turns.length}`
      : `newest turn${cur.n_turns ? ` (${cur.n_turns} total)` : ""}`;
  const nTurns = mode === "walk" ? walk.turns.length : cur.n_turns;
  const ratedHere = nTurns ? ` · rated in this episode: ${ratedInEpisode(cur.episode)}/${nTurns}` : "";
  $("obs-meta").textContent =
    `${cur.episode} · ${pos} · row ${cur.i} · ${when(cur.ts)} · will record src "${srcNow()}"${ratedHere}`;
  const changedKeys = renderTransition();
  renderPretty($("obs-view"), cur.obs, changedKeys);
  $("obs-text").textContent = cur.obs;
  $("obs-view").hidden = showRaw;
  $("obs-text").hidden = !showRaw;
  if (mode !== "walk") renderFollowup($("fu-list"), cur.followup, "nothing recorded after this turn (yet)");
  $("rate-state").textContent = cur.rated
    ? `this turn is already rated: ${cur.rated.verdict}${cur.rated.note ? " — " + cur.rated.note : ""} (rating again replaces it)`
    : "";
  $("obs-follow").classList.toggle("on", mode === "live");
}

async function tick() {
  // The banner tracks liveness in BOTH modes — walking a transcript while the
  // bot happens to come back up should say so.
  const c = await getJSON("/api/obsaudit/current").catch(() => null);
  if (c) {
    botLive = !!c.live;
    setBanner(botLive, c.ts);
  }
  if (mode !== "live" || !c) return;
  if (c.obs == null) {
    cur = null;
    renderObs();
    return;
  }
  if (!cur || c.sha1 !== cur.sha1 || c.i !== cur.i) {
    cur = c;
    renderObs();
  }
}

// ----------------------------------------------------------- episode picker

async function loadEpisodes() {
  const d = await getJSON("/api/episodes").catch(() => null);
  if (!d || !d.episodes) {
    setStatus("could not list episodes — is the server ok?");
    return;
  }
  // Archived (.gz) episodes are hidden because the server refuses to rate
  // them — offering them would just manufacture failed loads.
  const eps = d.episodes.filter((e) => !e.archived);
  $("obs-ep").innerHTML = eps
    .map(
      (e) =>
        `<option value="${esc(e.id)}">${esc(e.id)} · ${whenFull(e.mtime)} · ${mb(e.bytes)}${e.live ? " · LIVE" : ""}</option>`,
    )
    .join("");
  const pick = eps.find((e) => e.live) || eps[0];
  if (pick) $("obs-ep").value = pick.id;
}

async function loadWalk(ep, pos) {
  setStatus("");
  const t = await getJSON(`/api/obsaudit/turns?ep=${encodeURIComponent(ep)}`).catch(() => null);
  if (!t || t.error) {
    setStatus(`could not load ${ep}: ${t ? t.error : "network error"}`);
    return false;
  }
  if (!t.turns || !t.turns.length) {
    setStatus(`${ep} has no observation turns to rate`);
    return false;
  }
  walk = { ep, turns: t.turns, pos: Math.max(0, Math.min(pos, t.turns.length - 1)) };
  mode = "walk";
  $("obs-ep").value = ep; // keep the picker honest when the walk came from prev
  await showWalkRow();
  return true;
}

// Stepping forward re-uses the row we were just looking at as the new
// "previous" side, so each next-click costs one fetch, not two. The cache
// holds the payload objects themselves; a local rating mutates the cached
// object, which is exactly the staleness behaviour we want.
const rowCache = new Map();

async function fetchRow(ep, i) {
  const key = `${ep}:${i}`;
  if (rowCache.has(key)) return rowCache.get(key);
  const r = await getJSON(`/api/obsaudit/row?ep=${encodeURIComponent(ep)}&i=${i}`).catch(() => null);
  if (r && !r.error) {
    rowCache.set(key, r);
    if (rowCache.size > 80) rowCache.delete(rowCache.keys().next().value); // oldest out
  }
  return r;
}

async function showWalkRow() {
  const turn = walk.turns[walk.pos];
  if (!turn) return;
  const r = await fetchRow(walk.ep, turn.i);
  if (!r || r.error) {
    setStatus(`could not load row ${turn.i}: ${r ? r.error : "network error"}`);
    return;
  }
  setStatus("");
  cur = r;
  if (walk.pos > 0) {
    const p = await fetchRow(walk.ep, walk.turns[walk.pos - 1].i);
    prevRow = p && !p.error ? p : null;
  } else {
    prevRow = null;
  }
  renderObs();
}

$("obs-follow").onclick = () => {
  mode = "live";
  cur = null;
  prevRow = null;
  setStatus("");
  tick();
};

$("obs-prev").onclick = async () => {
  if (mode === "live") {
    // step back from the newest turn of whatever episode we're showing
    const ep = cur?.episode || $("obs-ep").value;
    if (!ep) return;
    await loadWalk(ep, (cur?.n_turns ?? 1) - 2);
  } else if (walk.pos > 0) {
    walk.pos -= 1;
    await showWalkRow();
  }
};

$("obs-next").onclick = async () => {
  if (mode !== "walk") return;
  if (walk.pos < walk.turns.length - 1) {
    walk.pos += 1;
    await showWalkRow();
  } else {
    mode = "live"; // walked off the newest end — resume following
    cur = null;
    prevRow = null;
    tick();
  }
};

$("obs-raw").onclick = () => {
  showRaw = !showRaw;
  $("obs-raw").classList.toggle("on", showRaw);
  renderObs();
};

$("obs-ep").onchange = () => {
  const ep = $("obs-ep").value;
  if (ep) loadWalk(ep, 0);
};

// ------------------------------------------------------------------ rating

for (const btn of document.querySelectorAll(".verdict")) {
  btn.onclick = async () => {
    if (!cur || cur.obs == null) {
      setStatus("nothing loaded to rate — pick an episode first");
      return;
    }
    const verdict = btn.dataset.v;
    const note = $("verdict-note").value.trim();
    if (verdict !== "faithful" && !note) {
      setStatus("a defect verdict needs a note naming the offending field — that's the audit's output");
      return;
    }
    const r = await post("/api/obsaudit/rate", {
      episode: cur.episode,
      i: cur.i,
      sha1: cur.sha1,
      verdict,
      note,
      src: srcNow(),
    }).catch(() => null);
    if (!r || r.error) {
      setStatus(`rating failed: ${r ? r.error : "network error"}`);
      return;
    }
    setStatus("");
    $("verdict-note").value = "";
    renderAudit(r);
    syncRated(cur.episode, cur.i, { verdict, note }); // also re-renders the pane
    if (mode === "walk") $("obs-next").onclick(); // keep the walk moving
  };
}

// ------------------------------------------------------------ review queue
// The audit inverted: eval/audit_obs.py reads episodes in bulk and emits
// findings; the human only adjudicates them here. Confirm/reject both go
// through the EXISTING /api/obsaudit/rate with the finding's (episode, i,
// sha1), so the queue writes the same folded log as manual rating — one
// audit, two front doors.

let queue = null; // {generated_at, sources_n, findings:[...]}
let qPos = 0;

// check id → the verdict a confirmed defect records. Anything unmapped is a
// new check the page hasn't learned yet; "false" is the conservative default.
const QUEUE_VERDICT = {
  obs_name_unaddressable: "misleading",
  stuck_walking: "missing",
  arrived_but_elsewhere: "false",
  frozen_observation: "false",
  got_but_inventory_frozen: "false",
  craftable_now_lied: "false",
};

// Evidence rows come in the raw episode shape ({arguments}/{content}/{event,
// detail}); normalize to what renderFollowup eats, flagging failed results.
function evToFu(e) {
  let err = false;
  if (e.kind === "result" && e.content) {
    try {
      err = JSON.parse(e.content).ok === false;
    } catch {
      /* truncated/non-JSON — don't guess */
    }
  }
  return {
    kind: e.kind,
    name: e.name || e.event,
    content: e.arguments ?? e.content ?? e.detail,
    err,
  };
}

// Keep the queue, the walk pane, and the row cache telling the same story
// about whether (episode, i) is rated.
function syncRated(ep, i, rated) {
  const cached = rowCache.get(`${ep}:${i}`);
  if (cached) cached.rated = rated;
  if (cur && cur.episode === ep && cur.i === i) {
    cur.rated = rated;
    renderObs();
  }
  if (queue) {
    for (const f of queue.findings) if (f.episode === ep && f.i === i) f.rated = rated;
    renderQueue();
  }
}

function qFind(from, dir) {
  if (!queue) return -1;
  const skip = $("q-skip").checked;
  for (let j = from; j >= 0 && j < queue.findings.length; j += dir) {
    if (!skip || !queue.findings[j].rated) return j;
  }
  return -1;
}

function renderQueue() {
  if (!queue) return;
  const f = queue.findings;
  const done = f.filter((x) => x.rated).length;
  $("q-meta").textContent =
    `${f.length} findings · ${done} adjudicated · generated ${whenFull(queue.generated_at)}`;
  const qf = f[qPos];
  if (!qf) {
    $("q-pos").textContent = "";
    $("q-check").textContent = "";
    $("q-claim-text").textContent = "no findings — run eval/audit_obs.py --write to generate the queue";
    $("q-evidence").innerHTML = "";
    $("q-state").textContent = "";
    $("q-confirm").disabled = $("q-reject").disabled = true;
    return;
  }
  $("q-pos").textContent = `finding ${qPos + 1}/${f.length} · ${qf.episode}:${qf.i}`;
  $("q-check").textContent = qf.check;
  $("q-claim-text").textContent = qf.claim;
  renderFollowup($("q-evidence"), (qf.evidence || []).map(evToFu), "no evidence rows attached");
  const stale = !qf.sha1;
  $("q-confirm").disabled = $("q-reject").disabled = stale;
  $("q-state").textContent = stale
    ? "episode rotated — regenerate findings (eval/audit_obs.py --write)"
    : qf.rated
      ? `adjudicated: ${qf.rated.verdict}${qf.rated.note ? " — " + qf.rated.note : ""} (adjudicating again replaces it)`
      : `confirm records "${QUEUE_VERDICT[qf.check] || "false"}" · not-a-defect records "faithful" · both src "walk"`;
}

async function adjudicate(confirm) {
  const qf = queue && queue.findings[qPos];
  if (!qf || !qf.sha1) return;
  const typed = $("q-note").value.trim();
  const verdict = confirm ? QUEUE_VERDICT[qf.check] || "false" : "faithful";
  const note =
    (confirm
      ? `[machine:${qf.check}] ${qf.claim}`
      : `[machine:${qf.check}] rejected: ${qf.claim.slice(0, 120)}`) +
    (typed ? " — " + typed : "");
  const r = await post("/api/obsaudit/rate", {
    episode: qf.episode,
    i: qf.i,
    sha1: qf.sha1,
    verdict,
    note,
    src: "walk", // machine findings come from transcripts; never camera-grounded
  }).catch(() => null);
  if (!r || r.error) {
    $("q-status").textContent = `adjudication failed: ${r ? r.error : "network error"}`;
    return;
  }
  $("q-status").textContent = "";
  $("q-note").value = "";
  renderAudit(r);
  syncRated(qf.episode, qf.i, { verdict, note });
  const j = qFind(qPos + 1, +1);
  if (j >= 0) qPos = j;
  renderQueue();
}

$("q-confirm").onclick = () => adjudicate(true);
$("q-reject").onclick = () => adjudicate(false);
$("q-prev").onclick = () => {
  const j = qFind(qPos - 1, -1);
  if (j >= 0) {
    qPos = j;
    $("q-status").textContent = "";
    renderQueue();
  } else $("q-status").textContent = "no earlier finding (with the current filter)";
};
$("q-next").onclick = () => {
  const j = qFind(qPos + 1, +1);
  if (j >= 0) {
    qPos = j;
    $("q-status").textContent = "";
    renderQueue();
  } else $("q-status").textContent = "no later finding (with the current filter)";
};
$("q-skip").onchange = () => renderQueue();
$("q-open").onclick = async () => {
  const qf = queue && queue.findings[qPos];
  if (!qf) return;
  const t = await getJSON(`/api/obsaudit/turns?ep=${encodeURIComponent(qf.episode)}`).catch(() => null);
  if (!t || t.error || !t.turns || !t.turns.length) {
    $("q-status").textContent = `cannot open ${qf.episode} in walk view: ${t && t.error ? t.error : "episode not loadable (rotated?)"}`;
    return;
  }
  const pos = t.turns.findIndex((x) => x.i === qf.i);
  if (pos < 0) {
    $("q-status").textContent = `row ${qf.i} is no longer a turn row of ${qf.episode}`;
    return;
  }
  $("q-status").textContent = "";
  walk = { ep: qf.episode, turns: t.turns, pos };
  mode = "walk";
  $("obs-ep").value = qf.episode;
  await showWalkRow();
  $("card-obs").scrollIntoView({ behavior: "smooth" });
};

// ---------------------------------------------------------------- summary

function renderAudit(a) {
  audit = a;
  const chips = Object.entries(a.by_verdict || {})
    .sort()
    .map(([v, n]) => `<span class="vb vb-${esc(v)}">${esc(v)} ${n}</span>`)
    .join(" ");
  $("audit-progress").textContent = `${a.total}/${a.target} rated`;
  $("audit-counts").innerHTML = chips || '<span class="dim">nothing rated yet</span>';
  $("ratings-n").textContent = `${a.total} · ${a.path}`;
  $("ratings-list").innerHTML = (a.ratings || [])
    .slice(0, 50)
    .map(
      (r) => `<div class="ratings-row">
        <span class="dim">${whenFull(r.ts)}</span>
        <span>${esc(r.episode)}:${r.i}</span>
        <span class="vb vb-${esc(r.verdict)}">${esc(r.verdict)}</span>
        <span class="dim">${esc(r.src || "?")}</span>
        <span class="note">${esc(r.note || "")}</span>
        <button class="btn unrate" title="withdraw this rating"
                data-ep="${esc(r.episode)}" data-i="${r.i}" data-sha="${esc(r.sha1)}">✕</button>
      </div>`,
    )
    .join("");
  for (const btn of document.querySelectorAll(".unrate")) {
    btn.onclick = async () => {
      const r = await post("/api/obsaudit/unrate", {
        episode: btn.dataset.ep,
        i: Number(btn.dataset.i),
        sha1: btn.dataset.sha,
      }).catch(() => null);
      if (!r || r.error) {
        setStatus(`unrate failed: ${r ? r.error : "network error"}`);
        return;
      }
      renderAudit(r);
      // every view of that row — pane, cache, queue — must drop its rated state
      syncRated(btn.dataset.ep, Number(btn.dataset.i), null);
    };
  }
}

// ----------------------------------------------------------------- camera
// Minimal duplicate of the overview page's cam wiring: status poll, frame
// refresh while on, fixed action buttons. Same endpoints, same guarantees.

let camOn = false;

function renderCam(c) {
  camOn = !!c.on;
  $("cam-state").textContent = c.on ? c.state || "on" : "off";
  $("cam-toggle").textContent = c.on ? "switch off" : "switch on";
  $("cam-hint").hidden = !!c.on;
  $("cam-ctl").hidden = !c.on;
  const fresh = c.on && c.frame_age_s != null && c.frame_age_s < 30;
  $("cam-frame").hidden = !fresh;
}

async function camTick() {
  renderCam(await getJSON("/api/cam").catch(() => ({})));
  if (camOn) $("cam-frame").src = `/cam/frame.jpg?t=${Date.now()}`;
}

$("cam-toggle").onclick = async () => {
  renderCam(await post(`/api/cam/${camOn ? "stop" : "start"}`, {}));
};

for (const btn of document.querySelectorAll(".cam-act")) {
  btn.onclick = async () => {
    renderCam(await post("/api/cam/view", { action: btn.dataset.act }));
  };
}

// ------------------------------------------------------------------- boot

(async () => {
  renderAudit(await getJSON("/api/obsaudit").catch(() => ({ ratings: [], total: 0, target: 50, path: "?" })));
  queue = await getJSON("/api/obsaudit/queue").catch(() => null);
  if (queue && queue.findings) {
    const j = qFind(0, +1); // start at the first unadjudicated finding
    qPos = j >= 0 ? j : 0;
    renderQueue();
  } else {
    $("q-meta").textContent = "queue unavailable";
    $("q-confirm").disabled = $("q-reject").disabled = true;
  }
  await loadEpisodes();
  await tick();
  await camTick();
  setInterval(tick, 3000);
  setInterval(camTick, 2000);
})();
