/* Memory explorer: the two stores lc_rag::KnowledgeStore recalls from. */
mountNav("/memory");

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const num = (n) => (n == null ? "?" : n.toLocaleString());
// Memories timestamps are epoch MILLIseconds (data/memories/<npc>.jsonl), unlike the
// episode records' seconds — do not "fix" this to match.
const stamp = (ms) => (ms ? new Date(ms).toLocaleString() : "?");

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

/* ---------------------------------------------------------- memories */

function renderMemories(d) {
  $("memories-info").textContent = `${num(d.total)} entries · ${d.file}`;
  $("memories").innerHTML =
    d.entries
      .map((e) => {
        // Entries are written "<Title>\n<body>" by the remember tool.
        const [head, ...rest] = (e.text || "").split("\n");
        const body = rest.join("\n").trim();
        const tags = (e.tags || [])
          .filter((t) => t !== "memories")
          .map((t) => `<span class="chip">${esc(t)}</span>`)
          .join("");
        return `<div class="rowcard">
            <div class="rowcard-head">
              <b>${esc(head)}</b>
              <span class="dim">${stamp(e.ts)}</span>
            </div>
            ${body ? `<pre>${esc(body)}</pre>` : ""}
            <div class="chips">${tags}</div>
          </div>`;
      })
      .join("") || "<span class='dim'>nothing matches</span>";
}

/* ---------------------------------------------------------- corpus */

function renderDocs(d) {
  const chunks = d.docs.reduce((n, x) => n + x.chunks, 0);
  $("kn-info").textContent = `${d.docs.length} documents · ${num(chunks)} retrievable chunks · ${d.dir}`;
  const warn = d.unloaded && d.unloaded.length
    ? `<p class="notice-bad">${d.unloaded.length} file(s) in this tree are <b>not loaded</b>:
         ${d.unloaded.map((f) => `<code>${esc(f)}</code>`).join(", ")}.
         <span class="dim">KnowledgeStore::open walks the directory flat — it never
         descends into subdirectories, so these are not retrievable and have never
         been recalled. Move them up a level to include them.</span></p>`
    : "";
  $("docs").innerHTML = warn + `
    <table>
      <thead><tr><th>document</th><th>chunks</th><th>size</th><th>first headings</th></tr></thead>
      <tbody>${d.docs
        .map(
          (x) => `<tr>
            <td><a href="#" data-doc="${esc(x.name)}">${esc(x.name)}</a></td>
            <td>${x.chunks}</td>
            <td>${Math.round(x.bytes / 1024)} KB</td>
            <td class="dim">${x.headings.slice(0, 3).map(esc).join(" · ")}</td>
          </tr>`,
        )
        .join("")}</tbody>
    </table>`;
  $("docs")
    .querySelectorAll("a[data-doc]")
    .forEach((a) =>
      a.addEventListener("click", async (e) => {
        e.preventDefault();
        const doc = await getJSON(`/api/memory/doc?name=${encodeURIComponent(a.dataset.doc)}`);
        $("doc-card").hidden = false;
        $("doc-name").textContent = doc.name;
        // Headings are the chunk boundaries the retriever uses, so mark them.
        $("doc").innerHTML = `<pre>${esc(doc.text).replace(
          /^(#{1,6} .+)$/gm,
          '<span class="heading">$1</span>',
        )}</pre>`;
        $("doc-card").scrollIntoView({ behavior: "smooth", block: "start" });
      }),
    );
}

(async function main() {
  let timer = null;
  $("memories-search").addEventListener("input", (e) => {
    clearTimeout(timer);
    const q = e.target.value.trim();
    timer = setTimeout(
      async () => renderMemories(await getJSON(`/api/memory/memories?q=${encodeURIComponent(q)}&limit=200`)),
      300,
    );
  });

  try {
    renderMemories(await getJSON("/api/memory/memories?limit=200"));
    renderDocs(await getJSON("/api/memory/knowledge"));
  } catch (e) {
    $("memories").textContent = `could not load: ${e.message}`;
  }
})();
