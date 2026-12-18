/* Shared header + nav for every dash page. Injected rather than duplicated in
 * each HTML file so a new page is one entry in this list. */
const NAV = [
  ["/", "live", "the harness turn by turn: picture, state, every option's probability, outcome, goal, chat, raw log"],
  ["/training", "training data", "the SFT dataset the flywheel builds"],
  ["/memory", "memory", "what the RAG can recall: knowledge corpus + memories"],
  ["/obsaudit", "obs audit", "rate what his observation claims against the camera (LOOP_PLAN P1)"],
  ["/dojo", "dojo", "the isolated drill scenarios that manufacture training trajectories"],
];

function mountNav(active) {
  const links = NAV.map(
    ([href, label, title]) =>
      `<a href="${href}" title="${title}" class="${href === active ? "on" : ""}">${label}</a>`,
  ).join("");
  document.querySelector("header").insertAdjacentHTML(
    "beforeend",
    `<nav class="nav">${links}</nav>`,
  );
}
