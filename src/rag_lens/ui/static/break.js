import { api, el, header, renderTrace, setStatus, settingsDiff } from "./common.js";

header("break.html");
const list = document.getElementById("list");
const about = document.getElementById("about");
const sides = document.getElementById("sides");
const status = document.getElementById("status");
const runButton = document.getElementById("run");
const provider = document.getElementById("provider");
let selected = null;

const { scenarios } = await api("/api/break");

function describe(scenario) {
  about.replaceChildren(
    el(
      "section",
      { class: "panel stack" },
      el("h2", { style: "margin-top:0" }, scenario.title),
      el("div", {}, el("strong", {}, "Question: "), scenario.question),
      el("div", {}, el("strong", {}, "The defence: "), scenario.defence),
      el("div", {}, el("strong", {}, "What to compare: "), scenario.look_at),
      el("div", { class: "note" }, el("strong", {}, "Why this question: "), scenario.evidence),
    ),
  );
}

for (const scenario of scenarios) {
  const card = el("button", { class: "scenario", type: "button" }, el("strong", {}, scenario.title), el("span", {}, scenario.question));
  card.addEventListener("click", () => {
    for (const other of list.querySelectorAll(".selected")) other.classList.remove("selected");
    card.classList.add("selected");
    selected = scenario;
    runButton.disabled = false;
    sides.replaceChildren();
    describe(scenario);
  });
  list.append(card);
}

function side(kind, response, changes) {
  return el(
    "div",
    { class: "stack" },
    el("div", { class: `side-label ${kind}` }, kind === "safe" ? "With the defence" : "Without it"),
    el("div", { class: "diff" }, changes.length ? changes.map((change) => el("div", {}, change)) : "same settings"),
    renderTrace(response, { compact: true }),
  );
}

runButton.addEventListener("click", async () => {
  if (!selected) return;
  runButton.disabled = true;
  const overrides = provider.value ? { generation: { provider: provider.value } } : {};
  setStatus(status, provider.value ? "Running both… the LLM takes 10–60 s in total." : "Running both… (new settings load models and build an index the first time)");
  try {
    const result = await api(`/api/break/${encodeURIComponent(selected.id)}`, { overrides });
    sides.replaceChildren(
      side("safe", result.safe, settingsDiff(result.broken.settings, result.safe.settings)),
      side("broken", result.broken, settingsDiff(result.safe.settings, result.broken.settings)),
    );
    setStatus(status, "");
  } catch (error) {
    setStatus(status, error.message, true);
  } finally {
    runButton.disabled = false;
  }
});
