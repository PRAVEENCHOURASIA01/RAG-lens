import { api, el, fmt, header, setStatus } from "./common.js";

header("experiments.html");
const status = document.getElementById("status");

function hardware(info) {
  if (!info || !info.processor) return "hardware not recorded";
  const gib = info.memory_bytes ? `${Math.round(info.memory_bytes / 2 ** 30)} GiB` : "";
  return `${info.processor}, ${info.cpu_count} cores, ${gib}, ${info.system} ${info.release}, Python ${info.python_version}`;
}

function suiteCard(suite) {
  const numeric = (header) => !["Variant"].includes(header);
  return el(
    "section",
    { class: "panel stack" },
    el("h2", { style: "margin-top:0" }, suite.name),
    el("p", { style: "margin:0" }, suite.question),
    el("div", { style: "overflow-x:auto" }, el(
      "table",
      {},
      el("thead", {}, el("tr", {}, suite.header.map((h) => el("th", { class: numeric(h) ? "num" : null }, h)))),
      el(
        "tbody",
        {},
        suite.rows.map((row) =>
          el("tr", {}, row.map((cell, i) => {
            const significant = i === row.length - 1 && /p=0\.0[0-4]/.test(cell);
            return el("td", { class: i === 0 ? null : "num" }, significant ? el("strong", {}, cell) : cell);
          })),
        ),
      ),
    )),
    el(
      "div",
      { class: "note" },
      `Run ${suite.directory} · ${suite.started_at ?? "time not recorded"} · commit ${suite.git_commit ? suite.git_commit.slice(0, 7) : "unknown"}${suite.git_dirty ? " + uncommitted changes" : ""} · ${hardware(suite.hardware)}. `,
      "Bold p-values are below 0.05. With several variants per table, expect about one in twenty comparisons to reach that by chance.",
    ),
    el("div", { class: "note mono" }, `uv run rag-lens experiment configs/experiments/${suite.name}.toml`),
  );
}

function headline(summary) {
  const retrieval = summary.retrieval ?? {};
  const answers = summary.answers ?? {};
  const parts = [];
  if (retrieval["hit@5"] !== undefined) parts.push(`Hit@5 ${fmt(retrieval["hit@5"])}`, `MRR ${fmt(retrieval.mrr)}`);
  if (answers.accuracy !== undefined) parts.push(`accuracy ${fmt(answers.accuracy)}`, `refusal on unanswerable ${fmt(answers.refusal_on_unanswerable)}`);
  if (summary.by_position) {
    for (const [position, values] of Object.entries(summary.by_position)) parts.push(`gold at ${position}: accuracy ${fmt(values.accuracy)}`);
  }
  return parts.join(" · ") || "–";
}

try {
  const [suites, runs] = await Promise.all([api("/api/experiments"), api("/api/runs")]);
  document.getElementById("suites").replaceChildren(
    ...(suites.length ? suites.map(suiteCard) : [el("p", { class: "panel" }, "No experiment runs yet. Run one with: uv run rag-lens experiment configs/experiments/retrievers.toml")]),
  );
  document.getElementById("runs").replaceChildren(
    runs.length
      ? el(
          "table",
          {},
          el("thead", {}, el("tr", {}, el("th", {}, "Run"), el("th", {}, "Questions"), el("th", {}, "Headline numbers"), el("th", {}, "Command"))),
          el(
            "tbody",
            {},
            runs.map((run) =>
              el(
                "tr",
                {},
                el("td", {}, run.directory, el("div", { class: "note" }, run.git_commit ? `commit ${run.git_commit.slice(0, 7)}${run.git_dirty ? " + uncommitted changes" : ""}` : "")),
                el("td", { class: "num" }, run.summary.questions ?? "–"),
                el("td", {}, headline(run.summary)),
                el("td", { class: "mono" }, run.command ?? "–"),
              ),
            ),
          ),
        )
      : el("p", { class: "note" }, "No single runs on disk."),
  );
} catch (error) {
  setStatus(status, error.message, true);
}
