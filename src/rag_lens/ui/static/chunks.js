import { api, el, fmt, header, setStatus } from "./common.js";

header("chunks.html");
const status = document.getElementById("status");
const docSelect = document.getElementById("doc");
const views = document.getElementById("views");
const STRATEGIES = ["recursive", "fixed", "sentence", "semantic"];

const documents = await api("/api/documents");
for (const doc of documents) {
  docSelect.append(el("option", { value: doc.doc_id }, `${doc.doc_id} (${doc.format}, ${doc.characters.toLocaleString()} chars)`));
}
const preferred = documents.find((doc) => doc.doc_id === "devops-mcp/SECURITY.md");
if (preferred) docSelect.value = preferred.doc_id;

function configPanel(name, strategy, size, overlap) {
  const panel = el(
    "div",
    { class: "fields" },
    el("strong", { style: "width:100%" }, name),
    el("label", {}, "Strategy", el("select", { name: "strategy" }, STRATEGIES.map((s) => el("option", { value: s, selected: s === strategy }, s)))),
    el("label", {}, "Size (tokens)", el("input", { type: "number", name: "size", value: size, min: 16, max: 1024 })),
    el("label", {}, "Overlap", el("input", { type: "number", name: "overlap", value: overlap, min: 0, max: 512 })),
  );
  panel.read = () => ({
    chunking: {
      strategy: panel.querySelector("[name=strategy]").value,
      chunk_size_tokens: Number(panel.querySelector("[name=size]").value),
      overlap_tokens: Number(panel.querySelector("[name=overlap]").value),
    },
  });
  return panel;
}

const left = configPanel("Setting A", "recursive", 256, 32);
const right = configPanel("Setting B", "fixed", 64, 0);
document.getElementById("configs").append(left, right);

function segments(text, chunks) {
  const points = new Set([0, text.length]);
  for (const chunk of chunks) {
    points.add(chunk.start);
    points.add(chunk.end);
  }
  const sorted = [...points].sort((a, b) => a - b);
  const starts = new Map(chunks.map((chunk) => [chunk.start, chunk]));
  const nodes = [];
  for (let i = 0; i < sorted.length - 1; i += 1) {
    const [from, to] = [sorted[i], sorted[i + 1]];
    if (to <= from) continue;
    const covering = chunks.filter((chunk) => chunk.start <= from && chunk.end >= to);
    const starting = starts.get(from);
    if (starting) nodes.push(el("span", { class: "boundary", title: `chunk ${starting.index}: ${starting.token_count} tokens`, dataset: { index: starting.index } }, `#${starting.index}`));
    let kind = "none";
    if (covering.length > 1) kind = "both";
    else if (covering.length === 1) kind = covering[0].index % 2 === 0 ? "a" : "b";
    const isWhitespace = text.slice(from, to).trim() === "";
    nodes.push(el("span", { class: `seg ${isWhitespace && kind === "none" ? "" : kind}`, dataset: { index: covering[0]?.index ?? "" } }, text.slice(from, to)));
  }
  return nodes;
}

function stats(chunks) {
  const tokens = chunks.map((chunk) => chunk.token_count).sort((a, b) => a - b);
  const mean = tokens.reduce((sum, t) => sum + t, 0) / Math.max(tokens.length, 1);
  return `${chunks.length} chunks · tokens min ${tokens[0] ?? 0}, median ${tokens[Math.floor(tokens.length / 2)] ?? 0}, max ${tokens[tokens.length - 1] ?? 0}, mean ${fmt(mean, 1)}`;
}

function view(title, data) {
  const textBox = el("div", { class: "doc-text" }, segments(data.text, data.chunks));
  const rows = data.chunks.map((chunk) =>
    el(
      "tr",
      {
        style: "cursor:pointer",
        onclick: () => {
          for (const node of textBox.querySelectorAll(".sel")) node.classList.remove("sel");
          const parts = textBox.querySelectorAll(`.seg[data-index="${chunk.index}"]`);
          for (const node of parts) node.classList.add("sel");
          parts[0]?.scrollIntoView({ block: "center", behavior: "smooth" });
        },
      },
      el("td", { class: "num" }, chunk.index),
      el("td", { class: "num" }, chunk.token_count),
      el("td", { class: "num" }, `${chunk.start}–${chunk.end}`),
      el("td", {}, chunk.heading_path.join(" › ")),
    ),
  );
  return el(
    "section",
    { class: "panel stack" },
    el("h2", { style: "margin-top:0" }, title),
    el("div", { class: "note" }, stats(data.chunks)),
    el(
      "div",
      { class: "note" },
      `${data.overlaps} consecutive pairs overlap · ${data.gaps} gaps with text between chunks`,
      data.gaps ? " (text between them is in no chunk and can never be retrieved)" : "",
    ),
    textBox,
    el("details", {}, el("summary", {}, "Chunk list (click a row to find it in the text)"), el("table", {}, el("thead", {}, el("tr", {}, el("th", { class: "num" }, "#"), el("th", { class: "num" }, "Tokens"), el("th", { class: "num" }, "Characters"), el("th", {}, "Heading path"))), el("tbody", {}, rows))),
  );
}

async function show() {
  const docId = docSelect.value;
  setStatus(status, "Chunking…");
  try {
    const path = `/api/documents/${docId.split("/").map(encodeURIComponent).join("/")}/chunks`;
    const [a, b] = await Promise.all([api(path, { overrides: left.read() }), api(path, { overrides: right.read() })]);
    const label = (s) => `${s.chunking.strategy}, ${s.chunking.chunk_size_tokens} / ${s.chunking.overlap_tokens}`;
    views.replaceChildren(view(`A: ${label(left.read())}`, a), view(`B: ${label(right.read())}`, b));
    setStatus(status, "");
  } catch (error) {
    setStatus(status, error.message, true);
  }
}

document.getElementById("run").addEventListener("click", show);
await show();
