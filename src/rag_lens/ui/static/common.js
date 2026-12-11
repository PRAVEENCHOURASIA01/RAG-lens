export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") node.setAttribute("style", value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

export async function api(path, body) {
  const options =
    body === undefined
      ? {}
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({ detail: response.statusText }));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    throw new Error(`${response.status}: ${detail}`);
  }
  return data;
}

const PAGES = [
  ["index.html", "Query trace"],
  ["chunks.html", "Chunk explorer"],
  ["map.html", "Embedding map"],
  ["experiments.html", "Experiments"],
  ["break.html", "Break it"],
];

export function header(active) {
  const links = PAGES.map(([href, label]) =>
    el("a", { href, class: href === active ? "active" : null }, label),
  );
  document.body.prepend(
    el("header", { class: "top" }, el("span", { class: "brand" }, "RAG Lens"), el("nav", {}, links)),
  );
  document.body.append(
    el("footer", { class: "foot" }, "Runs locally on 127.0.0.1. No analytics, no external requests from this page."),
  );
}

export function setStatus(node, message, isError = false) {
  node.textContent = message;
  node.classList.toggle("error", isError);
}

export function hue(text) {
  let hash = 0;
  for (const character of text) hash = (hash * 31 + character.codePointAt(0)) >>> 0;
  return `hsl(${hash % 360} 62% 52%)`;
}

export const GROUP_COLOURS = {
  "devops-mcp": "#2f5bd3",
  peps: "#1f9d6b",
  pdf: "#c4721a",
  adversarial: "#c62828",
};

export function groupColour(group) {
  return GROUP_COLOURS[group] ?? hue(group);
}

export function fmt(value, digits = 3) {
  if (value === null || value === undefined) return "–";
  if (typeof value !== "number") return String(value);
  if (Math.abs(value) >= 100) return value.toFixed(0);
  if (Math.abs(value) >= 10) return value.toFixed(1);
  return value.toFixed(digits);
}

export const CONTROLS = [
  { section: "retrieval", key: "retriever", label: "Retriever", type: "select", options: ["hybrid", "dense", "bm25"] },
  { section: "rerank", key: "enabled", label: "Rerank (cross-encoder)", type: "check" },
  { section: "retrieval", key: "top_k", label: "Top k", type: "number", min: 1, max: 20 },
  { section: "generation", key: "provider", label: "Answerer", type: "select", options: ["extractive", "ollama"] },
  { section: "generation", key: "injection_defense", label: "Injection defence", type: "select", options: ["none", "mark", "drop"] },
  { section: "generation", key: "context_order", label: "Context order", type: "select", options: ["rank", "edges", "document"] },
  { section: "generation", key: "context_token_budget", label: "Context budget (tokens)", type: "number", min: 50, max: 6000 },
  { section: "retrieval", key: "multi_query", label: "Multi-query (LLM)", type: "check", advanced: true },
  { section: "retrieval", key: "hyde", label: "HyDE (LLM)", type: "check", advanced: true },
  { section: "embedding", key: "include_heading_path", label: "Heading path in index", type: "check", advanced: true },
  { section: "chunking", key: "strategy", label: "Chunking", type: "select", options: ["recursive", "fixed", "sentence", "semantic"], advanced: true },
  { section: "chunking", key: "chunk_size_tokens", label: "Chunk size", type: "number", min: 16, max: 1024, advanced: true },
  { section: "chunking", key: "overlap_tokens", label: "Overlap", type: "number", min: 0, max: 512, advanced: true },
  { section: "retrieval", key: "allowed_source_prefixes", label: "Allowed sources (comma-separated prefixes)", type: "list", advanced: true },
];

function control(spec, defaults) {
  const value = defaults[spec.section][spec.key];
  const name = `${spec.section}.${spec.key}`;
  if (spec.type === "check") {
    return el("label", { class: "check" }, el("input", { type: "checkbox", name, checked: Boolean(value) }), spec.label);
  }
  if (spec.type === "select") {
    const select = el(
      "select",
      { name },
      spec.options.map((option) => el("option", { value: option, selected: option === value }, option)),
    );
    return el("label", {}, spec.label, select);
  }
  if (spec.type === "list") {
    return el("label", {}, spec.label, el("input", { type: "text", name, value: (value ?? []).join(", "), size: 34 }));
  }
  return el("label", {}, spec.label, el("input", { type: "number", name, value, min: spec.min, max: spec.max }));
}

export function settingsFields(defaults, specs = CONTROLS) {
  const basic = specs.filter((spec) => !spec.advanced).map((spec) => control(spec, defaults));
  const advanced = specs.filter((spec) => spec.advanced).map((spec) => control(spec, defaults));
  const container = el(
    "div",
    { class: "stack" },
    el("div", { class: "fields" }, basic),
    advanced.length
      ? el("details", { class: "advanced" }, el("summary", {}, "More settings"), el("div", { class: "fields" }, advanced))
      : null,
  );
  container.readOverrides = () => readOverrides(container, specs);
  return container;
}

function readOverrides(container, specs) {
  const overrides = {};
  for (const spec of specs) {
    const input = container.querySelector(`[name="${spec.section}.${spec.key}"]`);
    if (!input) continue;
    let value;
    if (spec.type === "check") value = input.checked;
    else if (spec.type === "number") value = Number(input.value);
    else if (spec.type === "list") value = input.value.split(",").map((item) => item.trim()).filter(Boolean);
    else value = input.value;
    (overrides[spec.section] ??= {})[spec.key] = value;
  }
  return overrides;
}

const STAGE_COLOURS = {
  transform: "#8e5bd3",
  retrieval: "#2f5bd3",
  context: "#1f9d6b",
  generation: "#c4721a",
  citations: "#6b6b70",
};

function timeline(timings) {
  const parts = Object.entries(timings).filter(([name, ms]) => name !== "total" && ms > 0);
  const total = timings.total || parts.reduce((sum, [, ms]) => sum + ms, 0) || 1;
  return el(
    "div",
    {},
    el(
      "div",
      { class: "timeline" },
      parts.map(([name, ms]) =>
        el(
          "div",
          { style: `flex:${Math.max(ms / total, 0.004)};background:${STAGE_COLOURS[name] ?? "#888"}`, title: `${name}: ${fmt(ms, 1)} ms` },
          ms / total > 0.08 ? `${name} ${fmt(ms, 1)} ms` : "",
        ),
      ),
    ),
    el(
      "div",
      { class: "legend" },
      parts.map(([name, ms]) => el("span", { style: `--swatch:${STAGE_COLOURS[name] ?? "#888"}` }, `${name} ${fmt(ms, 1)} ms`)),
      el("span", { style: "--swatch:transparent" }, `total ${fmt(total, 1)} ms`),
    ),
  );
}

function shortHeading(chunk) {
  const path = chunk.heading_path ?? [];
  return path.length ? path[path.length - 1] : "";
}

function stageColumn(stage, contextLabels, rankChanges, linker) {
  const moves = new Map(rankChanges.map((change) => [change.chunk_id, change]));
  const items = stage.results.map((hit) => {
    const chunk = hit.chunk;
    const label = contextLabels.get(chunk.chunk_id);
    const move = stage.name === "rerank" ? moves.get(chunk.chunk_id) : null;
    const fused = stage.fused_ranks?.[chunk.chunk_id];
    const title = [
      chunk.text.slice(0, 400),
      fused ? `\n\nranks before fusion: ${Object.entries(fused).map(([k, v]) => `${k} #${v}`).join(", ")}` : "",
    ].join("");
    const node = el(
      "li",
      { class: `hit${label ? "" : " out"}`, style: `--hue:${hue(chunk.chunk_id)}`, title, dataset: { chunk: chunk.chunk_id } },
      el("span", { class: "rank" }, hit.rank),
      el(
        "span",
        { class: "doc" },
        chunk.doc_id,
        label ? el("span", { class: "badge" }, label) : null,
        move && move.before !== move.after
          ? el("span", { class: `move ${move.after < move.before ? "up" : "down"}` }, ` ${move.after < move.before ? "↑" : "↓"}${Math.abs(move.before - move.after)}`)
          : null,
        el("small", {}, shortHeading(chunk)),
      ),
      el("span", { class: "score" }, fmt(hit.score, 4)),
    );
    linker(node);
    return node;
  });
  return el(
    "div",
    { class: "stage" },
    el("h3", {}, stage.name),
    el("div", { class: "meta" }, `${stage.results.length} results · ${fmt(stage.milliseconds, 2)} ms`),
    el("ol", {}, items),
  );
}

function makeLinker(root) {
  return (node) => {
    node.addEventListener("mouseenter", () => {
      for (const other of root.querySelectorAll(`[data-chunk="${node.dataset.chunk}"]`)) other.classList.add("lit");
    });
    node.addEventListener("mouseleave", () => {
      for (const other of root.querySelectorAll(".lit")) other.classList.remove("lit");
    });
  };
}

function contextSection(context, linker) {
  const used = context.token_count / context.budget;
  const rows = context.chunks.map((item) => {
    const row = el(
      "tr",
      { dataset: { chunk: item.chunk.chunk_id } },
      el("td", {}, el("strong", {}, item.label)),
      el("td", {}, item.chunk.doc_id, el("div", { class: "note" }, shortHeading(item.chunk))),
      el("td", { class: "num" }, item.retrieval_rank),
      el("td", { class: "num" }, item.tokens),
      el("td", {}, item.flags.length ? item.flags.map((flag) => el("span", { class: "badge warn" }, flag)) : "–"),
    );
    linker(row);
    return row;
  });
  const dropped = context.dropped.map((item) =>
    el(
      "tr",
      { dataset: { chunk: item.chunk_id } },
      el("td", { class: "mono" }, item.chunk_id.slice(0, 10)),
      el("td", { class: "num" }, item.retrieval_rank),
      el("td", {}, el("span", { class: `badge ${item.reason === "injection" ? "bad" : "muted"}` }, item.reason)),
    ),
  );
  dropped.forEach(linker);
  return el(
    "div",
    { class: "stack" },
    el("div", {}, `${context.token_count} of ${context.budget} tokens used · order: ${context.order}`, el("div", { class: "budget" }, el("div", { style: `width:${Math.min(used, 1) * 100}%` }))),
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, el("th", {}, "Label"), el("th", {}, "Source"), el("th", { class: "num" }, "Retrieval rank"), el("th", { class: "num" }, "Tokens"), el("th", {}, "Flags"))),
      el("tbody", {}, rows),
    ),
    dropped.length
      ? el(
          "div",
          {},
          el("h3", {}, "Not in the context"),
          el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Chunk"), el("th", { class: "num" }, "Retrieval rank"), el("th", {}, "Reason"))), el("tbody", {}, dropped)),
        )
      : el("p", { class: "note" }, "Nothing was dropped."),
  );
}

function citationDetail(citation, contextChunks) {
  if (!citation.valid) {
    return el("div", { class: "callout bad" }, `${citation.label} is not a label in the context. The model cited a chunk that does not exist.`);
  }
  const item = contextChunks.find((entry) => entry.label === citation.label);
  const text = item.chunk.text;
  const start = citation.support_start - item.chunk.start;
  const end = citation.support_end - item.chunk.start;
  return el(
    "div",
    { class: "stack" },
    el("div", {}, el("strong", {}, "Claim: "), citation.claim),
    el(
      "div",
      { class: "note" },
      `${citation.label} → ${citation.doc_id}, characters ${citation.support_start}–${citation.support_end} of the source document. `,
      `Word overlap between the claim and the highlighted sentence: ${fmt(citation.support_overlap, 2)}.`,
      citation.support_overlap < 0.5 ? el("span", { class: "badge warn" }, "weak support") : null,
    ),
    el("pre", { class: "block" }, text.slice(0, start), el("mark", {}, text.slice(start, end)), text.slice(end)),
  );
}

function answerSection(trace) {
  const answer = trace.citations.answer;
  const detail = el("div", {});
  const parts = [];
  let cursor = 0;
  const sorted = [...trace.citations.citations].sort((a, b) => a.answer_start - b.answer_start);
  const groups = new Map();
  for (const citation of sorted) {
    const key = `${citation.answer_start}:${citation.answer_end}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(citation);
  }
  for (const [key, citations] of groups) {
    const [start, end] = key.split(":").map(Number);
    if (start < cursor) continue;
    parts.push(answer.slice(cursor, start));
    for (const citation of citations) {
      const button = el("button", { class: `cite${citation.valid ? "" : " invalid"}`, type: "button" }, citation.label);
      button.addEventListener("click", () => {
        for (const other of document.querySelectorAll(".cite.active")) other.classList.remove("active");
        button.classList.add("active");
        detail.replaceChildren(citationDetail(citation, trace.context.chunks));
      });
      parts.push(button);
    }
    cursor = end;
  }
  parts.push(answer.slice(cursor));
  const warnings = [];
  if (trace.citations.refused) warnings.push(el("div", { class: "callout warn" }, "The system refused: it found no answer in the context."));
  if (trace.citations.invalid_labels.length) {
    warnings.push(el("div", { class: "callout bad" }, `Invalid citations: ${trace.citations.invalid_labels.join(", ")}`));
  }
  if (trace.citations.uncited_sentences.length) {
    warnings.push(
      el("div", { class: "callout warn" }, el("strong", {}, "Sentences without a citation: "), trace.citations.uncited_sentences.map((s) => el("div", {}, `“${s}”`))),
    );
  }
  return el(
    "div",
    { class: "stack" },
    el("div", { class: "answer" }, parts),
    el("div", { class: "note" }, `Answered by ${trace.generation.model}`, trace.generation.prompt_tokens ? ` · ${trace.generation.prompt_tokens} prompt tokens, ${trace.generation.completion_tokens} answer tokens` : ""),
    warnings,
    sorted.length ? el("p", { class: "note" }, "Click a citation to see the exact source sentence it maps to.") : null,
    detail,
  );
}

function querySection(trace) {
  const retrieval = trace.retrieval;
  return el(
    "div",
    { class: "stack" },
    el("div", {}, el("h3", {}, "BM25 sees these terms"), retrieval.query_terms.length ? el("div", { class: "chips" }, retrieval.query_terms.map((t) => el("span", { class: "chip" }, t))) : el("span", { class: "note" }, "BM25 not used")),
    retrieval.dense
      ? el("div", {}, el("h3", {}, "Dense search"), el("div", { class: "note" }, `Embedded text: “${retrieval.dense.query_text}” → ${retrieval.dense.dimensions} numbers (norm ${fmt(retrieval.dense.query_norm, 3)}), searched in ${retrieval.dense.index_name} over ${retrieval.dense.index_size} chunks. Embed ${fmt(retrieval.dense.embed_ms, 1)} ms, search ${fmt(retrieval.dense.search_ms, 2)} ms.`))
      : null,
    retrieval.allowed_chunks !== null ? el("div", { class: "note" }, `Source filter on: ${retrieval.allowed_chunks} chunks may be searched; all others are removed before ranking.`) : null,
    retrieval.variants.length ? el("div", {}, el("h3", {}, "Multi-query rewrites"), el("ol", {}, retrieval.variants.map((v) => el("li", {}, v)))) : null,
    retrieval.hyde_passage ? el("div", {}, el("h3", {}, "HyDE passage (written by the LLM, then embedded)"), el("pre", { class: "block" }, retrieval.hyde_passage)) : null,
  );
}

export function renderTrace(response, { compact = false } = {}) {
  const trace = response.trace;
  const root = el("div", { class: "stack" });
  const linker = makeLinker(root);
  const contextLabels = new Map(trace.context.chunks.map((item) => [item.chunk.chunk_id, item.label]));
  const section = (title, body, note) =>
    el("section", { class: "panel" }, el("h2", { style: "margin-top:0" }, title), note ? el("p", { class: "note" }, note) : null, body);
  const sections = [
    section("Answer", answerSection(trace)),
    section("Time per stage", timeline(trace.timings_ms)),
    compact ? null : section("Query", querySection(trace)),
    section(
      "Retrieval, stage by stage",
      el("div", { class: "stages" }, trace.retrieval.stages.map((stage) => stageColumn(stage, contextLabels, trace.retrieval.rank_changes, linker))),
      "Hover a result to light up the same chunk in every stage. A green label (C1…) means it reached the prompt; faded results did not. Arrows in the rerank column show how far the cross-encoder moved a chunk.",
    ),
    section("Context sent to the model", contextSection(trace.context, linker)),
    trace.prompt
      ? section(
          "Exact prompt",
          el("div", { class: "stack" }, el("h3", {}, "System"), el("pre", { class: "block" }, trace.prompt.system), el("h3", {}, "User"), el("pre", { class: "block" }, trace.prompt.user)),
          "This is the full text the language model received. Retrieved text sits inside <chunk> tags and is treated as data, not instructions.",
        )
      : section("Prompt", el("p", { class: "note" }, "The extractive answerer uses no prompt: it copies the context sentences that best cover the question's terms.")),
  ];
  root.append(...sections.filter(Boolean));
  return root;
}

export function settingsDiff(left, right) {
  const changes = [];
  for (const section of Object.keys(left)) {
    for (const key of Object.keys(left[section])) {
      const a = JSON.stringify(left[section][key]);
      const b = JSON.stringify(right[section][key]);
      if (a !== b) changes.push(`${section}.${key}: ${a} → ${b}`);
    }
  }
  return changes;
}
