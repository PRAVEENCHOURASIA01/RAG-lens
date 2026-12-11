import { api, el, fmt, groupColour, header, setStatus } from "./common.js";

header("map.html");
const canvas = document.getElementById("map");
const tip = document.getElementById("tip");
const status = document.getElementById("status");
const explain = document.getElementById("explain");
const legend = document.getElementById("legend");
let data = null;
let screen = [];

function scale(points, extra) {
  const xs = points.map((p) => p.x).concat(extra ? [extra.x] : []);
  const ys = points.map((p) => p.y).concat(extra ? [extra.y] : []);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = 24;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  return (p) => [
    pad + ((p.x - minX) / (maxX - minX || 1)) * (width - 2 * pad),
    height - pad - ((p.y - minY) / (maxY - minY || 1)) * (height - 2 * pad),
  ];
}

function draw() {
  if (!data) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const place = scale(data.points, data.query);
  const full = new Set(data.query?.neighbours_full ?? []);
  const flat = new Set(data.query?.neighbours_2d ?? []);
  screen = data.points.map((p) => [...place(p), p]);
  for (const [x, y, p] of screen) {
    ctx.globalAlpha = data.query && !full.has(p.chunk_id) ? 0.35 : 0.85;
    ctx.fillStyle = groupColour(p.group);
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  if (!data.query) return;
  const [qx, qy] = place(data.query);
  for (const [x, y, p] of screen) {
    if (full.has(p.chunk_id)) {
      ctx.strokeStyle = "#1f9d6b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (flat.has(p.chunk_id) && !full.has(p.chunk_id)) {
      ctx.strokeStyle = "#c62828";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  ctx.fillStyle = getComputedStyle(document.body).color;
  ctx.font = "20px system-ui";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("★", qx, qy);
}

canvas.addEventListener("mousemove", (event) => {
  const rect = canvas.getBoundingClientRect();
  const [mx, my] = [event.clientX - rect.left, event.clientY - rect.top];
  let best = null;
  let bestDistance = 64;
  for (const [x, y, p] of screen) {
    const distance = (x - mx) ** 2 + (y - my) ** 2;
    if (distance < bestDistance) [best, bestDistance] = [p, distance];
  }
  if (!best) {
    tip.style.display = "none";
    return;
  }
  tip.replaceChildren(el("strong", {}, best.doc_id), el("div", { class: "note" }, best.heading), el("div", {}, best.preview, "…"));
  tip.style.display = "block";
  tip.style.left = `${Math.min(mx + 14, canvas.clientWidth - 350)}px`;
  tip.style.top = `${my + 14}px`;
});
canvas.addEventListener("mouseleave", () => (tip.style.display = "none"));
window.addEventListener("resize", draw);

function describe() {
  const [first, second] = data.explained_ratio;
  const groups = [...new Set(data.points.map((p) => p.group))].sort();
  legend.replaceChildren(
    ...groups.map((group) => el("span", { style: `--swatch:${groupColour(group)}` }, `${group} (${data.points.filter((p) => p.group === group).length})`)),
    el("span", { style: "--swatch:transparent" }, "★ your question"),
  );
  const parts = [
    el(
      "p",
      { class: "note" },
      `${data.points.length} chunks, ${data.dimensions} dimensions each. The two axes keep ${fmt(first * 100, 1)}% and ${fmt(second * 100, 1)}% of the spread — ${fmt((first + second) * 100, 1)}% in total. `,
      "The rest is thrown away, so two points that look close here can be far apart in the real space, and the reverse. Use the map to see broad structure, never to judge a single retrieval.",
    ),
  ];
  if (data.query) {
    const q = data.query;
    parts.push(
      el(
        "div",
        { class: `callout ${q.shared >= 7 ? "good" : q.shared >= 4 ? "warn" : "bad"}` },
        `Of the ${q.neighbours_full.length} chunks closest to the question in all ${data.dimensions} dimensions (cosine, green rings), only ${q.shared} ${q.shared === 1 ? "is" : "are"} also among the ${q.neighbours_2d.length} closest on this 2-D map (red dashed rings mark the 2-D neighbours that are not truly close).`,
      ),
    );
  }
  explain.replaceChildren(...parts);
}

async function load() {
  const question = document.getElementById("question").value.trim();
  setStatus(status, "Embedding and projecting… (the first load embeds the corpus, or reads it from the cache)");
  try {
    data = await api("/api/map", {
      question: question || null,
      overrides: { embedding: { include_heading_path: document.getElementById("headings").checked } },
    });
    describe();
    draw();
    setStatus(status, "");
  } catch (error) {
    setStatus(status, error.message, true);
  }
}

document.getElementById("form").addEventListener("submit", (event) => {
  event.preventDefault();
  load();
});
await load();
