import { api, header, renderTrace, setStatus, settingsFields } from "./common.js";

header("index.html");
const status = document.getElementById("status");
const result = document.getElementById("result");
const question = document.getElementById("question");
const button = document.getElementById("run");

document.getElementById("examples").addEventListener("change", (event) => {
  if (event.target.value) question.value = event.target.value;
});

const defaults = await api("/api/settings");
const fields = settingsFields(defaults);
document.getElementById("settings").replaceWith(fields);

document.getElementById("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const overrides = fields.readOverrides();
  button.disabled = true;
  const slow = overrides.generation.provider === "ollama" || overrides.retrieval.multi_query || overrides.retrieval.hyde;
  setStatus(status, slow ? "Running… the local LLM takes 5–30 s." : "Running… (the first run with new settings loads models and builds the index)");
  const started = performance.now();
  try {
    const response = await api("/api/ask", { question: question.value, overrides });
    result.replaceChildren(renderTrace(response));
    setStatus(status, `Done in ${((performance.now() - started) / 1000).toFixed(1)} s (including model loading and network).`);
  } catch (error) {
    setStatus(status, error.message, true);
  } finally {
    button.disabled = false;
  }
});
