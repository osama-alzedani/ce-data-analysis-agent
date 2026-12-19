// Front-end of the CE Data Analysis & Decision Support System
const $ = (id) => document.getElementById(id);
const chat = $("chat");
const history = [];

// ---------- helpers
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function md(text) { // tiny markdown: **bold**, bullet lists, line breaks, highlighted recommendation
  const lines = esc(text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").split("\n");
  let html = "", inList = false;
  for (const line of lines) {
    const item = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)/);
    if (item) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${item[1]}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    html += line.trim() ? `<p>${line}</p>` : "";
  }
  if (inList) html += "</ul>";
  return html.replace(/(Recommendation:)/g, '<b class="reco">$1</b>');
}

function mode() { return document.querySelector('input[name="mode"]:checked').value; }

function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  div.innerHTML = html;
  chat.appendChild(div);
  div.scrollIntoView({ behavior: "smooth", block: "start" });
  return div;
}

// ---------- ask the agent
async function ask(question) {
  if (!question.trim()) return;
  addMsg("user", esc(question));
  const box = addMsg("bot", '<div class="working"><span class="dot"></span> The agent is selecting tools and analyzing the data…</div>');
  const payload = {
    message: question, history, mode: mode(),
    llm: { base_url: $("base-url").value, model: $("model").value, api_key: $("api-key").value },
  };
  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    render(box, data);
    history.push({ role: "user", content: question }, { role: "assistant", content: data.answer });
  } catch (err) {
    box.innerHTML = `<div class="error">Error: ${esc(err.message)}</div>`;
  }
}

function render(box, data) {
  let html = `<div class="mode-tag">${esc(data.mode)}</div><div class="answer">${md(data.answer)}</div>`;
  for (const c of data.charts) html += `<figure><img src="${c.src}" alt="${esc(c.title)}"><figcaption>${esc(c.title)}</figcaption></figure>`;
  data.tables.forEach((t, i) => {
    html += `<details class="table" ${i === 0 ? "open" : ""}><summary>${esc(t.title)}</summary><div class="scroll">${t.html}</div></details>`;
  });
  const steps = data.steps.map((s, i) => `<li><b>${i + 1}. ${esc(s.step)}</b>${s.tool ? ` → <code>${esc(s.tool)}(${esc(JSON.stringify(s.args || {}))})</code>` : ""}
      ${s.ms !== undefined ? `<span class="ms">${s.ms} ms</span>` : ""}<br><span class="detail">${esc(s.detail || "")}</span></li>`).join("");
  const openSteps = new URLSearchParams(location.search).has("steps") ? "open" : "";
  html += `<details class="steps" ${openSteps}><summary>How the agent answered (${data.steps.length} steps)</summary><ol>${steps}</ol></details>`;
  box.innerHTML = html;
}

// ---------- LLM settings
function fillProvider(key) {
  const p = PROVIDERS[key] || PROVIDERS.custom;
  $("base-url").value = p.base_url;
  $("model").value = p.model;
}
function updateMode() {
  const llm = mode() === "llm";
  $("llm-settings").hidden = !llm;
  $("mode-badge").textContent = llm ? "LLM agent" : "Offline agent";
  $("mode-badge").classList.toggle("on", llm);
}

for (const [key, p] of Object.entries(PROVIDERS)) $("provider").add(new Option(p.label, key));
$("provider").value = PROVIDERS[DEFAULTS.provider] ? DEFAULTS.provider : "gemini";
fillProvider($("provider").value);
if (DEFAULTS.base_url) $("base-url").value = DEFAULTS.base_url;
if (DEFAULTS.model) $("model").value = DEFAULTS.model;
if (DEFAULTS.has_env_key) $("api-key").placeholder = "using LLM_API_KEY from .env";
$("provider").addEventListener("change", (e) => fillProvider(e.target.value));
document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", updateMode));

$("load-models").addEventListener("click", async () => {
  $("llm-status").textContent = "Loading models…";
  try {
    const res = await fetch("/api/models", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ base_url: $("base-url").value, api_key: $("api-key").value }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    $("model-list").innerHTML = data.models.map((m) => `<option value="${esc(m)}">`).join("");
    $("llm-status").textContent = `${data.models.length} models found – pick one in the Model box.`;
  } catch (err) { $("llm-status").textContent = "Could not load models: " + err.message; }
});

// ---------- datasets
async function loadDatasets() {
  const list = await (await fetch("/api/datasets")).json();
  $("datasets").innerHTML = list.map((d) => `<li title="${esc(d.description)}"><b>${esc(d.name)}</b><span>${d.rows} rows</span></li>`).join("");
}
$("upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/upload", { method: "POST", body: form });
  const data = await res.json();
  $("upload-status").textContent = res.ok ? `Added dataset “${data.name}”.` : data.error;
  loadDatasets();
});

// ---------- events
document.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
$("ask").addEventListener("submit", (e) => { e.preventDefault(); const q = $("q").value; $("q").value = ""; ask(q); });

loadDatasets();
updateMode();
const params = new URLSearchParams(location.search);   // demo shortcut: /?q=your+question
if (params.get("q")) ask(params.get("q"));
