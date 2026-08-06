const titles = {
  task: "New Task",
  agents: "Agents",
  models: "Models",
  files: "Files",
  settings: "Settings",
};

const els = {
  views: [...document.querySelectorAll(".view")],
  nav: [...document.querySelectorAll(".nav-item")],
  title: document.getElementById("view-title"),
  backendPill: document.getElementById("backend-pill"),
  sessionPill: document.getElementById("session-pill"),
  eventLog: document.getElementById("event-log"),
  pending: document.getElementById("pending-command"),
  taskInput: document.getElementById("task-input"),
};

function showView(name) {
  els.views.forEach((v) => v.classList.toggle("hidden", v.id !== `view-${name}`));
  els.nav.forEach((n) => n.classList.toggle("active", n.dataset.view === name));
  els.title.textContent = titles[name] || name;
  if (name === "models") refreshModels();
  if (name === "files") refreshFiles();
  if (name === "agents") loadAgent();
  if (name === "settings") loadSettings();
}

els.nav.forEach((btn) => btn.addEventListener("click", () => showView(btn.dataset.view)));
document.getElementById("sidebar-toggle")?.addEventListener("click", () => {
  document.getElementById("sidebar").classList.toggle("hidden");
});

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function formatTime(ts) {
  return new Date((ts || 0) * 1000).toLocaleTimeString();
}

function formatArgs(args) {
  if (args == null || args === "") return "";
  if (typeof args !== "object") return escapeHtml(String(args));
  const entries = Object.entries(args);
  if (!entries.length) return "";
  return `<dl class="arg-list">${entries
    .map(
      ([k, v]) =>
        `<div class="arg-row"><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(
          typeof v === "string" ? v : JSON.stringify(v),
        )}</dd></div>`,
    )
    .join("")}</dl>`;
}

function formatPlan(plan) {
  if (!plan) return "";
  const lines = Array.isArray(plan)
    ? plan
    : String(plan)
        .split("\n")
        .map((l) => l.replace(/^[-•]\s*/, "").trim())
        .filter(Boolean);
  if (!lines.length) return "";
  return `<ul class="plan-list">${lines.map((l) => `<li>${escapeHtml(l)}</li>`).join("")}</ul>`;
}

function extractThoughts(ev) {
  const thoughts = ev.thoughts || {};
  // Parsed agent replies nest thoughts under thoughts.thoughts and command at top level
  const inner = thoughts.thoughts && typeof thoughts.thoughts === "object" ? thoughts.thoughts : thoughts;
  const command =
    (thoughts.command && typeof thoughts.command === "object" ? thoughts.command : null) ||
    (inner.command && typeof inner.command === "object" ? inner.command : null);
  return {
    text: inner.text || inner.speak || "",
    reasoning: inner.reasoning || "",
    plan: inner.plan || "",
    criticism: inner.criticism || "",
    speak: inner.speak || "",
    command,
  };
}

function renderAssistantBubble(ev) {
  const t = extractThoughts(ev);
  const body = t.text
    ? `<p class="chat-text">${escapeHtml(t.text)}</p>`
    : `<p class="chat-text muted">The agent replied, but no readable thought text was found.</p>`;
  const details = [
    t.reasoning
      ? `<div class="chat-detail"><span class="detail-label">Reasoning</span><p>${escapeHtml(t.reasoning)}</p></div>`
      : "",
    t.plan
      ? `<div class="chat-detail"><span class="detail-label">Plan</span>${formatPlan(t.plan)}</div>`
      : "",
    t.criticism
      ? `<div class="chat-detail"><span class="detail-label">Self-critique</span><p>${escapeHtml(t.criticism)}</p></div>`
      : "",
  ].join("");
  return `
    <article class="chat-msg agent">
      <header class="chat-meta"><span class="who">Agent</span><time>${formatTime(ev.ts)}</time></header>
      ${body}
      ${details ? `<div class="chat-details">${details}</div>` : ""}
    </article>`;
}

function renderActionBubble(ev) {
  const waiting = ev.type === "awaiting_approval";
  return `
    <article class="chat-msg action ${waiting ? "awaiting" : ""}">
      <header class="chat-meta">
        <span class="who">${waiting ? "Awaiting approval" : "Next action"}</span>
        <time>${formatTime(ev.ts)}</time>
      </header>
      <p class="chat-command"><code>${escapeHtml(ev.command || "unknown")}</code></p>
      ${formatArgs(ev.arguments)}
    </article>`;
}

function renderSystemBubble(ev) {
  let message = String(ev.message || "");
  // Soften the machine-prefixed result strings into readable copy
  const returned = message.match(/^Command\s+(\S+)\s+returned:\s*([\s\S]*)$/i);
  const errored = message.match(/^Command\s+(\S+)\s+threw the following error:\s*([\s\S]*)$/i);
  let title = "Result";
  let body = message;
  if (returned) {
    title = `Result · ${returned[1]}`;
    body = returned[2].trim() || "(empty)";
  } else if (errored) {
    title = `Error · ${errored[1]}`;
    body = errored[2].trim() || message;
  }
  return `
    <article class="chat-msg system">
      <header class="chat-meta"><span class="who">${escapeHtml(title)}</span><time>${formatTime(ev.ts)}</time></header>
      <p class="chat-text">${escapeHtml(body)}</p>
    </article>`;
}

function renderStatusLine(ev) {
  return `
    <div class="chat-status">
      <span>${escapeHtml(ev.message || "…")}</span>
      <time>${formatTime(ev.ts)}</time>
    </div>`;
}

function renderErrorBubble(ev) {
  const trace = ev.traceback
    ? `<details class="chat-trace"><summary>Technical details</summary><pre>${escapeHtml(ev.traceback)}</pre></details>`
    : "";
  return `
    <article class="chat-msg error">
      <header class="chat-meta"><span class="who">Error</span><time>${formatTime(ev.ts)}</time></header>
      <p class="chat-text">${escapeHtml(ev.message || "Something went wrong")}</p>
      ${trace}
    </article>`;
}

function renderEvent(ev) {
  switch (ev.type) {
    case "assistant_reply":
      return renderAssistantBubble(ev);
    case "next_action":
    case "awaiting_approval":
      return renderActionBubble(ev);
    case "system":
      return renderSystemBubble(ev);
    case "status":
      return renderStatusLine(ev);
    case "error":
      return renderErrorBubble(ev);
    default: {
      const body = { ...ev };
      delete body.type;
      delete body.ts;
      return `
        <article class="chat-msg system">
          <header class="chat-meta"><span class="who">${escapeHtml(ev.type || "event")}</span><time>${formatTime(ev.ts)}</time></header>
          <pre class="chat-fallback">${escapeHtml(JSON.stringify(body, null, 2))}</pre>
        </article>`;
    }
  }
}

function renderEvents(events) {
  const list = events || [];
  if (!list.length) {
    els.eventLog.innerHTML = `<div class="chat-empty">Run the agent to see a readable conversation here — thoughts, proposed actions, and results.</div>`;
    return;
  }
  // Chronological (oldest → newest) so it reads like a chat transcript
  els.eventLog.innerHTML = list.map(renderEvent).join("");
  els.eventLog.scrollTop = els.eventLog.scrollHeight;
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function formatPendingCommand(pending) {
  if (!pending || !pending.command) return "None — waiting for the agent to propose an action.";
  const args = formatArgs(pending.arguments);
  return `<div class="pending-readable">
    <div class="pending-cmd"><code>${escapeHtml(pending.command)}</code></div>
    ${args || "<p class=\"muted\">No arguments</p>"}
  </div>`;
}

function setApprovalEnabled(on) {
  ["btn-approve", "btn-reject", "btn-feedback"].forEach((id) => {
    document.getElementById(id).disabled = !on;
  });
}

async function refreshSession() {
  const state = await api("/api/session");
  const pill = els.sessionPill;
  if (!state.active) {
    pill.textContent = "idle";
    pill.className = "pill muted";
    setApprovalEnabled(false);
    els.pending.innerHTML = formatPendingCommand(null);
  } else if (state.paused_for_approval) {
    pill.textContent = "awaiting approval";
    pill.className = "pill warn";
    setApprovalEnabled(true);
    els.pending.innerHTML = formatPendingCommand(state.pending_command);
  } else if (state.running) {
    pill.textContent = "running";
    pill.className = "pill";
    setApprovalEnabled(false);
    // Keep last pending display while thinking; clear only when truly idle
  } else {
    pill.textContent = "idle";
    pill.className = "pill muted";
    setApprovalEnabled(false);
    if (!state.pending_command?.command) {
      els.pending.innerHTML = formatPendingCommand(null);
    }
  }
  renderEvents(state.events || []);
  if (state.backend) {
    els.backendPill.textContent = `backend: ${state.backend}`;
  }
}

async function refreshBackends() {
  const data = await api("/api/backends");
  els.backendPill.textContent = `backend: ${data.active}`;
  const root = document.getElementById("backend-list");
  root.innerHTML = data.backends
    .map(
      (b) => `<div class="list-item">
        <div>
          <div class="title">${escapeHtml(b.name)}</div>
          <div class="meta">${escapeHtml(b.detail || "")}${b.endpoint ? " · " + escapeHtml(b.endpoint) : ""}</div>
        </div>
        <span class="badge ${b.available ? "" : "off"}">${b.available ? "available" : "offline"}</span>
      </div>`,
    )
    .join("");
}

async function refreshModels() {
  await refreshBackends();
  const data = await api("/api/models");
  const root = document.getElementById("model-list");
  if (!data.models.length) {
    root.innerHTML = `<div class="list-item"><div class="meta">No local models found under ./models or LM Studio caches.</div></div>`;
    return;
  }
  root.innerHTML = data.models
    .map(
      (m) => `<div class="list-item">
        <div>
          <div class="title">${escapeHtml(m.name)}</div>
          <div class="meta">${escapeHtml(m.path)}</div>
        </div>
        <span class="badge">${escapeHtml(m.source)} · ${escapeHtml(m.format)}</span>
      </div>`,
    )
    .join("");
}

async function refreshFiles() {
  const data = await api("/api/files");
  const root = document.getElementById("file-list");
  if (!data.files.length) {
    root.innerHTML = `<div class="list-item"><div class="meta">No artifacts yet.</div></div>`;
    return;
  }
  root.innerHTML = data.files
    .map(
      (f) => `<div class="list-item">
        <div>
          <div class="title">${escapeHtml(f.name)}</div>
          <div class="meta">${escapeHtml(f.path)}</div>
        </div>
        <a class="badge" href="/files/${encodeURIComponent(f.path)}">open</a>
      </div>`,
    )
    .join("");
}

async function loadAgent() {
  const agent = await api("/api/agent");
  document.getElementById("ai-name").value = agent.ai_name || "";
  document.getElementById("ai-role").value = agent.ai_role || "";
  document.getElementById("ai-goals").value = (agent.ai_goals || []).join("\n");
}

async function loadSettings() {
  const s = await api("/api/settings");
  document.getElementById("set-backend").value = s.inference_backend || "llama.cpp";
  document.getElementById("set-model").value = s.smart_llm_model || "";
  document.getElementById("set-temp").value = s.temperature ?? 0.36;
  document.getElementById("set-gpu").value = s.gpu_layers ?? 0;
  document.getElementById("set-ctx").value = s.n_ctx ?? 2048;
  document.getElementById("set-json").checked = !!s.force_json;
  document.getElementById("set-ollama").value = s.ollama_host || "";
  document.getElementById("set-lmstudio").value = s.lm_studio_base_url || "";
}

document.getElementById("btn-start").addEventListener("click", async () => {
  const goal = els.taskInput.value.trim();
  const payload = {
    continuous: document.getElementById("continuous").checked,
    auto_authorize: document.getElementById("auto-authorize").checked,
    max_steps: document.getElementById("continuous").checked ? null : 1,
  };
  if (goal) {
    const agent = await api("/api/agent");
    payload.ai_name = agent.ai_name || "Local-GPT";
    payload.ai_role = agent.ai_role;
    payload.ai_goals = [goal, ...(agent.ai_goals || []).slice(0, 4)];
  }
  await api("/api/session/start", { method: "POST", body: JSON.stringify(payload) });
  await refreshSession();
});

document.getElementById("btn-stop").addEventListener("click", async () => {
  await api("/api/session/stop", { method: "POST", body: "{}" });
  await refreshSession();
});

document.getElementById("btn-approve").addEventListener("click", async () => {
  await api("/api/session/approve", {
    method: "POST",
    body: JSON.stringify({ decision: "y" }),
  });
  await refreshSession();
});

document.getElementById("btn-reject").addEventListener("click", async () => {
  await api("/api/session/approve", {
    method: "POST",
    body: JSON.stringify({ decision: "n" }),
  });
  await refreshSession();
});

document.getElementById("btn-feedback").addEventListener("click", async () => {
  const feedback = document.getElementById("feedback").value.trim();
  await api("/api/session/approve", {
    method: "POST",
    body: JSON.stringify({ decision: feedback || "update your plan", feedback }),
  });
  await refreshSession();
});

document.getElementById("btn-save-agent").addEventListener("click", async () => {
  const goals = document
    .getElementById("ai-goals")
    .value.split("\n")
    .map((g) => g.trim())
    .filter(Boolean);
  await api("/api/agent", {
    method: "POST",
    body: JSON.stringify({
      ai_name: document.getElementById("ai-name").value,
      ai_role: document.getElementById("ai-role").value,
      ai_goals: goals,
    }),
  });
  document.getElementById("agent-save-status").textContent = "Saved.";
});

document.getElementById("btn-refresh-backends").addEventListener("click", refreshModels);
document.getElementById("btn-refresh-files").addEventListener("click", refreshFiles);

document.getElementById("btn-download").addEventListener("click", async () => {
  const status = document.getElementById("download-status");
  status.textContent = "Downloading…";
  try {
    const result = await api("/api/models/download", {
      method: "POST",
      body: JSON.stringify({
        repo_id: document.getElementById("hf-repo").value,
        filename: document.getElementById("hf-file").value,
      }),
    });
    status.textContent = `Saved to ${result.path}`;
    await refreshModels();
  } catch (err) {
    status.textContent = err.message;
  }
});

document.getElementById("btn-save-settings").addEventListener("click", async () => {
  await api("/api/settings", {
    method: "POST",
    body: JSON.stringify({
      inference_backend: document.getElementById("set-backend").value,
      smart_llm_model: document.getElementById("set-model").value,
      temperature: Number(document.getElementById("set-temp").value),
      gpu_layers: Number(document.getElementById("set-gpu").value),
      n_ctx: Number(document.getElementById("set-ctx").value),
      force_json: document.getElementById("set-json").checked,
      ollama_host: document.getElementById("set-ollama").value,
      lm_studio_base_url: document.getElementById("set-lmstudio").value,
    }),
  });
  document.getElementById("settings-status").textContent = "Applied for this process.";
  await refreshBackends();
});

refreshBackends().catch(console.error);
refreshSession().catch(console.error);
setInterval(() => refreshSession().catch(() => {}), 1500);
