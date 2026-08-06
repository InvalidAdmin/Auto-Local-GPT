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

function renderEvents(events) {
  els.eventLog.innerHTML = (events || [])
    .slice()
    .reverse()
    .map((ev) => {
      const body = { ...ev };
      delete body.type;
      delete body.ts;
      return `<div class="event"><div class="tag">${ev.type}</div><div class="meta">${new Date(
        (ev.ts || 0) * 1000,
      ).toLocaleTimeString()}</div><pre>${escapeHtml(JSON.stringify(body, null, 2))}</pre></div>`;
    })
    .join("");
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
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
    els.pending.textContent = "None";
  } else if (state.paused_for_approval) {
    pill.textContent = "awaiting approval";
    pill.className = "pill warn";
    setApprovalEnabled(true);
    els.pending.textContent = JSON.stringify(state.pending_command, null, 2);
  } else if (state.running) {
    pill.textContent = "running";
    pill.className = "pill";
    setApprovalEnabled(false);
  } else {
    pill.textContent = "idle";
    pill.className = "pill muted";
    setApprovalEnabled(false);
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
