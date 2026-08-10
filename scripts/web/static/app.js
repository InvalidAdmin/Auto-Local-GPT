const titles = {
  task: "New Task",
  agents: "Agents",
  runs: "Runs",
  models: "Models",
  memory: "Memory",
  files: "Files",
  settings: "Settings",
};

const els = {
  views: [...document.querySelectorAll(".view")],
  nav: [...document.querySelectorAll(".nav-item")],
  title: document.getElementById("view-title"),
  backendPill: document.getElementById("backend-pill"),
  setupPill: document.getElementById("setup-pill"),
  setupBanner: document.getElementById("setup-banner"),
  sessionPill: document.getElementById("session-pill"),
  eventLog: document.getElementById("event-log"),
  pending: document.getElementById("pending-command"),
  taskInput: document.getElementById("task-input"),
  runProgress: document.getElementById("run-progress"),
  progressBar: document.getElementById("progress-bar"),
  progressLabel: document.getElementById("progress-label"),
  progressSteps: document.getElementById("progress-steps"),
  progressElapsed: document.getElementById("progress-elapsed"),
};

let setupReady = false;

function showView(name) {
  els.views.forEach((v) => v.classList.toggle("hidden", v.id !== `view-${name}`));
  els.nav.forEach((n) => n.classList.toggle("active", n.dataset.view === name));
  els.title.textContent = titles[name] || name;
  if (name === "models") refreshModels();
  if (name === "files") refreshFiles();
  if (name === "agents") loadAgent();
  if (name === "settings") loadSettings();
  if (name === "memory") refreshMemory();
  if (name === "runs") refreshRuns();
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
  const inner =
    thoughts.thoughts && typeof thoughts.thoughts === "object" ? thoughts.thoughts : thoughts;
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

function stepBadge(ev) {
  return ev.step ? `<span class="step-badge">step ${escapeHtml(ev.step)}</span>` : "";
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
      <header class="chat-meta"><span class="who">Thoughts</span>${stepBadge(ev)}<time>${formatTime(ev.ts)}</time></header>
      ${body}
      ${details ? `<div class="chat-details">${details}</div>` : ""}
    </article>`;
}

function renderActionBubble(ev) {
  const waiting = ev.type === "awaiting_approval";
  return `
    <article class="chat-msg action ${waiting ? "awaiting" : ""}">
      <header class="chat-meta">
        <span class="who">${waiting ? "Command · needs approval" : "Command"}</span>
        ${stepBadge(ev)}
        <time>${formatTime(ev.ts)}</time>
      </header>
      <p class="chat-command"><code>${escapeHtml(ev.command || "unknown")}</code></p>
      ${formatArgs(ev.arguments)}
    </article>`;
}

function renderSystemBubble(ev) {
  let message = String(ev.message || "");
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
      <header class="chat-meta"><span class="who">${escapeHtml(title)}</span>${stepBadge(ev)}<time>${formatTime(ev.ts)}</time></header>
      <p class="chat-text">${escapeHtml(body)}</p>
    </article>`;
}

function renderStatusLine(ev) {
  return `
    <div class="chat-status">
      <span>${escapeHtml(ev.message || "…")}</span>
      ${stepBadge(ev)}
      <time>${formatTime(ev.ts)}</time>
    </div>`;
}

function renderErrorBubble(ev) {
  const trace = ev.traceback
    ? `<details class="chat-trace"><summary>Technical details</summary><pre>${escapeHtml(ev.traceback)}</pre></details>`
    : "";
  return `
    <article class="chat-msg error">
      <header class="chat-meta"><span class="who">Error</span>${stepBadge(ev)}<time>${formatTime(ev.ts)}</time></header>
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
      delete body.step;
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
    els.eventLog.innerHTML = `<div class="chat-empty">Run the agent to see thoughts, commands, and results as a conversation.</div>`;
    return;
  }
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
  if (!pending || !pending.command) {
    return "None — waiting for the agent to propose an action.";
  }
  const args = formatArgs(pending.arguments);
  return `<div class="pending-readable">
    <div class="pending-cmd"><code>${escapeHtml(pending.command)}</code></div>
    ${args || '<p class="muted">No arguments</p>'}
  </div>`;
}

function setApprovalEnabled(on) {
  ["btn-approve", "btn-approve-3", "btn-reject", "btn-feedback"].forEach((id) => {
    document.getElementById(id).disabled = !on;
  });
}

function updateProgress(state) {
  const active = state.active && (state.running || state.paused_for_approval || state.thinking);
  els.runProgress.classList.toggle("hidden", !active);
  if (!active) return;
  let label = "Idle";
  let pct = 15;
  if (state.thinking) {
    label = "Waiting on local model…";
    pct = 70;
  } else if (state.paused_for_approval) {
    label = "Awaiting your approval";
    pct = 100;
  } else if (state.running) {
    label = "Running";
    pct = 40;
  }
  els.progressLabel.textContent = label;
  els.progressSteps.textContent = `step ${state.step_count || 0}`;
  els.progressElapsed.textContent = `${state.elapsed_seconds || 0}s`;
  els.progressBar.style.width = `${pct}%`;
  els.progressBar.classList.toggle("pulse", !!state.thinking);
}

async function refreshSetup() {
  const status = await api("/api/setup/status");
  setupReady = !!status.ready;
  els.setupPill.textContent = setupReady ? "setup: ready" : "setup: needs work";
  els.setupPill.className = setupReady ? "pill" : "pill warn";

  const banner = els.setupBanner;
  if (setupReady) {
    banner.classList.add("hidden");
    banner.innerHTML = "";
  } else {
    banner.classList.remove("hidden");
    const issues = (status.issues || []).map((i) => `<li>${escapeHtml(i)}</li>`).join("");
    banner.innerHTML = `
      <div class="setup-title">Finish local setup before running the agent</div>
      <ol class="setup-steps">${(status.steps || [])
        .map(
          (s) =>
            `<li class="${s.done ? "done" : ""}"><strong>${escapeHtml(s.label)}</strong> — ${escapeHtml(
              s.detail || "",
            )}</li>`,
        )
        .join("")}</ol>
      <ul class="setup-issues">${issues}</ul>
      <div class="actions">
        <button class="primary" data-goto="models">Open Models</button>
        <button class="ghost" data-goto="settings">Open Settings</button>
      </div>`;
    banner.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => showView(btn.dataset.goto));
    });
  }
  document.getElementById("btn-start").disabled = !setupReady;
  return status;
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
  } else if (state.thinking) {
    pill.textContent = "thinking";
    pill.className = "pill";
    setApprovalEnabled(false);
  } else if (state.running) {
    pill.textContent = "running";
    pill.className = "pill";
    setApprovalEnabled(false);
  } else {
    pill.textContent = "idle";
    pill.className = "pill muted";
    setApprovalEnabled(false);
    if (!state.pending_command?.command) {
      els.pending.innerHTML = formatPendingCommand(null);
    }
  }
  updateProgress(state);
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
          <div class="meta">${escapeHtml(b.detail || "")}${
            b.endpoint ? " · " + escapeHtml(b.endpoint) : ""
          }</div>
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
    root.innerHTML = `<div class="list-item"><div class="meta">No local models found under ./models or LM Studio caches. Download a GGUF above.</div></div>`;
    return;
  }
  root.innerHTML = data.models
    .map(
      (m) => `<div class="list-item ${m.active ? "active-model" : ""}">
        <div>
          <div class="title">${escapeHtml(m.name)}</div>
          <div class="meta">${escapeHtml(m.path)}</div>
        </div>
        <div class="actions">
          <span class="badge">${escapeHtml(m.source)} · ${escapeHtml(m.format)}</span>
          <button class="ghost btn-use-model" data-path="${encodeURIComponent(m.path)}" ${
            m.active ? "disabled" : ""
          }>${m.active ? "Active" : "Use"}</button>
        </div>
      </div>`,
    )
    .join("");
  root.querySelectorAll(".btn-use-model").forEach((btn) => {
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.textContent = "Saving…";
      try {
        await api("/api/models/select", {
          method: "POST",
          body: JSON.stringify({ path: decodeURIComponent(btn.dataset.path), persist: true }),
        });
        await refreshModels();
        await refreshSetup();
      } catch (err) {
        btn.textContent = "Use";
        btn.disabled = false;
        alert(err.message);
      }
    });
  });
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
          <div class="meta">${escapeHtml(f.path)} · ${f.size_bytes} bytes</div>
        </div>
        <div class="actions">
          ${
            f.previewable
              ? `<button class="ghost btn-preview" data-path="${encodeURIComponent(f.path)}">Preview</button>`
              : ""
          }
          <a class="badge" href="/files/${encodeURIComponent(f.path)}">open</a>
          <button class="ghost btn-delete-file" data-path="${encodeURIComponent(f.path)}">Delete</button>
        </div>
      </div>`,
    )
    .join("");

  root.querySelectorAll(".btn-preview").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const path = decodeURIComponent(btn.dataset.path);
        const preview = await api(`/api/files/preview?path=${encodeURIComponent(path)}`);
        document.getElementById("file-preview").textContent =
          preview.text + (preview.truncated ? "\n\n…truncated…" : "");
      } catch (err) {
        document.getElementById("file-preview").textContent = err.message;
      }
    });
  });
  root.querySelectorAll(".btn-delete-file").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const path = decodeURIComponent(btn.dataset.path);
      if (!confirm(`Delete ${path}?`)) return;
      await api("/api/files", {
        method: "DELETE",
        body: JSON.stringify({ path }),
      });
      document.getElementById("file-preview").textContent = "Select a file to preview.";
      await refreshFiles();
    });
  });
}

async function refreshMemory() {
  const data = await api("/api/memory");
  document.getElementById("memory-meta").textContent =
    `${data.count || 0} entries · backend=${data.backend || "?"} (configured=${data.configured_backend || "?"})`;
  const root = document.getElementById("memory-list");
  if (!data.items?.length) {
    root.innerHTML = `<div class="list-item"><div class="meta">Memory is empty.</div></div>`;
    return;
  }
  root.innerHTML = data.items
    .slice()
    .reverse()
    .map(
      (item) => `<div class="list-item">
        <div>
          <div class="title">#${item.index}</div>
          <div class="meta memory-text">${escapeHtml(item.text)}</div>
        </div>
      </div>`,
    )
    .join("");
}

async function refreshRuns() {
  const data = await api("/api/runs");
  const root = document.getElementById("runs-list");
  if (!data.runs?.length) {
    root.innerHTML = `<div class="list-item"><div class="meta">No saved runs yet. Start a task to create one.</div></div>`;
    return;
  }
  root.innerHTML = data.runs
    .map(
      (run) => `<div class="list-item">
        <div>
          <div class="title">${escapeHtml(run.title || run.id)}</div>
          <div class="meta">${escapeHtml(run.id)} · ${escapeHtml(run.status || "?")} · steps ${run.step_count || 0}</div>
        </div>
        <div class="row">
          <button class="ghost" data-resume-run="${escapeHtml(run.id)}">Resume</button>
          <button class="ghost" data-delete-run="${escapeHtml(run.id)}">Delete</button>
        </div>
      </div>`,
    )
    .join("");
  root.querySelectorAll("[data-resume-run]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api(`/api/runs/${encodeURIComponent(btn.dataset.resumeRun)}/resume`, {
          method: "POST",
          body: JSON.stringify({
            continuous: document.getElementById("continuous")?.checked || false,
            auto_authorize: document.getElementById("auto-authorize")?.checked || false,
          }),
        });
        showView("task");
        await refreshSession();
      } catch (err) {
        alert(err.message);
      }
    });
  });
  root.querySelectorAll("[data-delete-run]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete run ${btn.dataset.deleteRun}?`)) return;
      await api(`/api/runs/${encodeURIComponent(btn.dataset.deleteRun)}`, { method: "DELETE" });
      await refreshRuns();
    });
  });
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
  const jsonMode = document.getElementById("set-json-mode");
  if (jsonMode) jsonMode.value = s.json_mode || "auto";
  const memBackend = document.getElementById("set-memory-backend");
  if (memBackend) memBackend.value = s.memory_backend || "auto";
  const execLocal = document.getElementById("set-exec-local");
  if (execLocal) execLocal.checked = !!s.execute_local_commands;
  const workspace = document.getElementById("set-workspace");
  if (workspace) workspace.value = s.workspace_dir || "auto_gpt_workspace";
  const maxSteps = document.getElementById("set-max-steps");
  if (maxSteps) maxSteps.value = s.agent_max_steps ?? 50;
  const maxRetries = document.getElementById("set-max-retries");
  if (maxRetries) maxRetries.value = s.agent_max_retries ?? 2;
  document.getElementById("set-ollama").value = s.ollama_host || "";
  document.getElementById("set-ollama-model").value = s.ollama_model || "";
  document.getElementById("set-lmstudio").value = s.lm_studio_base_url || "";
  document.getElementById("set-openai-compat").value = s.openai_compat_base_url || "";
  document.getElementById("set-local-api-key").value = s.local_openai_api_key || "";
  document.getElementById("set-hf-token").value = s.huggingface_api_token || "";
}

document.getElementById("btn-start").addEventListener("click", async () => {
  try {
    await refreshSetup();
    if (!setupReady) {
      alert("Finish local setup first (see banner).");
      return;
    }
    const goal = els.taskInput.value.trim();
    const payload = {
      continuous: document.getElementById("continuous").checked,
      auto_authorize: document.getElementById("auto-authorize").checked,
    };
    if (goal) {
      const agent = await api("/api/agent");
      payload.ai_name = agent.ai_name || "Local-GPT";
      payload.ai_role = agent.ai_role;
      payload.ai_goals = [goal, ...(agent.ai_goals || []).slice(0, 4)];
    }
    await api("/api/session/start", { method: "POST", body: JSON.stringify(payload) });
    await refreshSession();
  } catch (err) {
    alert(err.message);
  }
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

document.getElementById("btn-approve-3").addEventListener("click", async () => {
  await api("/api/session/approve", {
    method: "POST",
    body: JSON.stringify({ decision: "y", count: 3 }),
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

document.getElementById("btn-test-chat").addEventListener("click", async () => {
  const input = document.getElementById("test-chat-input");
  const out = document.getElementById("test-chat-result");
  out.textContent = "Sending to local backend…";
  try {
    const result = await api("/api/chat/test", {
      method: "POST",
      body: JSON.stringify({ message: input.value || "Hello from Auto-Local-GPT" }),
    });
    out.textContent = `[${result.backend}] ${result.model || ""}\n\n${result.reply}`;
    await refreshSetup();
  } catch (err) {
    out.textContent = err.message;
  }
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
document.getElementById("btn-refresh-memory").addEventListener("click", refreshMemory);
document.getElementById("btn-refresh-runs")?.addEventListener("click", refreshRuns);
document.getElementById("btn-clear-memory").addEventListener("click", async () => {
  if (!confirm("Clear all local memory entries?")) return;
  await api("/api/memory/clear", { method: "POST", body: "{}" });
  await refreshMemory();
});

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
    await refreshSetup();
  } catch (err) {
    status.textContent = err.message;
  }
});

document.getElementById("btn-save-settings").addEventListener("click", async () => {
  try {
    const result = await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({
        inference_backend: document.getElementById("set-backend").value,
        smart_llm_model: document.getElementById("set-model").value,
        temperature: Number(document.getElementById("set-temp").value),
        gpu_layers: Number(document.getElementById("set-gpu").value),
        n_ctx: Number(document.getElementById("set-ctx").value),
        force_json: document.getElementById("set-json").checked,
        json_mode: document.getElementById("set-json-mode")?.value || "auto",
        memory_backend: document.getElementById("set-memory-backend")?.value || "auto",
        execute_local_commands: document.getElementById("set-exec-local")?.checked || false,
        workspace_dir: document.getElementById("set-workspace")?.value || "auto_gpt_workspace",
        agent_max_steps: Number(document.getElementById("set-max-steps")?.value || 50),
        agent_max_retries: Number(document.getElementById("set-max-retries")?.value || 2),
        ollama_host: document.getElementById("set-ollama").value,
        ollama_model: document.getElementById("set-ollama-model").value,
        lm_studio_base_url: document.getElementById("set-lmstudio").value,
        openai_compat_base_url: document.getElementById("set-openai-compat").value,
        local_openai_api_key: document.getElementById("set-local-api-key").value,
        huggingface_api_token: document.getElementById("set-hf-token").value,
        persist: document.getElementById("set-persist").checked,
      }),
    });
    document.getElementById("settings-status").textContent = result.persisted
      ? `Saved to ${result.env_path}`
      : "Applied for this process only.";
    await refreshBackends();
    await refreshSetup();
  } catch (err) {
    document.getElementById("settings-status").textContent = err.message;
  }
});

document.getElementById("set-show-api-key")?.addEventListener("change", (ev) => {
  document.getElementById("set-local-api-key").type = ev.target.checked ? "text" : "password";
  document.getElementById("set-hf-token").type = ev.target.checked ? "text" : "password";
});

refreshSetup().catch(console.error);
refreshBackends().catch(console.error);
refreshSession().catch(console.error);
setInterval(() => {
  refreshSession().catch(() => {});
}, 1500);
setInterval(() => {
  refreshSetup().catch(() => {});
}, 8000);
