(() => {
  "use strict";

  const SESSION_STORAGE_KEY = "researchos-session-v1";
  const AGENTS = ["Planner Agent", "Research Agent", "Document Agent", "Fact-Checking Agent", "Writing Agent"];
  const DEFAULT_MODELS = {
    openai: "gpt-6-luna",
    anthropic: "claude-haiku-4-5-20251001",
    gemini: "gemini-3.8-flash",
    openrouter: "openai/gpt-6-luna",
    "ollama-local": "gemma4",
    "ollama-cloud": "gemma4:31b",
  };
  const DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434";
  const state = { sessionId: loadSessionId(), current: null, pollTimer: null, toastTimer: null, documents: [] };

  const $ = (selector) => document.querySelector(selector);
  const refs = {
    question: $("#question-input"),
    start: $("#start-research"),
    progress: $("#progress-panel"),
    report: $("#report-panel"),
    empty: $("#empty-state"),
    steps: $("#agent-steps"),
    docs: $("#document-list"),
    history: $("#history-list"),
    inputFile: $("#document-input"),
    provider: $("#provider-select"),
    model: $("#model-input"),
    key: $("#api-key-input"),
    ollamaUrl: $("#ollama-url-input"),
    aiStatus: $("#ai-status"),
    aiNote: $("#ai-note"),
    toast: $("#toast"),
  };

  function loadSessionId() {
    try {
      const existing = localStorage.getItem(SESSION_STORAGE_KEY);
      if (existing && /^[0-9a-f]{32}$/.test(existing)) return existing;
    } catch (_) { /* Private browsing can disable localStorage. */ }
    const value = crypto.randomUUID().replaceAll("-", "");
    try { localStorage.setItem(SESSION_STORAGE_KEY, value); } catch (_) { /* Session still works until reload. */ }
    return value;
  }

  async function api(path, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("X-ResearchOS-Session", state.sessionId);
    if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
    const response = await fetch(path, { ...options, headers, cache: "no-store" });
    if (!response.ok) {
      let message = `Request failed (${response.status}).`;
      try { message = (await response.json()).error || message; } catch (_) { /* Keep status message. */ }
      throw new Error(message);
    }
    return response;
  }

  async function apiJson(path, options) {
    return (await api(path, options)).json();
  }

  function showToast(message, isError = false) {
    refs.toast.textContent = message;
    refs.toast.classList.toggle("error", isError);
    refs.toast.classList.add("visible");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => refs.toast.classList.remove("visible"), 3600);
  }

  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function labelStatus(status) {
    return status === "complete" ? "Done" : status === "failed" ? "Stopped" : status === "running" ? "Working" : "Queued";
  }

  function updateAI(ai) {
    if (!ai) return;
    if ([...refs.provider.options].some((option) => option.value === ai.provider)) refs.provider.value = ai.provider;
    refs.model.value = ai.model || DEFAULT_MODELS[ai.provider] || "";
    refs.ollamaUrl.value = ai.base_url || DEFAULT_OLLAMA_URL;
    refs.key.value = "";
    refs.aiStatus.textContent = ai.provider === "ollama-local"
      ? "Ollama local selected"
      : ai.configured ? `${ai.label} · ${ai.key_source === "environment" ? "server key" : "ready"}` : "No API key";
    $("#provider-label").textContent = ai.provider === "ollama-local"
      ? "Ollama local selected"
      : ai.configured ? `${ai.label} configured` : "Local evidence mode";
    $("#provider-dot").parentElement.classList.toggle("connected", Boolean(ai.configured && ai.key_source !== "local"));
    syncProviderFields(ai);
  }

  function syncProviderFields(ai = null) {
    const localOllama = refs.provider.value === "ollama-local";
    const cloudOllama = refs.provider.value === "ollama-cloud";
    $("#ollama-url-field").hidden = !localOllama;
    $("#api-key-field").hidden = localOllama;
    $("#api-key-field label").textContent = cloudOllama ? "Ollama Cloud API key" : "API key";
    refs.key.placeholder = cloudOllama ? "Paste Ollama API key" : "Paste provider key";
    if (localOllama) {
      refs.aiNote.textContent = "No API key needed. Start Ollama, pull the selected model, then use its local server URL.";
      $(".transmission-note").textContent = "Your question and retrieved excerpts go to your configured Ollama server. With the default URL, processing stays on this machine.";
    } else if (cloudOllama) {
      refs.aiNote.textContent = ai?.key_source === "environment"
        ? "Using OLLAMA_API_KEY from the server environment. A session key stays in memory only."
        : "Create a key at ollama.com/settings/keys. It stays in server memory and is not saved to the browser or database.";
      $(".transmission-note").textContent = "Your question and retrieved excerpts are sent to Ollama Cloud for analysis. Full uploaded files stay local.";
    } else {
      refs.aiNote.textContent = ai?.key_source === "environment"
        ? "Using the server environment key. An optional session key stays in server memory only."
        : "Keys stay in server memory for this session. Leave blank to use a server environment key.";
      $(".transmission-note").textContent = "With AI enabled, your question and retrieved text excerpts go to the selected provider. Full uploaded files stay local.";
    }
  }

  function renderDocuments(documents) {
    state.documents = documents || [];
    refs.docs.replaceChildren();
    if (!state.documents.length) {
      refs.docs.append(make("p", "empty-sidebar", "Uploaded files stay in this project folder."));
      return;
    }
    for (const doc of state.documents) {
      const row = make("div", "document-row");
      const icon = make("span", "doc-icon", (doc.file_type || "DOC").slice(0, 3).toUpperCase());
      icon.setAttribute("aria-hidden", "true");
      const copy = make("span", "doc-copy");
      copy.append(make("strong", "", doc.filename));
      const detail = doc.page_count ? `${doc.page_count} pages` : doc.file_type;
      copy.append(make("small", "", detail));
      const remove = make("button", "remove-doc", "×");
      remove.type = "button";
      remove.setAttribute("aria-label", `Remove ${doc.filename}`);
      remove.addEventListener("click", () => removeDocument(doc.id));
      row.append(icon, copy, remove);
      refs.docs.append(row);
    }
  }

  function renderHistory(history) {
    refs.history.replaceChildren();
    $("#history-count").textContent = String((history || []).length);
    if (!history || !history.length) {
      refs.history.append(make("p", "empty-sidebar", "Your completed research will appear here."));
      return;
    }
    for (const item of history) {
      const button = make("button", `history-item${state.current?.id === item.id ? " active" : ""}`);
      button.type = "button";
      button.append(make("strong", "", item.question));
      const meta = make("small");
      meta.append(make("span", "", formatDate(item.created_at)));
      const status = make("span", `history-status${item.status === "failed" ? " failed" : ""}`, labelStatus(item.status));
      meta.append(status);
      button.append(meta);
      button.addEventListener("click", () => loadResearch(item.id));
      refs.history.append(button);
    }
  }

  function formatDate(value) {
    const date = new Date(value || "");
    if (Number.isNaN(date.getTime())) return "Recent";
    return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
  }

  function renderProgress(research) {
    refs.progress.hidden = false;
    $("#progress-question").textContent = research.question;
    const badge = $("#progress-status");
    badge.className = `running-badge ${research.status}`;
    badge.replaceChildren(make("i"), document.createTextNode(research.status === "complete" ? " COMPLETE" : research.status === "failed" ? " FAILED" : " WORKING"));
    refs.steps.replaceChildren();
    const trace = research.trace || [];
    for (const [index, name] of AGENTS.entries()) {
      const events = trace.filter((event) => event.agent === name);
      const last = events.at(-1);
      const status = last?.status || "queued";
      const card = make("div", `agent-step ${status}`);
      const heading = make("strong");
      heading.append(make("i", "", String(index + 1).padStart(2, "0")), document.createTextNode(name.replace(" Agent", "")));
      card.append(heading);
      card.append(make("p", "", last?.detail || "Waiting for the previous step."));
      refs.steps.append(card);
    }
  }

  function renderSources(sources, evidence) {
    const container = $("#source-list");
    container.replaceChildren();
    $("#source-count").textContent = String((sources || []).length);
    if (!sources?.length) {
      container.append(make("p", "empty-result", "No passages matched the selected sources."));
      return;
    }
    for (const source of sources) {
      const item = make("div", "source-item");
      const title = source.url && /^https:\/\//i.test(source.url) ? make("a", "source-title", source.title) : make("div", "source-title", source.title);
      if (title.tagName === "A") {
        title.href = source.url;
        title.target = "_blank";
        title.rel = "noopener noreferrer";
      }
      item.append(title);
      const authors = Array.isArray(source.authors) ? source.authors.slice(0, 2).join(", ") : "";
      const metaParts = [source.provider, authors, source.year, source.source_type].filter(Boolean);
      item.append(make("p", "source-meta", metaParts.join(" · ")));
      const related = (evidence || []).filter((passage) => passage.source_id === source.id);
      for (const passage of related.slice(0, 3)) {
        const snippet = make("div", "evidence-snippet", `“${passage.text}”`);
        const cite = passage.page ? `${source.id} · page ${passage.page}` : source.id;
        snippet.append(make("span", "evidence-citation", cite));
        item.append(snippet);
      }
      container.append(item);
    }
  }

  function renderClaims(claims, evidence) {
    const container = $("#claim-list");
    container.replaceChildren();
    if (!claims?.length) {
      container.append(make("p", "empty-result", evidence?.length ? "The fact checker returned no claim to review." : "No evidence was found, so no claims were made."));
      return;
    }
    const evidenceById = new Map((evidence || []).map((item) => [item.id, item]));
    for (const claim of claims) {
      const row = make("div", "claim-row");
      const statusClass = claim.status === "supported" ? "supported" : claim.status === "unsupported" ? "unsupported" : "needs-review";
      row.append(make("span", `claim-status ${statusClass}`, claim.status));
      row.append(make("p", "", claim.claim));
      if (claim.reason) row.append(make("small", "", claim.reason));
      for (const ref of claim.references || []) {
        const passage = evidenceById.get(ref.evidence_id);
        if (!passage) continue;
        const sourceLine = ref.page ? `${ref.source_id}, page ${ref.page}` : ref.source_id;
        row.append(make("small", "", `Evidence ${ref.evidence_id} · ${sourceLine}: “${ref.quote}”`));
      }
      container.append(row);
    }
  }

  function renderReport(research) {
    const result = research.result;
    state.current = research;
    refs.empty.hidden = true;
    refs.report.hidden = !result;
    if (!result) {
      $("#download-markdown").disabled = true;
      $("#download-pdf").disabled = true;
      return;
    }
    $("#report-title").textContent = "Evidence review";
    $("#report-summary").textContent = result.summary || "Research is complete.";
    $("#report-content").textContent = result.report_markdown || "No report was produced.";
    $("#download-markdown").disabled = false;
    $("#download-pdf").disabled = false;
    renderSources(result.sources, result.evidence);
    renderClaims(result.claims, result.evidence);
    const feedback = $("#feedback-thanks");
    feedback.hidden = !research.feedback;
    document.querySelectorAll(".feedback-button").forEach((button) => { button.disabled = Boolean(research.feedback); });
  }

  function renderResearch(research) {
    state.current = research;
    renderProgress(research);
    renderReport(research);
    if (research.status === "failed") showToast("Research stopped before a report was ready. Check the server log for details.", true);
    renderHistoryCache();
  }

  let historyCache = [];
  function renderHistoryCache() {
    renderHistory(historyCache);
  }

  async function refreshWorkspace() {
    const session = await apiJson("/api/session");
    updateAI(session.ai);
    renderDocuments(session.documents);
    historyCache = session.history || [];
    renderHistory(historyCache);
  }

  async function refreshHistory() {
    const result = await apiJson("/api/history");
    historyCache = result.history || [];
    renderHistory(historyCache);
  }

  async function startResearch() {
    const question = refs.question.value.trim();
    if (!question) {
      refs.question.focus();
      showToast("Write a research question first.", true);
      return;
    }
    clearTimeout(state.pollTimer);
    refs.start.disabled = true;
    refs.start.firstChild.textContent = "Starting… ";
    refs.report.hidden = true;
    refs.empty.hidden = true;
    const payload = {
      question,
      approved_sources: [...document.querySelectorAll(".source-options input:checked")].map((input) => input.value),
    };
    try {
      const created = await apiJson("/api/research", { method: "POST", body: JSON.stringify(payload) });
      const initial = { id: created.research_id, question, status: "running", trace: [], result: null };
      state.current = initial;
      renderResearch(initial);
      await refreshHistory();
      pollResearch(initial.id);
    } catch (error) {
      showToast(error.message, true);
      refs.empty.hidden = false;
    } finally {
      refs.start.disabled = false;
      refs.start.firstChild.textContent = "Start research ";
    }
  }

  async function pollResearch(identifier) {
    clearTimeout(state.pollTimer);
    try {
      const research = await apiJson(`/api/research/${identifier}`);
      renderResearch(research);
      await refreshHistory();
      if (research.status === "running") state.pollTimer = setTimeout(() => pollResearch(identifier), 850);
      else if (research.status === "complete") showToast("Evidence review is ready.");
    } catch (error) {
      showToast(error.message, true);
    }
  }

  async function loadResearch(identifier) {
    clearTimeout(state.pollTimer);
    try {
      const research = await apiJson(`/api/research/${identifier}`);
      refs.question.value = research.question;
      renderResearch(research);
      if (research.status === "running") pollResearch(identifier);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (error) { showToast(error.message, true); }
  }

  function newResearch() {
    clearTimeout(state.pollTimer);
    state.current = null;
    refs.question.value = "";
    refs.progress.hidden = true;
    refs.report.hidden = true;
    refs.empty.hidden = false;
    document.querySelectorAll(".feedback-button").forEach((button) => { button.disabled = false; });
    renderHistory(historyCache);
    refs.question.focus();
  }

  async function uploadDocument(file) {
    if (!file) return;
    const form = new FormData();
    form.append("file", file, file.name);
    try {
      const result = await apiJson("/api/documents", { method: "POST", body: form });
      renderDocuments(result.documents);
      showToast(`Added ${result.document.filename}.`);
    } catch (error) { showToast(error.message, true); }
    finally { refs.inputFile.value = ""; }
  }

  async function removeDocument(identifier) {
    try {
      const result = await apiJson(`/api/documents/${identifier}`, { method: "DELETE" });
      renderDocuments(result.documents);
      showToast("Document removed from this workspace.");
    } catch (error) { showToast(error.message, true); }
  }

  async function saveAISettings() {
    const button = $("#save-ai");
    button.disabled = true;
    try {
      const saved = await apiJson("/api/ai-config", {
        method: "POST",
        body: JSON.stringify({
          provider: refs.provider.value,
          model: refs.model.value.trim(),
          api_key: refs.key.value,
          base_url: refs.ollamaUrl.value.trim(),
        }),
      });
      updateAI(saved.ai);
      $(".ai-settings").classList.remove("mobile-open");
      showToast(`${saved.ai.label} settings saved for this session.`);
    } catch (error) { showToast(error.message, true); }
    finally { button.disabled = false; }
  }

  async function saveFeedback(rating) {
    if (!state.current?.id || state.current.status !== "complete") return;
    try {
      await apiJson(`/api/research/${state.current.id}/feedback`, { method: "POST", body: JSON.stringify({ rating }) });
      state.current.feedback = rating;
      $("#feedback-thanks").hidden = false;
      document.querySelectorAll(".feedback-button").forEach((button) => { button.disabled = true; });
      await refreshHistory();
    } catch (error) { showToast(error.message, true); }
  }

  async function downloadReport(format) {
    if (!state.current?.id) return;
    try {
      const response = await api(`/api/research/${state.current.id}/report.${format}`);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `researchos-${state.current.id.slice(0, 8)}.${format}`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) { showToast(error.message, true); }
  }

  refs.start.addEventListener("click", startResearch);
  refs.question.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") startResearch();
  });
  $("#new-research").addEventListener("click", newResearch);
  $("#add-document").addEventListener("click", () => refs.inputFile.click());
  $("#document-input").addEventListener("change", (event) => uploadDocument(event.target.files?.[0]));
  $("#save-ai").addEventListener("click", saveAISettings);
  $("#mobile-ai").addEventListener("click", () => $(".ai-settings").classList.toggle("mobile-open"));
  $("#download-markdown").addEventListener("click", () => downloadReport("md"));
  $("#download-pdf").addEventListener("click", () => downloadReport("pdf"));
  $("#privacy-button").addEventListener("click", () => $("#privacy-dialog").showModal());
  document.querySelectorAll(".feedback-button").forEach((button) => button.addEventListener("click", () => saveFeedback(Number(button.dataset.rating))));
  refs.provider.addEventListener("change", () => {
    refs.model.value = DEFAULT_MODELS[refs.provider.value] || "";
    refs.key.value = "";
    if (!refs.ollamaUrl.value) refs.ollamaUrl.value = DEFAULT_OLLAMA_URL;
    syncProviderFields();
  });

  refreshWorkspace().catch((error) => showToast(`Could not load workspace: ${error.message}`, true));
})();
