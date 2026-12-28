/* ==========================================================================
   PyGraph Commercial Frontend
   Live Physics Knowledge Graph · Real-Time LLM Token Streaming · IDE Explorer
   ========================================================================== */

const STORAGE_KEYS = {
  theme: "pygraph.theme",
  qaWidth: "pygraph.qaWidth",
  maxNodes: "pygraph.maxNodes",
  fastTrace: "pygraph.fastTrace",
  dimMode: "pygraph.dimMode",
};

const state = {
  repos: [],
  activeRepo: null,
  repoFiles: [],
  suggestions: [],
  graphMode: "overview", // "overview" | "subgraph"
  dimMode: "2d", // "2d" | "3d"
  focusNodeId: null,
  lastSubgraph: null,
  lastGraphData: null,
  lastGraphIsSubgraph: false,
  network: null,
  graph3d: null,
  graph3dNodesMap: new Map(),
  graph3dResizeObserver: null,
  physicsEnabled: true,
  theme: "dark",
  highlightedNodeId: null,
  litEdgeIds: new Set(),
  baseNodesMeta: new Map(),
  baseEdgesMeta: new Map(),
  activeJobSource: null,
  activeJobStatus: null,
  inspectedEntityId: null,
  inspectedRawCode: "",
  inspectedSymbolName: "",
  // Streaming Q&A control
  askAbortController: null,
  isStreaming: false,
  // Command Palette
  cmdItems: [],
  cmdSelectedIdx: 0,
  cmdSearchTimer: null,
  // Delete Confirmation Modal
  pendingDeleteRepo: null,
};

const els = {};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(message, type = "info", durationMs = 2600) {
  if (!els.toastContainer) return;
  const el = document.createElement("div");
  el.className = `toast ${type === "success" ? "toast-success" : type === "error" ? "toast-error" : ""}`;
  el.textContent = message;
  els.toastContainer.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.2s";
    setTimeout(() => el.remove(), 220);
  }, durationMs);
}

async function copyToClipboard(text, label = "Copied to clipboard") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(label, "success");
  } catch {
    showToast("Could not access clipboard", "error");
  }
}

/* ==========================================================================
   Initialization & Persisted Preferences
   ========================================================================== */

window.addEventListener("DOMContentLoaded", async () => {
  [
    "workspace",
    "repoSwitcher",
    "repoDropdownBtn",
    "repoTriggerDot",
    "repoTriggerName",
    "repoTriggerMeta",
    "repoDropdownMenu",
    "repoCountBadge",
    "repoListContainer",
    "menuIndexRepoBtn",
    "cmdPaletteBtn",
    "jobStatusPill",
    "jobPillText",
    "openIndexModalBtn",
    "ollamaBadge",
    "ollamaText",
    "themeToggleBtn",
    "themeIconSun",
    "themeIconMoon",
    "fileSidebar",
    "fileCountChip",
    "closeSidebarBtn",
    "fileFilterInput",
    "fileTreeContainer",
    "toggleSidebarBtn",
    "modeOverviewBtn",
    "modeSubgraphBtn",
    "dim2dBtn",
    "dim3dBtn",
    "filterPopoverWrap",
    "filterPopoverBtn",
    "filterPopoverMenu",
    "activeFilterCount",
    "entityFilters",
    "relationFilters",
    "maxNodesSelect",
    "resetFocusBtn",
    "edgeHoverTip",
    "showQaBtn",
    "cy",
    "cyEmpty",
    "graphStatsPill",
    "overviewLegend",
    "subgraphLegend",
    "zoomInBtn",
    "zoomOutBtn",
    "fitGraphBtn",
    "physicsToggleBtn",
    "physicsLabel",
    "exportPngBtn",
    "inspectorDrawer",
    "inspectorResizer",
    "inspectorType",
    "inspectorName",
    "inspectorLoc",
    "inspectorAskAiBtn",
    "inspectorCopyBtn",
    "inspectorNeighborhoodBtn",
    "inspectorCloseBtn",
    "inspectorRelations",
    "inspectorCode",
    "splitResizer",
    "qaPane",
    "activeRepoTag",
    "retrievalOnlyToggle",
    "clearChatBtn",
    "collapseQaBtn",
    "chatFeed",
    "askForm",
    "questionInput",
    "askBtn",
    "askIconSend",
    "askIconStop",
    "askBtnLabel",
    "cmdModal",
    "cmdInput",
    "cmdResults",
    "indexModal",
    "closeIndexModalBtn",
    "indexForm",
    "githubUrlInput",
    "forceResetCheck",
    "indexBtn",
    "indexProgressBox",
    "indexStepper",
    "jobMessage",
    "jobPercent",
    "jobProgressBar",
    "minimizeJobBtn",
    "deleteModal",
    "deleteRepoTargetName",
    "closeDeleteModalBtn",
    "cancelDeleteBtn",
    "confirmDeleteBtn",
    "toastContainer",
  ].forEach((id) => {
    els[id] = $(id);
  });

  restorePreferences();
  bindEvents();
  renderWelcomePanel();
  updateFilterCountBadge();
  await Promise.all([checkHealth(), loadRepos(true)]);
});

function restorePreferences() {
  const savedTheme = localStorage.getItem(STORAGE_KEYS.theme);
  applyTheme(savedTheme === "light" ? "light" : "dark", false);

  const savedWidth = Number(localStorage.getItem(STORAGE_KEYS.qaWidth));
  if (savedWidth >= 340 && savedWidth <= 860) {
    els.qaPane.style.width = `${savedWidth}px`;
  }

  const savedMax = localStorage.getItem(STORAGE_KEYS.maxNodes);
  if (savedMax !== null && [...els.maxNodesSelect.options].some((o) => o.value === savedMax)) {
    els.maxNodesSelect.value = savedMax;
  }

  const savedFast = localStorage.getItem(STORAGE_KEYS.fastTrace);
  if (savedFast === "1") {
    els.retrievalOnlyToggle.checked = true;
  }

  const savedDim = localStorage.getItem(STORAGE_KEYS.dimMode);
  state.dimMode = savedDim === "3d" ? "3d" : "2d";
  updateDimButtons();
}

function applyTheme(theme, persist = true) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = state.theme;
  if (persist) localStorage.setItem(STORAGE_KEYS.theme, state.theme);

  const isDark = state.theme === "dark";
  // Show Sun icon in dark mode (click to go light), Moon in light mode (click to go dark)
  els.themeIconSun.classList.toggle("hidden", !isDark);
  els.themeIconMoon.classList.toggle("hidden", isDark);

  if (state.network) {
    const fontC = isDark ? "#f1f5f9" : "#0f172a";
    const strokeC = isDark ? "#080c14" : "#ffffff";
    const updates = state.network.body.data.nodes.get().map((n) => ({
      id: n.id,
      font: { ...(n.font || {}), color: fontC, strokeColor: strokeC },
    }));
    state.network.body.data.nodes.update(updates);
  }
  if (state.graph3d) {
    state.graph3d.backgroundColor(isDark ? "#070b14" : "#eef4fa");
  }
}

/* ==========================================================================
   Event Bindings & Resizers
   ========================================================================== */

function bindEvents() {
  // Theme toggle
  els.themeToggleBtn.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark", true);
  });

  // Repo switcher dropdown
  els.repoDropdownBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = els.repoDropdownMenu.classList.toggle("hidden");
    els.repoDropdownBtn.setAttribute("aria-expanded", String(!open));
    els.filterPopoverMenu.classList.add("hidden");
  });

  // Filter popover
  els.filterPopoverBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    els.filterPopoverMenu.classList.toggle("hidden");
    els.repoDropdownMenu.classList.add("hidden");
  });

  // Outside click closes popovers
  document.addEventListener("click", (e) => {
    if (!els.repoSwitcher.contains(e.target)) {
      els.repoDropdownMenu.classList.add("hidden");
      els.repoDropdownBtn.setAttribute("aria-expanded", "false");
    }
    if (!els.filterPopoverWrap.contains(e.target)) {
      els.filterPopoverMenu.classList.add("hidden");
    }
  });

  // Index Repo modal
  const openIndexModal = () => {
    els.repoDropdownMenu.classList.add("hidden");
    els.indexModal.classList.remove("hidden");
    setTimeout(() => els.githubUrlInput.focus(), 40);
  };
  els.openIndexModalBtn.addEventListener("click", openIndexModal);
  els.menuIndexRepoBtn.addEventListener("click", openIndexModal);
  els.jobStatusPill.addEventListener("click", openIndexModal);
  els.closeIndexModalBtn.addEventListener("click", () => els.indexModal.classList.add("hidden"));
  els.minimizeJobBtn.addEventListener("click", () => els.indexModal.classList.add("hidden"));
  els.indexModal.addEventListener("click", (e) => {
    if (e.target === els.indexModal) els.indexModal.classList.add("hidden");
  });
  els.indexForm.addEventListener("submit", onSubmitIndexRepo);

  // Delete Repository Modal
  els.closeDeleteModalBtn.addEventListener("click", closeDeleteModal);
  els.cancelDeleteBtn.addEventListener("click", closeDeleteModal);
  els.deleteModal.addEventListener("click", (e) => {
    if (e.target === els.deleteModal) closeDeleteModal();
  });
  els.confirmDeleteBtn.addEventListener("click", executeDeleteRepo);

  // Command Palette (Ctrl+K / Cmd+K)
  els.cmdPaletteBtn.addEventListener("click", openCommandPalette);
  els.cmdModal.addEventListener("click", (e) => {
    if (e.target === els.cmdModal) closeCommandPalette();
  });
  els.cmdInput.addEventListener("input", () => {
    clearTimeout(state.cmdSearchTimer);
    state.cmdSearchTimer = setTimeout(() => updateCommandResults(els.cmdInput.value.trim()), 120);
  });
  els.cmdInput.addEventListener("keydown", onCommandPaletteKeydown);

  // Global keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (els.cmdModal.classList.contains("hidden")) openCommandPalette();
      else closeCommandPalette();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
      e.preventDefault();
      toggleFileSidebar();
    } else if (e.key === "Escape") {
      if (!els.deleteModal.classList.contains("hidden")) {
        closeDeleteModal();
      } else if (!els.cmdModal.classList.contains("hidden")) {
        closeCommandPalette();
      } else if (!els.indexModal.classList.contains("hidden")) {
        els.indexModal.classList.add("hidden");
      } else if (!els.inspectorDrawer.classList.contains("hidden")) {
        els.inspectorDrawer.classList.add("hidden");
        state.inspectedEntityId = null;
      }
    }
  });

  // File Explorer Sidebar
  els.toggleSidebarBtn.addEventListener("click", () => toggleFileSidebar());
  els.closeSidebarBtn.addEventListener("click", () => toggleFileSidebar(false));
  els.fileFilterInput.addEventListener("input", () => {
    renderFileTree(els.fileFilterInput.value.trim());
  });

  // Graph Modes & Controls
  els.modeOverviewBtn.addEventListener("click", () => {
    if (!state.activeRepo) return;
    state.graphMode = "overview";
    updateModeButtons();
    loadOverviewGraph();
  });

  els.modeSubgraphBtn.addEventListener("click", () => {
    if (!state.lastSubgraph) return;
    state.graphMode = "subgraph";
    updateModeButtons();
    renderGraph(state.lastSubgraph, true);
  });

  els.dim2dBtn.addEventListener("click", () => setDimMode("2d"));
  els.dim3dBtn.addEventListener("click", () => setDimMode("3d"));

  els.maxNodesSelect.addEventListener("change", () => {
    localStorage.setItem(STORAGE_KEYS.maxNodes, els.maxNodesSelect.value);
    if (state.activeRepo && state.graphMode === "overview") {
      loadOverviewGraph();
    }
  });

  els.resetFocusBtn.addEventListener("click", () => {
    state.focusNodeId = null;
    els.resetFocusBtn.classList.add("hidden");
    state.graphMode = "overview";
    updateModeButtons();
    loadOverviewGraph();
  });

  // Entity & Relation filter toggles
  els.entityFilters.querySelectorAll(".chip-toggle").forEach((chip) => {
    chip.addEventListener("click", () => {
      chip.classList.toggle("active");
      updateFilterCountBadge();
      if (state.activeRepo && state.graphMode === "overview") loadOverviewGraph();
    });
  });

  els.relationFilters.querySelectorAll(".chip-toggle").forEach((chip) => {
    chip.addEventListener("click", () => {
      chip.classList.toggle("active");
      updateFilterCountBadge();
      if (state.activeRepo && state.graphMode === "overview") loadOverviewGraph();
    });
  });

  // Bottom-Right HUD: Zoom, Fit, Physics, Export PNG
  els.zoomInBtn.addEventListener("click", () => {
    if (state.dimMode === "3d" && state.graph3d) {
      const pos = state.graph3d.cameraPosition();
      state.graph3d.cameraPosition(
        { x: pos.x * 0.76, y: pos.y * 0.76, z: pos.z * 0.76 },
        undefined,
        240
      );
      return;
    }
    if (!state.network) return;
    const s = state.network.getScale();
    state.network.moveTo({ scale: Math.min(4, s * 1.3), animation: { duration: 180 } });
  });

  els.zoomOutBtn.addEventListener("click", () => {
    if (state.dimMode === "3d" && state.graph3d) {
      const pos = state.graph3d.cameraPosition();
      state.graph3d.cameraPosition(
        { x: pos.x * 1.3, y: pos.y * 1.3, z: pos.z * 1.3 },
        undefined,
        240
      );
      return;
    }
    if (!state.network) return;
    const s = state.network.getScale();
    state.network.moveTo({ scale: Math.max(0.12, s / 1.3), animation: { duration: 180 } });
  });

  els.fitGraphBtn.addEventListener("click", () => {
    if (state.dimMode === "3d" && state.graph3d) {
      state.graph3d.zoomToFit(420, 48);
      return;
    }
    if (state.network) {
      state.network.fit({ animation: { duration: 320, easingFunction: "easeInOutQuad" } });
    }
  });

  els.physicsToggleBtn.addEventListener("click", () => {
    setPhysicsEnabled(!state.physicsEnabled);
  });

  els.exportPngBtn.addEventListener("click", exportGraphPng);

  // Code Inspector Actions
  els.inspectorCloseBtn.addEventListener("click", () => {
    els.inspectorDrawer.classList.add("hidden");
    state.inspectedEntityId = null;
  });

  els.inspectorNeighborhoodBtn.addEventListener("click", () => {
    if (!state.inspectedEntityId || !state.activeRepo) return;
    focusOnNode(state.inspectedEntityId);
  });

  els.inspectorCopyBtn.addEventListener("click", () => {
    if (state.inspectedRawCode) {
      copyToClipboard(state.inspectedRawCode, "Copied source code");
    }
  });

  els.inspectorAskAiBtn.addEventListener("click", () => {
    if (!state.inspectedSymbolName) return;
    setQaCollapsed(false);
    els.questionInput.value = `Explain \`${state.inspectedSymbolName}\` based strictly on the retrieved code, including its parameters, behavior, and any direct callers or callees shown.`;
    els.questionInput.focus();
  });

  // Q&A Collapse / Show / Clear / Fast Trace
  els.collapseQaBtn.addEventListener("click", () => setQaCollapsed(true));
  els.showQaBtn.addEventListener("click", () => setQaCollapsed(false));
  els.clearChatBtn.addEventListener("click", clearChat);
  els.retrievalOnlyToggle.addEventListener("change", () => {
    localStorage.setItem(STORAGE_KEYS.fastTrace, els.retrievalOnlyToggle.checked ? "1" : "0");
  });

  // Q&A Form & Stop Streaming
  els.askForm.addEventListener("submit", onSubmitAsk);
  els.questionInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      if (!state.isStreaming) els.askForm.requestSubmit();
    }
  });

  initSplitResizer();
  initInspectorResizer();
}

function updateDimButtons() {
  if (!els.dim2dBtn || !els.dim3dBtn) return;
  els.dim2dBtn.classList.toggle("active", state.dimMode === "2d");
  els.dim3dBtn.classList.toggle("active", state.dimMode === "3d");
}

function setDimMode(mode) {
  const next = mode === "3d" ? "3d" : "2d";
  if (state.dimMode === next) return;
  state.dimMode = next;
  localStorage.setItem(STORAGE_KEYS.dimMode, next);
  updateDimButtons();
  if (state.lastGraphData) {
    renderGraph(state.lastGraphData, state.lastGraphIsSubgraph);
  }
}

function setPhysicsEnabled(enabled) {
  state.physicsEnabled = enabled;
  els.physicsToggleBtn.classList.toggle("hud-physics-on", enabled);
  els.physicsLabel.textContent = enabled ? "Physics" : "Paused";
  if (state.network) {
    state.network.setOptions({ physics: { enabled } });
  }
  if (state.graph3d && typeof state.toggle3DPhysics === "function") {
    state.toggle3DPhysics(enabled);
  }
}

function resizeActiveGraph() {
  if (state.network) state.network.redraw();
  if (state.graph3d && els.cy) {
    const rect = els.cy.parentElement.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      state.graph3d.width(rect.width).height(rect.height);
    }
  }
}

function setQaCollapsed(collapsed) {
  els.workspace.classList.toggle("qa-collapsed", collapsed);
  els.showQaBtn.classList.toggle("hidden", !collapsed);
  setTimeout(() => {
    resizeActiveGraph();
    if (state.network) {
      state.network.fit({ animation: { duration: 240, easingFunction: "easeInOutQuad" } });
    }
  }, 60);
}

function toggleFileSidebar(forceState) {
  const shouldOpen =
    typeof forceState === "boolean"
      ? forceState
      : els.fileSidebar.classList.contains("hidden");
  els.fileSidebar.classList.toggle("hidden", !shouldOpen);
  els.toggleSidebarBtn.classList.toggle("active", shouldOpen);
  setTimeout(() => resizeActiveGraph(), 50);
}

function updateFilterCountBadge() {
  const n =
    els.entityFilters.querySelectorAll(".chip-toggle.active").length +
    els.relationFilters.querySelectorAll(".chip-toggle.active").length;
  els.activeFilterCount.textContent = String(n);
}

function initSplitResizer() {
  let dragging = false;
  els.splitResizer.addEventListener("mousedown", (e) => {
    dragging = true;
    els.splitResizer.classList.add("dragging");
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    e.preventDefault();
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const width = Math.max(340, Math.min(window.innerWidth * 0.65, window.innerWidth - e.clientX));
    els.qaPane.style.width = `${Math.round(width)}px`;
  });
  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    els.splitResizer.classList.remove("dragging");
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
    const w = parseInt(els.qaPane.style.width, 10);
    if (w) localStorage.setItem(STORAGE_KEYS.qaWidth, String(w));
    resizeActiveGraph();
  });
}

function initInspectorResizer() {
  let dragging = false;
  let startY = 0;
  let startH = 0;
  els.inspectorResizer.addEventListener("mousedown", (e) => {
    dragging = true;
    startY = e.clientY;
    startH = els.inspectorDrawer.getBoundingClientRect().height;
    document.body.style.cursor = "ns-resize";
    document.body.style.userSelect = "none";
    e.preventDefault();
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const nextH = Math.max(140, Math.min(window.innerHeight * 0.62, startH + (startY - e.clientY)));
    els.inspectorDrawer.style.height = `${Math.round(nextH)}px`;
  });
  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
    resizeActiveGraph();
  });
}

/* ==========================================================================
   Health & Repository Management
   ========================================================================== */

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const ol = data.ollama || {};
    els.ollamaBadge.classList.remove("status-checking", "status-online", "status-offline");
    if (ol.online) {
      els.ollamaBadge.classList.add("status-online");
      els.ollamaText.textContent = ol.llm_model;
      els.ollamaBadge.title = `Ollama Online (${ol.base_url}) · Embed: ${ol.embedding_model}`;
    } else {
      els.ollamaBadge.classList.add("status-offline");
      els.ollamaText.textContent = "Ollama Offline";
      els.ollamaBadge.title = "Start local Ollama server (`ollama serve`) for Q&A";
    }
  } catch {
    els.ollamaBadge.classList.remove("status-checking");
    els.ollamaBadge.classList.add("status-offline");
    els.ollamaText.textContent = "API Offline";
  }
}

async function loadRepos(autoSelectFirst = false) {
  try {
    const res = await fetch("/api/repos");
    const data = await res.json();
    state.repos = data.repos || [];
    renderRepoDropdown();

    if (autoSelectFirst && !state.activeRepo && state.repos.length > 0) {
      await selectRepo(state.repos[0].repo_name);
    } else if (!state.repos.length) {
      els.repoTriggerName.textContent = "No repositories";
      els.repoTriggerMeta.textContent = "";
    }
  } catch (err) {
    els.repoTriggerName.textContent = "Load error";
    showToast(`Failed to load repositories: ${err.message}`, "error");
  }
}

function renderRepoDropdown() {
  els.repoCountBadge.textContent = String(state.repos.length);
  const activeObj = state.repos.find((r) => r.repo_name === state.activeRepo);
  if (activeObj) {
    els.repoTriggerDot.className = `status-dot ${activeObj.is_indexed ? "dot-ready" : "dot-pending"}`;
    els.repoTriggerName.textContent = activeObj.repo_name;
    els.repoTriggerMeta.textContent = `${activeObj.entities.toLocaleString()} nodes`;
  }

  if (!state.repos.length) {
    els.repoListContainer.innerHTML = `<div class="muted-hint pad-sm">No indexed repositories yet.</div>`;
    return;
  }

  const trashSvg = `<svg class="ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>`;

  els.repoListContainer.innerHTML = state.repos
    .map((r) => {
      const active = r.repo_name === state.activeRepo ? "active" : "";
      const dotCls = r.is_indexed ? "dot-ready" : "dot-pending";
      const isProtected = CORE_BENCHMARK_REPOS.has(r.repo_name);
      const delBtnHtml = isProtected
        ? ""
        : `<button class="repo-del-btn" type="button" data-del-repo="${escapeHtml(r.repo_name)}" title="Delete ${escapeHtml(r.repo_name)}">${trashSvg}</button>`;
      return `
        <div class="repo-option-row ${active}">
          <button class="repo-option" type="button" data-repo="${escapeHtml(r.repo_name)}">
            <span class="repo-option-left">
              <span class="status-dot ${dotCls}"></span>
              <span class="repo-option-name">${escapeHtml(r.repo_name)}</span>
            </span>
            <span class="repo-option-meta">${r.entities.toLocaleString()} nodes</span>
          </button>
          ${delBtnHtml}
        </div>
      `;
    })
    .join("");

  els.repoListContainer.querySelectorAll(".repo-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.repoDropdownMenu.classList.add("hidden");
      selectRepo(btn.dataset.repo);
    });
  });

  els.repoListContainer.querySelectorAll(".repo-del-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await onDeleteRepo(btn.dataset.delRepo);
    });
  });
}

const CORE_BENCHMARK_REPOS = new Set(["dinov3", "CogVideo", "alphafold3", "dspy"]);

async function onDeleteRepo(repoName) {
  if (!repoName || CORE_BENCHMARK_REPOS.has(repoName)) return;
  state.pendingDeleteRepo = repoName;
  els.repoDropdownMenu.classList.add("hidden");
  els.deleteRepoTargetName.textContent = repoName;
  els.confirmDeleteBtn.disabled = false;
  els.confirmDeleteBtn.textContent = "Delete Repository";
  els.deleteModal.classList.remove("hidden");
}

function closeDeleteModal() {
  state.pendingDeleteRepo = null;
  els.deleteModal.classList.add("hidden");
}

async function executeDeleteRepo() {
  const repoName = state.pendingDeleteRepo;
  if (!repoName) return;

  els.confirmDeleteBtn.disabled = true;
  els.confirmDeleteBtn.textContent = "Deleting…";

  try {
    const res = await fetch(`/api/repos/${encodeURIComponent(repoName)}`, {
      method: "DELETE",
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Delete failed");

    closeDeleteModal();
    showToast(`Deleted repository "${repoName}"`, "success");
    const wasActive = state.activeRepo === repoName;
    if (wasActive) {
      state.activeRepo = null;
      state.lastSubgraph = null;
      state.lastGraphData = null;
      destroyActiveGraph();
      els.cyEmpty.classList.remove("hidden");
      els.graphStatsPill.classList.add("hidden");
      els.inspectorDrawer.classList.add("hidden");
      els.fileTreeContainer.innerHTML = `<div class="muted-hint pad-sm">Select a repository to browse files.</div>`;
      els.fileCountChip.textContent = "0";
      clearChat();
    }
    await loadRepos(wasActive);
    if (!state.repos.length) {
      els.activeRepoTag.textContent = "No repo";
    }
  } catch (err) {
    els.confirmDeleteBtn.disabled = false;
    els.confirmDeleteBtn.textContent = "Delete Repository";
    showToast(`Failed to delete ${repoName}: ${err.message}`, "error", 3600);
  }
}

async function selectRepo(repoName) {
  state.activeRepo = repoName;
  state.focusNodeId = null;
  state.lastSubgraph = null;
  state.graphMode = "overview";
  els.resetFocusBtn.classList.add("hidden");
  els.inspectorDrawer.classList.add("hidden");
  els.activeRepoTag.textContent = repoName;
  updateModeButtons();
  renderRepoDropdown();

  await Promise.all([
    loadOverviewGraph(),
    loadSuggestions(repoName),
    loadRepoFiles(repoName),
  ]);
}

/* ==========================================================================
   GitHub Repository Indexing Modal (4-Step Stepper + SSE)
   ========================================================================== */

async function onSubmitIndexRepo(ev) {
  ev.preventDefault();
  const url = els.githubUrlInput.value.trim();
  if (!url) return;

  els.indexBtn.disabled = true;
  updateIndexStepper("cloning", `Submitting ${url}…`, 5, false);

  try {
    const res = await fetch("/api/repos/index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        github_url: url,
        reset: Boolean(els.forceResetCheck.checked),
      }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Failed to start indexing job");
    subscribeJobStream(payload.job_id);
  } catch (err) {
    updateIndexStepper("error", err.message, 0, true);
    els.indexBtn.disabled = false;
    showToast(err.message, "error");
  }
}

function subscribeJobStream(jobId) {
  if (state.activeJobSource) state.activeJobSource.close();
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/stream`);
  state.activeJobSource = es;
  let loadedGraph = false;

  es.onmessage = async (ev) => {
    const data = JSON.parse(ev.data);
    const isErr = data.status === "error";
    updateIndexStepper(data.status, data.message, data.progress, isErr);

    if (data.graph_ready && !loadedGraph) {
      loadedGraph = true;
      showToast(`Knowledge Graph ready for ${data.repo_name}!`, "success");
      await loadRepos(false);
      await selectRepo(data.repo_name);
    }

    if (data.status === "done") {
      es.close();
      state.activeJobSource = null;
      els.indexBtn.disabled = false;
      els.githubUrlInput.value = "";
      els.jobStatusPill.classList.add("hidden");
      showToast(`Fully indexed ${data.repo_name} (Graph + Vectors)`, "success", 3500);
      await loadRepos(false);
      if (state.activeRepo !== data.repo_name) await selectRepo(data.repo_name);
    } else if (isErr) {
      es.close();
      state.activeJobSource = null;
      els.indexBtn.disabled = false;
      els.jobStatusPill.classList.add("hidden");
      showToast(`Indexing failed: ${data.message}`, "error", 4000);
    }
  };

  es.onerror = () => {
    es.close();
    state.activeJobSource = null;
    els.indexBtn.disabled = false;
  };
}

const STEP_ORDER = ["cloning", "parsing", "graph_ready", "done"];

function updateIndexStepper(status, message, percent, isError) {
  els.indexProgressBox.classList.remove("hidden", "job-error");
  if (isError) els.indexProgressBox.classList.add("job-error");
  els.jobMessage.textContent = message;
  els.jobPercent.textContent = `${percent}%`;
  els.jobProgressBar.style.width = `${Math.max(3, Math.min(100, percent))}%`;

  const normStage =
    status === "embedding"
      ? "done"
      : status === "queued"
      ? "cloning"
      : status;
  const activeIdx = STEP_ORDER.indexOf(normStage);

  els.indexStepper.querySelectorAll(".step").forEach((stepEl, idx) => {
    stepEl.classList.remove("active", "done");
    if (status === "done") {
      stepEl.classList.add("done");
    } else if (!isError && activeIdx >= 0) {
      if (idx < activeIdx) stepEl.classList.add("done");
      else if (idx === activeIdx) stepEl.classList.add("active");
    }
  });

  if (status !== "done" && !isError) {
    els.jobStatusPill.classList.remove("hidden");
    els.jobPillText.textContent = `${percent}% · ${status.replace("_", " ")}`;
  }
}

/* ==========================================================================
   Collapsible File Explorer Sidebar (Nexus-Style)
   ========================================================================== */

async function loadRepoFiles(repoName) {
  try {
    const res = await fetch(`/api/repos/${encodeURIComponent(repoName)}/files`);
    if (!res.ok) return;
    const data = await res.json();
    state.repoFiles = data.files || [];
    els.fileCountChip.textContent = String(state.repoFiles.length);
    renderFileTree(els.fileFilterInput.value.trim());
  } catch {
    state.repoFiles = [];
    els.fileCountChip.textContent = "0";
  }
}

function renderFileTree(filterText = "") {
  const q = filterText.toLowerCase();
  const filtered = q
    ? state.repoFiles.filter((f) => f.file_path.toLowerCase().includes(q))
    : state.repoFiles;

  if (!filtered.length) {
    els.fileTreeContainer.innerHTML = `<div class="muted-hint pad-sm">No matching files.</div>`;
    return;
  }

  // Build nested folder object
  const root = { dirs: new Map(), files: [] };
  filtered.forEach((f) => {
    const parts = f.file_path.split("/");
    let cur = root;
    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      if (!cur.dirs.has(seg)) cur.dirs.set(seg, { dirs: new Map(), files: [] });
      cur = cur.dirs.get(seg);
    }
    cur.files.push(f);
  });

  const chevSvg = `<svg class="ico-xs tree-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>`;

  function buildNodeHtml(node, depth = 0) {
    let html = "";
    [...node.dirs.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .forEach(([dirName, child]) => {
        const collapsed = !q && depth >= 2 ? "collapsed" : "";
        html += `
          <div class="tree-dir ${collapsed}">
            <div class="tree-dir-head">${chevSvg}<span>${escapeHtml(dirName)}</span></div>
            <div class="tree-dir-children">${buildNodeHtml(child, depth + 1)}</div>
          </div>
        `;
      });

    node.files.forEach((f) => {
      const dotCls = f.is_notebook ? "file-dot-nb" : "file-dot-py";
      html += `
        <button class="tree-file" type="button" data-pid="${escapeHtml(f.primary_id)}" data-path="${escapeHtml(f.file_path)}" title="${escapeHtml(f.file_path)} (${f.entity_count} symbols)">
          <span class="tree-file-left">
            <span class="${dotCls}"></span>
            <span class="tree-file-name">${escapeHtml(f.name)}</span>
          </span>
          <span class="tree-file-badge">${f.entity_count}</span>
        </button>
      `;
    });
    return html;
  }

  els.fileTreeContainer.innerHTML = buildNodeHtml(root);

  els.fileTreeContainer.querySelectorAll(".tree-dir-head").forEach((head) => {
    head.addEventListener("click", () => {
      head.parentElement.classList.toggle("collapsed");
    });
  });

  els.fileTreeContainer.querySelectorAll(".tree-file").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.fileTreeContainer.querySelectorAll(".tree-file.active").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const pid = btn.dataset.pid;
      const on2d =
        state.dimMode === "2d" &&
        state.graphMode === "overview" &&
        Boolean(state.network?.body?.data?.nodes?.get(pid));
      const on3d =
        state.dimMode === "3d" &&
        state.graphMode === "overview" &&
        state.graph3dNodesMap.has(pid);

      if (on2d) {
        if (typeof state.highlightNode === "function") state.highlightNode(pid);
        state.network.selectNodes([pid]);
        state.network.focus(pid, {
          scale: 1.25,
          animation: { duration: 350, easingFunction: "easeInOutQuad" },
        });
      } else if (on3d) {
        if (typeof state.highlightNode === "function") state.highlightNode(pid);
        focus3DNode(pid);
      } else {
        focusOnNode(pid);
      }
    });
    btn.addEventListener("dblclick", () => {
      openNodeInspector(btn.dataset.pid);
    });
  });
}

/* ==========================================================================
   Knowledge Graph Rendering (vis-network Live Physics + Outer Import Ring)
   ========================================================================== */

function getSelectedFilters() {
  const etypes = [...els.entityFilters.querySelectorAll(".chip-toggle.active")].map(
    (c) => c.dataset.etype
  );
  const rtypes = [...els.relationFilters.querySelectorAll(".chip-toggle.active")].map(
    (c) => c.dataset.rtype
  );
  return { etypes, rtypes };
}

function updateModeButtons() {
  els.modeOverviewBtn.classList.toggle("active", state.graphMode === "overview");
  els.modeSubgraphBtn.classList.toggle("active", state.graphMode === "subgraph");
  els.modeSubgraphBtn.disabled = !state.lastSubgraph;
  els.overviewLegend.classList.toggle("hidden", state.graphMode !== "overview");
  els.subgraphLegend.classList.toggle("hidden", state.graphMode !== "subgraph");
}

async function loadOverviewGraph() {
  if (!state.activeRepo) return;
  const { etypes, rtypes } = getSelectedFilters();
  const maxNodes = Number(els.maxNodesSelect.value);
  const params = new URLSearchParams({ max_nodes: String(maxNodes) });
  params.set("entity_types", etypes.length ? etypes.join(",") : "__none__");
  params.set("relation_types", rtypes.length ? rtypes.join(",") : "__none__");
  if (state.focusNodeId) {
    params.set("focus_id", state.focusNodeId);
    params.set("hops", "1");
  }

  try {
    const res = await fetch(
      `/api/repos/${encodeURIComponent(state.activeRepo)}/graph?${params.toString()}`
    );
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    renderGraph(data, false);
  } catch (err) {
    els.cyEmpty.classList.remove("hidden");
    els.cyEmpty.querySelector("p").textContent = `Could not load graph: ${err.message}`;
  }
}

const NODE_BORDER_MAP = {
  module: "#7DD3FC",
  class: "#F9A8D4",
  function: "#86EFAC",
  method: "#5EEAD4",
  notebook: "#FDE68A",
  cell: "#CBD5E1",
  external: "#64748B",
};

const RELATION_COLOR_MAP = {
  calls: "#38BDF8",
  inherits: "#F472B6",
  imports: "#A855F7",
  contains: "#94A3B8",
};

function destroyActiveGraph() {
  if (state.network) {
    state.network.destroy();
    state.network = null;
  }
  if (state.graph3dResizeObserver) {
    state.graph3dResizeObserver.disconnect();
    state.graph3dResizeObserver = null;
  }
  if (state.graph3d) {
    try {
      state.graph3d._destructor?.();
    } catch {
      // Ignore WebGL cleanup warnings
    }
    state.graph3d = null;
  }
  state.graph3dNodesMap = new Map();
  els.cy.onmousemove = null;
  els.cy.onmouseleave = null;
  els.cy.innerHTML = "";
}

function updateGraphStatsPill(graphData, isSubgraph) {
  const rawNodes = graphData.nodes || [];
  const rawEdges = graphData.edges || [];
  if (isSubgraph) {
    els.graphStatsPill.textContent = `Query Subgraph · ${rawNodes.length} nodes · ${rawEdges.length} edges (${graphData.seed_ids?.length || 0} seeds, ${graphData.evidence_ids?.length || 0} evidence)`;
  } else if (graphData.stats) {
    const s = graphData.stats;
    const filesStr = s.total_files ? `${s.total_files.toLocaleString()} files · ` : "";
    const ringStr = s.shown_import_nodes ? ` + ${s.shown_import_nodes} imports` : "";
    els.graphStatsPill.textContent = `${filesStr}${s.total_entities.toLocaleString()} symbols (${s.shown_nodes} core${ringStr}) · ${s.total_edges.toLocaleString()} edges`;
  }
  els.graphStatsPill.classList.remove("hidden");
}

function focus3DNode(entityId) {
  if (!state.graph3d) return;
  const node = state.graph3dNodesMap.get(entityId);
  if (!node || typeof node.x !== "number") return;
  const dist = 155;
  const norm = Math.hypot(node.x, node.y, node.z) || 1;
  // Position camera radially outside the sphere looking directly at the node
  const scale = (norm + dist) / norm;
  state.graph3d.cameraPosition(
    { x: node.x * scale, y: node.y * scale, z: node.z * scale },
    { x: node.x, y: node.y, z: node.z },
    520
  );
}

function compute3DSphereCoords(rawNodes, isSubgraph) {
  const coords = new Map();
  if (isSubgraph) {
    const isSeedRole = (r) => r === "seed" || r === "seed_evidence";
    const seeds = rawNodes.filter((n) => isSeedRole(n.data.role));
    const hop1 = rawNodes.filter((n) => !isSeedRole(n.data.role) && (n.data.hop ?? 1) <= 1);
    const hop2 = rawNodes.filter((n) => !isSeedRole(n.data.role) && (n.data.hop ?? 1) > 1);
    seeds.forEach((n, i) => {
      const ang = (2 * Math.PI * i) / Math.max(1, seeds.length);
      const r = seeds.length > 1 ? 32 : 0;
      coords.set(n.data.id, { x: r * Math.cos(ang), y: r * Math.sin(ang), z: 0 });
    });
    const placeShell = (list, radius) => {
      const n = Math.max(1, list.length);
      const golden = Math.PI * (3 - Math.sqrt(5));
      list.forEach((item, idx) => {
        const y = 1 - (idx / Math.max(1, n - 1)) * 2;
        const rr = Math.sqrt(Math.max(0, 1 - y * y));
        const theta = golden * idx;
        coords.set(item.data.id, {
          x: Math.cos(theta) * rr * radius,
          y: y * radius,
          z: Math.sin(theta) * rr * radius,
        });
      });
    };
    placeShell(hop1, 115);
    placeShell(hop2, 195);
    return coords;
  }

  const coreNodes = rawNodes.filter((n) => n.data.role !== "import_ring");
  const ringNodes = rawNodes.filter((n) => n.data.role === "import_ring");

  // Group core nodes by file so each file forms a tight constellation on the Fibonacci sphere
  const byFile = new Map();
  coreNodes.forEach((n) => {
    const fp = n.data.file_path || n.data.id;
    if (!byFile.has(fp)) byFile.set(fp, []);
    byFile.get(fp).push(n);
  });
  const files = [...byFile.keys()].sort();
  const nFiles = Math.max(1, files.length);
  const coreRadius = Math.max(165, 130 + Math.sqrt(nFiles) * 26);
  const golden = Math.PI * (3 - Math.sqrt(5));

  files.forEach((fp, fIdx) => {
    const yNorm = nFiles === 1 ? 0 : 1 - (fIdx / (nFiles - 1)) * 2;
    const rSlice = Math.sqrt(Math.max(0, 1 - yNorm * yNorm));
    const theta = golden * fIdx;
    const cx = Math.cos(theta) * rSlice * coreRadius;
    const cy = yNorm * coreRadius;
    const cz = Math.sin(theta) * rSlice * coreRadius;

    // Build local tangent basis (u, v) on the sphere surface at (cx, cy, cz)
    const len = Math.hypot(cx, cy, cz) || 1;
    const nx = cx / len, ny = cy / len, nz = cz / len;
    const refX = Math.abs(ny) < 0.9 ? 0 : 1;
    const refY = Math.abs(ny) < 0.9 ? 1 : 0;
    const refZ = 0;
    let ux = ny * refZ - nz * refY;
    let uy = nz * refX - nx * refZ;
    let uz = nx * refY - ny * refX;
    const uLen = Math.hypot(ux, uy, uz) || 1;
    ux /= uLen; uy /= uLen; uz /= uLen;
    const vx = ny * uz - nz * uy;
    const vy = nz * ux - nx * uz;
    const vz = nx * uy - ny * ux;

    const ents = byFile.get(fp);
    const modIdx = ents.findIndex(
      (e) => e.data.entity_type === "module" || e.data.entity_type === "notebook"
    );
    let localSlot = 0;
    ents.forEach((ent, idx) => {
      if (idx === modIdx || ents.length === 1) {
        coords.set(ent.data.id, { x: cx, y: cy, z: cz });
        return;
      }
      const ring = Math.floor(localSlot / 8);
      const slot = localSlot % 8;
      localSlot += 1;
      const lr = 16 + ring * 13;
      const ang = (2 * Math.PI * slot) / 8 + ring * 0.4;
      const lift = 6 + ring * 5;
      coords.set(ent.data.id, {
        x: cx + (ux * Math.cos(ang) + vx * Math.sin(ang)) * lr + nx * lift,
        y: cy + (uy * Math.cos(ang) + vy * Math.sin(ang)) * lr + ny * lift,
        z: cz + (uz * Math.cos(ang) + vz * Math.sin(ang)) * lr + nz * lift,
      });
    });
  });

  // Outer Import Halo Shell enveloping the core sphere
  const outerRadius = coreRadius + 145;
  const nRing = ringNodes.length;
  ringNodes.forEach((rn, idx) => {
    const yNorm = nRing <= 1 ? 0 : 1 - (idx / (nRing - 1)) * 2;
    const rSlice = Math.sqrt(Math.max(0, 1 - yNorm * yNorm));
    const theta = golden * idx;
    coords.set(rn.data.id, {
      x: Math.cos(theta) * rSlice * outerRadius,
      y: yNorm * outerRadius,
      z: Math.sin(theta) * rSlice * outerRadius,
    });
  });

  return coords;
}

function renderGraph3D(graphData, isSubgraph) {
  const rawNodes = graphData.nodes || [];
  const rawEdges = graphData.edges || [];

  if (!rawNodes.length) {
    destroyActiveGraph();
    els.cyEmpty.classList.remove("hidden");
    els.graphStatsPill.classList.add("hidden");
    return;
  }

  if (typeof window.ForceGraph3D !== "function") {
    showToast("3D WebGL library still loading — falling back to 2D", "error");
    state.dimMode = "2d";
    updateDimButtons();
    renderGraph(graphData, isSubgraph);
    return;
  }

  els.cyEmpty.classList.add("hidden");
  destroyActiveGraph();

  state.highlightedNodeId = null;
  state.litEdgeIds = new Set();
  state.baseNodesMeta = new Map();
  state.baseEdgesMeta = new Map();
  els.edgeHoverTip.classList.add("hidden");

  const isDark = state.theme === "dark";
  const coords = compute3DSphereCoords(rawNodes, isSubgraph);
  const coreCount = rawNodes.filter((n) => n.data.role !== "import_ring").length;
  const isLarge3D = rawNodes.length > 600;

  // Auto-pause only on initial load of giant >1200-node graphs; user can still click Physics to run live 3D forces!
  if (coreCount > 1200 && state.physicsEnabled) {
    state.physicsEnabled = false;
    els.physicsToggleBtn.classList.remove("hud-physics-on");
    els.physicsLabel.textContent = "Paused";
  }
  const pinCore = !state.physicsEnabled;

  const nodes3d = rawNodes.map((n) => {
    const d = n.data;
    const role = d.role || "normal";
    const etype = d.entity_type || "function";
    const isRing = role === "import_ring";
    let color = d.color || "#38BDF8";
    let val = isRing ? 0.65 : Math.max(1.4, Math.min(8, (d.size || 14) * 0.24));

    if (role === "seed" || role === "seed_evidence") {
      color = "#0EA5E9";
      val = 8.5;
    } else if (role === "evidence") {
      color = "#10B981";
      val = 5.5;
    } else if (role === "focus") {
      color = "#38BDF8";
      val = 8.5;
    } else if (role === "traversed") {
      color = "#60A5FA";
      val = 4.0;
    }

    const p = coords.get(d.id) || { x: 0, y: 0, z: 0 };
    const targetR = Math.hypot(p.x, p.y, p.z) || 180;
    const fullShort = (d.label || "").length > 32 ? `${d.label.slice(0, 30)}…` : d.label || "";
    const locLine = isRing
      ? `External import: ${d.qualified_name || d.label}`
      : `${d.file_path || ""}${d.line_start ? `:L${d.line_start}-${d.line_end}` : ""}`;

    state.baseNodesMeta.set(d.id, {
      id: d.id,
      fullShort,
      isRing,
      bg: color,
      etype,
    });

    const nodeObj = {
      id: d.id,
      name: fullShort,
      qname: d.qualified_name || d.label || d.id,
      etype,
      role,
      isRing,
      locLine,
      baseColor: color,
      val,
      targetR,
      x: p.x,
      y: p.y,
      z: p.z,
    };
    // Outer import shell stays pinned on its orbital sphere; core nodes obey live Physics toggle
    if (isRing || pinCore) {
      nodeObj.fx = p.x;
      nodeObj.fy = p.y;
      nodeObj.fz = p.z;
    }
    state.graph3dNodesMap.set(d.id, nodeObj);
    return nodeObj;
  });

  const links3d = rawEdges.map((e) => {
    const d = e.data;
    const rtype = (d.relation_type || "").toLowerCase();
    const isImpEdge = d.role === "import_edge";
    const isTrav = d.role === "traversed";
    const typeColor = RELATION_COLOR_MAP[rtype] || d.color || "#38BDF8";
    const srcMeta = state.baseNodesMeta.get(d.source);
    const tgtMeta = state.baseNodesMeta.get(d.target);
    const rLabel = isImpEdge ? "IMPORTS (EXTERNAL)" : rtype.toUpperCase();

    const meta = {
      id: d.id,
      from: d.source,
      to: d.target,
      srcName: srcMeta ? srcMeta.fullShort : d.source,
      tgtName: tgtMeta ? tgtMeta.fullShort : d.target,
      rtype,
      rLabel,
      typeColor,
      isImpEdge,
      isTrav,
    };
    state.baseEdgesMeta.set(d.id, meta);

    return {
      id: d.id,
      source: d.source,
      target: d.target,
      rtype,
      rLabel,
      typeColor,
      isImpEdge,
      isTrav,
      srcName: meta.srcName,
      tgtName: meta.tgtName,
    };
  });

  const connectedNodes = new Set();
  const rect = els.cy.parentElement.getBoundingClientRect();

  const graph3d = window
    .ForceGraph3D({
      controlType: "orbit",
      rendererConfig: {
        antialias: !isLarge3D,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true,
      },
    })(els.cy)
    .width(rect.width || 800)
    .height(rect.height || 600)
    .backgroundColor(isDark ? "#070b14" : "#eef4fa")
    .showNavInfo(false)
    .nodeResolution(isLarge3D ? 10 : 14)
    .nodeVal((n) => n.val)
    .nodeOpacity(0.92)
    .nodeColor((n) => {
      if (!state.highlightedNodeId) return n.baseColor;
      return connectedNodes.has(n.id) ? n.baseColor : isDark ? "rgba(71,85,105,0.22)" : "rgba(148,163,184,0.28)";
    })
    .nodeLabel((n) => {
      const tipBg = isDark ? "rgba(13,19,32,0.94)" : "rgba(255,255,255,0.96)";
      const tipFg = isDark ? "#eef2f8" : "#0f172a";
      const subFg = isDark ? "#94a3b8" : "#475569";
      return `<div style="background:${tipBg};color:${tipFg};padding:6px 9px;border-radius:6px;border:1px solid rgba(148,163,184,0.25);font-family:Inter,sans-serif;font-size:11.5px;line-height:1.4">
        <div style="font-weight:700">${escapeHtml(n.qname)}</div>
        <div style="color:${subFg};font-family:JetBrains Mono,monospace;font-size:10px">${escapeHtml((n.etype || "").toUpperCase())} · ${escapeHtml(n.locLine)}</div>
      </div>`;
    })
    // Use fast native WebGL GL_LINES (linkWidth=0, straight on large graphs) at rest
    // so 3,000-15,000 edges render at 60 FPS; promote ONLY highlighted/traversed edges
    // to thick glowing curved 3D tubes with animated directional particles!
    .linkCurvature((l) => {
      if (l.isTrav || state.litEdgeIds.has(l.id)) return 0.16;
      if (isLarge3D) return 0;
      return l.isImpEdge ? 0.14 : 0.1;
    })
    .linkColor((l) => {
      if (state.highlightedNodeId) {
        return state.litEdgeIds.has(l.id)
          ? l.typeColor
          : isDark
          ? "rgba(51,65,85,0.08)"
          : "rgba(148,163,184,0.12)";
      }
      if (l.isTrav) return l.typeColor;
      if (l.isImpEdge) return isDark ? "rgba(168,85,247,0.34)" : "rgba(168,85,247,0.38)";
      if (l.rtype === "contains") return isDark ? "rgba(203,213,225,0.72)" : "rgba(71,85,105,0.68)";
      return l.typeColor;
    })
    .linkOpacity(isSubgraph ? 0.85 : isLarge3D ? 0.52 : 0.62)
    .linkWidth((l) => {
      if (l.isTrav) return 2.0;
      if (state.litEdgeIds.has(l.id)) return 1.8;
      // 0 = native WebGL 1px line (100x faster than 3D TubeGeometry per edge!)
      return 0;
    })
    .linkResolution(4)
    .linkDirectionalArrowLength((l) =>
      l.isTrav || state.litEdgeIds.has(l.id) ? 4.5 : 0
    )
    .linkDirectionalArrowRelPos(0.92)
    .linkDirectionalParticles((l) =>
      l.isTrav || state.litEdgeIds.has(l.id) ? 3 : 0
    )
    .linkDirectionalParticleSpeed(0.008)
    .linkDirectionalParticleWidth(2.4)
    .linkDirectionalParticleColor((l) => l.typeColor)
    .enableNodeDrag(true)
    .d3AlphaDecay(isLarge3D ? 0.035 : 0.022)
    .d3VelocityDecay(0.32)
    .cooldownTicks(pinCore ? 0 : isLarge3D ? 110 : Infinity)
    .graphData({ nodes: nodes3d, links: links3d });

  // Tune 3D spring + spherical-shell gravity force so live Physics stays a lively,
  // cohesive 3D globe (instead of exploding apart) and stretches elastically when dragged!
  const chargeForce = graph3d.d3Force("charge");
  if (chargeForce && typeof chargeForce.strength === "function") {
    chargeForce.strength(isSubgraph ? -90 : -45);
  }
  const linkForce = graph3d.d3Force("link");
  if (linkForce && typeof linkForce.distance === "function") {
    linkForce.distance((l) => (l.isImpEdge ? 140 : isSubgraph ? 65 : 42));
  }
  if (!isSubgraph) {
    graph3d.d3Force("sphere", (alpha) => {
      const k = alpha * 0.14;
      for (let i = 0; i < nodes3d.length; i++) {
        const n = nodes3d[i];
        if (n.isRing || n.fx !== undefined) continue;
        const r = Math.hypot(n.x || 0, n.y || 0, n.z || 0) || 1;
        const dr = ((n.targetR || 180) - r) * k;
        n.vx = (n.vx || 0) + ((n.x || 0) / r) * dr;
        n.vy = (n.vy || 0) + ((n.y || 0) / r) * dr;
        n.vz = (n.vz || 0) + ((n.z || 0) / r) * dr;
      }
    });
  }

  state.toggle3DPhysics = (enabled) => {
    nodes3d.forEach((n) => {
      if (n.isRing) return;
      if (enabled) {
        delete n.fx;
        delete n.fy;
        delete n.fz;
      } else {
        n.fx = n.x;
        n.fy = n.y;
        n.fz = n.z;
      }
    });
    graph3d.cooldownTicks(enabled ? (isLarge3D ? 110 : Infinity) : 0);
    if (enabled) {
      graph3d.d3ReheatSimulation();
    }
  };

  function handleLinkHover(link) {
    if (!link) {
      els.edgeHoverTip.classList.add("hidden");
      return;
    }
    if (state.litEdgeIds.size > 0 && !state.litEdgeIds.has(link.id)) {
      els.edgeHoverTip.classList.add("hidden");
      return;
    }
    els.edgeHoverTip.innerHTML = `
      <span class="edge-tip-badge" style="background:${escapeHtml(link.typeColor)}">${escapeHtml(link.rLabel)}</span>
      <span>${escapeHtml(link.srcName)} &rarr; ${escapeHtml(link.tgtName)}</span>
    `;
    els.edgeHoverTip.classList.remove("hidden");
  }

  function highlight3DNode(targetId) {
    state.highlightedNodeId = targetId;
    connectedNodes.clear();
    state.litEdgeIds.clear();
    if (targetId) {
      connectedNodes.add(targetId);
      links3d.forEach((l) => {
        const sId = typeof l.source === "object" ? l.source.id : l.source;
        const tId = typeof l.target === "object" ? l.target.id : l.target;
        if (sId === targetId || tId === targetId) {
          connectedNodes.add(sId);
          connectedNodes.add(tId);
          state.litEdgeIds.add(l.id);
        }
      });
    }
    els.edgeHoverTip.classList.add("hidden");
    // On large 3D graphs, only enable link raycasting while a node is highlighted
    if (isLarge3D) {
      graph3d.onLinkHover(targetId ? handleLinkHover : null);
    }
    // Refresh accessors smoothly
    graph3d
      .nodeColor(graph3d.nodeColor())
      .linkColor(graph3d.linkColor())
      .linkWidth(graph3d.linkWidth())
      .linkCurvature(graph3d.linkCurvature())
      .linkDirectionalArrowLength(graph3d.linkDirectionalArrowLength())
      .linkDirectionalParticles(graph3d.linkDirectionalParticles());
  }

  let lastClickId = null;
  let lastClickTime = 0;

  graph3d
    .onNodeClick((node) => {
      if (!node) return;
      const now = Date.now();
      const isDouble = lastClickId === node.id && now - lastClickTime < 360;
      lastClickId = node.id;
      lastClickTime = now;

      highlight3DNode(node.id);
      if (isDouble && !node.isRing) {
        focus3DNode(node.id);
        openNodeInspector(node.id);
      }
    })
    .onBackgroundClick(() => {
      highlight3DNode(null);
      els.inspectorDrawer.classList.add("hidden");
      state.inspectedEntityId = null;
    })
    .onLinkHover(isLarge3D ? null : handleLinkHover);

  state.graph3d = graph3d;
  state.highlightNode = highlight3DNode;

  // Keep 3D WebGL viewport crisp on any container resize
  if (typeof ResizeObserver === "function") {
    state.graph3dResizeObserver = new ResizeObserver(() => resizeActiveGraph());
    state.graph3dResizeObserver.observe(els.cy.parentElement);
  }

  setTimeout(() => {
    state.graph3d?.zoomToFit(450, 48);
  }, 120);

  updateGraphStatsPill(graphData, isSubgraph);
}

function renderGraph(graphData, isSubgraph) {
  state.lastGraphData = graphData;
  state.lastGraphIsSubgraph = isSubgraph;

  if (state.dimMode === "3d") {
    renderGraph3D(graphData, isSubgraph);
    return;
  }

  const rawNodes = graphData.nodes || [];
  const rawEdges = graphData.edges || [];

  if (!rawNodes.length) {
    destroyActiveGraph();
    els.cyEmpty.classList.remove("hidden");
    els.graphStatsPill.classList.add("hidden");
    return;
  }

  els.cyEmpty.classList.add("hidden");
  destroyActiveGraph();
  state.highlightedNodeId = null;
  state.litEdgeIds = new Set();
  state.baseNodesMeta = new Map();
  state.baseEdgesMeta = new Map();
  els.edgeHoverTip.classList.add("hidden");

  const isDark = state.theme === "dark";
  const fontColor = isDark ? "#f1f5f9" : "#0f172a";
  const fontStroke = isDark ? "#080c14" : "#ffffff";

  const coreNodesCount = rawNodes.filter((n) => n.data.role !== "import_ring").length;
  const isLarge = coreNodesCount > 260;
  const isVeryLarge = coreNodesCount > 800;

  const visNodes = rawNodes.map((n) => {
    const d = n.data;
    const role = d.role || "normal";
    const etype = d.entity_type || "function";
    const isRing = role === "import_ring";

    let bg = d.color || "#38BDF8";
    let border = NODE_BORDER_MAP[etype] || "#94A3B8";
    let borderW = 1.6;
    let size = isRing ? 5.2 : Math.max(9.5, Math.min(26, (d.size || 15) * 0.85));

    if (role === "seed" || role === "seed_evidence") {
      bg = "#0EA5E9";
      border = "#E0F2FE";
      borderW = 3.2;
      size = Math.max(20, size + 5);
    } else if (role === "evidence") {
      bg = "#10B981";
      border = "#A7F3D0";
      borderW = 2.6;
      size = Math.max(16, size + 2);
    } else if (role === "focus") {
      bg = "#0284C7";
      border = "#BAE6FD";
      borderW = 3.2;
      size = Math.max(22, size + 5);
    } else if (role === "traversed") {
      bg = "#60A5FA";
      border = "#BAE6FD";
      borderW = 2.0;
    }

    const fullShort =
      (d.label || "").length > 26 ? `${d.label.slice(0, 24)}…` : d.label || "";
    const showLabelAtRest =
      isSubgraph ||
      role === "focus" ||
      (!isRing && (!isVeryLarge || (d.degree || 0) >= 6 || etype === "module"));

    const locLine = isRing
      ? `External import: ${d.qualified_name || d.label}`
      : `${d.file_path || ""}${d.line_start ? `:L${d.line_start}-${d.line_end}` : ""}`;

    state.baseNodesMeta.set(d.id, {
      id: d.id,
      fullShort,
      showLabelAtRest,
      isRing,
      bg,
      border,
      size,
      etype,
    });

    const nodeObj = {
      id: d.id,
      label: showLabelAtRest ? fullShort : "",
      title: `${(etype || "symbol").toUpperCase()} · ${d.qualified_name || d.label}\n${locLine}${
        !isRing ? "\nClick: Highlight edges · Double-click: Inspect code" : ""
      }`,
      shape: "dot",
      size,
      borderWidth: borderW,
      borderWidthSelected: borderW + 1.4,
      physics: !isRing,
      color: {
        background: bg,
        border,
        highlight: { background: bg, border: "#FFFFFF" },
        hover: { background: bg, border: "#FFFFFF" },
      },
      shadow: isRing
        ? false
        : {
            enabled: true,
            color:
              role === "seed" || role === "seed_evidence" || role === "focus"
                ? "rgba(56,189,248,0.55)"
                : "rgba(0,0,0,0.45)",
            size: role === "seed" || role === "seed_evidence" || role === "focus" ? 14 : 6,
            x: 0,
            y: 0,
          },
      font: {
        color: fontColor,
        size: isSubgraph ? 12 : isLarge ? 10.5 : 11.5,
        face: "Inter, system-ui, sans-serif",
        bold:
          role === "seed" ||
          role === "seed_evidence" ||
          role === "focus" ||
          etype === "module" ||
          etype === "class",
        strokeWidth: isDark ? 3.2 : 2.6,
        strokeColor: fontStroke,
        vadjust: -3,
      },
    };
    if (typeof d.x === "number" && typeof d.y === "number") {
      nodeObj.x = d.x;
      nodeObj.y = d.y;
    }
    return nodeObj;
  });

  const visEdges = rawEdges.map((e) => {
    const d = e.data;
    const isTrav = d.role === "traversed";
    const isCtx = d.role === "context";
    const isImpEdge = d.role === "import_edge";
    const rtype = (d.relation_type || "").toLowerCase();
    const isContains = rtype === "contains";
    const typeColor = RELATION_COLOR_MAP[rtype] || d.color || "#38BDF8";

    const restOpacity = isTrav
      ? 0.96
      : isCtx
      ? 0.24
      : isImpEdge
      ? isDark
        ? 0.24
        : 0.3
      : isContains
      ? isDark
        ? 0.52
        : 0.56
      : isDark
      ? 0.58
      : 0.68;
    const restColor = isCtx ? "#64748B" : isImpEdge ? "#A855F7" : isContains ? (isDark ? "#CBD5E1" : "#64748B") : typeColor;
    const restWidth = isTrav ? 2.8 : isImpEdge ? 1.0 : isContains ? 1.4 : 1.65;

    const srcMeta = state.baseNodesMeta.get(d.source);
    const tgtMeta = state.baseNodesMeta.get(d.target);
    const srcName = srcMeta ? srcMeta.fullShort : d.source;
    const tgtName = tgtMeta ? tgtMeta.fullShort : d.target;
    const rLabel = isImpEdge ? "IMPORTS (EXTERNAL)" : rtype.toUpperCase();

    state.baseEdgesMeta.set(d.id, {
      id: d.id,
      from: d.source,
      to: d.target,
      srcName,
      tgtName,
      rtype,
      rLabel,
      typeColor,
      isImpEdge,
      isTrav,
      restColor,
      restOpacity,
      restWidth,
    });

    return {
      id: d.id,
      from: d.source,
      to: d.target,
      label: isTrav ? d.relation_type : undefined,
      arrows: {
        to: { enabled: true, scaleFactor: isTrav ? 0.85 : isImpEdge ? 0.48 : 0.65 },
      },
      width: restWidth,
      dashes: isCtx || isContains,
      color: {
        color: restColor,
        highlight: typeColor,
        hover: typeColor,
        opacity: restOpacity,
      },
      font: isTrav
        ? {
            size: 10,
            color: isDark ? "#e0f2fe" : "#073957",
            background: isDark ? "rgba(11,85,130,0.88)" : "#E8F2FA",
            strokeWidth: 0,
            align: "middle",
          }
        : undefined,
      smooth: isSubgraph
        ? { enabled: true, type: "curvedCW", roundness: 0.18 }
        : isImpEdge
        ? { enabled: true, type: "curvedCW", roundness: 0.14 }
        : false,
    };
  });

  const barnesHutCfg = isLarge
    ? {
        gravitationalConstant: -45000,
        centralGravity: 0.015,
        springLength: 210,
        springConstant: 0.004,
        damping: 0.38,
        avoidOverlap: 1.0,
      }
    : isSubgraph
    ? {
        gravitationalConstant: -14000,
        centralGravity: 0.025,
        springLength: 200,
        springConstant: 0.018,
        damping: 0.32,
        avoidOverlap: 1.0,
      }
    : {
        gravitationalConstant: -12000,
        centralGravity: 0.04,
        springLength: 145,
        springConstant: 0.018,
        damping: 0.32,
        avoidOverlap: 1.0,
      };

  const effectivePhysics = isVeryLarge ? false : state.physicsEnabled;
  if (isVeryLarge && state.physicsEnabled) {
    state.physicsEnabled = false;
    els.physicsToggleBtn.classList.remove("hud-physics-on");
    els.physicsLabel.textContent = "Paused";
  }

  const options = {
    autoResize: true,
    interaction: {
      hover: true,
      tooltipDelay: 120,
      dragNodes: true,
      dragView: true,
      zoomView: true,
      hideEdgesOnDrag: isLarge,
      hideEdgesOnZoom: isLarge,
    },
    physics: {
      enabled: effectivePhysics,
      solver: "barnesHut",
      barnesHut: barnesHutCfg,
      maxVelocity: 45,
      minVelocity: 0.5,
      adaptiveTimestep: true,
      stabilization: {
        enabled: effectivePhysics,
        iterations: isLarge ? 140 : 180,
        updateInterval: 25,
        fit: true,
      },
    },
  };

  state.network = new window.vis.Network(
    els.cy,
    { nodes: new window.vis.DataSet(visNodes), edges: new window.vis.DataSet(visEdges) },
    options
  );

  function layoutImportRing() {
    if (!state.network || isSubgraph) return;
    const coreIds = [];
    const ringIds = [];
    state.baseNodesMeta.forEach((m) => (m.isRing ? ringIds : coreIds).push(m.id));
    if (!ringIds.length || !coreIds.length) return;

    const pos = state.network.getPositions(coreIds);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    coreIds.forEach((id) => {
      const p = pos[id];
      if (!p) return;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    });
    if (!isFinite(minX)) return;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    let maxR = 0;
    coreIds.forEach((id) => {
      const p = pos[id];
      if (!p) return;
      const r = Math.hypot(p.x - cx, p.y - cy);
      if (r > maxR) maxR = r;
    });
    const baseR = Math.max(360, maxR + 185);
    const updates = ringIds.map((nid, idx) => {
      const r = baseR + (idx % 2) * 44;
      const ang = (2 * Math.PI * idx) / ringIds.length;
      return { id: nid, x: cx + r * Math.cos(ang), y: cy + r * Math.sin(ang), physics: false };
    });
    state.network.body.data.nodes.update(updates);
  }

  function highlightNodeNeighborhood(targetId) {
    if (!state.network || isSubgraph) return;
    if (state.highlightedNodeId === targetId) return;
    state.highlightedNodeId = targetId;

    const connectedNodes = new Set(targetId ? [targetId] : []);
    const nextLitEdges = new Set();
    const edgeUpdates = [];

    state.baseEdgesMeta.forEach((em) => {
      const isHit = targetId && (em.from === targetId || em.to === targetId);
      if (isHit) {
        connectedNodes.add(em.from);
        connectedNodes.add(em.to);
        nextLitEdges.add(em.id);
        const glowColor = em.typeColor || em.restColor;
        edgeUpdates.push({
          id: em.id,
          width: 2.8,
          color: { color: glowColor, highlight: glowColor, hover: glowColor, opacity: 1.0 },
          arrows: { to: { enabled: true, scaleFactor: 0.82 } },
        });
      } else {
        edgeUpdates.push({
          id: em.id,
          width: em.restWidth,
          color: {
            color: em.restColor,
            highlight: em.typeColor,
            hover: em.typeColor,
            opacity: targetId ? em.restOpacity * 0.25 : em.restOpacity,
          },
          arrows: { to: { enabled: true, scaleFactor: em.isImpEdge ? 0.48 : 0.65 } },
        });
      }
    });

    state.litEdgeIds = nextLitEdges;
    els.edgeHoverTip.classList.add("hidden");

    const nodeUpdates = [];
    state.baseNodesMeta.forEach((nm) => {
      const active = !targetId || connectedNodes.has(nm.id);
      const showLbl = targetId ? connectedNodes.has(nm.id) : nm.showLabelAtRest;
      nodeUpdates.push({ id: nm.id, label: showLbl ? nm.fullShort : "", opacity: active ? 1.0 : 0.35 });
    });

    state.network.body.data.edges.update(edgeUpdates);
    state.network.body.data.nodes.update(nodeUpdates);
  }

  if (effectivePhysics) {
    state.network.once("stabilizationIterationsDone", () => {
      layoutImportRing();
      state.network?.fit({ animation: { duration: 300, easingFunction: "easeInOutQuad" } });
    });
  } else {
    layoutImportRing();
    state.network.fit({ animation: { duration: 300, easingFunction: "easeInOutQuad" } });
  }

  function showEdgeTip(em) {
    if (!em) return;
    els.edgeHoverTip.innerHTML = `
      <span class="edge-tip-badge" style="background:${escapeHtml(em.typeColor)}">${escapeHtml(em.rLabel)}</span>
      <span>${escapeHtml(em.srcName)} &rarr; ${escapeHtml(em.tgtName)}</span>
    `;
    els.edgeHoverTip.classList.remove("hidden");
  }

  function hideEdgeTip() {
    els.edgeHoverTip.classList.add("hidden");
  }

  function findNearestLitEdgeAtDom(domX, domY) {
    if (!state.network || !state.litEdgeIds.size) return null;
    if (state.network.getNodeAt({ x: domX, y: domY })) return null;

    const canvasPt = state.network.DOMtoCanvas({ x: domX, y: domY });
    const scale = state.network.getScale() || 1;
    const maxCanvasDist = 8 / scale;
    const bodyEdges = state.network.body?.edges || {};

    let bestEm = null;
    let bestDist = maxCanvasDist;
    state.litEdgeIds.forEach((eid) => {
      const em = state.baseEdgesMeta.get(eid);
      const edgeObj = bodyEdges[eid];
      if (!em || !edgeObj?.from || !edgeObj?.to) return;
      const dist = edgeObj.edgeType.getDistanceToEdge(
        edgeObj.from.x,
        edgeObj.from.y,
        edgeObj.to.x,
        edgeObj.to.y,
        canvasPt.x,
        canvasPt.y
      );
      if (typeof dist === "number" && dist < bestDist) {
        bestDist = dist;
        bestEm = em;
      }
    });
    return bestEm;
  }

  state.network.on("hoverEdge", (params) => {
    if (state.litEdgeIds.size > 0) return;
    const em = state.baseEdgesMeta.get(params.edge);
    if (em) showEdgeTip(em);
  });

  state.network.on("blurEdge", () => {
    if (state.litEdgeIds.size === 0) hideEdgeTip();
  });

  els.cy.onmousemove = (ev) => {
    if (!state.network || !state.litEdgeIds.size) return;
    const rect = els.cy.getBoundingClientRect();
    const litHit = findNearestLitEdgeAtDom(ev.clientX - rect.left, ev.clientY - rect.top);
    if (litHit) showEdgeTip(litHit);
    else hideEdgeTip();
  };

  els.cy.onmouseleave = () => hideEdgeTip();
  state.highlightNode = highlightNodeNeighborhood;

  // Click 1x: Highlight edges | Double-click: Open Code Inspector | Empty click: Reset + Close code
  state.network.on("click", (params) => {
    if (params.nodes && params.nodes.length > 0) {
      highlightNodeNeighborhood(params.nodes[0]);
    } else {
      highlightNodeNeighborhood(null);
      els.inspectorDrawer.classList.add("hidden");
      state.inspectedEntityId = null;
    }
  });

  state.network.on("doubleClick", (params) => {
    if (params.nodes && params.nodes.length > 0) {
      const nid = params.nodes[0];
      highlightNodeNeighborhood(nid);
      const meta = state.baseNodesMeta.get(nid);
      if (!meta || !meta.isRing) {
        openNodeInspector(nid);
      }
    }
  });

  if (isSubgraph) {
    els.graphStatsPill.textContent = `Query Subgraph · ${rawNodes.length} nodes · ${rawEdges.length} edges (${graphData.seed_ids?.length || 0} seeds, ${graphData.evidence_ids?.length || 0} evidence)`;
  } else if (graphData.stats) {
    const s = graphData.stats;
    const filesStr = s.total_files ? `${s.total_files.toLocaleString()} files · ` : "";
    const ringStr = s.shown_import_nodes ? ` + ${s.shown_import_nodes} imports` : "";
    els.graphStatsPill.textContent = `${filesStr}${s.total_entities.toLocaleString()} symbols (${s.shown_nodes} core${ringStr}) · ${s.total_edges.toLocaleString()} edges`;
  }
  els.graphStatsPill.classList.remove("hidden");
}

function exportGraphPng() {
  const srcCanvas = els.cy.querySelector("canvas");
  if (!srcCanvas) {
    showToast("No graph rendered to export", "error");
    return;
  }
  const out = document.createElement("canvas");
  out.width = srcCanvas.width;
  out.height = srcCanvas.height;
  const ctx = out.getContext("2d");
  ctx.fillStyle = state.theme === "dark" ? "#080c14" : "#f3f6fa";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(srcCanvas, 0, 0);

  const link = document.createElement("a");
  link.download = `pygraph-${state.activeRepo || "graph"}-${state.graphMode}.png`;
  link.href = out.toDataURL("image/png");
  link.click();
  showToast("Exported graph PNG", "success");
}

/* ==========================================================================
   Command Palette (Ctrl+K)
   ========================================================================== */

function openCommandPalette() {
  els.cmdModal.classList.remove("hidden");
  els.cmdInput.value = "";
  els.cmdInput.focus();
  updateCommandResults("");
}

function closeCommandPalette() {
  els.cmdModal.classList.add("hidden");
}

function getQuickCommands() {
  const cmds = [
    { group: "Commands", title: "Index new GitHub repository…", sub: "Modal", run: () => els.openIndexModalBtn.click() },
    { group: "Commands", title: "Toggle File Explorer sidebar", sub: "Ctrl+B", run: () => toggleFileSidebar() },
    { group: "Commands", title: "Switch Dark / Light theme", sub: "Theme", run: () => els.themeToggleBtn.click() },
    { group: "Commands", title: state.dimMode === "3d" ? "Switch to 2D Flat Graph" : "Switch to 3D Sphere Graph", sub: "2D / 3D", run: () => setDimMode(state.dimMode === "3d" ? "2d" : "3d") },
    { group: "Commands", title: "Fit graph to screen", sub: "Graph", run: () => els.fitGraphBtn.click() },
    { group: "Commands", title: state.physicsEnabled ? "Pause graph physics" : "Resume graph physics", sub: "Physics", run: () => els.physicsToggleBtn.click() },
    { group: "Commands", title: "Export Knowledge Graph as PNG", sub: "PNG", run: () => exportGraphPng() },
    { group: "Commands", title: "Clear Q&A conversation", sub: "Chat", run: () => clearChat() },
  ];
  state.repos.forEach((r) => {
    if (r.repo_name !== state.activeRepo) {
      cmds.push({
        group: "Switch Repository",
        title: `Open ${r.repo_name}`,
        sub: `${r.entities.toLocaleString()} nodes`,
        run: () => selectRepo(r.repo_name),
      });
    }
  });
  return cmds;
}

async function updateCommandResults(query) {
  const q = query.toLowerCase();
  const items = [];

  // 1. Live symbol search if query >= 1 char and repo active
  if (q.length >= 1 && state.activeRepo) {
    try {
      const res = await fetch(
        `/api/repos/${encodeURIComponent(state.activeRepo)}/search?q=${encodeURIComponent(query)}&limit=10`
      );
      if (res.ok) {
        const data = await res.json();
        (data.results || []).forEach((h) => {
          items.push({
            group: "Symbols",
            badge: h.entity_type,
            title: h.qualified_name || h.name,
            sub: `${h.file_path}:L${h.line_start}`,
            run: () => {
              const onCanvas =
                state.graphMode === "overview" &&
                (state.dimMode === "3d"
                  ? state.graph3dNodesMap.has(h.id)
                  : Boolean(state.network?.body?.data?.nodes?.get(h.id)));
              if (onCanvas) {
                state.highlightNode?.(h.id);
                openNodeInspector(h.id);
              } else {
                focusOnNode(h.id);
                openNodeInspector(h.id);
              }
            },
          });
        });
      }
    } catch {
      // Ignore search error
    }
  }

  // 2. Matching files
  if (q.length >= 1 && state.repoFiles.length) {
    state.repoFiles
      .filter((f) => f.file_path.toLowerCase().includes(q))
      .slice(0, 6)
      .forEach((f) => {
        items.push({
          group: "Files",
          badge: f.is_notebook ? "ipynb" : "file",
          title: f.file_path,
          sub: `${f.entity_count} symbols`,
          run: () => {
            const on2d =
              state.dimMode === "2d" &&
              state.graphMode === "overview" &&
              Boolean(state.network?.body?.data?.nodes?.get(f.primary_id));
            const on3d =
              state.dimMode === "3d" &&
              state.graphMode === "overview" &&
              state.graph3dNodesMap.has(f.primary_id);
            if (on2d) {
              state.highlightNode?.(f.primary_id);
              state.network.focus(f.primary_id, { scale: 1.25, animation: { duration: 300 } });
            } else if (on3d) {
              state.highlightNode?.(f.primary_id);
              focus3DNode(f.primary_id);
            } else {
              focusOnNode(f.primary_id);
            }
          },
        });
      });
  }

  // 3. Matching quick commands
  getQuickCommands()
    .filter((c) => !q || c.title.toLowerCase().includes(q) || c.sub.toLowerCase().includes(q))
    .slice(0, 8)
    .forEach((c) => items.push(c));

  state.cmdItems = items;
  state.cmdSelectedIdx = 0;
  renderCommandPaletteItems();
}

function renderCommandPaletteItems() {
  if (!state.cmdItems.length) {
    els.cmdResults.innerHTML = `<div class="muted-hint pad-sm">No matching symbols, files, or commands.</div>`;
    return;
  }

  let lastGroup = "";
  let html = "";
  state.cmdItems.forEach((item, idx) => {
    if (item.group !== lastGroup) {
      lastGroup = item.group;
      html += `<div class="cmd-group-title">${escapeHtml(lastGroup)}</div>`;
    }
    const sel = idx === state.cmdSelectedIdx ? "selected" : "";
    const badgeHtml = item.badge
      ? `<span class="type-pill" style="font-size:8.5px">${escapeHtml(item.badge)}</span>`
      : "";
    html += `
      <button class="cmd-item ${sel}" type="button" data-idx="${idx}">
        <span class="cmd-item-left">${badgeHtml}<span class="cmd-item-title">${escapeHtml(item.title)}</span></span>
        <span class="cmd-item-sub">${escapeHtml(item.sub || "")}</span>
      </button>
    `;
  });

  els.cmdResults.innerHTML = html;
  els.cmdResults.querySelectorAll(".cmd-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.idx);
      const item = state.cmdItems[idx];
      closeCommandPalette();
      item?.run?.();
    });
  });
}

function onCommandPaletteKeydown(e) {
  if (!state.cmdItems.length) return;
  if (e.key === "ArrowDown") {
    e.preventDefault();
    state.cmdSelectedIdx = (state.cmdSelectedIdx + 1) % state.cmdItems.length;
    renderCommandPaletteItems();
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    state.cmdSelectedIdx =
      (state.cmdSelectedIdx - 1 + state.cmdItems.length) % state.cmdItems.length;
    renderCommandPaletteItems();
  } else if (e.key === "Enter") {
    e.preventDefault();
    const item = state.cmdItems[state.cmdSelectedIdx];
    closeCommandPalette();
    item?.run?.();
  }
}

/* ==========================================================================
   Syntax-Highlighted Code Inspector
   ========================================================================== */

const PY_KEYWORDS = new Set([
  "def", "class", "return", "import", "from", "as", "if", "elif", "else",
  "for", "while", "try", "except", "finally", "with", "yield", "async", "await",
  "lambda", "pass", "break", "continue", "raise", "assert", "in", "is", "not",
  "and", "or", "None", "True", "False", "del", "global", "nonlocal",
]);

function highlightPythonLine(rawLine) {
  // Single-pass tokenizer so comments/strings never collide with keyword regexes
  const tokenRe =
    /(#.*$)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(@[A-Za-z_][A-Za-z0-9_.]*)|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

  let out = "";
  let lastIdx = 0;
  let m;
  while ((m = tokenRe.exec(rawLine)) !== null) {
    if (m.index > lastIdx) {
      out += escapeHtml(rawLine.slice(lastIdx, m.index));
    }
    const [full, cmt, str, dec, num, ident] = m;
    if (cmt) {
      out += `<span class="syn-cmt">${escapeHtml(cmt)}</span>`;
    } else if (str) {
      out += `<span class="syn-str">${escapeHtml(str)}</span>`;
    } else if (dec) {
      out += `<span class="syn-dec">${escapeHtml(dec)}</span>`;
    } else if (num) {
      out += `<span class="syn-num">${escapeHtml(num)}</span>`;
    } else if (ident) {
      if (PY_KEYWORDS.has(ident)) {
        out += `<span class="syn-kw">${escapeHtml(ident)}</span>`;
      } else if (ident === "self" || ident === "cls") {
        out += `<span class="syn-self">${escapeHtml(ident)}</span>`;
      } else if (rawLine[m.index + ident.length] === "(") {
        out += `<span class="syn-fn">${escapeHtml(ident)}</span>`;
      } else {
        out += escapeHtml(ident);
      }
    } else {
      out += escapeHtml(full);
    }
    lastIdx = tokenRe.lastIndex;
  }
  if (lastIdx < rawLine.length) {
    out += escapeHtml(rawLine.slice(lastIdx));
  }
  return out || " ";
}

function focusOnNode(entityId) {
  state.focusNodeId = entityId;
  state.graphMode = "overview";
  els.resetFocusBtn.classList.remove("hidden");
  updateModeButtons();
  loadOverviewGraph();
}

async function openNodeInspector(entityId, citeRange = null) {
  if (!state.activeRepo || !entityId) return;
  state.inspectedEntityId = entityId;

  if (state.dimMode === "3d" && state.graph3d && state.graph3dNodesMap.has(entityId)) {
    if (state.graphMode === "overview" && typeof state.highlightNode === "function") {
      state.highlightNode(entityId);
    }
    focus3DNode(entityId);
  } else if (state.network) {
    try {
      const exists = state.network.body?.data?.nodes?.get(entityId);
      if (exists) {
        if (state.graphMode === "overview" && typeof state.highlightNode === "function") {
          state.highlightNode(entityId);
        }
        state.network.selectNodes([entityId]);
        state.network.focus(entityId, {
          scale: 1.4,
          animation: { duration: 320, easingFunction: "easeInOutQuad" },
        });
      }
    } catch {
      // Node not in current filtered view
    }
  }

  try {
    const res = await fetch(
      `/api/repos/${encodeURIComponent(state.activeRepo)}/node/${encodeURIComponent(entityId)}`
    );
    if (!res.ok) return;
    const d = await res.json();
    state.inspectedRawCode = d.source_code || "";
    state.inspectedSymbolName = d.qualified_name || d.name;

    els.inspectorType.textContent = d.entity_type;
    els.inspectorName.textContent = state.inspectedSymbolName;
    const cellTag = d.cell_index != null ? `#cell${d.cell_index}` : "";
    els.inspectorLoc.textContent = `${d.file_path}${cellTag}:L${d.line_start}-${d.line_end}`;

    const relChips = [];
    (d.outgoing || []).slice(0, 12).forEach((r) => {
      relChips.push(
        `<button class="rel-chip" data-id="${escapeHtml(r.id)}" title="${escapeHtml(r.file_path)}">→ ${escapeHtml(r.relation_type)}: ${escapeHtml(r.name)}</button>`
      );
    });
    (d.incoming || []).slice(0, 12).forEach((r) => {
      relChips.push(
        `<button class="rel-chip" data-id="${escapeHtml(r.id)}" title="${escapeHtml(r.file_path)}">← ${escapeHtml(r.relation_type)}: ${escapeHtml(r.name)}</button>`
      );
    });
    els.inspectorRelations.innerHTML =
      relChips.join("") || `<span class="muted-hint">No resolved internal edges</span>`;
    els.inspectorRelations.querySelectorAll(".rel-chip").forEach((b) => {
      b.addEventListener("click", () => openNodeInspector(b.dataset.id));
    });

    const lines = (d.source_code || "# Source snippet unavailable").split("\n");
    const startNo = Math.max(1, Number(d.line_start) || 1);
    els.inspectorCode.innerHTML = lines
      .map((ln, idx) => {
        const lineNum = startNo + idx;
        const isCited =
          citeRange && lineNum >= citeRange.start && lineNum <= citeRange.end;
        return `<span class="code-line ${isCited ? "cited-line" : ""}"><span class="code-ln">${lineNum}</span><span class="code-src">${highlightPythonLine(ln)}</span></span>`;
      })
      .join("");

    els.inspectorDrawer.classList.remove("hidden");

    if (citeRange) {
      const firstCited = els.inspectorCode.querySelector(".cited-line");
      firstCited?.scrollIntoView({ block: "center", behavior: "smooth" });
    }
  } catch {
    // Ignore inspector error
  }
}

/* ==========================================================================
   AI Copilot Q&A with Real-Time SSE Token Streaming & Stop Button
   ========================================================================== */

async function loadSuggestions(repoName) {
  try {
    const res = await fetch(`/api/repos/${encodeURIComponent(repoName)}/suggestions`);
    const data = await res.json();
    state.suggestions = data.suggestions || [];
  } catch {
    state.suggestions = [];
  }
  if (els.chatFeed.querySelector(".welcome-panel")) {
    renderWelcomePanel();
  }
}

function renderWelcomePanel() {
  const repoLabel = state.activeRepo ? `\`${state.activeRepo}\`` : "this codebase";
  const items = state.suggestions.length
    ? state.suggestions.slice(0, 4)
    : [
        { type: "CALLS_OUT", question: "Which internal functions does the main entrypoint call?" },
        { type: "INHERITS", question: "Which classes inherit from the base model?" },
        { type: "UNANSWERABLE", question: "How does `QuantumHyperRouter.warp_tensors` work?" },
      ];

  const shortTag = {
    CALLS_OUT: "CALLS",
    CALLED_BY: "CALLERS",
    INHERITS: "INHERITS",
    IMPORTS: "IMPORTS",
    UNANSWERABLE: "OOD TEST",
  };

  const rowsHtml = items
    .map((s) => {
      const oodCls = s.type === "UNANSWERABLE" ? "starter-ood" : "";
      const tag = shortTag[s.type] || s.type;
      return `
        <button class="starter-row ${oodCls}" type="button" data-q="${escapeHtml(s.question)}" title="${escapeHtml(s.question)}">
          <span class="starter-kind">${escapeHtml(tag)}</span>
          <span class="starter-text">${escapeHtml(s.question)}</span>
        </button>
      `;
    })
    .join("");

  els.chatFeed.innerHTML = `
    <div class="welcome-panel">
      <div class="welcome-head">
        <h3>Ask about ${escapeHtml(repoLabel.replace(/`/g, ""))}</h3>
        <p>Graph-grounded answers with verified file &amp; line citations.</p>
      </div>
      <div class="starter-list">
        <div class="starter-label">Examples</div>
        ${rowsHtml}
      </div>
    </div>
  `;

  els.chatFeed.querySelectorAll(".starter-row").forEach((row) => {
    row.addEventListener("click", () => {
      els.questionInput.value = row.dataset.q;
      els.askForm.requestSubmit();
    });
  });
}

function setStreamingUi(active) {
  state.isStreaming = active;
  els.askBtn.classList.toggle("is-stop", active);
  els.askIconSend.classList.toggle("hidden", active);
  els.askIconStop.classList.toggle("hidden", !active);
  els.askBtnLabel.textContent = active ? "Stop" : "Send";
  els.askBtn.title = active ? "Stop generating" : "Send question (Enter)";
}

async function onSubmitAsk(ev) {
  ev.preventDefault();

  // Clicking button while streaming stops generation cleanly
  if (state.isStreaming) {
    state.askAbortController?.abort();
    return;
  }

  const question = els.questionInput.value.trim();
  if (!question) return;
  if (!state.activeRepo) {
    showToast("Select or index a repository first", "error");
    return;
  }

  const retrievalOnly = els.retrievalOnlyToggle.checked;
  els.questionInput.value = "";
  els.clearChatBtn.disabled = false;

  const welcome = els.chatFeed.querySelector(".welcome-panel");
  if (welcome) welcome.remove();

  const card = document.createElement("div");
  card.className = "qa-card";
  card.innerHTML = `
    <div class="qa-q-row">
      <div class="qa-q">${escapeHtml(question)}</div>
      <div class="qa-card-actions"></div>
    </div>
    <div class="qa-badges">
      <span class="badge badge-streaming">ANALYZING…</span>
    </div>
    <div class="qa-stage-line">
      <span class="spinner-xs"></span>
      <span class="stage-msg">${
        retrievalOnly
          ? "Running Relation-Aware Retrieval &amp; Graph Trace…"
          : "Analyzing query intent &amp; traversing Code Knowledge Graph…"
      }</span>
    </div>
    <div class="qa-answer hidden"></div>
    <div class="qa-extra"></div>
    <div class="qa-footer hidden"></div>
  `;
  els.chatFeed.appendChild(card);
  card.scrollIntoView({ behavior: "smooth", block: "start" });

  const controller = new AbortController();
  state.askAbortController = controller;
  setStreamingUi(true);

  let streamedText = "";
  let lastRetrievalPayload = null;
  let lastSubgraphPayload = null;
  let finishedPayload = null;

  try {
    const res = await fetch(
      `/api/repos/${encodeURIComponent(state.activeRepo)}/ask/stream`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question,
          strategy: "P1",
          top_k: 10,
          retrieval_only: retrievalOnly,
        }),
      }
    );

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errJson = await res.json();
        detail = errJson.detail || detail;
      } catch {
        // fallback
      }
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const badgesEl = card.querySelector(".qa-badges");
    const stageEl = card.querySelector(".qa-stage-line");
    const stageMsgEl = card.querySelector(".stage-msg");
    const ansEl = card.querySelector(".qa-answer");
    const extraEl = card.querySelector(".qa-extra");

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const dataLine = frame
          .split("\n")
          .find((ln) => ln.startsWith("data:"));
        if (!dataLine) continue;
        const evt = JSON.parse(dataLine.slice(5).trim());

        if (evt.event === "stage") {
          stageMsgEl.textContent = evt.message || "Working…";
        } else if (evt.event === "retrieval") {
          lastRetrievalPayload = evt.retrieval;
          lastSubgraphPayload = evt.query_subgraph;

          // Update Query Plan badges immediately
          badgesEl.innerHTML = buildPlanBadgesHtml("P1", "STREAMING", evt.retrieval?.query_plan);

          // Immediately light up Query Subgraph on the left canvas!
          if (evt.query_subgraph && evt.query_subgraph.nodes?.length) {
            state.lastSubgraph = evt.query_subgraph;
            state.graphMode = "subgraph";
            updateModeButtons();
            renderGraph(evt.query_subgraph, true);
          }

          // Render evidence drawer right away
          extraEl.innerHTML = buildEvidenceAccordionHtml(
            evt.retrieval?.evidence || [],
            retrievalOnly
          );
          bindEvidenceRowClicks(extraEl);
        } else if (evt.event === "token") {
          const prevScroll = els.chatFeed.scrollTop;
          stageEl.classList.add("hidden");
          ansEl.classList.remove("hidden");
          streamedText += evt.delta || "";
          ansEl.innerHTML = `${renderMarkdown(streamedText, new Map(), lastRetrievalPayload?.evidence || [])}<span class="stream-cursor"></span>`;
          els.chatFeed.scrollTop = prevScroll;
        } else if (evt.event === "done") {
          const prevScroll = els.chatFeed.scrollTop;
          finishedPayload = evt;
          renderFinalAnswerCard(card, evt);
          els.chatFeed.scrollTop = prevScroll;
        } else if (evt.event === "error") {
          throw new Error(evt.detail || "Streaming error");
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      // User clicked Stop — keep partial streamed content cleanly
      const stageEl = card.querySelector(".qa-stage-line");
      stageEl?.classList.add("hidden");
      const ansEl = card.querySelector(".qa-answer");
      if (streamedText && ansEl) {
        ansEl.classList.remove("hidden");
        ansEl.innerHTML = renderMarkdown(
          streamedText,
          new Map(),
          lastRetrievalPayload?.evidence || []
        );
      }
      const badgesEl = card.querySelector(".qa-badges");
      if (badgesEl) {
        badgesEl.innerHTML = buildPlanBadgesHtml(
          "P1",
          "STOPPED",
          lastRetrievalPayload?.query_plan
        );
      }
      const footerEl = card.querySelector(".qa-footer");
      if (footerEl) {
        footerEl.classList.remove("hidden");
        footerEl.innerHTML = `<span>Generation stopped by user</span>`;
      }
      showToast("Generation stopped");
    } else if (!finishedPayload) {
      card.innerHTML = `
        <div class="qa-q-row"><div class="qa-q">${escapeHtml(question)}</div><span class="badge badge-abstain">ERROR</span></div>
        <div class="abstain-box">${escapeHtml(err.message)}</div>
      `;
    }
  } finally {
    state.askAbortController = null;
    setStreamingUi(false);
  }
}

function buildPlanBadgesHtml(_strategy, statusLabel, plan) {
  let catClass = "badge-answered";
  if (
    statusLabel === "OUT_OF_SCOPE" ||
    statusLabel === "INSUFFICIENT_EVIDENCE" ||
    statusLabel === "AMBIGUOUS"
  ) {
    catClass = "badge-abstain";
  } else if (statusLabel === "RETRIEVAL_ONLY" || statusLabel === "STOPPED") {
    catClass = "badge-trace";
  } else if (statusLabel === "STREAMING") {
    catClass = "badge-streaming";
  }

  const parts = [`<span class="badge ${catClass}">${escapeHtml(statusLabel)}</span>`];
  if (plan) {
    parts.push(`<span class="badge badge-plan">Intent: ${escapeHtml(plan.intent)}</span>`);
    if (plan.relation_types?.length) {
      const pairs = plan.relation_types
        .map((r, i) => `${r}:${plan.directions?.[i] || "both"}`)
        .join(", ");
      parts.push(`<span class="badge badge-plan">${escapeHtml(pairs)}</span>`);
    }
    if (plan.max_hops > 0) {
      parts.push(`<span class="badge badge-plan">hop=${plan.max_hops}</span>`);
    }
    if (plan.target_symbol) {
      parts.push(`<span class="badge badge-plan">Seed: ${escapeHtml(plan.target_symbol)}</span>`);
    }
  }
  return parts.join("");
}

function buildEvidenceAccordionHtml(evidence, openByDefault = false) {
  const rows = evidence
    .map(
      (ev, i) => `
      <div class="ev-row" data-eid="${escapeHtml(ev.entity_id)}" data-start="${ev.line_start}" data-end="${ev.line_end}">
        <div>
          <span class="ev-sym">#${i + 1} ${escapeHtml(ev.symbol)}</span>
          <div class="ev-path">${escapeHtml(ev.file_path)}:L${ev.line_start}-${ev.line_end}</div>
        </div>
        <div class="ev-meta">score ${ev.score.toFixed(3)} · hop ${ev.hop_distance}</div>
      </div>
    `
    )
    .join("");
  return `
    <details class="evidence-details" ${openByDefault ? "open" : ""}>
      <summary>Graph Trace &amp; Ranked Evidence (${evidence.length} chunks)</summary>
      <div class="evidence-list">${rows || '<span class="muted-hint">No chunks retrieved.</span>'}</div>
    </details>
  `;
}

function bindEvidenceRowClicks(root) {
  root.querySelectorAll(".ev-row[data-eid]").forEach((row) => {
    row.addEventListener("click", () => {
      const start = Number(row.dataset.start);
      const end = Number(row.dataset.end);
      openNodeInspector(
        row.dataset.eid,
        start && end ? { start, end } : null
      );
    });
  });
}

function renderFinalAnswerCard(card, data) {
  const ret = data.retrieval || {};
  const evidence = ret.evidence || [];
  const isAbstained =
    data.category === "OUT_OF_SCOPE" ||
    data.category === "INSUFFICIENT_EVIDENCE" ||
    data.category === "AMBIGUOUS";

  const citeValidityMap = new Map();
  (data.citations || []).forEach((c) => citeValidityMap.set(c.raw_text, c));

  let bodyHtml = "";
  if (isAbstained) {
    bodyHtml = `
      <div class="abstain-box">
        <strong>Abstention Gate Triggered (${escapeHtml(data.category)}):</strong><br/>
        ${escapeHtml(data.answer || data.abstention_reason || "Insufficient grounded code evidence.")}
      </div>
    `;
  } else if (data.category === "RETRIEVAL_ONLY") {
    bodyHtml = `<div class="muted-hint">Fast Trace mode — LLM skipped. Inspect the highlighted Query Subgraph on the left and ranked evidence below.</div>`;
  } else {
    bodyHtml = `<div class="qa-answer">${renderMarkdown(data.answer || "", citeValidityMap, evidence)}</div>`;
  }

  const evidenceHtml = isAbstained
    ? ""
    : buildEvidenceAccordionHtml(evidence, data.category === "RETRIEVAL_ONLY");

  const citeSummary =
    data.citation_total_count > 0
      ? ` · ${data.citation_valid_count}/${data.citation_total_count} citations ✓`
      : "";

  const footerMetrics = isAbstained
    ? `Gate ${(data.total_ms / 1000).toFixed(2)}s · LLM skipped (0 hallucination)`
    : `Ret ${(data.retrieval_ms / 1000).toFixed(2)}s · Total ${(data.total_ms / 1000).toFixed(2)}s · ${ret.nodes_visited ?? 0} nodes · ${ret.edges_traversed ?? 0} edges${citeSummary}`;

  const subBtnHtml =
    !isAbstained && data.query_subgraph && data.query_subgraph.nodes?.length
      ? `<button class="btn btn-subtle btn-xs show-sub-btn" type="button">Subgraph</button>`
      : "";

  const copyBtnHtml =
    !isAbstained && data.answer
      ? `<button class="icon-tool-btn btn-xs copy-ans-btn" type="button" title="Copy answer">
           <svg class="ico-xs" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
         </button>`
      : "";

  card.innerHTML = `
    <div class="qa-q-row">
      <div class="qa-q">${escapeHtml(data.question)}</div>
      <div class="qa-card-actions">${copyBtnHtml}</div>
    </div>
    <div class="qa-badges">${buildPlanBadgesHtml(data.strategy, data.category, ret.query_plan)}</div>
    ${bodyHtml}
    ${evidenceHtml}
    <div class="qa-footer">
      <span>${footerMetrics}</span>
      ${subBtnHtml}
    </div>
  `;

  card.querySelector(".copy-ans-btn")?.addEventListener("click", () => {
    copyToClipboard(data.answer || "", "Copied answer");
  });

  // Bind citation clicks -> open Code Inspector AND highlight cited line range!
  card.querySelectorAll(".cite-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const eid = btn.dataset.eid;
      const start = Number(btn.dataset.start);
      const end = Number(btn.dataset.end);
      if (eid) {
        openNodeInspector(eid, start && end ? { start, end } : null);
      }
    });
  });

  // Bind fenced code copy buttons
  card.querySelectorAll(".md-copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const codeEl = btn.closest(".md-code-wrap")?.querySelector("code");
      if (codeEl) copyToClipboard(codeEl.textContent || "", "Copied code snippet");
    });
  });

  bindEvidenceRowClicks(card);

  const subBtn = card.querySelector(".show-sub-btn");
  if (subBtn && data.query_subgraph) {
    subBtn.addEventListener("click", () => {
      state.lastSubgraph = data.query_subgraph;
      state.graphMode = "subgraph";
      updateModeButtons();
      renderGraph(data.query_subgraph, true);
    });
  }
}

function renderInlineWithCitations(rawText, citeMap, evidence) {
  let html = escapeHtml(rawText);

  // 1. Verified / unverified citation pills with line-range metadata
  html = html.replace(
    /\[([A-Za-z0-9_.\-/\\]+\.(?:py|ipynb)(?:(?:#cell|\s*\(cell\s+)\d+\)?)?:L?(\d+)(?:[\-\u2013\u2014]L?(\d+))?)\]/g,
    (fullMatch, inner, sLine, eLine) => {
      const rec = citeMap.get(fullMatch);
      const isValid = rec ? rec.valid : true;
      let eid = "";
      if (rec?.matched_chunk_id) {
        const hit = evidence.find((e) => e.chunk_id === rec.matched_chunk_id);
        if (hit) eid = hit.entity_id;
      }
      if (!eid) {
        const fp = inner.split(":")[0].split("#")[0].toLowerCase();
        const hit = evidence.find((e) => e.file_path.toLowerCase().endsWith(fp));
        if (hit) eid = hit.entity_id;
      }
      const shortDisplay =
        inner.length > 42 ? `…/${inner.split("/").slice(-2).join("/")}` : inner;
      const icon = isValid ? "✓" : "!";
      const cls = isValid ? "cite-btn" : "cite-btn cite-invalid";
      const start = rec?.start_line || Number(sLine) || 0;
      const end = rec?.end_line || Number(eLine) || start;
      return `<button type="button" class="${cls}" data-eid="${escapeHtml(eid)}" data-start="${start}" data-end="${end}" title="${escapeHtml(inner)} — ${
        isValid ? "Verified citation (click to inspect exact lines)" : "Unverified citation"
      }">${icon} ${shortDisplay}</button>`;
    }
  );

  // 2. Stripped unverified citations or hallucinated file paths
  html = html.replace(
    /\[citation removed: unverified\]/g,
    '<span class="cite-removed" title="Removed by Citation Verifier: not grounded in retrieved spans">unverified ref removed</span>'
  );
  html = html.replace(
    /\[unverified file removed\]/g,
    '<span class="cite-removed" title="Removed: file does not exist in indexed repository">unverified file removed</span>'
  );

  // 3. Inline `code` and **bold**
  html = html.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return html;
}

function renderMarkdown(text, citeMap, evidence) {
  // Split fenced ```code``` blocks first
  const parts = String(text || "").split(/(```[\w-]*\n[\s\S]*?```)/g);
  return parts
    .map((part) => {
      if (part.startsWith("```") && part.endsWith("```")) {
        const nl = part.indexOf("\n");
        const lang = part.slice(3, nl).trim() || "python";
        const body = part.slice(nl + 1, -3);
        const highlighted =
          lang === "python" || lang === "py"
            ? body.split("\n").map(highlightPythonLine).join("\n")
            : escapeHtml(body);
        return `
          <div class="md-code-wrap">
            <div class="md-code-head">
              <span>${escapeHtml(lang)}</span>
              <button type="button" class="link-toggle-btn md-copy-btn">Copy</button>
            </div>
            <pre><code>${highlighted}</code></pre>
          </div>
        `;
      }

      const lines = part.split("\n");
      let html = "";
      let inList = false;
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          if (inList) {
            html += "</ul>";
            inList = false;
          }
          continue;
        }
        if (/^#{1,4}\s+/.test(line)) {
          if (inList) {
            html += "</ul>";
            inList = false;
          }
          html += `<h4>${renderInlineWithCitations(line.replace(/^#{1,4}\s+/, ""), citeMap, evidence)}</h4>`;
        } else if (/^[-*•]\s+/.test(line)) {
          if (!inList) {
            html += "<ul>";
            inList = true;
          }
          html += `<li>${renderInlineWithCitations(line.replace(/^[-*•]\s+/, ""), citeMap, evidence)}</li>`;
        } else {
          if (inList) {
            html += "</ul>";
            inList = false;
          }
          html += `<p>${renderInlineWithCitations(line, citeMap, evidence)}</p>`;
        }
      }
      if (inList) html += "</ul>";
      return html;
    })
    .join("");
}

function clearChat() {
  if (state.isStreaming) {
    state.askAbortController?.abort();
  }
  renderWelcomePanel();
  els.clearChatBtn.disabled = true;

  const wasSubgraph = state.graphMode === "subgraph";
  state.lastSubgraph = null;
  if (wasSubgraph) {
    state.graphMode = "overview";
    updateModeButtons();
    if (state.activeRepo) loadOverviewGraph();
  } else {
    updateModeButtons();
  }
}
