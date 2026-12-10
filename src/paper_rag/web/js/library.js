import { request } from "./api.js";
import { setReadingPanel, showNotebook } from "./notebook.js";
import {
  compact,
  element,
  get,
  getNotebookState,
  getReadingPanel,
  getTopicSession,
  hooks,
  noteEditors,
  registerHooks,
  selectionLimit,
  setNotebookState,
  sourcePaneState,
  state,
} from "./state.js";
import { closeSourcePane, paperPdfLink, syncPaperPdfLink } from "./viewer.js";

let importTimer;
let importRefresh = 0;
let runtimeConfig = null;
let runtimeBusy = false;
let runtimeLoadGen = 0;

export function shortModelName(name) {
  return String(name || "").split(/[\\/]/).filter(Boolean).at(-1) || String(name || "");
}

export function describeModel(model) {
  const name = shortModelName(model.name);
  const connection = model.connection === "loopback" ? "本机连接" : "远程连接";
  return `${connection} · ${name}`;
}

export function showModel(model) {
  const status = get("model-status");
  const retry = get("retry-model-health");
  const hint = get("model-health-hint");
  const shortName = shortModelName(model.name);
  const fullLabel = describeModel(model);
  status.textContent = `已就绪 · ${shortName}`;
  status.title = `${fullLabel} · 已就绪`;
  status.classList.add("is-ready");
  status.classList.remove("is-unavailable", "is-error");
  status.classList.toggle("is-remote", model.connection !== "loopback");
  status.hidden = false;
  if (retry) retry.hidden = true;
  if (hint) {
    hint.textContent = "";
    hint.hidden = true;
  }
  document.title = `PaperPilot · ${fullLabel}`;
}

export function showModelHealth(health) {
  if (health?.ready) {
    if (health.model) {
      showModel(health.model);
      return;
    }
    const status = get("model-status");
    status.textContent = health.detail || "模型服务已就绪";
    status.title = status.textContent;
    status.classList.add("is-ready");
    status.classList.remove("is-unavailable", "is-error", "is-remote");
    status.hidden = false;
    get("retry-model-health").hidden = true;
    get("model-health-hint").hidden = true;
    return;
  }

  const status = get("model-status");
  const retry = get("retry-model-health");
  const hint = get("model-health-hint");
  const detailText = health?.detail || "模型服务未启动";
  const modelSuffix = health?.model?.name ? ` · ${shortModelName(health.model.name)}` : "";
  status.textContent = `${detailText}${modelSuffix}`;
  status.title = [detailText, health?.hint].filter(Boolean).join(" — ");
  status.classList.remove("is-ready", "is-remote", "is-error");
  status.classList.add("is-unavailable");
  status.hidden = false;

  if (hint) {
    if (health?.hint) {
      hint.textContent = health.hint;
      hint.title = health.hint;
      hint.hidden = false;
    } else {
      hint.textContent = "";
      hint.hidden = true;
    }
  }
  if (retry) {
    retry.hidden = false;
    retry.disabled = false;
  }
  document.title = "PaperPilot · 论文问答";
}

export async function refreshModel() {
  const retry = get("retry-model-health");
  if (retry) retry.disabled = true;
  try {
    const health = await request("/model/health");
    showModelHealth(health);
  } catch {
    showModelHealth({
      ready: false,
      status: "unavailable",
      detail: "无法读取模型状态",
      hint: "请检查服务状态后重试",
    });
  } finally {
    if (retry && !retry.hidden) retry.disabled = false;
  }
}

export function matchesPaperTitle(title, query) {
  const lowerTitle = title.toLowerCase();
  if (lowerTitle.includes(query)) return true;
  if (!/^[a-z]{2,}$/.test(query)) return false;
  const words = lowerTitle.match(/[\p{L}\p{N}]+/gu) || [];
  return words.map((word) => word[0]).join("").includes(query);
}

export function matchesPaper(paper, query) {
  const normalizedQuery = String(query || "").trim().toLowerCase();
  if (!normalizedQuery) return true;
  if (matchesPaperTitle(paper?.title || "", normalizedQuery)) return true;
  if ((paper?.authors || "").toLowerCase().includes(normalizedQuery)) return true;
  return String(paper?.year ?? "").includes(normalizedQuery);
}

function setRuntimePopoverStatus(text, isError = false) {
  const status = get("runtime-popover-status");
  if (!status) return;
  status.textContent = text;
  status.classList.toggle("error", Boolean(isError && text));
}

function setRuntimeControlsBusy(busy) {
  const profiles = get("runtime-profiles");
  if (profiles) {
    for (const btn of profiles.querySelectorAll(".runtime-profile-btn")) {
      if (busy) btn.disabled = true;
      else if (btn.dataset.configured !== "false") btn.disabled = false;
    }
  }
  const presets = get("runtime-reranker-presets");
  if (presets) {
    for (const btn of presets.querySelectorAll(".runtime-preset-btn")) {
      btn.disabled = busy;
    }
  }
  const toggle = get("runtime-reranker-toggle");
  if (toggle) toggle.disabled = busy;
  const topN = get("runtime-reranker-top-n");
  if (topN) topN.disabled = busy;
  const applyTopN = get("runtime-apply-top-n");
  if (applyTopN) applyTopN.disabled = busy;
  const probeBtn = get("runtime-probe-btn");
  if (probeBtn) probeBtn.disabled = busy;
}

export function renderRuntimePopover(runtimeCfg) {
  if (!runtimeCfg) return;
  runtimeConfig = runtimeCfg;

  const profilesBox = get("runtime-profiles");
  if (profilesBox) {
    profilesBox.replaceChildren();
    for (const profile of runtimeCfg.profiles || []) {
      const btn = element("button", "", "runtime-profile-btn");
      btn.type = "button";
      btn.dataset.profileId = profile.id || "";
      btn.dataset.configured = String(Boolean(profile.configured));
      btn.classList.toggle("is-active", Boolean(profile.active));
      btn.setAttribute("aria-pressed", String(Boolean(profile.active)));
      if (!profile.configured) {
        btn.disabled = true;
        btn.title = profile.detail || "配置无效";
      } else if (runtimeBusy) {
        btn.disabled = true;
      }

      const labelNode = element("span", profile.label || profile.id || "", "runtime-profile-label");
      const metaNode = element("span", "", "runtime-profile-meta");
      if (profile.model) {
        metaNode.append(element("span", shortModelName(profile.model), "pill-badge"));
      }
      const badgeText = profile.active
        ? "当前"
        : !profile.configured
          ? "未配置"
          : profile.connection === "loopback"
            ? "本机"
            : "远程";
      const badge = element(
        "span",
        badgeText,
        profile.active ? "pill-badge pill-badge-accent" : "pill-badge",
      );
      metaNode.append(badge);
      btn.append(labelNode, metaNode);

      btn.addEventListener("click", () => {
        if (!profile.configured || runtimeBusy) return;
        void updateRuntimeConfig({ profile_id: profile.id });
      });
      profilesBox.append(btn);
    }
  }

  const retrieval = runtimeCfg.retrieval || {};
  const embeddingNode = get("runtime-embedding-model");
  if (embeddingNode) {
    const fullEmbedding = retrieval.embedding_model || "";
    embeddingNode.textContent = fullEmbedding ? shortModelName(fullEmbedding) : "—";
    embeddingNode.title = fullEmbedding;
  }

  const toggle = get("runtime-reranker-toggle");
  if (toggle) {
    toggle.checked = Boolean(retrieval.reranker_enabled);
    toggle.disabled = runtimeBusy;
  }

  const presetsBox = get("runtime-reranker-presets");
  if (presetsBox) {
    presetsBox.replaceChildren();
    for (const preset of retrieval.reranker_presets || []) {
      const btn = element("button", "", "runtime-preset-btn");
      btn.type = "button";
      btn.dataset.rerankerModel = preset.id || "";
      const isActive = preset.id === retrieval.reranker_model;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
      btn.disabled = runtimeBusy;
      btn.append(element("span", preset.label || shortModelName(preset.id), "runtime-preset-label"));
      if (isActive) {
        btn.append(element("span", "当前", "pill-badge pill-badge-accent"));
      }
      btn.addEventListener("click", () => {
        if (runtimeBusy) return;
        void updateRuntimeConfig({ reranker_model: preset.id, reranker_enabled: true });
      });
      presetsBox.append(btn);
    }
  }

  const topNInput = get("runtime-reranker-top-n");
  if (topNInput) {
    topNInput.value = retrieval.reranker_top_n != null ? String(retrieval.reranker_top_n) : "";
    topNInput.disabled = runtimeBusy;
  }

  const applyTopN = get("runtime-apply-top-n");
  if (applyTopN) applyTopN.disabled = runtimeBusy;
  const probeBtn = get("runtime-probe-btn");
  if (probeBtn) probeBtn.disabled = runtimeBusy;

  if (runtimeCfg.health) {
    showModelHealth(runtimeCfg.health);
  }
}

export async function loadRuntimeConfig({ probe = false } = {}) {
  const gen = ++runtimeLoadGen;
  setRuntimePopoverStatus(probe ? "正在检测模型连接…" : "正在加载配置…");
  if (probe) setRuntimeControlsBusy(true);
  try {
    const path = probe ? "/model/runtime?probe=true" : "/model/runtime";
    const data = await request(path);
    if (gen !== runtimeLoadGen) return null;
    renderRuntimePopover(data);
    if (probe) {
      setRuntimePopoverStatus(
        data.health?.ready ? "连接正常 · 模型服务已就绪" : (data.health?.detail || "模型服务不可用"),
        !data.health?.ready,
      );
    } else {
      setRuntimePopoverStatus("");
    }
    return data;
  } catch (error) {
    if (gen === runtimeLoadGen) {
      setRuntimePopoverStatus(error.message || "无法读取模型配置", true);
    }
    return null;
  } finally {
    if (probe && gen === runtimeLoadGen && !runtimeBusy) {
      setRuntimeControlsBusy(false);
    }
  }
}

export async function updateRuntimeConfig(payload) {
  if (runtimeBusy) return null;
  runtimeBusy = true;
  setRuntimeControlsBusy(true);
  setRuntimePopoverStatus("正在应用配置…");
  try {
    const updated = await request("/model/runtime", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    runtimeBusy = false;
    renderRuntimePopover(updated);
    setRuntimePopoverStatus("配置已生效");
    return updated;
  } catch (error) {
    runtimeBusy = false;
    if (runtimeConfig) renderRuntimePopover(runtimeConfig);
    else setRuntimeControlsBusy(false);
    setRuntimePopoverStatus(error.message || "配置应用失败", true);
    return null;
  }
}

export function setRuntimePopoverOpen(open, { restoreFocus = false } = {}) {
  const popover = get("runtime-popover");
  const statusBtn = get("model-status");
  if (!popover || !statusBtn) return;
  popover.hidden = !open;
  statusBtn.setAttribute("aria-expanded", String(open));
  if (open) {
    void loadRuntimeConfig({ probe: false });
  } else if (restoreFocus) {
    statusBtn.focus();
  }
}

export function closeInlinePanels(entry) {
  for (const panel of entry.querySelectorAll(".paper-inline-panel")) {
    panel.remove();
  }
}

export function openRenamePanel(entry, paper, titleSpan, trigger) {
  const existing = entry.querySelector(".paper-rename-form");
  if (existing) {
    existing.remove();
    return;
  }
  closeInlinePanels(entry);
  const form = element("form", "", "paper-inline-panel paper-rename-form");
  const input = element("input", "", "search paper-rename-input");
  input.type = "text";
  input.maxLength = 300;
  input.required = true;
  input.value = paper.title;
  input.setAttribute("aria-label", "新的论文标题");
  const save = element("button", "保存", "button button-primary");
  save.type = "submit";
  const cancel = element("button", "取消", "link-button link-button-subtle");
  cancel.type = "button";

  const close = () => {
    form.remove();
    trigger.focus();
  };
  cancel.addEventListener("click", close);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const nextTitle = input.value.trim();
    if (!nextTitle || save.disabled) return;
    save.disabled = true;
    input.disabled = true;
    try {
      const updated = await request(`/papers/${encodeURIComponent(paper.paper_id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: nextTitle }),
      });
      paper.title = updated.title;
      if (getNotebookState()?.paperId === paper.paper_id) {
        get("notebook-title").textContent = updated.title;
      }
      if (sourcePaneState.paperId === paper.paper_id) {
        sourcePaneState.title = updated.title;
        get("source-pane-title").textContent = updated.title;
      }
      const topicSession = getTopicSession();
      if (topicSession?.picked) {
        topicSession.picked.delete(paper.paper_id);
      }
      if (topicSession?.papers) {
        const match = topicSession.papers.find((item) => item.paper_id === paper.paper_id);
        if (match) match.title = updated.title;
        if (getReadingPanel() === "topics") hooks.renderTopicPapers?.(topicSession);
      }
      uploadNote(`已重命名 · ${updated.title}`);
      renderPapers();
    } catch (error) {
      save.disabled = false;
      input.disabled = false;
      uploadNote(error.message, true);
    }
  });

  form.append(input, save, cancel);
  entry.append(form);
  input.focus();
  input.select?.();
}

export function handlePaperDeleted(paperId, paperTitle) {
  state.papers = state.papers.filter((item) => item.paper_id !== paperId);
  state.selected.delete(paperId);
  noteEditors.delete(paperId);
  state.activeImports.delete(paperId);
  state.selectAfterImport.delete(paperId);

  if (state.followUp?.paperIds.includes(paperId)) {
    hooks.setFollowUp?.(null);
  }
  if (getNotebookState()?.paperId === paperId) {
    setNotebookState(null);
    setReadingPanel(null);
  }
  if (sourcePaneState.paperId === paperId) {
    sourcePaneState.paperId = null;
    sourcePaneState.url = "";
    closeSourcePane({ restoreFocus: false });
  }
  const topicSession = getTopicSession();
  if (topicSession?.picked) {
    topicSession.picked.delete(paperId);
  }
  if (topicSession?.papers) {
    const before = topicSession.papers.length;
    topicSession.papers = topicSession.papers.filter((item) => item.paper_id !== paperId);
    if (topicSession.papers.length !== before && getReadingPanel() === "topics") {
      hooks.renderTopicPapers?.(topicSession);
    }
  }
  uploadNote(`已永久删除 · ${paperTitle}`);
  renderPapers();
}

export function openDeletePanel(entry, paper, trigger) {
  const existing = entry.querySelector(".paper-delete-confirm");
  if (existing) {
    existing.remove();
    return;
  }
  closeInlinePanels(entry);
  const panel = element("div", "", "paper-inline-panel paper-delete-confirm");
  panel.setAttribute("role", "group");
  panel.setAttribute("aria-label", `确认删除 ${paper.title}`);
  const notice = element("span", `确认永久删除「${paper.title}」及其索引？`, "paper-confirm-text");
  const confirmBtn = element("button", "确认删除", "button button-danger paper-delete-confirm-btn");
  confirmBtn.type = "button";
  const cancelBtn = element("button", "取消", "link-button link-button-subtle paper-delete-cancel-btn");
  cancelBtn.type = "button";

  const close = () => {
    panel.remove();
    trigger.focus();
  };
  cancelBtn.addEventListener("click", close);
  panel.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    }
  });
  confirmBtn.addEventListener("click", async () => {
    confirmBtn.disabled = true;
    cancelBtn.disabled = true;
    try {
      await request(`/papers/${encodeURIComponent(paper.paper_id)}`, { method: "DELETE" });
      handlePaperDeleted(paper.paper_id, paper.title);
    } catch (error) {
      confirmBtn.disabled = false;
      cancelBtn.disabled = false;
      uploadNote(error.message, true);
    }
  });

  panel.append(notice, confirmBtn, cancelBtn);
  entry.append(panel);
  confirmBtn.focus();
}

export function uploadNote(text, isError = false) {
  const node = get("upload-note");
  node.hidden = false;
  node.textContent = text;
  node.classList.toggle("error", isError);
}

export function paperAction(paper, label, action, extraClass = "") {
  const button = element("button", label, extraClass ? `link-button ${extraClass}` : "link-button");
  button.type = "button";
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await request(`/papers/${encodeURIComponent(paper.paper_id)}/${action}`, { method: "POST" });
      if (action === "reindex") {
        state.activeImports.add(paper.paper_id);
        uploadNote(`已提交重建 · ${paper.title}`);
        await refreshImports();
      } else {
        uploadNote(`${action === "archive" ? "已归档" : "已恢复"} · ${paper.title}`);
        await refreshPapers();
      }
    } catch (error) {
      uploadNote(error.message, true);
    } finally {
      button.disabled = false;
    }
  });
  return button;
}

export function renderReindexBanner() {
  const banner = get("reindex-banner");
  if (!banner) return;
  const mismatched = state.papers.filter(
    (paper) => paper.status === "ready" && paper.needs_reindex,
  );
  banner.replaceChildren();
  if (!mismatched.length) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  const text = element(
    "span",
    `${mismatched.length} 篇论文的索引与当前向量模型不匹配，需重建索引。`,
    "reindex-banner-text",
  );
  const rebuildAll = element(
    "button",
    "全部重建",
    "link-button reindex-banner-action",
  );
  rebuildAll.type = "button";
  rebuildAll.addEventListener("click", async () => {
    rebuildAll.disabled = true;
    let submitted = 0;
    const problems = [];
    try {
      for (const paper of mismatched) {
        try {
          await request(
            `/papers/${encodeURIComponent(paper.paper_id)}/reindex`,
            { method: "POST" },
          );
          state.activeImports.add(paper.paper_id);
          submitted += 1;
        } catch (error) {
          problems.push(`${paper.title} · ${error.message}`);
        }
      }
      if (submitted) {
        uploadNote(
          problems.length
            ? `已提交 ${submitted} 篇重建，部分失败：${problems.join(" ")}`
            : `已提交 ${submitted} 篇论文重建索引。`,
          problems.length > 0,
        );
        await refreshImports();
      } else if (problems.length) {
        uploadNote(problems.join(" "), true);
      }
    } finally {
      rebuildAll.disabled = false;
    }
  });
  banner.append(text, rebuildAll);
}

export function renderPapers() {
  renderReindexBanner();
  const list = get("papers");
  const query = get("filter").value.trim().toLowerCase();
  const sortBy = get("paper-sort")?.value || "default";
  const visible = state.papers.filter(
    (paper) => paper.status !== "archived" || get("show-archived").checked,
  );
  const papers = visible.filter((paper) => matchesPaper(paper, query));
  if (sortBy === "recent") {
    papers.sort(
      (a, b) =>
        String(b.created_at || "").localeCompare(String(a.created_at || "")) ||
        String(b.paper_id || "").localeCompare(String(a.paper_id || "")),
    );
  } else if (sortBy === "year_desc") {
    papers.sort(
      (a, b) =>
        (b.year ?? -1) - (a.year ?? -1) ||
        String(b.created_at || "").localeCompare(String(a.created_at || "")) ||
        String(b.paper_id || "").localeCompare(String(a.paper_id || "")),
    );
  } else if (sortBy === "title_asc") {
    papers.sort((a, b) =>
      String(a.title || "").localeCompare(String(b.title || ""), "en", { sensitivity: "base" }),
    );
  }
  state.displayedPapers = papers;
  list.replaceChildren();
  if (state.listError) {
    list.append(element("p", state.listError, "feedback error"));
    const retry = element("button", "重新加载", "button");
    retry.type = "button";
    retry.addEventListener("click", refreshPapers);
    list.append(retry);
  } else if (!papers.length) {
    const message = visible.length ? "没有匹配的论文。" : "上传 PDF 或截图后可以开始提问。";
    list.append(element("p", message, "feedback"));
  }
  for (const paper of papers) {
    const entry = element("article", "", "paper-card");
    entry.dataset.paperId = paper.paper_id;
    const label = element("label", "", "paper");
    const checkbox = element("input");
    const title = element("span", paper.title, "paper-title");
    title.title = paper.abstract ? `${paper.title}\n\n${paper.abstract}` : paper.title;
    checkbox.type = "checkbox";
    checkbox.disabled = paper.status !== "ready";
    checkbox.checked = state.selected.has(paper.paper_id);
    label.classList.toggle("checked", checkbox.checked);
    label.classList.toggle("disabled", checkbox.disabled);
    entry.classList.toggle("is-checked", checkbox.checked);
    entry.classList.toggle("is-disabled", checkbox.disabled);
    if (checkbox.disabled) {
      title.append(element("small", paper.status === "archived" ? "已归档" : "索引不可用"));
    } else if (paper.status === "ready" && paper.needs_reindex) {
      const badge = element("small", "需重建索引", "paper-reindex-badge");
      badge.title = `索引模型：${paper.embedding_model || "旧版索引"}，当前模型：${paper.active_embedding_model || "已变更"}`;
      title.append(badge);
    }
    checkbox.addEventListener("change", () => {
      if (checkbox.checked && state.selected.size >= selectionLimit) {
        checkbox.checked = false;
        const scopeNode = get("scope");
        scopeNode.textContent = `每次最多选择 ${selectionLimit} 篇论文`;
        scopeNode.classList.add("is-warning");
        return;
      }
      if (checkbox.checked) state.selected.add(paper.paper_id);
      else state.selected.delete(paper.paper_id);
      label.classList.toggle("checked", checkbox.checked);
      entry.classList.toggle("is-checked", checkbox.checked);
      hooks.syncSelection?.();
    });
    label.append(checkbox, title);
    entry.append(label);

    if (paper.year || paper.page_count || paper.authors || paper.abstract) {
      const metaRow = element("div", "", "paper-meta-row");
      if (paper.year) {
        metaRow.append(element("span", String(paper.year), "paper-meta-pill"));
      }
      if (paper.page_count) {
        metaRow.append(element("span", `${paper.page_count} 页`, "paper-meta-pill"));
      }
      if (paper.authors) {
        const authorsPill = element("span", paper.authors, "paper-meta-pill paper-meta-authors");
        authorsPill.title = paper.authors;
        metaRow.append(authorsPill);
      }
      let abstractPreview = null;
      if (paper.abstract) {
        const abstractToggle = element("button", "摘要", "paper-abstract-toggle");
        abstractToggle.type = "button";
        abstractToggle.setAttribute("aria-expanded", "false");
        abstractPreview = element("p", paper.abstract, "paper-abstract-preview");
        abstractPreview.hidden = true;
        abstractToggle.addEventListener("click", () => {
          const nextHidden = !abstractPreview.hidden;
          abstractPreview.hidden = nextHidden;
          abstractToggle.setAttribute("aria-expanded", String(!nextHidden));
        });
        metaRow.append(abstractToggle);
      }
      entry.append(metaRow);
      if (abstractPreview) entry.append(abstractPreview);
    }

    const actions = element("div", "", "paper-actions");
    const pdfLink = paperPdfLink(
      paper.paper_id,
      "",
      paper.reading_page || 1,
      null,
      { split: true, paperTitle: paper.title },
    );
    pdfLink.id = `paper-source-${paper.paper_id}`;
    syncPaperPdfLink(pdfLink, paper);
    actions.append(pdfLink);

    const notebook = element("button", "笔记", "link-button");
    notebook.type = "button";
    notebook.setAttribute("aria-label", `查看笔记 · ${paper.title}`);
    notebook.addEventListener("click", () => showNotebook(paper.paper_id, paper.title, notebook));
    actions.append(notebook);

    const refreshMetaBtn = element(
      "button",
      "刷新元数据",
      "link-button paper-secondary-action paper-refresh-meta-trigger",
    );
    refreshMetaBtn.type = "button";
    refreshMetaBtn.setAttribute("aria-label", `刷新元数据 · ${paper.title}`);
    refreshMetaBtn.addEventListener("click", async () => {
      if (refreshMetaBtn.disabled) return;
      refreshMetaBtn.disabled = true;
      try {
        const updated = await request(
          `/papers/${encodeURIComponent(paper.paper_id)}/refresh-metadata`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ update_title: true }),
          },
        );
        paper.title = updated.title;
        paper.authors = updated.authors ?? "";
        paper.year = updated.year ?? null;
        paper.page_count = updated.page_count ?? null;
        paper.abstract = updated.abstract ?? "";
        if (getNotebookState()?.paperId === paper.paper_id) {
          const nbTitle = get("notebook-title");
          if (nbTitle) nbTitle.textContent = updated.title;
        }
        if (sourcePaneState.paperId === paper.paper_id) {
          sourcePaneState.title = updated.title;
          const spTitle = get("source-pane-title");
          if (spTitle) spTitle.textContent = updated.title;
        }
        const topicSession = getTopicSession();
        if (topicSession?.papers) {
          const match = topicSession.papers.find((item) => item.paper_id === paper.paper_id);
          if (match) {
            match.title = updated.title;
            match.authors = updated.authors ?? "";
            match.year = updated.year ?? null;
            match.page_count = updated.page_count ?? null;
            match.abstract = updated.abstract ?? "";
          }
          if (getReadingPanel() === "topics") hooks.renderTopicPapers?.(topicSession);
        }
        uploadNote(`已刷新元数据 · ${updated.title}`);
        renderPapers();
      } catch (error) {
        refreshMetaBtn.disabled = false;
        uploadNote(error.message, true);
      }
    });
    actions.append(refreshMetaBtn);

    const renameBtn = element("button", "重命名", "link-button paper-secondary-action paper-rename-trigger");
    renameBtn.type = "button";
    renameBtn.setAttribute("aria-label", `重命名 · ${paper.title}`);
    renameBtn.addEventListener("click", () => openRenamePanel(entry, paper, title, renameBtn));
    actions.append(renameBtn);

    if (paper.status === "archived") {
      actions.append(paperAction(paper, "恢复", "restore"));
    } else {
      const needsReindex = paper.status === "ready" && Boolean(paper.needs_reindex);
      actions.append(
        paperAction(
          paper,
          "重建索引",
          "reindex",
          needsReindex ? "paper-reindex-needed" : "paper-secondary-action",
        ),
        paperAction(paper, "归档", "archive", "paper-secondary-action"),
      );
    }

    const deleteBtn = element("button", "删除", "link-button link-button-danger paper-delete-trigger");
    deleteBtn.type = "button";
    deleteBtn.setAttribute("aria-label", `删除 · ${paper.title}`);
    deleteBtn.addEventListener("click", () => openDeletePanel(entry, paper, deleteBtn));
    actions.append(deleteBtn);

    entry.append(actions);
    list.append(entry);
  }
  hooks.syncSelection?.();
  const topicSession = getTopicSession();
  if (topicSession?.papers && getReadingPanel() === "topics") {
    hooks.syncTopicScope?.(topicSession);
    if (get("topic-picker").open) hooks.renderTopicPicker?.(topicSession);
  }
}

export async function refreshPapers() {
  try {
    state.papers = await request("/papers?include_archived=true");
    state.listError = "";
    const ready = state.papers.filter((paper) => paper.status === "ready");
    const ids = new Set(ready.map((paper) => paper.paper_id));
    state.selected = new Set([...state.selected].filter((id) => ids.has(id)));
    if (!state.loaded && ready.length === 1) state.selected.add(ready[0].paper_id);
    state.loaded = true;
  } catch (error) {
    state.listError = `论文库加载失败。${error.message}`;
  }
  renderPapers();
}

export async function refreshImports() {
  const refresh = ++importRefresh;
  clearTimeout(importTimer);
  const list = get("import-jobs");
  try {
    const jobs = await request("/paper-imports");
    if (refresh !== importRefresh) return;
    const labels = { queued: "等待导入", indexing: "正在构建索引", failed: "导入失败" };
    const rebuildLabels = { queued: "等待重建", indexing: "正在重建索引", failed: "重建索引失败" };
    list.replaceChildren();
    const visible = jobs.filter((job) => job.status !== "ready");
    list.hidden = !visible.length;
    for (const job of visible) {
      const row = element("div", "", "import-job");
      const status = (job.kind === "rebuild" ? rebuildLabels : labels)[job.status];
      row.append(element("p", `${job.filename} · ${status}`, "feedback"));
      if (job.status === "failed") {
        row.append(element("p", job.error, "feedback error"));
        const retry = element("button", job.kind === "rebuild" ? "重试重建" : "重试导入", "link-button");
        retry.type = "button";
        retry.addEventListener("click", async () => {
          retry.disabled = true;
          try {
            await request(`/paper-imports/${encodeURIComponent(job.paper_id)}/retry`, { method: "POST" });
            if (job.kind !== "rebuild") state.selectAfterImport.add(job.paper_id);
            await refreshImports();
          } catch (error) {
            retry.disabled = false;
            uploadNote(error.message, true);
          }
        });
        row.append(retry);
      }
      list.append(row);
    }
    const completed = jobs.filter((job) => job.status === "ready" && (
      state.activeImports.has(job.paper_id) || state.selectAfterImport.has(job.paper_id)
    ));
    state.activeImports = new Set(
      jobs.filter((job) => job.status === "queued" || job.status === "indexing").map((job) => job.paper_id),
    );
    for (const job of completed) {
      if (state.selectAfterImport.delete(job.paper_id) && state.selected.size < selectionLimit) {
        state.selected.add(job.paper_id);
      }
    }
    if (completed.length) await refreshPapers();
  } catch (error) {
    if (refresh !== importRefresh) return;
    list.hidden = false;
    const retry = element("button", "重新加载导入任务", "link-button");
    retry.type = "button";
    retry.addEventListener("click", refreshImports);
    list.replaceChildren(element("p", error.message, "feedback error"), retry);
  }
  if (refresh === importRefresh && state.activeImports.size) {
    importTimer = setTimeout(refreshImports, 1500);
  }
}

export async function upload(files) {
  if (!files.length || state.uploading) return;
  state.uploading = true;
  get("upload").disabled = true;
  const problems = [];
  let submitted = 0;
  try {
    for (const [index, file] of files.entries()) {
      uploadNote(`正在上传 ${index + 1}/${files.length} · ${file.name}`);
      const form = new FormData();
      form.append("file", file);
      try {
        const job = await request("/paper-imports", { method: "POST", body: form });
        state.selectAfterImport.add(job.paper_id);
        submitted += 1;
      } catch (error) {
        problems.push(`${file.name} · ${error.message}`);
      }
    }
    if (submitted && get("filter").value) {
      get("filter").value = "";
      renderPapers();
    }
    const summary = submitted ? `已提交 ${submitted} 个文件。` : "";
    uploadNote([summary, ...problems].filter(Boolean).join(" "), problems.length > 0);
    await refreshImports();
  } finally {
    state.uploading = false;
    get("upload").disabled = false;
  }
}

export function showLibrary(open) {
  get("library").classList.toggle("open", open);
  get("toggle-library").setAttribute("aria-expanded", String(open));
}

registerHooks({
  showLibrary,
  renderPapers,
});

export function initLibraryListeners() {
  get("retry-model-health")?.addEventListener("click", () => {
    void refreshModel();
  });

  get("model-status")?.addEventListener("click", () => {
    const popover = get("runtime-popover");
    if (!popover) return;
    setRuntimePopoverOpen(popover.hidden);
  });

  get("runtime-popover-close")?.addEventListener("click", () => {
    setRuntimePopoverOpen(false, { restoreFocus: true });
  });

  get("runtime-reranker-toggle")?.addEventListener("change", (event) => {
    const checked = Boolean(event.currentTarget?.checked);
    void updateRuntimeConfig({ reranker_enabled: checked });
  });

  const submitTopN = () => {
    const input = get("runtime-reranker-top-n");
    if (!input) return;
    const raw = Number(input.value);
    if (!Number.isInteger(raw) || raw < 1 || raw > 200) {
      setRuntimePopoverStatus("精排 Top-N 需为 1 到 200 的整数", true);
      input.focus();
      return;
    }
    void updateRuntimeConfig({ reranker_top_n: raw });
  };

  get("runtime-apply-top-n")?.addEventListener("click", submitTopN);
  get("runtime-reranker-top-n")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      submitTopN();
    }
  });

  get("runtime-probe-btn")?.addEventListener("click", () => {
    if (runtimeBusy) return;
    void loadRuntimeConfig({ probe: true });
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const popover = get("runtime-popover");
    if (popover && !popover.hidden) {
      event.preventDefault();
      setRuntimePopoverOpen(false, { restoreFocus: true });
    }
  });

  document.addEventListener("click", (event) => {
    const popover = get("runtime-popover");
    const statusBtn = get("model-status");
    if (!popover || popover.hidden || !statusBtn) return;
    if (event.target && event.target.isConnected === false) return;
    if (!popover.contains(event.target) && !statusBtn.contains(event.target)) {
      setRuntimePopoverOpen(false);
    }
  });

  compact.addEventListener("change", (event) => {
    if (event.matches) showLibrary(false);
  });

  get("toggle-library").addEventListener("click", () => {
    showLibrary(!get("library").classList.contains("open"));
  });

  get("filter").addEventListener("input", renderPapers);
  get("show-archived").addEventListener("change", renderPapers);
  get("paper-sort")?.addEventListener("change", renderPapers);

  get("select").addEventListener("click", () => {
    for (const paper of state.displayedPapers) {
      if (state.selected.size >= selectionLimit) break;
      if (paper.status === "ready") state.selected.add(paper.paper_id);
    }
    renderPapers();
  });

  get("clear").addEventListener("click", () => {
    state.selected.clear();
    renderPapers();
  });

  get("upload").addEventListener("click", () => get("paper-files").click());

  get("paper-files").addEventListener("change", (event) => {
    const files = [...event.target.files];
    event.target.value = "";
    void upload(files);
  });

  const drop = get("upload");
  drop.addEventListener("dragover", (event) => {
    event.preventDefault();
    drop.classList.toggle("drag", !state.uploading);
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("drag");
    void upload([...event.dataTransfer.files]);
  });
}
