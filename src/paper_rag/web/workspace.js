const get = (id) => document.getElementById(id);
const selectionLimit = 8;
const SVG_NS = "http://www.w3.org/2000/svg";
const state = {
  papers: [], displayedPapers: [], selected: new Set(), loaded: false,
  listError: "", uploading: false, asking: false,
  followUp: null, askTopic: null,
  activeImports: new Set(), selectAfterImport: new Set(),
};
let importTimer;
let importRefresh = 0;
let readingRequest = 0;
let readingBefore = null;
let readingQuery = "";
let readingPanel = null;
let notebookState = null;
let topicSession = null;
let topicListRequest = 0;
let askAbortController = null;
let sourcePaneState = {
  open: false, paperId: null, title: "", page: null,
  url: "", isTable: false, opener: null, savingPage: false,
};
const noteEditors = new Map();
const topicEditors = new Map();
const liveHistoryIds = new Set();
const historyDate = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function setSvgPaths(svg, specs) {
  if (!svg) return;
  const nodes = specs.map((spec) => {
    const node = document.createElementNS(SVG_NS, spec.tag || "path");
    for (const [key, val] of Object.entries(spec)) {
      if (key !== "tag") node.setAttribute(key, val);
    }
    return node;
  });
  svg.replaceChildren(...nodes);
}

function paperPdfLink(paperId, label, page, locationUrl, options = {}) {
  const link = element("a", label);
  const resolvedPage = page ? Number(page) : null;
  link.href = locationUrl || `/papers/${encodeURIComponent(paperId)}/pdf`;
  if (resolvedPage && !locationUrl) link.hash = `page=${encodeURIComponent(resolvedPage)}`;
  link.target = "_blank";
  link.rel = "noopener";
  if (options.split) {
    link.dataset.splitSource = "1";
    link.dataset.paperId = paperId || "";
    if (resolvedPage) link.dataset.page = String(resolvedPage);
    if (locationUrl) link.dataset.locationUrl = locationUrl;
    if (options.paperTitle) link.dataset.paperTitle = options.paperTitle;
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) {
        return;
      }
      event.preventDefault();
      const title = options.paperTitle
        || state.papers.find((item) => item.paper_id === paperId)?.title
        || "原文对照";
      openSourcePane({
        paperId,
        title,
        page: resolvedPage,
        locationUrl: locationUrl || null,
        opener: link,
      });
    });
  }
  return link;
}

function syncPaperPdfLink(link, paper) {
  const page = paper.reading_page;
  const label = page ? `继续读第 ${page} 页` : "打开原文";
  link.textContent = `${label} ↗`;
  link.setAttribute("aria-label", `${label}：${paper.title}`);
  link.hash = page ? `page=${page}` : "";
  link.classList.toggle("paper-reading-badge", Boolean(page));
}

function syncLibraryReadingPage(paperId, page) {
  const paper = state.papers.find((item) => item.paper_id === paperId);
  if (!paper) return;
  paper.reading_page = page;
  const link = get(`paper-source-${paperId}`);
  if (link) syncPaperPdfLink(link, paper);
}

function openSourcePane({ paperId, title, page, locationUrl, opener = null }) {
  const safePaperId = paperId || "";
  const resolvedPage = page && Number.isFinite(Number(page)) ? Number(page) : null;
  const targetUrl = locationUrl || (resolvedPage
    ? `/papers/${encodeURIComponent(safePaperId)}/pdf#page=${encodeURIComponent(resolvedPage)}`
    : `/papers/${encodeURIComponent(safePaperId)}/pdf`);

  sourcePaneState = {
    open: true,
    paperId: safePaperId,
    title: title || "原文对照",
    page: resolvedPage,
    url: targetUrl,
    isTable: Boolean(locationUrl),
    opener,
    savingPage: false,
  };

  get("source-pane-title").textContent = sourcePaneState.title;
  const pageBadge = get("source-pane-page");
  if (resolvedPage) {
    pageBadge.textContent = `第 ${resolvedPage} 页`;
    pageBadge.hidden = false;
  } else {
    pageBadge.textContent = "";
    pageBadge.hidden = true;
  }

  const kindBadge = get("source-pane-kind");
  if (locationUrl) {
    kindBadge.textContent = "表格行定位";
    kindBadge.hidden = false;
  } else {
    kindBadge.textContent = "";
    kindBadge.hidden = true;
  }

  const setReadingBtn = get("split-set-reading-page");
  setReadingBtn.hidden = !(safePaperId && resolvedPage);
  setReadingBtn.disabled = false;

  const feedback = get("split-reading-feedback");
  feedback.textContent = "";
  feedback.classList.remove("error");
  feedback.hidden = true;

  get("split-open-tab").href = targetUrl;

  const frame = get("source-frame");
  const prevSrc = frame.getAttribute("src") || "";
  if (prevSrc && prevSrc.split("#")[0] === targetUrl.split("#")[0] && targetUrl.includes("#")) {
    frame.src = "about:blank";
  }
  frame.src = targetUrl;

  get("source-pane").hidden = false;
  get("workspace-layout").classList.add("has-source-pane");

  const toggle = get("toggle-source-pane");
  if (toggle) {
    toggle.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    toggle.classList.add("is-active");
    toggle.textContent = "收起对照";
  }
}

function closeSourcePane({ restoreFocus = true } = {}) {
  sourcePaneState.open = false;
  const frame = get("source-frame");
  if (frame) {
    frame.src = "about:blank";
    if (typeof frame.cloneNode === "function" && typeof frame.replaceWith === "function") {
      // Force Chromium/Electron PDF MimeHandlerViewGuest to detach immediately on hide.
      const blankFrame = frame.cloneNode(false);
      blankFrame.removeAttribute("src");
      frame.replaceWith(blankFrame);
    }
  }
  get("source-pane").hidden = true;
  get("workspace-layout").classList.remove("has-source-pane");

  const toggle = get("toggle-source-pane");
  if (toggle) {
    toggle.hidden = !sourcePaneState.url;
    toggle.setAttribute("aria-expanded", "false");
    toggle.classList.remove("is-active");
    toggle.textContent = "对照分屏";
  }

  if (restoreFocus) {
    const { opener } = sourcePaneState;
    const target = opener?.isConnected && opener.getClientRects?.().length
      ? opener
      : get("question");
    target?.focus();
  }
}

function formatRetryAfterMessage(retryAfter) {
  const raw = retryAfter == null ? "" : String(retryAfter).trim();
  if (!raw) return "模型服务达到请求限额，请稍后重试。";
  const now = Date.now();
  const retryAt = /^\d{1,10}$/.test(raw)
    ? now + Number(raw) * 1000
    : Date.parse(raw);
  if (retryAt > now) {
    const time = new Date(retryAt).toLocaleString("zh-CN", {
      month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit",
      second: "2-digit", hour12: false,
    });
    return `模型服务达到请求限额，${time} 后可重试。`;
  }
  return "模型服务达到请求限额，请稍后重试。";
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 429) {
      const retryAfter = response.headers.get("Retry-After");
      const message = formatRetryAfterMessage(retryAfter);
      if (retryAfter) {
        throw Object.assign(new Error(message), { status: 429 });
      }
    }
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).filter(Boolean).join("，")
      : typeof detail === "string" ? detail : "";
    throw Object.assign(new Error(message || `请求失败（${response.status}）`), { status: response.status });
  }
  if (data === null) throw new Error("服务返回了无法读取的数据");
  return data;
}

function shortModelName(name) {
  return String(name || "").split(/[\\/]/).filter(Boolean).at(-1) || String(name || "");
}

function describeModel(model) {
  const name = shortModelName(model.name);
  const connection = model.connection === "loopback" ? "本机连接" : "远程连接";
  return `${connection} · ${name}`;
}

function showModel(model) {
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

function showModelHealth(health) {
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

async function refreshModel() {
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

function syncSendControl(count, scopeChanged) {
  const send = get("send");
  const label = get("send-label");
  const icon = get("send-icon");
  if (state.asking) {
    send.type = "button";
    send.disabled = false;
    send.classList.add("is-stop");
    send.setAttribute("aria-label", "停止生成");
    if (label) label.textContent = "停止";
    setSvgPaths(icon, [
      { tag: "rect", x: "6", y: "6", width: "12", height: "12", rx: "2" },
    ]);
    return;
  }
  send.type = "submit";
  send.disabled = count === 0 || scopeChanged || !get("question").value.trim();
  send.classList.remove("is-stop");
  send.removeAttribute("aria-label");
  if (label) label.textContent = "发送";
  setSvgPaths(icon, [
    { d: "M12 19V5" },
    { d: "m5 12 7-7 7 7" },
  ]);
}

function syncSelection() {
  const count = state.selected.size;
  const displayedCount = state.displayedPapers.filter(
    (paper) => state.selected.has(paper.paper_id),
  ).length;
  const hidden = count - displayedCount;
  get("count").value = hidden ? `已选 ${count} 篇（${hidden} 篇未显示）` : `已选 ${count} 篇`;
  const totalNode = get("library-total");
  if (totalNode) {
    const activeCount = state.papers.filter((paper) => paper.status !== "archived").length;
    totalNode.textContent = `${activeCount} 篇`;
  }
  const followUp = state.followUp;
  const scopeChanged = followUp && (followUp.paperIds.length !== count ||
    followUp.paperIds.some((id) => !state.selected.has(id)));
  const scopeNode = get("scope");
  scopeNode.textContent = scopeChanged
    ? "请恢复原论文范围或取消追问"
    : count ? `检索范围 · ${count} 篇论文` : "请先勾选论文";
  scopeNode.classList.toggle("has-scope", count > 0 && !scopeChanged);
  scopeNode.classList.toggle("is-warning", Boolean(scopeChanged));
  get("select").textContent = get("filter").value.trim() ? "选择筛选结果" : "批量选择";
  get("select").disabled = count >= selectionLimit || !state.displayedPapers.some(
    (paper) => paper.status === "ready" && !state.selected.has(paper.paper_id),
  );
  get("clear").disabled = count === 0;
  syncSendControl(count, Boolean(scopeChanged));
  get("toggle-library").textContent = count ? `论文库 · ${count}` : "论文库";
}

function matchesPaperTitle(title, query) {
  const lowerTitle = title.toLowerCase();
  if (lowerTitle.includes(query)) return true;
  if (!/^[a-z]{2,}$/.test(query)) return false;
  const words = lowerTitle.match(/[\p{L}\p{N}]+/gu) || [];
  return words.map((word) => word[0]).join("").includes(query);
}

function closeInlinePanels(entry) {
  for (const panel of entry.querySelectorAll(".paper-inline-panel")) {
    panel.remove();
  }
}

function openRenamePanel(entry, paper, titleSpan, trigger) {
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
      if (notebookState?.paperId === paper.paper_id) {
        get("notebook-title").textContent = updated.title;
      }
      if (sourcePaneState.paperId === paper.paper_id) {
        sourcePaneState.title = updated.title;
        get("source-pane-title").textContent = updated.title;
      }
      if (topicSession?.picked) {
    topicSession.picked.delete(paperId);
  }
  if (topicSession?.papers) {
        const match = topicSession.papers.find((item) => item.paper_id === paper.paper_id);
        if (match) match.title = updated.title;
        if (readingPanel === "topics") renderTopicPapers(topicSession);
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

function handlePaperDeleted(paperId, paperTitle) {
  state.papers = state.papers.filter((item) => item.paper_id !== paperId);
  state.selected.delete(paperId);
  noteEditors.delete(paperId);
  state.activeImports.delete(paperId);
  state.selectAfterImport.delete(paperId);

  if (state.followUp?.paperIds.includes(paperId)) {
    setFollowUp(null);
  }
  if (notebookState?.paperId === paperId) {
    notebookState = null;
    setReadingPanel(null);
  }
  if (sourcePaneState.paperId === paperId) {
    sourcePaneState.paperId = null;
    sourcePaneState.url = "";
    closeSourcePane({ restoreFocus: false });
  }
  if (topicSession?.picked) {
    topicSession.picked.delete(paperId);
  }
  if (topicSession?.papers) {
    const before = topicSession.papers.length;
    topicSession.papers = topicSession.papers.filter((item) => item.paper_id !== paperId);
    if (topicSession.papers.length !== before && readingPanel === "topics") {
      renderTopicPapers(topicSession);
    }
  }
  uploadNote(`已永久删除 · ${paperTitle}`);
  renderPapers();
}

function openDeletePanel(entry, paper, trigger) {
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

function renderPapers() {
  const list = get("papers");
  const query = get("filter").value.trim().toLowerCase();
  const visible = state.papers.filter(
    (paper) => paper.status !== "archived" || get("show-archived").checked,
  );
  const papers = visible.filter((paper) => matchesPaperTitle(paper.title, query));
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
    checkbox.type = "checkbox";
    checkbox.disabled = paper.status !== "ready";
    checkbox.checked = state.selected.has(paper.paper_id);
    label.classList.toggle("checked", checkbox.checked);
    label.classList.toggle("disabled", checkbox.disabled);
    entry.classList.toggle("is-checked", checkbox.checked);
    entry.classList.toggle("is-disabled", checkbox.disabled);
    if (checkbox.disabled) {
      title.append(element("small", paper.status === "archived" ? "已归档" : "索引不可用"));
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
      syncSelection();
    });
    label.append(checkbox, title);
    entry.append(label);

    const actions = element("div", "", "paper-actions");
    const pdfLink = paperPdfLink(paper.paper_id, "");
    pdfLink.id = `paper-source-${paper.paper_id}`;
    syncPaperPdfLink(pdfLink, paper);
    actions.append(pdfLink);

    const notebook = element("button", "笔记", "link-button");
    notebook.type = "button";
    notebook.setAttribute("aria-label", `查看笔记 · ${paper.title}`);
    notebook.addEventListener("click", () => showNotebook(paper.paper_id, paper.title, notebook));
    actions.append(notebook);

    const renameBtn = element("button", "重命名", "link-button paper-secondary-action paper-rename-trigger");
    renameBtn.type = "button";
    renameBtn.setAttribute("aria-label", `重命名 · ${paper.title}`);
    renameBtn.addEventListener("click", () => openRenamePanel(entry, paper, title, renameBtn));
    actions.append(renameBtn);

    if (paper.status === "archived") {
      actions.append(paperAction(paper, "恢复", "restore"));
    } else {
      actions.append(
        paperAction(paper, "重建索引", "reindex", "paper-secondary-action"),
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
  syncSelection();
  if (topicSession?.papers && readingPanel === "topics") {
    syncTopicScope(topicSession);
    if (get("topic-picker").open) renderTopicPicker(topicSession);
  }
}

async function refreshPapers() {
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

function uploadNote(text, isError = false) {
  const node = get("upload-note");
  node.hidden = false;
  node.textContent = text;
  node.classList.toggle("error", isError);
}

function paperAction(paper, label, action, extraClass = "") {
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

async function refreshImports() {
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

async function upload(files) {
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

function scrollTo(node) {
  const thread = get("thread");
  thread.scrollTop += node.getBoundingClientRect().top - thread.getBoundingClientRect().top - 12;
}

function messageCard(speaker, text, className) {
  const item = element("article", "", `message ${className}`);
  const body = element("div", text, "message-body");
  item.append(element("h3", speaker), body);
  return { item, body };
}

function message(speaker, text, className) {
  get("welcome").hidden = true;
  const { item, body } = messageCard(speaker, text, className);
  get("messages").append(item);
  scrollTo(item);
  return { item, body };
}

function renderStreamStage(body, stageName, seenStages) {
  if (stageName && seenStages[seenStages.length - 1] !== stageName) {
    seenStages.push(stageName);
  }
  const container = element("div", "", "stream-stages");
  container.setAttribute("role", "status");
  for (const [index, name] of seenStages.entries()) {
    const isActive = index === seenStages.length - 1;
    const pill = element("span", "", `stage-pill ${isActive ? "is-active" : "is-done"}`);
    const dot = element("span", "", "stage-dot");
    dot.setAttribute("aria-hidden", "true");
    pill.append(dot, name);
    container.append(pill);
  }
  body.replaceChildren(container);
}

function bookmarkControl(historyId, evidenceId) {
  const controls = element("div", "", "bookmark-control");
  const save = element("button", "收藏引用", "link-button");
  save.type = "button";
  const status = element("span", "", "feedback");
  status.setAttribute("role", "status");
  const open = element("button", "查看笔记", "link-button");
  open.type = "button";
  open.hidden = true;
  save.addEventListener("click", async () => {
    save.disabled = true;
    save.textContent = "正在收藏…";
    status.textContent = "";
    try {
      const result = await request(
        `/reading-history/${historyId}/bookmarks/${encodeURIComponent(evidenceId)}`,
        { method: "POST" },
      );
      open.onclick = () => showNotebook(result.citation.paper_id, result.citation.paper_title, open);
      open.hidden = false;
      status.textContent = "已收藏";
      status.classList.remove("error");
    } catch (error) {
      status.textContent = `收藏失败。${error.message}`;
      status.classList.add("error");
    } finally {
      save.disabled = false;
      save.textContent = "收藏引用";
    }
  });
  controls.append(save, status, open);
  return controls;
}

function showCitations(item, citations, historyId) {
  const references = new Map();
  if (!citations.length) return references;
  const list = element("div", "", "source-list");
  for (const [index, citation] of citations.entries()) {
    const details = element("details", "", "source");
    const id = citation.evidence_id || `E${index + 1}`;
    const page = citation.page_number || String(citation.page || "").match(/\d+/)?.[0];
    const title = citation.paper_title || "引用论文";
    const isTable = citation.kind === "table";
    const locationUrl = isTable ? citation.location_url : null;
    const location = page ? `${title} · 第 ${page} 页` : title;
    const label = [location, isTable && "表格行", citation.ocr && "OCR 转录"].filter(Boolean).join(" · ");
    details.append(
      element("summary", `[${id}] ${label}`),
      element("p", citation.text || "", isTable ? "table-row" : ""),
    );
    if (citation.paper_id) {
      const pdfLabel = page ? `第 ${page} 页` : "打开原文";
      const actions = element("div", "", "source-actions");
      if (locationUrl) {
        actions.append(paperPdfLink(
          citation.paper_id, "定位表格行", page, locationUrl,
          { split: true, paperTitle: title },
        ));
      }
      actions.append(paperPdfLink(
        citation.paper_id, pdfLabel, page, null,
        { split: true, paperTitle: title },
      ));
      if (historyId) actions.append(bookmarkControl(historyId, id));
      details.append(actions);
    }
    references.set(id, {
      details, label, page, paperId: citation.paper_id,
      paperTitle: title, isTable, locationUrl,
    });
    list.append(details);
  }
  item.append(list);
  return references;
}

function showAnswer(item, body, result, historyId) {
  const hasClaims = result.answerable && result.claims?.length;
  const references = showCitations(item, result.citations || [], hasClaims ? null : historyId);
  body.replaceChildren();
  if (hasClaims) {
    for (const claim of result.claims) {
      const section = element("div", "", "answer-claim");
      section.append(element("p", claim.text));
      for (const { evidence_id, quote, precise } of claim.citations) {
        const source = references.get(evidence_id);
        const evidence = element("figure", "", "claim-evidence");
        const caption = element("figcaption", "", "claim-source");
        caption.append(referenceButton(evidence_id, source?.details));
        if (source?.paperId) {
          const sourceLink = paperPdfLink(
            source.paperId,
            source.locationUrl ? `${source.label} · 定位表格行` : source.label,
            source.page,
            source.locationUrl,
            { split: true, paperTitle: source.paperTitle },
          );
          if (source.locationUrl) sourceLink.setAttribute("aria-label", `${source.label}，定位原文行`);
          caption.append(sourceLink);
        } else if (source) {
          caption.append(element("span", source.label));
        }
        const excerpt = element("blockquote", "", source?.isTable ? "claim-quote table-row" : "claim-quote");
        if (precise === false) {
          const details = element("details");
          details.append(element("summary", "查看原文段落"), element("p", quote));
          excerpt.append(details);
        } else {
          excerpt.textContent = quote;
        }
        evidence.append(caption, excerpt);
        if (historyId && source?.paperId) evidence.append(bookmarkControl(historyId, evidence_id));
        section.append(evidence);
      }
      body.append(section);
    }
    return;
  }
  const missing = result.missing_papers?.map((paper) => paper.title).join("、");
  const answer = result.answerable === false
    ? result.comparison_note || (missing ? `以下论文缺少可用于对比的证据：${missing}。` : "已选论文中的证据不足，无法回答这个问题。")
    : result.answer || "服务未返回答案。";
  for (const part of answer.split(/(\[E\d+\])/g)) {
    const id = part.slice(1, -1);
    const details = references.get(id)?.details;
    body.append(part.startsWith("[") && details ? referenceButton(id, details) : part);
  }
}

function syncNoteEditor(editor, loadText = false) {
  const input = get("note-text");
  if (loadText) input.value = editor.draft;
  input.disabled = !editor.saved;
  const dirty = editor.draft !== editor.saved?.text;
  get("save-note").disabled = !editor.saved || !dirty || editor.saving;
  get("note-message").textContent = editor.saving ? "正在保存…" :
    editor.notice || (editor.saved ? (dirty ? "有未保存的改动。" : "") : "正在加载笔记…");
  get("note-version").hidden = editor.review === null;
  get("other-note").textContent = editor.review === "" ? "已保存版本为空。" : editor.review;
}

function applyNoteSnapshot(editor, note) {
  if (!editor.saved || editor.draft === editor.saved.text) {
    editor.draft = note.text;
    editor.review = null;
    editor.notice = "";
  } else if (editor.saved.version !== note.version && editor.draft !== note.text) {
    editor.review = note.text;
    editor.notice = "检测到另一处修改。对照版本后，再次保存会更新笔记。";
  } else if (editor.draft === note.text) {
    editor.review = null;
    editor.notice = "已保存";
  }
  editor.saved = note;
}

function bookmarkItem(bookmark, session = null) {
  const citation = bookmark.citation;
  const item = element("article", "", "bookmark-item");
  const header = element("header");
  const label = [`第 ${citation.page_number} 页`, citation.kind === "table" && "表格行",
    citation.ocr && "OCR 转录"].filter(Boolean).join(" · ");
  header.append(paperPdfLink(
    citation.paper_id,
    citation.location_url ? `定位表格行 · ${label}` : `对照原文 · ${label}`,
    citation.page_number,
    citation.location_url,
    { split: true, paperTitle: citation.paper_title },
  ));
  const question = element("details", "", "feedback");
  question.append(element("summary", "来源问题"), element("p", bookmark.question));
  item.append(header, element("blockquote", citation.text), question);
  if (session) {
    const remove = element("button", "取消收藏", "link-button");
    remove.type = "button";
    remove.setAttribute("aria-label", `取消收藏 · ${label}`);
    const status = element("p", "", "feedback error");
    status.setAttribute("role", "status");
    remove.addEventListener("click", async () => {
      remove.disabled = true;
      status.textContent = "";
      try {
        await request(`/papers/${encodeURIComponent(session.paperId)}/bookmarks/${bookmark.id}`, { method: "DELETE" });
        item.remove();
        if (notebookState === session && !get("bookmark-list").childElementCount && !session.before) {
          get("bookmark-message").textContent = "可从问答的引用旁收藏证据。";
        }
      } catch (error) {
        status.textContent = error.message;
        remove.disabled = false;
      }
    });
    header.append(remove);
    item.append(status);
  }
  return item;
}

async function loadNotebook(session, older = false) {
  if (session.loading) return;
  session.loading = true;
  const status = get("bookmark-message");
  const more = get("more-bookmarks");
  const retry = get("retry-notebook");
  more.disabled = true;
  retry.hidden = true;
  status.textContent = "正在加载收藏…";
  const params = older ? `?before=${session.before}` : "";
  const { position } = session.editor;
  const positionRevision = position.revision;
  try {
    const page = await request(`/papers/${encodeURIComponent(session.paperId)}/notebook${params}`);
    if (notebookState !== session) return;
    const bookmarks = get("bookmark-list");
    const items = page.bookmarks.map((bookmark) => bookmarkItem(bookmark, session));
    if (older) {
      bookmarks.append(...items);
    } else {
      bookmarks.replaceChildren(...items);
      if (page.note.version >= (session.editor.saved?.version || 0)) {
        applyNoteSnapshot(session.editor, page.note);
      }
      syncNoteEditor(session.editor, true);
      if (!position.saving && position.revision === positionRevision) {
        const saved = page.reading_page ?? null;
        if (position.draft === String(position.saved ?? "")) {
          position.draft = String(saved ?? "");
        }
        if (position.saved !== saved) position.notice = "";
        position.saved = saved;
        syncLibraryReadingPage(session.paperId, saved);
        syncReadingPosition(session, true);
      }
    }
    session.before = page.next_before;
    more.hidden = !session.before;
    status.textContent = items.length || older ? "" : "可从问答的引用旁收藏证据。";
  } catch (error) {
    if (notebookState !== session) return;
    status.textContent = `加载失败。${error.message}`;
    if (!session.editor.saved) get("note-message").textContent = "请重新加载这篇论文的笔记。";
    retry.hidden = false;
    retry.onclick = () => loadNotebook(session, older);
  } finally {
    session.loading = false;
    if (notebookState === session) more.disabled = false;
  }
}

function setReadingPanel(panel) {
  readingPanel = panel;
  get("room").classList.toggle("reading-mode", Boolean(panel));
  get("room-title").textContent = { notebook: "论文笔记", topics: "研究专题" }[panel] || "论文问答";
  get("close-notebook").hidden = !panel;
  get("close-notebook").textContent = panel === "notebook" && notebookState?.returnToTopic
    ? "返回专题" : "返回问答";
  get("notebook").hidden = panel !== "notebook";
  get("topics").hidden = panel !== "topics";
  get("toggle-topics").classList.toggle("is-active", panel === "topics");
  if (panel && compact.matches) showLibrary(false);
}

function showNotebook(paperId, title, opener, onReturn = null) {
  if (!noteEditors.has(paperId)) {
    noteEditors.set(paperId, {
      draft: "", saved: null, review: null, notice: "", saving: false,
      position: { draft: "", saved: undefined, notice: "", error: false, saving: false, revision: 0 },
    });
  }
  const session = {
    paperId, opener, returnToTopic: readingPanel === "topics", onReturn,
    editor: noteEditors.get(paperId), before: null, loading: false,
  };
  notebookState = session;
  setReadingPanel("notebook");
  get("notebook").scrollTop = 0;
  get("notebook-title").textContent = title;
  get("notebook-source").href = paperPdfLink(paperId, "").href;
  get("export-notebook").href = `/papers/${encodeURIComponent(paperId)}/notebook.md`;
  get("note-version").open = false;
  get("bookmark-list").replaceChildren();
  get("more-bookmarks").hidden = true;
  get("notebook-title").focus();
  syncNoteEditor(session.editor, true);
  syncReadingPosition(session, true);
  void loadNotebook(session);
}

function syncReadingPosition(session, replaceInput = false) {
  const { position } = session.editor;
  const input = get("reading-page");
  if (replaceInput) input.value = position.draft;
  input.disabled = position.saving || position.saved === undefined;
  const page = input.valueAsNumber;
  get("save-reading-page").disabled = input.disabled || !input.validity.valid ||
    !Number.isSafeInteger(page) || page === position.saved;
  const clear = get("clear-reading-page");
  clear.hidden = !position.saved;
  clear.disabled = position.saving;
  const resume = get("resume-reading");
  resume.hidden = !position.saved;
  resume.href = paperPdfLink(session.paperId, "", position.saved).href;
  resume.textContent = position.saved ? `继续读第 ${position.saved} 页 ↗` : "";
  const message = get("reading-position-message");
  message.textContent = position.notice;
  message.classList.toggle("error", position.error);
}

async function saveReadingPosition(session, pageNumber) {
  const { paperId, editor: { position } } = session;
  position.revision++;
  position.saving = true;
  position.notice = "正在保存…";
  position.error = false;
  syncReadingPosition(session);
  try {
    const result = await request(`/papers/${encodeURIComponent(paperId)}/reading-position`, {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page_number: pageNumber }),
    });
    position.saved = result.page_number;
    position.draft = String(position.saved ?? "");
    position.notice = position.saved ? `已保存第 ${position.saved} 页` : "已清除页码";
    syncLibraryReadingPage(paperId, position.saved);
  } catch (error) {
    position.notice = `保存失败。${error.message}`;
    position.error = true;
  } finally {
    position.saving = false;
    if (notebookState?.editor.position === position) syncReadingPosition(notebookState, true);
  }
}

get("reading-page").addEventListener("input", (event) => {
  if (!notebookState) return;
  const { position } = notebookState.editor;
  position.draft = event.target.value;
  position.notice = "";
  syncReadingPosition(notebookState);
});
get("reading-position-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!notebookState || get("save-reading-page").disabled) return;
  void saveReadingPosition(notebookState, get("reading-page").valueAsNumber);
});
get("clear-reading-page").addEventListener("click", () => {
  if (notebookState && !get("clear-reading-page").disabled) {
    void saveReadingPosition(notebookState, null);
  }
});

get("close-notebook").addEventListener("click", () => {
  const { opener, returnToTopic, onReturn } = notebookState || {};
  notebookState = null;
  if (readingPanel === "notebook" && returnToTopic) {
    setReadingPanel("topics");
    onReturn?.();
    (opener?.isConnected && opener.getClientRects().length ? opener : get("topics-title")).focus();
    return;
  }
  setReadingPanel(null);
  const target = opener?.isConnected && opener.getClientRects().length ? opener : get("toggle-history");
  target.focus();
});
get("more-bookmarks").addEventListener("click", () => {
  if (notebookState?.before) void loadNotebook(notebookState, true);
});
get("note-text").addEventListener("input", (event) => {
  if (!notebookState) return;
  const { editor } = notebookState;
  editor.draft = event.target.value;
  if (editor.review === null) editor.notice = "";
  syncNoteEditor(editor);
});
get("notebook-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!notebookState || get("save-note").disabled) return;
  const { paperId, editor } = notebookState;
  const url = `/papers/${encodeURIComponent(paperId)}/notebook`;
  editor.saving = true;
  editor.notice = "";
  syncNoteEditor(editor);
  try {
    editor.saved = await request(url, {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: editor.draft, version: editor.saved.version }),
    });
    editor.review = null;
    editor.notice = editor.draft === editor.saved.text ? "已保存" : "";
  } catch (error) {
    editor.notice = `保存失败。${error.message}`;
    if (error.status === 409) {
      try {
        const { note } = await request(`${url}?limit=1`);
        applyNoteSnapshot(editor, note);
      } catch (refreshError) {
        editor.notice = `同步笔记失败。${refreshError.message} 草稿仍在，请重试。`;
      }
    }
  } finally {
    editor.saving = false;
    if (notebookState?.editor === editor) syncNoteEditor(editor, true);
  }
});

async function showTopicList() {
  notebookState = null;
  topicSession = null;
  const generation = ++topicListRequest;
  setReadingPanel("topics");
  get("topics").scrollTop = 0;
  get("topics-title").textContent = "全部专题";
  get("topics-title").focus();
  get("topic-back").hidden = true;
  get("topic-export").hidden = true;
  get("toggle-topic-search").hidden = true;
  get("topic-search").hidden = true;
  get("rename-topic").hidden = true;
  get("topic-detail").hidden = true;
  get("topic-index").hidden = false;
  get("topic-message").hidden = true;
  const list = get("topic-list");
  list.replaceChildren(element("p", "正在加载专题…", "feedback"));
  try {
    const topics = await request("/topics");
    if (generation !== topicListRequest || topicSession) return;
    list.replaceChildren();
    for (const topic of topics) {
      const button = element("button", "", "link-button topic-link");
      button.type = "button";
      button.append(element("span", topic.title), element("span", `${topic.paper_count} 篇论文`, "feedback"));
      button.addEventListener("click", () => showTopic(topic.id));
      list.append(button);
    }
    if (!topics.length) list.append(element("p", "还没有专题。新建专题后，可以把相关论文加入其中。", "feedback"));
  } catch (error) {
    if (generation !== topicListRequest || topicSession) return;
    const retry = element("button", "重新加载", "link-button");
    retry.type = "button";
    retry.addEventListener("click", showTopicList);
    list.replaceChildren(element("p", error.message, "feedback error"), retry);
  }
}

function sameTopicContent(first, second) {
  return first.title.trim() === second.title && first.text === second.text;
}

function applyTopicVersion(editor, topic) {
  for (const source of topic.evidence || []) editor.evidence.set(source.number, source);
  if (!editor.saved || sameTopicContent(editor, editor.saved)) {
    editor.title = topic.title;
    editor.text = topic.text;
    editor.review = null;
    editor.notice = "";
  } else if (sameTopicContent(editor, topic)) {
    editor.review = null;
    editor.notice = "已保存";
  } else if (editor.saved.version !== topic.version) {
    editor.review = topic;
    editor.notice = "检测到另一处修改。对照版本后，再次保存会更新专题。";
  }
  editor.saved = topic;
}

function syncTopicEditor(editor, loadText = false) {
  if (loadText) {
    get("topic-title").value = editor.title;
    get("topic-text").value = editor.text;
  }
  get("topics-title").textContent = editor.saved.title;
  const dirty = !sameTopicContent(editor, editor.saved);
  get("topic-save").disabled = editor.saving || !editor.title.trim() || !dirty;
  get("topic-edit-message").textContent = editor.saving ? "正在保存…" :
    editor.notice || (dirty ? "有未保存的改动。" : "");
  const review = editor.review;
  get("topic-version").hidden = !review;
  get("other-topic").textContent = review ? `${review.title}\n\n${review.text || "暂无小结。"}` : "";
  renderTopicEvidence(editor);
}

function renderTopicEvidence(editor) {
  const preview = get("topic-evidence-preview");
  const matches = [...editor.text.matchAll(/〔证据 ([1-9][0-9]{0,11})〕/g)];
  preview.hidden = !matches.length;
  if (preview.hidden || !preview.open) return;
  const text = get("topic-summary-preview");
  const sources = get("topic-summary-evidence");
  const expanded = new Set([...sources.querySelectorAll(".topic-evidence-item[open]")]
    .map((source) => source.dataset.number));
  text.replaceChildren();
  sources.replaceChildren();
  const cited = new Map();
  let offset = 0;
  for (const match of matches) {
    text.append(editor.text.slice(offset, match.index));
    offset = match.index + match[0].length;
    const number = Number(match[1]);
    const source = editor.evidence.get(number);
    if (!source) {
      const unresolved = element("span", match[0], "feedback");
      unresolved.title = "此专题里没有对应的收藏证据";
      text.append(unresolved);
      continue;
    }
    const { citation } = source;
    const link = paperPdfLink(
      citation.paper_id, match[0], citation.page_number, citation.location_url,
      { split: true, paperTitle: citation.paper_title },
    );
    link.title = `${citation.paper_title} · 第 ${citation.page_number} 页`;
    text.append(link);
    cited.set(number, source);
  }
  text.append(editor.text.slice(offset));
  for (const [number, source] of cited) {
    const detail = element("details", "", "topic-evidence-item");
    detail.dataset.number = String(number);
    detail.open = expanded.has(String(number));
    detail.append(
      element("summary", `证据 ${number} · 第 ${source.citation.page_number} 页 · ${source.citation.paper_title}`),
      bookmarkItem(source),
    );
    sources.append(detail);
  }
}

function showTopicRename(open) {
  get("topic-rename").hidden = !open;
  get("rename-topic").setAttribute("aria-expanded", String(open));
}

async function showTopic(id, created = null) {
  const session = {
    id, url: `/topics/${id}`, picked: new Set(), savingPapers: false,
    search: { query: "", next: null, request: 0 },
  };
  topicSession = session;
  get("topics").scrollTop = 0;
  get("topics-title").textContent = "专题详情";
  get("topics-title").focus();
  get("topic-back").hidden = false;
  get("topic-index").hidden = true;
  get("topic-export").hidden = true;
  get("toggle-topic-search").hidden = true;
  get("topic-search").hidden = true;
  get("rename-topic").hidden = true;
  get("topic-detail").hidden = true;
  const status = get("topic-message");
  status.hidden = false;
  status.textContent = "正在加载专题…";
  try {
    const topic = created || await request(session.url);
    if (topicSession !== session) return;
    session.editor = topicEditors.get(id) || {
      saved: null, notice: "", review: null, saving: false, evidence: new Map(),
    };
    topicEditors.set(id, session.editor);
    if (!session.editor.saved || topic.version >= session.editor.saved.version) {
      applyTopicVersion(session.editor, topic);
    }
    session.papers = topic.papers;
    get("topic-export").href = `${session.url}.md`;
    get("topic-export").hidden = false;
    get("toggle-topic-search").hidden = false;
    get("topic-search-query").value = "";
    get("topic-search-status").textContent = "";
    get("topic-search-results").replaceChildren();
    get("more-topic-search").hidden = true;
    setTopicSearch(false);
    showTopicRename(session.editor.title.trim() !== session.editor.saved.title);
    get("topic-version").open = false;
    get("topic-evidence-preview").open = false;
    get("topic-picker").open = false;
    get("topic-paper-filter").value = "";
    get("topic-paper-message").textContent = "";
    get("delete-topic").disabled = false;
    status.hidden = true;
    syncTopicEditor(session.editor, true);
    renderTopicPapers(session);
  } catch (error) {
    if (topicSession === session) status.textContent = `加载失败。${error.message}`;
  }
}

function setTopicSearch(open, focus = false) {
  const toggle = get("toggle-topic-search");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "返回小结" : "搜索专题";
  get("topic-search").hidden = !open;
  get("topic-detail").hidden = open;
  get("rename-topic").hidden = open;
  if (focus) (open ? get("topic-search-query") : toggle).focus();
}

function highlightSearch(node, text, query) {
  const terms = query.normalize("NFKC").trim().split(/\s+/)
    .map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const pattern = new RegExp(terms.join("|"), "giu");
  const normalized = text.normalize("NFKC");
  const source = normalized.length === text.length ? normalized : text;
  let offset = 0;
  for (const match of source.matchAll(pattern)) {
    node.append(text.slice(offset, match.index), element("mark", text.slice(match.index, match.index + match[0].length)));
    offset = match.index + match[0].length;
  }
  node.append(text.slice(offset));
}

function topicSearchHit(hit, query) {
  const row = element("article", "", "topic-search-hit");
  const tags = {
    summary: "研究小结", note: "论文笔记", bookmark: "收藏引文",
    summary_evidence: `小结证据 ${hit.number}`,
  };
  const snippet = element("p", "", "topic-search-snippet");
  highlightSearch(snippet, hit.snippet, query);
  const tag = hit.matched_question ? `${tags[hit.kind]} · 来源问题` : tags[hit.kind];
  if (hit.kind === "summary") {
    row.append(element("h4", tag), snippet);
  } else {
    row.append(element("p", tag, "feedback"), element("h4", hit.title), snippet);
  }
  if (hit.page_number) {
    const place = `第 ${hit.page_number} 页${hit.location_url ? " · 表格行" : ""}`;
    row.append(paperPdfLink(
      hit.paper_id,
      hit.location_url ? `定位表格行 · ${place}` : `对照原文 · ${place}`,
      hit.page_number,
      hit.location_url,
      { split: true, paperTitle: hit.title },
    ));
  } else {
    const open = element("button", hit.kind === "summary" ? "打开小结" : "打开笔记", "link-button");
    open.type = "button";
    open.addEventListener("click", () => {
      if (hit.kind === "summary") {
        setTopicSearch(false);
        get("topic-text").focus();
      } else {
        showNotebook(hit.paper_id, hit.title, open);
      }
    });
    row.append(open);
  }
  return row;
}

async function runTopicSearch(session, query, older = false) {
  const search = session.search;
  const generation = ++search.request;
  const params = new URLSearchParams({ q: query });
  if (older) params.set("offset", search.next);
  const status = get("topic-search-status");
  const results = get("topic-search-results");
  const more = get("more-topic-search");
  more.disabled = true;
  if (!older) {
    search.query = query;
    search.next = null;
    results.replaceChildren();
    more.hidden = true;
  }
  status.textContent = "正在搜索…";
  try {
    const page = await request(`${session.url}/search?${params}`);
    if (topicSession !== session || search.request !== generation) return;
    results.append(...page.results.map((item) => topicSearchHit(item, query)));
    search.next = page.next_offset;
    more.hidden = search.next === null;
    status.textContent = results.childElementCount
      ? `已显示 ${results.childElementCount} 项结果`
      : "没有找到匹配的小结、笔记或引文。";
  } catch (error) {
    if (topicSession === session && search.request === generation) {
      status.textContent = `搜索失败。${error.message}`;
    }
  } finally {
    if (topicSession === session && search.request === generation) more.disabled = false;
  }
}

function renderTopicPicker(session) {
  get("topic-add").disabled = session.savingPapers || !session.picked.size;
  const list = get("topic-candidates");
  const query = get("topic-paper-filter").value.trim().toLowerCase();
  const members = new Set(session.papers.map(({ paper_id }) => paper_id));
  const candidates = state.papers.filter((paper) => !members.has(paper.paper_id));
  const visible = candidates.filter((paper) => matchesPaperTitle(paper.title, query));
  list.replaceChildren();
  for (const paper of visible) {
    const label = element("label", "", "paper");
    const box = element("input");
    box.type = "checkbox";
    box.checked = session.picked.has(paper.paper_id);
    const title = element("span", paper.title);
    if (paper.status === "archived") title.append(element("small", "已归档"));
    box.addEventListener("change", () => {
      if (box.checked) session.picked.add(paper.paper_id);
      else session.picked.delete(paper.paper_id);
      get("topic-add").disabled = session.savingPapers || !session.picked.size;
    });
    label.append(box, title);
    list.append(label);
  }
  if (!visible.length) {
    const message = state.listError || (candidates.length ? "没有匹配的论文。" : "论文库没有可添加的论文。");
    list.append(element("p", message, "feedback"));
  }
}

function topicBookmarkItem(session, bookmark) {
  const item = bookmarkItem(bookmark);
  const insert = element("button", "引用到小结", "link-button topic-cite");
  insert.type = "button";
  const status = element("p", "", "feedback error");
  status.setAttribute("role", "status");
  insert.addEventListener("click", async () => {
    insert.disabled = true;
    status.textContent = "";
    try {
      const source = await request(`${session.url}/evidence/${bookmark.id}`, { method: "POST" });
      const editor = session.editor;
      editor.evidence.set(source.number, source);
      if (topicSession !== session || readingPanel !== "topics") return;
      const field = get("topic-text");
      const at = field.selectionEnd;
      const marker = `〔证据 ${source.number}〕`;
      const adjacent = field.value.slice(Math.max(0, at - marker.length), at) === marker ||
        field.value.startsWith(marker, at);
      if (!adjacent) {
        if (field.value.length + marker.length > field.maxLength) {
          status.textContent = "小结已达长度上限，请缩短后再插入。";
          return;
        }
        field.setRangeText(marker, at, at, "end");
        editor.text = field.value;
        if (!editor.review) editor.notice = `已插入证据 ${source.number}。点「保存专题」保存小结。`;
      }
      get("topic-evidence-preview").open = true;
      syncTopicEditor(editor);
      field.focus();
    } catch (error) {
      status.textContent = `插入失败。${error.message}`;
    } finally {
      insert.disabled = false;
    }
  });
  item.querySelector("header").append(insert);
  item.append(status);
  return item;
}

function topicPaper(session, paper) {
  const item = element("article", "", "topic-paper");
  const actions = element("div", "", "source-actions topic-paper-actions");
  const edit = element("button", "编辑笔记", "link-button");
  edit.type = "button";
  edit.setAttribute("aria-label", `编辑笔记 · ${paper.title}`);
  const remove = element("button", "移出专题", "link-button topic-remove");
  remove.type = "button";
  remove.setAttribute("aria-label", `移出专题 · ${paper.title}`);
  const details = element("details");
  const content = element("div", "", "topic-paper-content");
  const note = element("p", "", "topic-note");
  const citations = element("div");
  const status = element("p", "", "feedback");
  status.setAttribute("role", "status");
  const loadMore = element("button", "加载更早收藏", "link-button");
  loadMore.type = "button";
  loadMore.hidden = true;
  let next = null;
  let loading = false;
  async function load(older = false) {
    if (loading) return;
    loading = true;
    loadMore.disabled = true;
    status.textContent = "正在加载笔记和收藏…";
    try {
      const suffix = older ? `&before=${next}` : "";
      const page = await request(`/papers/${encodeURIComponent(paper.paper_id)}/notebook?limit=8${suffix}`);
      if (!older) {
        note.textContent = page.note.text || "暂无笔记。";
        citations.replaceChildren();
      }
      citations.append(...page.bookmarks.map((bookmark) => topicBookmarkItem(session, bookmark)));
      next = page.next_before;
      loadMore.hidden = !next;
      status.textContent = citations.childElementCount ? "" : "暂无收藏。";
    } catch (error) {
      status.textContent = `加载失败。${error.message}`;
    } finally {
      loading = false;
      loadMore.disabled = false;
    }
  }
  details.append(element("summary", "阅读笔记与收藏"), content);
  content.append(element("h6", "阅读笔记"), note, element("h6", "收藏引用"), status, citations, loadMore);
  details.addEventListener("toggle", () => { if (details.open) void load(); });
  loadMore.addEventListener("click", () => { if (next) void load(true); });
  edit.addEventListener("click", () => showNotebook(paper.paper_id, paper.title, edit, () => {
    if (details.open) void load();
  }));
  remove.addEventListener("click", () => changeTopicPapers(session, paper));
  actions.append(paperPdfLink(paper.paper_id, "打开原文 ↗"), edit, remove);
  item.append(element("h5", paper.title));
  if (paper.status !== "ready") item.append(element(
    "p", paper.status === "archived" ? "已归档" : "索引不可用", "feedback",
  ));
  item.append(actions, details);
  return item;
}

function renderTopicPapers(session) {
  const list = get("topic-papers");
  list.replaceChildren(...session.papers.map((paper) => topicPaper(session, paper)));
  get("find-topic-evidence").hidden = !session.papers.length;
  if (!session.papers.length) list.append(element("p", "还没有论文。", "feedback"));
  syncTopicScope(session);
  renderTopicPicker(session);
}

function topicReadyPapers(session) {
  const members = new Set(session.papers.map(({ paper_id }) => paper_id));
  return (state.loaded ? state.papers : session.papers).filter(
    (paper) => members.has(paper.paper_id) && paper.status === "ready",
  );
}

function syncTopicScope(session) {
  const ready = topicReadyPapers(session).length;
  get("topic-ask").hidden = ready === 0 || ready > selectionLimit;
  get("topic-scope").textContent = ready > selectionLimit
    ? `专题有 ${ready} 篇可问答论文，请在论文库选取最多 ${selectionLimit} 篇提问。`
    : ready > 0 && ready < session.papers.length ? `将使用 ${ready} 篇可问答论文。` : "";
}

async function changeTopicPapers(session, removed = null) {
  if (session.savingPapers || (!removed && !session.picked.size)) return;
  session.savingPapers = true;
  get("topic-add").disabled = true;
  const status = get("topic-paper-message");
  status.textContent = "正在保存论文范围…";
  try {
    if (removed) {
      await request(`${session.url}/papers/${encodeURIComponent(removed.paper_id)}`, { method: "DELETE" });
      session.papers = session.papers.filter((paper) => paper.paper_id !== removed.paper_id);
    } else {
      const updated = await request(`${session.url}/papers`, {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_ids: [...session.picked] }),
      });
      session.papers = updated.papers;
      session.picked.clear();
    }
    if (topicSession !== session) return;
    renderTopicPapers(session);
    if (!removed) get("topic-picker").open = false;
    status.textContent = removed ? "已移出专题。" : "论文已加入专题。";
    if (readingPanel === "topics") get("topic-papers-title").focus();
  } catch (error) {
    if (topicSession === session) status.textContent = `保存失败。${error.message}`;
  } finally {
    session.savingPapers = false;
    if (topicSession === session) get("topic-add").disabled = !session.picked.size;
  }
}

get("retry-model-health")?.addEventListener("click", () => { void refreshModel(); });
get("toggle-source-pane")?.addEventListener("click", () => {
  const pane = get("source-pane");
  if (pane.hidden && sourcePaneState.url) {
    sourcePaneState.open = true;
    pane.hidden = false;
    get("workspace-layout").classList.add("has-source-pane");
    const toggle = get("toggle-source-pane");
    if (toggle) {
      toggle.setAttribute("aria-expanded", "true");
      toggle.classList.add("is-active");
      toggle.textContent = "收起对照";
    }
  } else {
    closeSourcePane({ restoreFocus: false });
  }
});
get("close-source-pane")?.addEventListener("click", () => closeSourcePane({ restoreFocus: true }));
get("split-set-reading-page")?.addEventListener("click", async () => {
  const { paperId, page, savingPage } = sourcePaneState;
  if (!paperId || !page || savingPage) return;
  const button = get("split-set-reading-page");
  const feedback = get("split-reading-feedback");
  sourcePaneState.savingPage = true;
  button.disabled = true;
  feedback.textContent = "正在保存…";
  feedback.classList.remove("error");
  feedback.hidden = false;
  try {
    const result = await request(`/papers/${encodeURIComponent(paperId)}/reading-position`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page_number: page }),
    });
    const savedPage = result.page_number;
    syncLibraryReadingPage(paperId, savedPage);
    if (noteEditors.has(paperId)) {
      const editor = noteEditors.get(paperId);
      editor.position.saved = savedPage;
      editor.position.draft = String(savedPage ?? "");
      editor.position.notice = savedPage ? `已设为第 ${savedPage} 页` : "已清除页码";
      editor.position.error = false;
      if (notebookState?.paperId === paperId) {
        syncReadingPosition(notebookState, true);
      }
    }
    feedback.textContent = `已设为第 ${savedPage} 页`;
    feedback.classList.remove("error");
    feedback.hidden = false;
  } catch (error) {
    feedback.textContent = `设置失败：${error.message}`;
    feedback.classList.add("error");
    feedback.hidden = false;
  } finally {
    sourcePaneState.savingPage = false;
    button.disabled = false;
  }
});

get("toggle-topics").addEventListener("click", showTopicList);
get("topic-back").addEventListener("click", showTopicList);
get("toggle-topic-search").addEventListener("click", () => setTopicSearch(get("topic-search").hidden, true));
get("topic-search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = get("topic-search-query").value.trim();
  if (query && topicSession?.editor) void runTopicSearch(topicSession, query);
});
get("more-topic-search").addEventListener("click", () => {
  if (topicSession?.search.next != null) void runTopicSearch(topicSession, topicSession.search.query, true);
});
get("rename-topic").addEventListener("click", () => {
  const open = get("topic-rename").hidden;
  showTopicRename(open);
  if (open) get("topic-title").focus();
});
get("topic-create").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const input = get("new-topic-title");
  const title = input.value.trim();
  const button = form.querySelector("button");
  if (!title || button.disabled) return;
  const generation = topicListRequest;
  const status = get("topic-message");
  status.hidden = false;
  status.textContent = "正在新建专题…";
  button.disabled = true;
  try {
    const topic = await request("/topics", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });
    if (input.value.trim() === title) input.value = "";
    if (!topicSession && generation === topicListRequest) void showTopic(topic.id, topic);
  } catch (error) {
    if (!topicSession && generation === topicListRequest) status.textContent = `新建失败。${error.message}`;
  } finally {
    button.disabled = false;
  }
});
get("topic-edit").addEventListener("input", () => {
  const editor = topicSession?.editor;
  if (!editor) return;
  editor.title = get("topic-title").value;
  editor.text = get("topic-text").value;
  if (!editor.review) editor.notice = "";
  syncTopicEditor(editor);
});
get("find-topic-evidence").addEventListener("click", () => {
  get("topic-paper-message").textContent = "展开对应论文的「阅读笔记与收藏」，点「引用到小结」。";
  get("topic-papers-title").focus();
});
get("topic-evidence-preview").addEventListener("toggle", () => {
  if (topicSession?.editor && get("topic-evidence-preview").open) renderTopicEvidence(topicSession.editor);
});
get("topic-edit").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!topicSession?.editor || get("topic-save").disabled) return;
  const { url, editor } = topicSession;
  editor.saving = true;
  editor.notice = "";
  syncTopicEditor(editor);
  try {
    const saved = await request(url, {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: editor.title, text: editor.text, version: editor.saved.version }),
    });
    editor.saved = saved;
    editor.review = null;
    editor.notice = sameTopicContent(editor, saved) ? "已保存" : "";
    if (state.askTopic?.id === saved.id) setTopicConversation({ id: saved.id, title: saved.title });
  } catch (error) {
    editor.notice = `保存失败。${error.message}`;
    if (error.status === 409) {
      try {
        applyTopicVersion(editor, await request(url));
      } catch (refreshError) {
        editor.notice = `同步专题失败。${refreshError.message} 草稿仍在，请重试。`;
      }
    }
  } finally {
    editor.saving = false;
    if (topicSession?.editor === editor) syncTopicEditor(editor, true);
  }
});
get("topic-paper-filter").addEventListener("input", () => {
  if (topicSession?.papers) renderTopicPicker(topicSession);
});
get("add-topic-papers").addEventListener("submit", (event) => {
  event.preventDefault();
  if (topicSession?.papers) void changeTopicPapers(topicSession);
});
function openTopicConversation(historyOpen) {
  if (!topicSession?.papers) return;
  const ready = topicReadyPapers(topicSession);
  if (!historyOpen && (!ready.length || ready.length > selectionLimit)) return;
  state.selected = new Set(ready.length <= selectionLimit ? ready.map(({ paper_id }) => paper_id) : []);
  setTopicConversation(topicSession.editor.saved);
  setFollowUp(null);
  renderPapers();
  setReadingPanel(null);
  toggleHistory(historyOpen);
  if (!historyOpen) get("question").focus();
}
get("topic-ask").addEventListener("click", () => openTopicConversation(false));
get("topic-history").addEventListener("click", () => openTopicConversation(true));
get("open-current-topic").addEventListener("click", () => {
  notebookState = null;
  setReadingPanel("topics");
  void showTopic(state.askTopic.id);
});
get("exit-topic").addEventListener("click", () => {
  setTopicConversation(null);
  setFollowUp(null);
  const historyOpen = !get("history-form").hidden;
  toggleHistory(historyOpen);
  if (!historyOpen) get("question").focus();
});
get("delete-topic").addEventListener("click", async (event) => {
  const session = topicSession;
  if (!session?.editor || !window.confirm(`删除「${session.editor.saved.title}」及其研究小结？论文笔记和收藏会保留。`)) return;
  const button = event.currentTarget;
  button.disabled = true;
  try {
    await request(session.url, { method: "DELETE" });
    topicEditors.delete(session.id);
    if (state.askTopic?.id === session.id) {
      setTopicConversation(null);
      setFollowUp(null);
      toggleHistory(false);
    }
    if (topicSession === session && readingPanel === "topics") void showTopicList();
  } catch (error) {
    if (topicSession === session) get("topic-edit-message").textContent = `删除失败。${error.message}`;
  } finally {
    button.disabled = false;
  }
});

function showPaperScope(node, papers) {
  node.textContent = `检索范围 · ${papers.map(({ title }) => title).join("、")}`;
}

function syncLiveQuestions() {
  for (const messageNode of get("messages").children) {
    messageNode.hidden = Boolean(state.askTopic && messageNode.dataset.topicId !== String(state.askTopic.id));
  }
}

function setTopicConversation(topic) {
  state.askTopic = topic ? { id: topic.id, title: topic.title } : null;
  get("topic-conversation").hidden = !topic;
  get("topic-conversation-title").textContent = topic ? `专题 · ${topic.title}` : "";
  syncLiveQuestions();
}

function setFollowUp(anchor) {
  state.followUp = anchor;
  get("follow-up-context").hidden = !anchor;
  const label = get("follow-up-label");
  label.textContent = anchor ? `追问自 · ${anchor.question}` : "";
  label.title = anchor?.question || "";
  syncSelection();
}

function showFollowUpDetails(item, question, result) {
  if (result.topic) {
    item.append(element("p", `专题 · ${result.topic.title}`, "question-papers"));
  }
  if (!result.follow_up) return;
  item.append(element("p", `追问自 · ${result.follow_up.question}`, "question-papers"));
  if (result.resolved_question && result.resolved_question !== question) {
    item.append(element("p", `检索问题 · ${result.resolved_question}`, "question-papers"));
  }
}

function downloadReading(question, result, date) {
  const claims = result.claims?.length ? result.claims.map((claim) => {
    const refs = claim.citations.map(({ evidence_id }) => `[${evidence_id}]`).join(" ");
    return `${claim.text} ${refs}`;
  }).join("\n\n") : result.answerable ? result.answer : result.comparison_note || "证据不足，无法回答。";
  const lines = [
    "# 阅读记录", "", historyDate.format(date), "", "## 问题", "", question, "",
    `检索范围 · ${result.paper_scope.map((paper) => paper.title).join("、")}`,
  ];
  if (result.topic) lines.push("", `专题 · ${result.topic.title}`);
  if (result.follow_up) {
    lines.push("", `追问自 · ${result.follow_up.question}`);
    if (result.resolved_question && result.resolved_question !== question) {
      lines.push("", `检索问题 · ${result.resolved_question}`);
    }
  }
  lines.push("", "## 回答", "", claims);
  if (result.citations?.length) lines.push("", "## 原文引用");
  for (const citation of result.citations || []) {
    const url = new URL(citation.location_url || citation.source_url, window.location.href);
    const title = citation.paper_title.replace(/[\[\]\\]/g, "\\$&");
    const label = [citation.evidence_id, title, `第 ${citation.page_number} 页`,
      citation.ocr && "OCR 转录"].filter(Boolean).join(" · ");
    lines.push("", `[${label}](<${url.href}>)`, "");
    lines.push(...citation.text.split("\n").map((text) => `> ${text}`));
  }
  const link = element("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/markdown;charset=utf-8" }));
  const day = [date.getFullYear(), date.getMonth() + 1, date.getDate()]
    .map((part) => String(part).padStart(2, "0")).join("-");
  link.download = `paperpilot-${day}.md`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function addReadingActions(item, question, result, date, historyId) {
  const actions = element("div", "", "reading-actions");
  const stamp = element("time", historyDate.format(date));
  stamp.dateTime = date.toISOString();
  const reuse = element("button", "沿用论文", "link-button");
  reuse.type = "button";
  const notice = element("p", historyId ? "" : "这条问答未能保存，可先导出 Markdown。", "feedback");
  notice.hidden = Boolean(historyId);
  notice.setAttribute("role", "status");
  function usePapers(asFollowUp) {
    const ids = result.paper_scope.map(({ paper_id }) => paper_id);
    const ready = new Set(state.papers.filter((paper) => paper.status === "ready").map((paper) => paper.paper_id));
    if (!ids.length || ids.some((id) => !ready.has(id))) {
      notice.textContent = !state.loaded && !state.listError
        ? "论文库正在加载，请稍后再试。"
        : "有论文已归档或索引不可用，请在论文库中恢复后再沿用。";
      notice.hidden = false;
      return;
    }
    state.selected = new Set(ids);
    get("filter").value = "";
    if (asFollowUp) setTopicConversation(result.topic);
    setFollowUp(asFollowUp ? { id: historyId, question, paperIds: ids } : null);
    renderPapers();
    if (asFollowUp || !get("history-form").hidden) toggleHistory(false);
    if (compact.matches) showLibrary(false);
    get("question").focus();
  }
  reuse.addEventListener("click", () => usePapers(false));
  actions.append(stamp, reuse);
  if (historyId) {
    const follow = element("button", "继续追问", "link-button");
    follow.type = "button";
    follow.addEventListener("click", () => usePapers(true));
    actions.append(follow);
  }
  const exportButton = element("button", "导出 Markdown", "link-button");
  exportButton.type = "button";
  exportButton.addEventListener("click", () => downloadReading(question, result, date));
  actions.append(exportButton, notice);
  if (result.model) item.append(element("p", describeModel(result.model), "question-papers"));
  item.append(actions);
}

function renderReading(entry) {
  const exchange = element("div", "", "reading-exchange");
  exchange.dataset.readingId = entry.id;
  const question = messageCard("你", entry.question, "user").item;
  const scope = element("p", "", "question-papers");
  showPaperScope(scope, entry.result.paper_scope);
  question.append(scope);
  showFollowUpDetails(question, entry.question, entry.result);
  const { item, body } = messageCard("PaperPilot", "", "assistant");
  showAnswer(item, body, entry.result, entry.id);
  addReadingActions(item, entry.question, entry.result, new Date(entry.created_at), entry.id);
  exchange.append(question, item);
  return exchange;
}

async function loadReadingHistory({ older = false } = {}) {
  const requestId = ++readingRequest;
  const status = get("history-status");
  const more = get("history-older");
  const retry = get("history-retry");
  const list = get("saved-messages");
  const thread = get("thread");
  const searching = !get("history-form").hidden;
  const params = new URLSearchParams({ q: readingQuery });
  if (older) params.set("before", readingBefore);
  if (state.askTopic) params.set("topic_id", state.askTopic.id);
  retry.hidden = true;
  more.disabled = true;
  status.hidden = false;
  status.textContent = "正在加载阅读记录…";
  status.classList.remove("error");
  if (!older) {
    list.replaceChildren();
    more.hidden = true;
    readingBefore = null;
  }
  try {
    const page = await request(`/reading-history?${params}`);
    if (requestId !== readingRequest) return;
    const scrollHeight = thread.scrollHeight;
    const entries = page.entries.filter((entry) => searching || !liveHistoryIds.has(entry.id));
    list.prepend(...entries.reverse().map(renderReading));
    readingBefore = page.next_before;
    more.hidden = !readingBefore;
    status.hidden = !searching || list.childElementCount > 0;
    status.textContent = readingQuery ? "没有找到匹配的阅读记录。" :
      state.askTopic ? "这个专题还没有问答。" : "还没有阅读记录。";
    const hasLive = Boolean(get("messages").querySelector(":scope > :not([hidden])"));
    get("welcome").hidden = searching || Boolean(state.askTopic) || list.childElementCount > 0 || hasLive;
    if (older) thread.scrollTop += thread.scrollHeight - scrollHeight;
    else if (searching) thread.scrollTop = 0;
    else if (list.lastElementChild && !hasLive) scrollTo(list.lastElementChild);
  } catch (error) {
    if (requestId !== readingRequest) return;
    status.textContent = `阅读记录加载失败。${error.message}`;
    status.classList.add("error");
    retry.hidden = false;
    retry.onclick = () => loadReadingHistory({ older });
  } finally {
    if (requestId === readingRequest) more.disabled = false;
  }
}

function toggleHistory(open) {
  const toggle = get("toggle-history");
  get("history-form").hidden = !open;
  get("composer").hidden = open;
  get("messages").hidden = open;
  get("welcome").hidden = true;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "返回问答" : state.askTopic ? "查找专题历史" : "查找历史";
  readingQuery = "";
  get("history-query").value = "";
  if (open) {
    if (compact.matches) showLibrary(false);
    get("history-query").focus();
  }
  void loadReadingHistory();
}

function referenceButton(id, details) {
  const label = `[${id}]`;
  if (!details) return label;
  const reference = element("button", label, "reference");
  reference.type = "button";
  const summary = details.querySelector("summary");
  reference.setAttribute("aria-label", `查看证据 ${summary.textContent}`);
  reference.addEventListener("click", () => {
    details.open = true;
    summary.focus();
  });
  return reference;
}

function showLibrary(open) {
  get("library").classList.toggle("open", open);
  get("toggle-library").setAttribute("aria-expanded", String(open));
}

const compact = matchMedia("(max-width: 740px)");
compact.addEventListener("change", (event) => {
  if (event.matches) showLibrary(false);
});
get("toggle-library").addEventListener("click", () => {
  showLibrary(!get("library").classList.contains("open"));
});
get("filter").addEventListener("input", renderPapers);
get("show-archived").addEventListener("change", renderPapers);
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

const questionInput = get("question");
get("cancel-follow-up").addEventListener("click", () => {
  setFollowUp(null);
  questionInput.focus();
});
get("toggle-history").addEventListener("click", () => toggleHistory(get("history-form").hidden));
get("history-form").addEventListener("submit", (event) => {
  event.preventDefault();
  readingQuery = get("history-query").value.trim();
  void loadReadingHistory();
});
get("history-older").addEventListener("click", () => {
  if (readingBefore) void loadReadingHistory({ older: true });
});
for (const button of document.querySelectorAll("[data-question]")) {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question;
    syncSelection();
    questionInput.focus();
  });
}
questionInput.addEventListener("input", syncSelection);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (state.asking) return;
    get("ask").requestSubmit();
  }
});

get("send").addEventListener("click", () => {
  if (state.asking && askAbortController) {
    askAbortController.abort();
  }
});

function parseSseFrame(rawFrame) {
  let eventName = "message";
  const dataLines = [];
  for (const line of rawFrame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.startsWith("data: ") ? line.slice(6) : line.slice(5));
    }
  }
  if (!dataLines.length) return null;
  return { event: eventName, data: dataLines.join("\n") };
}

async function consumeAskStream(response, onStage) {
  let terminalResult = null;

  const processFrame = (rawFrame) => {
    const parsed = parseSseFrame(rawFrame);
    if (!parsed) return;
    let payload = null;
    try {
      payload = JSON.parse(parsed.data);
    } catch {
      payload = null;
    }
    if (parsed.event === "stage" && payload?.stage) {
      onStage(payload.stage);
    } else if (parsed.event === "result" && payload) {
      terminalResult = payload;
    } else if (parsed.event === "error") {
      if (payload?.status === 429) {
        throw Object.assign(
          new Error(formatRetryAfterMessage(payload.retry_after)),
          { status: 429 },
        );
      }
      throw Object.assign(
        new Error(payload?.detail || "模型服务调用失败，请稍后重试。"),
        { status: payload?.status },
      );
    }
  };

  if (!response.body || typeof response.body.getReader !== "function") {
    const text = (await response.text()).replaceAll("\r\n", "\n").replaceAll("\r", "\n");
    for (const chunk of text.split("\n\n")) {
      if (chunk.trim()) processFrame(chunk);
    }
    if (!terminalResult) {
      throw new Error("连接意外中断，未收到完整回答。");
    }
    return terminalResult;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const drainFrames = () => {
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (frame.trim()) processFrame(frame);
      boundary = buffer.indexOf("\n\n");
    }
  };
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      buffer = (buffer + decoder.decode()).replaceAll("\r\n", "\n").replaceAll("\r", "\n");
      break;
    }
    buffer = (buffer + decoder.decode(value, { stream: true })).replaceAll("\r\n", "\n");
    drainFrames();
  }
  drainFrames();
  const tail = buffer.trim();
  if (tail) processFrame(tail);
  if (!terminalResult) {
    throw new Error("连接意外中断，未收到完整回答。");
  }
  return terminalResult;
}

get("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.asking) return;
  const question = questionInput.value.trim();
  const selectedPapers = state.papers.filter((paper) => state.selected.has(paper.paper_id));
  if (!question || !selectedPapers.length || get("send").disabled) return;
  const paperIds = selectedPapers.map((paper) => paper.paper_id);
  const followUp = state.followUp;
  const askTopic = state.askTopic;
  const controller = new AbortController();
  askAbortController = controller;
  state.asking = true;
  questionInput.value = "";
  setFollowUp(null);
  if (!get("history-form").hidden) toggleHistory(false);
  syncSelection();
  if (compact.matches) showLibrary(false);
  const { item: questionItem } = message("你", question, "user");
  const scope = element("p", "", "question-papers");
  showPaperScope(scope, selectedPapers);
  questionItem.append(scope);
  const { item, body } = message("PaperPilot", "", "assistant");
  const seenStages = [];
  renderStreamStage(body, "正在提交问题…", []);
  for (const node of [questionItem, item]) node.dataset.topicId = askTopic?.id ?? "";
  try {
    const response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question, paper_ids: paperIds, save_to_history: true,
        follow_up_to: followUp?.id, topic_id: askTopic?.id,
      }),
      signal: controller.signal,
    });
    if (!response.ok) {
      const errData = await response.json().catch(() => null);
      if (response.status === 429) {
        const retryAfter = response.headers.get("Retry-After");
        throw Object.assign(new Error(formatRetryAfterMessage(retryAfter)), { status: 429 });
      }
      const detail = errData?.detail;
      const errMessage = Array.isArray(detail)
        ? detail.map((entry) => entry.msg).filter(Boolean).join("，")
        : typeof detail === "string" ? detail : "";
      throw Object.assign(new Error(errMessage || `请求失败（${response.status}）`), { status: response.status });
    }

    const result = await consumeAskStream(response, (stageName) => {
      renderStreamStage(body, stageName, seenStages);
    });

    if (result.history_id) {
      liveHistoryIds.add(result.history_id);
      if (get("history-form").hidden) {
        get("saved-messages").querySelector(`[data-reading-id="${result.history_id}"]`)?.remove();
      }
    }
    for (const node of [questionItem, item]) node.dataset.topicId = result.topic?.id ?? "";
    if (askTopic && result.history_id && !result.topic && state.askTopic?.id === askTopic.id) {
      setTopicConversation(null);
      toggleHistory(false);
    } else {
      syncLiveQuestions();
    }
    showPaperScope(scope, result.paper_scope);
    showFollowUpDetails(questionItem, question, result);
    const thread = get("thread");
    const showCalculation = result.calculations?.length && !readingPanel &&
      get("history-form").hidden && !item.hidden &&
      thread.scrollHeight - thread.scrollTop - thread.clientHeight < 24;
    showAnswer(item, body, result, result.history_id);
    addReadingActions(item, question, result, new Date(), result.history_id);
    if (showCalculation) scrollTo(item);
    if (result.model) {
      showModel(result.model);
    }
  } catch (error) {
    if (error?.name === "AbortError") {
      body.classList.remove("error");
      body.replaceChildren(element("p", "已停止生成。", "stream-stopped"));
    } else {
      body.textContent = `提问失败。${error.message}`;
      body.classList.add("error");
    }
    if (!questionInput.value.trim() && !state.followUp && state.askTopic?.id === askTopic?.id) {
      questionInput.value = question;
      if (followUp) setFollowUp(followUp);
    }
  } finally {
    if (askAbortController === controller) {
      askAbortController = null;
    }
    state.asking = false;
    syncSelection();
  }
});

const art = get("art");
const hideArt = () => { (art.closest(".welcome-art-frame") || art).hidden = true; };
art.addEventListener("error", hideArt);
if (art.complete && !art.naturalWidth) hideArt();
void refreshModel();
void refreshPapers();
void refreshImports();
void loadReadingHistory();
