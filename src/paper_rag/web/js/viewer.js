import { request } from "./api.js";
import {
  element,
  get,
  getNotebookState,
  hooks,
  noteEditors,
  sourcePaneState,
  state,
} from "./state.js";

export function paperPdfLink(paperId, label, page, locationUrl, options = {}) {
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

export function syncPaperPdfLink(link, paper) {
  const page = paper.reading_page;
  const label = page ? `继续读第 ${page} 页` : "打开原文";
  link.textContent = `${label} ↗`;
  link.setAttribute("aria-label", `${label}：${paper.title}`);
  link.hash = page ? `page=${page}` : "";
  link.classList.toggle("paper-reading-badge", Boolean(page));
}

export function syncLibraryReadingPage(paperId, page) {
  const paper = state.papers.find((item) => item.paper_id === paperId);
  if (!paper) return;
  paper.reading_page = page;
  const link = get(`paper-source-${paperId}`);
  if (link) syncPaperPdfLink(link, paper);
}

export function openSourcePane({ paperId, title, page, locationUrl, opener = null }) {
  const safePaperId = paperId || "";
  const resolvedPage = page && Number.isFinite(Number(page)) ? Number(page) : null;
  const targetUrl = locationUrl || (resolvedPage
    ? `/papers/${encodeURIComponent(safePaperId)}/pdf#page=${encodeURIComponent(resolvedPage)}`
    : `/papers/${encodeURIComponent(safePaperId)}/pdf`);

  Object.assign(sourcePaneState, {
    open: true,
    paperId: safePaperId,
    title: title || "原文对照",
    page: resolvedPage,
    url: targetUrl,
    isTable: Boolean(locationUrl),
    opener,
    savingPage: false,
  });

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

export function closeSourcePane({ restoreFocus = true } = {}) {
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

export function initViewerListeners() {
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

  get("close-source-pane")?.addEventListener("click", () => {
    closeSourcePane({ restoreFocus: true });
  });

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
        const notebookState = getNotebookState();
        if (notebookState?.paperId === paperId) {
          hooks.syncReadingPosition?.(notebookState, true);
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
}
