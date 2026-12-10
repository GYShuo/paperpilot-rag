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

const SOURCE_ZOOM_LEVELS = [0.85, 1.0, 1.25, 1.5];

function parseLocationParams(locationUrl) {
  if (!locationUrl) return { page: null, box: null, quad: null };
  try {
    const base = typeof window !== "undefined" && window.location?.href
      ? window.location.href
      : "http://localhost/";
    const parsed = new URL(locationUrl, base);
    const rawPage = parsed.searchParams.get("page");
    const parsedPage = Number(rawPage);
    const page = rawPage && Number.isFinite(parsedPage) && parsedPage >= 1
      ? Math.floor(parsedPage)
      : null;
    return {
      page,
      box: parsed.searchParams.get("box") || null,
      quad: parsed.searchParams.get("quad") || null,
    };
  } catch {
    return { page: null, box: null, quad: null };
  }
}

function setLocateStatus(text, tone = "", showRetry = false) {
  const status = get("source-locate-status");
  const statusText = get("source-locate-status-text");
  const retryBtn = get("source-retry-load");
  if (!status) return;
  status.classList.remove("is-loading", "is-exact", "is-matched", "is-table", "is-warning", "is-none", "is-error");
  if (!text) {
    if (statusText) statusText.textContent = "";
    if (retryBtn) retryBtn.hidden = true;
    status.hidden = true;
    return;
  }
  if (statusText) statusText.textContent = text;
  if (tone) status.classList.add(tone);
  if (retryBtn) retryBtn.hidden = !showRetry;
  status.hidden = false;
}

function updateSourceToolbar() {
  const page = sourcePaneState.page;
  const pageCount = sourcePaneState.pageCount;
  const indicator = get("source-page-indicator");
  if (indicator) {
    indicator.textContent = page
      ? (pageCount ? `第 ${page} / ${pageCount} 页` : `第 ${page} 页`)
      : "第 — 页";
  }
  const prevBtn = get("source-prev-page");
  if (prevBtn) prevBtn.disabled = !page || page <= 1;
  const nextBtn = get("source-next-page");
  if (nextBtn) nextBtn.disabled = !pageCount || !page || page >= pageCount;
  setSourceZoom(sourcePaneState.zoom || 1.0);
}

function renderHighlights(matches, strategy) {
  const container = get("source-highlights");
  if (!container) return;
  const isTable = strategy === "box" || sourcePaneState.isTable;
  const marks = [];
  for (const region of matches || []) {
    const width = region.right - region.left;
    const height = region.bottom - region.top;
    if (!(width > 0 && height > 0)) continue;
    const mark = element("div", "", isTable ? "source-highlight-mark is-table" : "source-highlight-mark");
    mark.style.left = `${(region.left * 100).toFixed(4)}%`;
    mark.style.top = `${(region.top * 100).toFixed(4)}%`;
    mark.style.width = `${(width * 100).toFixed(4)}%`;
    mark.style.height = `${(height * 100).toFixed(4)}%`;
    if (Array.isArray(region.quad) && region.quad.length === 4) {
      const points = region.quad.map(([x, y]) => {
        const px = ((x - region.left) / width) * 100;
        const py = ((y - region.top) / height) * 100;
        return `${px.toFixed(4)}% ${py.toFixed(4)}%`;
      });
      mark.style.clipPath = `polygon(${points.join(", ")})`;
    }
    marks.push(mark);
  }
  container.replaceChildren(...marks);
}

function scrollFirstHighlightIntoView() {
  const highlights = get("source-highlights");
  const viewport = get("source-viewport");
  const firstMark = highlights?.children?.[0];
  if (!viewport || !firstMark) return;
  const curScrollTop = Number.isFinite(viewport.scrollTop) ? viewport.scrollTop : 0;
  const curScrollLeft = Number.isFinite(viewport.scrollLeft) ? viewport.scrollLeft : 0;
  const vpHeight = Number.isFinite(viewport.clientHeight) ? viewport.clientHeight : 0;
  const vpWidth = Number.isFinite(viewport.clientWidth) ? viewport.clientWidth : 0;
  const vpRect = typeof viewport.getBoundingClientRect === "function"
    ? viewport.getBoundingClientRect()
    : { top: 0, left: 0 };
  const markRect = typeof firstMark.getBoundingClientRect === "function"
    ? firstMark.getBoundingClientRect()
    : { top: 0, left: 0, width: 0, height: 0 };
  const targetTop = Math.max(
    0,
    curScrollTop + (markRect.top - vpRect.top) - Math.max(0, (vpHeight - markRect.height) / 2),
  );
  const targetLeft = Math.max(
    0,
    curScrollLeft + (markRect.left - vpRect.left) - Math.max(0, (vpWidth - markRect.width) / 2),
  );
  const reducedMotion = typeof matchMedia === "function"
    && Boolean(matchMedia("(prefers-reduced-motion: reduce)").matches);
  const behavior = reducedMotion ? "auto" : "smooth";
  if (typeof viewport.scrollTo === "function") {
    viewport.scrollTo({ top: targetTop, left: targetLeft, behavior });
  } else {
    viewport.scrollTop = targetTop;
    viewport.scrollLeft = targetLeft;
  }
}

export function setSourceZoom(nextZoom) {
  const target = Number(nextZoom);
  const zoom = SOURCE_ZOOM_LEVELS.reduce((best, level) => (
    Math.abs(level - target) < Math.abs(best - target) ? level : best
  ), SOURCE_ZOOM_LEVELS[1]);
  sourcePaneState.zoom = zoom;
  const stage = get("source-canvas-stage");
  if (stage) stage.style.width = `${Math.round(zoom * 100)}%`;
  const label = get("source-zoom-label");
  if (label) label.textContent = `${Math.round(zoom * 100)}%`;
  const outBtn = get("source-zoom-out");
  if (outBtn) outBtn.disabled = zoom <= SOURCE_ZOOM_LEVELS[0];
  const inBtn = get("source-zoom-in");
  if (inBtn) inBtn.disabled = zoom >= SOURCE_ZOOM_LEVELS[SOURCE_ZOOM_LEVELS.length - 1];
}

export function goToSourcePage(nextPage) {
  if (!sourcePaneState.paperId) return;
  const num = Math.floor(Number(nextPage));
  if (!Number.isFinite(num)) return;
  const clamped = sourcePaneState.pageCount
    ? Math.min(Math.max(1, num), sourcePaneState.pageCount)
    : Math.max(1, num);
  if (clamped === sourcePaneState.page && !sourcePaneState.quote && !sourcePaneState.box) return;
  sourcePaneState.quote = "";
  sourcePaneState.fallbackText = "";
  sourcePaneState.box = null;
  sourcePaneState.quad = null;
  openSourcePane({
    paperId: sourcePaneState.paperId,
    title: sourcePaneState.title,
    page: clamped,
    locationUrl: null,
    quote: "",
    fallbackText: "",
    opener: sourcePaneState.opener,
  });
}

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
    if (options.quote) link.dataset.quote = options.quote;
    if (options.fallbackText) link.dataset.fallbackText = options.fallbackText;
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) {
        return;
      }
      event.preventDefault();
      const currentPage = link.dataset.page ? Number(link.dataset.page) : resolvedPage;
      const title = link.dataset.paperTitle
        || state.papers.find((item) => item.paper_id === paperId)?.title
        || "原文对照";
      openSourcePane({
        paperId,
        title,
        page: currentPage,
        locationUrl: link.dataset.locationUrl || locationUrl || null,
        quote: link.dataset.quote || "",
        fallbackText: link.dataset.fallbackText || "",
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
  link.dataset.page = page ? String(page) : "1";
  link.dataset.paperTitle = paper.title;
  link.classList.toggle("paper-reading-badge", Boolean(page));
}

export function syncLibraryReadingPage(paperId, page) {
  const paper = state.papers.find((item) => item.paper_id === paperId);
  if (!paper) return;
  paper.reading_page = page;
  const link = get(`paper-source-${paperId}`);
  if (link) syncPaperPdfLink(link, paper);
}

export function openSourcePane({
  paperId,
  title,
  page,
  locationUrl,
  quote = "",
  fallbackText = "",
  opener = null,
}) {
  const safePaperId = paperId || "";
  const loc = parseLocationParams(locationUrl);
  const rawPage = page ?? loc.page;
  const parsedPage = Number(rawPage);
  const resolvedPage = Number.isFinite(parsedPage) && parsedPage >= 1
    ? Math.floor(parsedPage)
    : 1;
  const box = loc.box;
  const quad = loc.quad;
  const targetUrl = locationUrl
    || `/papers/${encodeURIComponent(safePaperId)}/pdf#page=${encodeURIComponent(resolvedPage)}`;

  const reqId = ++sourcePaneState.requestId;
  const nextPageCount = safePaperId === sourcePaneState.paperId ? sourcePaneState.pageCount : null;
  const currentZoom = sourcePaneState.zoom || 1.0;

  Object.assign(sourcePaneState, {
    open: true,
    paperId: safePaperId,
    title: title || "原文对照",
    page: resolvedPage,
    pageCount: nextPageCount,
    url: targetUrl,
    isTable: Boolean(locationUrl || box),
    zoom: currentZoom,
    quote: quote || "",
    fallbackText: fallbackText || "",
    box,
    quad,
    strategy: "none",
    opener,
    savingPage: false,
  });

  get("source-pane-title").textContent = sourcePaneState.title;
  const pageBadge = get("source-pane-page");
  pageBadge.textContent = `第 ${resolvedPage} 页`;
  pageBadge.hidden = false;

  const kindBadge = get("source-pane-kind");
  if (sourcePaneState.isTable) {
    kindBadge.textContent = "表格行定位";
    kindBadge.hidden = false;
  } else {
    kindBadge.textContent = "";
    kindBadge.hidden = true;
  }

  const setReadingBtn = get("split-set-reading-page");
  setReadingBtn.hidden = !safePaperId;
  setReadingBtn.disabled = false;

  const feedback = get("split-reading-feedback");
  feedback.textContent = "";
  feedback.classList.remove("error");
  feedback.hidden = true;

  get("split-open-tab").href = targetUrl;

  get("source-pane").hidden = false;
  get("workspace-layout").classList.add("has-source-pane");

  const toggle = get("toggle-source-pane");
  if (toggle) {
    toggle.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    toggle.classList.add("is-active");
    toggle.textContent = "收起对照";
  }

  updateSourceToolbar();
  get("source-highlights")?.replaceChildren();
  const viewport = get("source-viewport");
  if (viewport) viewport.scrollTop = 0;

  if (!safePaperId) {
    setLocateStatus("缺少论文标识，无法加载页图", "is-error", false);
    return;
  }

  setLocateStatus("正在加载高清页图…", "is-loading", false);

  let imageReady = false;
  let locateReady = false;
  let imageError = false;
  let locateError = null;

  const finalizeIfReady = () => {
    if (reqId !== sourcePaneState.requestId) return;
    if (imageError) {
      setLocateStatus("高清页图加载失败，请重试", "is-error", true);
      return;
    }
    if (!imageReady || !locateReady) return;
    if (locateError) {
      setLocateStatus(`引文定位失败：${locateError.message}`, "is-error", true);
      return;
    }
    const strategy = sourcePaneState.strategy;
    if (strategy === "box") {
      setLocateStatus("已定位表格行", "is-table", false);
    } else if (strategy === "exact" || strategy === "words" || strategy === "clause") {
      setLocateStatus("已高亮原文引文", "is-exact", false);
    } else if (sourcePaneState.quote || sourcePaneState.box) {
      setLocateStatus("未在本页精确匹配该引文，请浏览整页", "is-none", false);
    } else {
      setLocateStatus("", "", false);
    }
    if ((get("source-highlights")?.children?.length || 0) > 0) {
      scrollFirstHighlightIntoView();
    }
  };

  const img = get("source-page-image");
  const imageUrl = `/papers/${encodeURIComponent(safePaperId)}/pages/${resolvedPage}/image?scale=2`;
  if (img) {
    if (img.getAttribute("src") === imageUrl && img.complete && img.naturalWidth > 0) {
      img.onload = null;
      img.onerror = null;
      imageReady = true;
    } else {
      img.onload = () => {
        if (reqId !== sourcePaneState.requestId) return;
        imageReady = true;
        imageError = false;
        finalizeIfReady();
      };
      img.onerror = () => {
        if (reqId !== sourcePaneState.requestId) return;
        imageError = true;
        imageReady = false;
        finalizeIfReady();
      };
      if (img.getAttribute("src") === imageUrl && img.complete && img.naturalWidth === 0) {
        img.removeAttribute("src");
      }
      if (img.getAttribute("src") !== imageUrl) {
        img.src = imageUrl;
      }
    }
  } else {
    imageReady = true;
  }

  const params = new URLSearchParams();
  const trimmedQuote = String(sourcePaneState.quote || "").trim().slice(0, 1200);
  const trimmedFallback = String(sourcePaneState.fallbackText || "").trim().slice(0, 1200);
  if (trimmedQuote) params.set("quote", trimmedQuote);
  if (trimmedFallback && trimmedFallback !== trimmedQuote) params.set("fallback", trimmedFallback);
  if (box) params.set("box", box);
  if (quad) params.set("quad", quad);
  const queryString = params.toString();
  const locateUrl = `/papers/${encodeURIComponent(safePaperId)}/pages/${resolvedPage}/locate${queryString ? `?${queryString}` : ""}`;

  void request(locateUrl)
    .then((data) => {
      if (reqId !== sourcePaneState.requestId) return;
      sourcePaneState.pageCount = data.page_count ?? null;
      sourcePaneState.strategy = data.strategy || "none";
      updateSourceToolbar();
      renderHighlights(data.matches || [], sourcePaneState.strategy);
      locateReady = true;
      finalizeIfReady();
    })
    .catch((error) => {
      if (reqId !== sourcePaneState.requestId) return;
      locateError = error;
      locateReady = true;
      if (!imageError) {
        setLocateStatus(`引文定位失败：${error.message}`, "is-error", true);
      }
    });

  if (imageReady && locateReady) {
    finalizeIfReady();
  }
}

export function closeSourcePane({ restoreFocus = true } = {}) {
  sourcePaneState.requestId += 1;
  sourcePaneState.open = false;
  const img = get("source-page-image");
  if (img) {
    img.onload = null;
    img.onerror = null;
    img.removeAttribute("src");
    img.src = "";
  }
  get("source-highlights")?.replaceChildren();
  setLocateStatus("", "", false);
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
    if (pane.hidden && sourcePaneState.url && sourcePaneState.paperId) {
      openSourcePane({
        paperId: sourcePaneState.paperId,
        title: sourcePaneState.title,
        page: sourcePaneState.page,
        locationUrl: sourcePaneState.isTable ? sourcePaneState.url : null,
        quote: sourcePaneState.quote,
        fallbackText: sourcePaneState.fallbackText,
        opener: sourcePaneState.opener,
      });
    } else {
      closeSourcePane({ restoreFocus: false });
    }
  });

  get("close-source-pane")?.addEventListener("click", () => {
    closeSourcePane({ restoreFocus: true });
  });

  get("source-prev-page")?.addEventListener("click", () => {
    if (sourcePaneState.page && sourcePaneState.page > 1) {
      goToSourcePage(sourcePaneState.page - 1);
    }
  });

  get("source-next-page")?.addEventListener("click", () => {
    if (sourcePaneState.page && sourcePaneState.pageCount && sourcePaneState.page < sourcePaneState.pageCount) {
      goToSourcePage(sourcePaneState.page + 1);
    }
  });

  get("source-zoom-out")?.addEventListener("click", () => {
    const cur = sourcePaneState.zoom || 1.0;
    const idx = SOURCE_ZOOM_LEVELS.indexOf(cur);
    const nextIdx = idx === -1 ? 0 : Math.max(0, idx - 1);
    setSourceZoom(SOURCE_ZOOM_LEVELS[nextIdx]);
  });

  get("source-zoom-in")?.addEventListener("click", () => {
    const cur = sourcePaneState.zoom || 1.0;
    const idx = SOURCE_ZOOM_LEVELS.indexOf(cur);
    const nextIdx = idx === -1 ? SOURCE_ZOOM_LEVELS.length - 1 : Math.min(SOURCE_ZOOM_LEVELS.length - 1, idx + 1);
    setSourceZoom(SOURCE_ZOOM_LEVELS[nextIdx]);
  });

  get("source-retry-load")?.addEventListener("click", () => {
    if (!sourcePaneState.paperId) return;
    openSourcePane({
      paperId: sourcePaneState.paperId,
      title: sourcePaneState.title,
      page: sourcePaneState.page,
      locationUrl: sourcePaneState.isTable ? sourcePaneState.url : null,
      quote: sourcePaneState.quote,
      fallbackText: sourcePaneState.fallbackText,
      opener: sourcePaneState.opener,
    });
  });

  get("source-viewport")?.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    if (event.key === "ArrowLeft") {
      if (sourcePaneState.page && sourcePaneState.page > 1) {
        event.preventDefault();
        goToSourcePage(sourcePaneState.page - 1);
      }
    } else if (event.key === "ArrowRight") {
      if (sourcePaneState.page && sourcePaneState.pageCount && sourcePaneState.page < sourcePaneState.pageCount) {
        event.preventDefault();
        goToSourcePage(sourcePaneState.page + 1);
      }
    }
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
