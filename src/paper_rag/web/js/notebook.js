import { request } from "./api.js";
import {
  compact,
  element,
  get,
  getNotebookState,
  getReadingPanel,
  hooks,
  noteEditors,
  registerHooks,
  setNotebookState,
  setReadingPanelState,
} from "./state.js";
import { paperPdfLink, syncLibraryReadingPage } from "./viewer.js";

export function setReadingPanel(panel) {
  setReadingPanelState(panel);
  const notebookState = getNotebookState();
  get("room").classList.toggle("reading-mode", Boolean(panel));
  get("room-title").textContent = { notebook: "论文笔记", topics: "研究专题" }[panel] || "论文问答";
  get("close-notebook").hidden = !panel;
  get("close-notebook").textContent = panel === "notebook" && notebookState?.returnToTopic
    ? "返回专题"
    : "返回问答";
  get("notebook").hidden = panel !== "notebook";
  get("topics").hidden = panel !== "topics";
  get("toggle-topics").classList.toggle("is-active", panel === "topics");
  if (panel && compact.matches) hooks.showLibrary?.(false);
}

export function syncNoteEditor(editor, loadText = false) {
  const input = get("note-text");
  if (loadText) input.value = editor.draft;
  input.disabled = !editor.saved;
  const dirty = editor.draft !== editor.saved?.text;
  get("save-note").disabled = !editor.saved || !dirty || editor.saving;
  get("note-message").textContent = editor.saving
    ? "正在保存…"
    : editor.notice || (editor.saved ? (dirty ? "有未保存的改动。" : "") : "正在加载笔记…");
  get("note-version").hidden = editor.review === null;
  get("other-note").textContent = editor.review === "" ? "已保存版本为空。" : editor.review;
}

export function applyNoteSnapshot(editor, note) {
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

export function bookmarkItem(bookmark, session = null) {
  const citation = bookmark.citation;
  const item = element("article", "", "bookmark-item");
  const header = element("header");
  const label = [
    `第 ${citation.page_number} 页`,
    citation.kind === "table" && "表格行",
    citation.ocr && "OCR 转录",
  ].filter(Boolean).join(" · ");
  header.append(paperPdfLink(
    citation.paper_id,
    citation.location_url ? `定位表格行 · ${label}` : `对照原文 · ${label}`,
    citation.page_number,
    citation.location_url,
    { split: true, paperTitle: citation.paper_title, quote: citation.text || "" },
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
        await request(
          `/papers/${encodeURIComponent(session.paperId)}/bookmarks/${bookmark.id}`,
          { method: "DELETE" },
        );
        item.remove();
        if (
          getNotebookState() === session
          && !get("bookmark-list").childElementCount
          && !session.before
        ) {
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

export function syncReadingPosition(session, replaceInput = false) {
  const { position } = session.editor;
  const input = get("reading-page");
  if (replaceInput) input.value = position.draft;
  input.disabled = position.saving || position.saved === undefined;
  const page = input.valueAsNumber;
  get("save-reading-page").disabled = input.disabled || !input.validity.valid
    || !Number.isSafeInteger(page) || page === position.saved;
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

export async function saveReadingPosition(session, pageNumber) {
  const { paperId, editor: { position } } = session;
  position.revision++;
  position.saving = true;
  position.notice = "正在保存…";
  position.error = false;
  syncReadingPosition(session);
  try {
    const result = await request(`/papers/${encodeURIComponent(paperId)}/reading-position`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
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
    const notebookState = getNotebookState();
    if (notebookState?.editor.position === position) syncReadingPosition(notebookState, true);
  }
}

export async function loadNotebook(session, older = false) {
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
    if (getNotebookState() !== session) return;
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
    if (getNotebookState() !== session) return;
    status.textContent = `加载失败。${error.message}`;
    if (!session.editor.saved) get("note-message").textContent = "请重新加载这篇论文的笔记。";
    retry.hidden = false;
    retry.onclick = () => loadNotebook(session, older);
  } finally {
    session.loading = false;
    if (getNotebookState() === session) more.disabled = false;
  }
}

export function showNotebook(paperId, title, opener, onReturn = null) {
  if (!noteEditors.has(paperId)) {
    noteEditors.set(paperId, {
      draft: "",
      saved: null,
      review: null,
      notice: "",
      saving: false,
      position: { draft: "", saved: undefined, notice: "", error: false, saving: false, revision: 0 },
    });
  }
  const session = {
    paperId,
    opener,
    returnToTopic: getReadingPanel() === "topics",
    onReturn,
    editor: noteEditors.get(paperId),
    before: null,
    loading: false,
  };
  setNotebookState(session);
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

registerHooks({
  syncReadingPosition,
});

export function initNotebookListeners() {
  get("reading-page").addEventListener("input", (event) => {
    const notebookState = getNotebookState();
    if (!notebookState) return;
    const { position } = notebookState.editor;
    position.draft = event.target.value;
    position.notice = "";
    syncReadingPosition(notebookState);
  });

  get("reading-position-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const notebookState = getNotebookState();
    if (!notebookState || get("save-reading-page").disabled) return;
    void saveReadingPosition(notebookState, get("reading-page").valueAsNumber);
  });

  get("clear-reading-page").addEventListener("click", () => {
    const notebookState = getNotebookState();
    if (notebookState && !get("clear-reading-page").disabled) {
      void saveReadingPosition(notebookState, null);
    }
  });

  get("close-notebook").addEventListener("click", () => {
    const notebookState = getNotebookState();
    const { opener, returnToTopic, onReturn } = notebookState || {};
    setNotebookState(null);
    if (getReadingPanel() === "notebook" && returnToTopic) {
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
    const notebookState = getNotebookState();
    if (notebookState?.before) void loadNotebook(notebookState, true);
  });

  get("note-text").addEventListener("input", (event) => {
    const notebookState = getNotebookState();
    if (!notebookState) return;
    const { editor } = notebookState;
    editor.draft = event.target.value;
    if (editor.review === null) editor.notice = "";
    syncNoteEditor(editor);
  });

  get("notebook-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const notebookState = getNotebookState();
    if (!notebookState || get("save-note").disabled) return;
    const { paperId, editor } = notebookState;
    const url = `/papers/${encodeURIComponent(paperId)}/notebook`;
    editor.saving = true;
    editor.notice = "";
    syncNoteEditor(editor);
    try {
      editor.saved = await request(url, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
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
      if (getNotebookState()?.editor === editor) syncNoteEditor(editor, true);
    }
  });
}
