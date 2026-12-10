import { request } from "./api.js";
import { matchesPaperTitle } from "./library.js";
import { bookmarkItem, setReadingPanel, showNotebook } from "./notebook.js";
import {
  element,
  get,
  getReadingPanel,
  getTopicSession,
  hooks,
  registerHooks,
  selectionLimit,
  setNotebookState,
  setTopicSession,
  state,
  topicEditors,
} from "./state.js";
import { paperPdfLink } from "./viewer.js";

let topicListRequest = 0;

export function sameTopicContent(first, second) {
  return first.title.trim() === second.title && first.text === second.text;
}

export function applyTopicVersion(editor, topic) {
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

export function renderTopicEvidence(editor) {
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
      citation.paper_id,
      match[0],
      citation.page_number,
      citation.location_url,
      { split: true, paperTitle: citation.paper_title, quote: citation.text || "" },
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

export function syncTopicEditor(editor, loadText = false) {
  if (loadText) {
    get("topic-title").value = editor.title;
    get("topic-text").value = editor.text;
  }
  get("topics-title").textContent = editor.saved.title;
  const dirty = !sameTopicContent(editor, editor.saved);
  get("topic-save").disabled = editor.saving || !editor.title.trim() || !dirty;
  get("topic-edit-message").textContent = editor.saving
    ? "正在保存…"
    : editor.notice || (dirty ? "有未保存的改动。" : "");
  const review = editor.review;
  get("topic-version").hidden = !review;
  get("other-topic").textContent = review ? `${review.title}\n\n${review.text || "暂无小结。"}` : "";
  renderTopicEvidence(editor);
}

export function showTopicRename(open) {
  get("topic-rename").hidden = !open;
  get("rename-topic").setAttribute("aria-expanded", String(open));
}

export function setTopicSearch(open, focus = false) {
  const toggle = get("toggle-topic-search");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "返回小结" : "搜索专题";
  get("topic-search").hidden = !open;
  get("topic-detail").hidden = open;
  get("rename-topic").hidden = open;
  if (focus) (open ? get("topic-search-query") : toggle).focus();
}

export function highlightSearch(node, text, query) {
  const terms = query.normalize("NFKC").trim().split(/\s+/)
    .map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const pattern = new RegExp(terms.join("|"), "giu");
  const normalized = text.normalize("NFKC");
  const source = normalized.length === text.length ? normalized : text;
  let offset = 0;
  for (const match of source.matchAll(pattern)) {
    node.append(
      text.slice(offset, match.index),
      element("mark", text.slice(match.index, match.index + match[0].length)),
    );
    offset = match.index + match[0].length;
  }
  node.append(text.slice(offset));
}

export function topicSearchHit(hit, query) {
  const row = element("article", "", "topic-search-hit");
  const tags = {
    summary: "研究小结",
    note: "论文笔记",
    bookmark: "收藏引文",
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
      { split: true, paperTitle: hit.title, quote: hit.snippet || "" },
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

export async function runTopicSearch(session, query, older = false) {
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
    if (getTopicSession() !== session || search.request !== generation) return;
    results.append(...page.results.map((item) => topicSearchHit(item, query)));
    search.next = page.next_offset;
    more.hidden = search.next === null;
    status.textContent = results.childElementCount
      ? `已显示 ${results.childElementCount} 项结果`
      : "没有找到匹配的小结、笔记或引文。";
  } catch (error) {
    if (getTopicSession() === session && search.request === generation) {
      status.textContent = `搜索失败。${error.message}`;
    }
  } finally {
    if (getTopicSession() === session && search.request === generation) more.disabled = false;
  }
}

export function renderTopicPicker(session) {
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

export function topicBookmarkItem(session, bookmark) {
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
      if (getTopicSession() !== session || getReadingPanel() !== "topics") return;
      const field = get("topic-text");
      const at = field.selectionEnd;
      const marker = `〔证据 ${source.number}〕`;
      const adjacent = field.value.slice(Math.max(0, at - marker.length), at) === marker
        || field.value.startsWith(marker, at);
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

export function topicReadyPapers(session) {
  const members = new Set(session.papers.map(({ paper_id }) => paper_id));
  return (state.loaded ? state.papers : session.papers).filter(
    (paper) => members.has(paper.paper_id) && paper.status === "ready",
  );
}

export function syncTopicScope(session) {
  const ready = topicReadyPapers(session).length;
  get("topic-ask").hidden = ready === 0 || ready > selectionLimit;
  get("topic-scope").textContent = ready > selectionLimit
    ? `专题有 ${ready} 篇可问答论文，请在论文库选取最多 ${selectionLimit} 篇提问。`
    : ready > 0 && ready < session.papers.length ? `将使用 ${ready} 篇可问答论文。` : "";
}

export function topicPaper(session, paper) {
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
  details.addEventListener("toggle", () => {
    if (details.open) void load();
  });
  loadMore.addEventListener("click", () => {
    if (next) void load(true);
  });
  edit.addEventListener("click", () => showNotebook(paper.paper_id, paper.title, edit, () => {
    if (details.open) void load();
  }));
  remove.addEventListener("click", () => changeTopicPapers(session, paper));
  actions.append(paperPdfLink(paper.paper_id, "打开原文 ↗"), edit, remove);
  item.append(element("h5", paper.title));
  if (paper.status !== "ready") {
    item.append(element(
      "p",
      paper.status === "archived" ? "已归档" : "索引不可用",
      "feedback",
    ));
  }
  item.append(actions, details);
  return item;
}

export function renderTopicPapers(session) {
  const list = get("topic-papers");
  list.replaceChildren(...session.papers.map((paper) => topicPaper(session, paper)));
  get("find-topic-evidence").hidden = !session.papers.length;
  if (!session.papers.length) list.append(element("p", "还没有论文。", "feedback"));
  syncTopicScope(session);
  renderTopicPicker(session);
}

export async function changeTopicPapers(session, removed = null) {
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
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paper_ids: [...session.picked] }),
      });
      session.papers = updated.papers;
      session.picked.clear();
    }
    if (getTopicSession() !== session) return;
    renderTopicPapers(session);
    if (!removed) get("topic-picker").open = false;
    status.textContent = removed ? "已移出专题。" : "论文已加入专题。";
    if (getReadingPanel() === "topics") get("topic-papers-title").focus();
  } catch (error) {
    if (getTopicSession() === session) status.textContent = `保存失败。${error.message}`;
  } finally {
    session.savingPapers = false;
    if (getTopicSession() === session) get("topic-add").disabled = !session.picked.size;
  }
}

export async function showTopic(id, created = null) {
  const session = {
    id,
    url: `/topics/${id}`,
    picked: new Set(),
    savingPapers: false,
    search: { query: "", next: null, request: 0 },
  };
  setTopicSession(session);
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
    if (getTopicSession() !== session) return;
    session.editor = topicEditors.get(id) || {
      saved: null,
      notice: "",
      review: null,
      saving: false,
      evidence: new Map(),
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
    if (getTopicSession() === session) status.textContent = `加载失败。${error.message}`;
  }
}

export async function showTopicList() {
  setNotebookState(null);
  setTopicSession(null);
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
    if (generation !== topicListRequest || getTopicSession()) return;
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
    if (generation !== topicListRequest || getTopicSession()) return;
    const retry = element("button", "重新加载", "link-button");
    retry.type = "button";
    retry.addEventListener("click", showTopicList);
    list.replaceChildren(element("p", error.message, "feedback error"), retry);
  }
}

export function openTopicConversation(historyOpen) {
  const topicSession = getTopicSession();
  if (!topicSession?.papers) return;
  const ready = topicReadyPapers(topicSession);
  if (!historyOpen && (!ready.length || ready.length > selectionLimit)) return;
  state.selected = new Set(ready.length <= selectionLimit ? ready.map(({ paper_id }) => paper_id) : []);
  hooks.setTopicConversation?.(topicSession.editor.saved);
  hooks.setFollowUp?.(null);
  hooks.renderPapers?.();
  setReadingPanel(null);
  hooks.toggleHistory?.(historyOpen);
  if (!historyOpen) get("question").focus();
}

registerHooks({
  renderTopicPapers,
  syncTopicScope,
  renderTopicPicker,
});

export function initTopicsListeners() {
  get("toggle-topics").addEventListener("click", showTopicList);
  get("topic-back").addEventListener("click", showTopicList);
  get("toggle-topic-search").addEventListener("click", () => setTopicSearch(get("topic-search").hidden, true));

  get("topic-search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const query = get("topic-search-query").value.trim();
    const topicSession = getTopicSession();
    if (query && topicSession?.editor) void runTopicSearch(topicSession, query);
  });

  get("more-topic-search").addEventListener("click", () => {
    const topicSession = getTopicSession();
    if (topicSession?.search.next != null) {
      void runTopicSearch(topicSession, topicSession.search.query, true);
    }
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
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      if (input.value.trim() === title) input.value = "";
      if (!getTopicSession() && generation === topicListRequest) void showTopic(topic.id, topic);
    } catch (error) {
      if (!getTopicSession() && generation === topicListRequest) status.textContent = `新建失败。${error.message}`;
    } finally {
      button.disabled = false;
    }
  });

  get("topic-edit").addEventListener("input", () => {
    const editor = getTopicSession()?.editor;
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
    const topicSession = getTopicSession();
    if (topicSession?.editor && get("topic-evidence-preview").open) {
      renderTopicEvidence(topicSession.editor);
    }
  });

  get("topic-edit").addEventListener("submit", async (event) => {
    event.preventDefault();
    const topicSession = getTopicSession();
    if (!topicSession?.editor || get("topic-save").disabled) return;
    const { url, editor } = topicSession;
    editor.saving = true;
    editor.notice = "";
    syncTopicEditor(editor);
    try {
      const saved = await request(url, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: editor.title, text: editor.text, version: editor.saved.version }),
      });
      editor.saved = saved;
      editor.review = null;
      editor.notice = sameTopicContent(editor, saved) ? "已保存" : "";
      if (state.askTopic?.id === saved.id) hooks.setTopicConversation?.({ id: saved.id, title: saved.title });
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
      if (getTopicSession()?.editor === editor) syncTopicEditor(editor, true);
    }
  });

  get("topic-paper-filter").addEventListener("input", () => {
    const topicSession = getTopicSession();
    if (topicSession?.papers) renderTopicPicker(topicSession);
  });

  get("add-topic-papers").addEventListener("submit", (event) => {
    event.preventDefault();
    const topicSession = getTopicSession();
    if (topicSession?.papers) void changeTopicPapers(topicSession);
  });

  get("topic-ask").addEventListener("click", () => openTopicConversation(false));
  get("topic-history").addEventListener("click", () => openTopicConversation(true));

  get("open-current-topic").addEventListener("click", () => {
    setNotebookState(null);
    setReadingPanel("topics");
    void showTopic(state.askTopic.id);
  });

  get("exit-topic").addEventListener("click", () => {
    hooks.setTopicConversation?.(null);
    hooks.setFollowUp?.(null);
    const historyOpen = !get("history-form").hidden;
    hooks.toggleHistory?.(historyOpen);
    if (!historyOpen) get("question").focus();
  });

  get("delete-topic").addEventListener("click", async (event) => {
    const session = getTopicSession();
    if (!session?.editor || !window.confirm(`删除「${session.editor.saved.title}」及其研究小结？论文笔记和收藏会保留。`)) return;
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await request(session.url, { method: "DELETE" });
      topicEditors.delete(session.id);
      if (state.askTopic?.id === session.id) {
        hooks.setTopicConversation?.(null);
        hooks.setFollowUp?.(null);
        hooks.toggleHistory?.(false);
      }
      if (getTopicSession() === session && getReadingPanel() === "topics") void showTopicList();
    } catch (error) {
      if (getTopicSession() === session) get("topic-edit-message").textContent = `删除失败。${error.message}`;
    } finally {
      button.disabled = false;
    }
  });
}
