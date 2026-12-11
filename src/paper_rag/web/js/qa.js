import { consumeAskStream, formatRetryAfterMessage, request } from "./api.js";
import { describeModel, refreshPapers, renderPapers, showLibrary, showModel } from "./library.js";
import { showNotebook } from "./notebook.js";
import {
  compact,
  element,
  get,
  getAskAbortController,
  getReadingPanel,
  historyDate,
  liveHistoryIds,
  registerHooks,
  selectionLimit,
  setAskAbortController,
  setSvgPaths,
  state,
} from "./state.js";
import { paperPdfLink } from "./viewer.js";

let readingRequest = 0;
let readingBefore = null;
let readingQuery = "";

export function syncSendControl(count, scopeChanged) {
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

export function syncSelection() {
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
  const scopeChanged = followUp && (followUp.paperIds.length !== count
    || followUp.paperIds.some((id) => !state.selected.has(id)));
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

export function scrollTo(node) {
  const thread = get("thread");
  thread.scrollTop += node.getBoundingClientRect().top - thread.getBoundingClientRect().top - 12;
}

export function messageCard(speaker, text, className) {
  const item = element("article", "", `message ${className}`);
  const body = element("div", text, "message-body");
  item.append(element("h3", speaker), body);
  return { item, body };
}

export function message(speaker, text, className) {
  get("welcome").hidden = true;
  const { item, body } = messageCard(speaker, text, className);
  get("messages").append(item);
  scrollTo(item);
  return { item, body };
}

export function shortTraceModel(name) {
  return String(name || "").split(/[\\/]/).filter(Boolean).at(-1) || String(name || "");
}

export function renderStreamStage(body, stageName, seenStages) {
  if (stageName && seenStages[seenStages.length - 1] !== stageName) {
    seenStages.push(stageName);
  }
  const existingStages = body.querySelector?.(".stream-stages");
  const container = existingStages || element("div", "", "stream-stages");
  if (!existingStages) {
    container.setAttribute("role", "status");
    body.prepend(container);
  }
  const pills = [];
  for (const [index, name] of seenStages.entries()) {
    const isActive = index === seenStages.length - 1;
    const pill = element("span", "", `stage-pill ${isActive ? "is-active" : "is-done"}`);
    const dot = element("span", "", "stage-dot");
    dot.setAttribute("aria-hidden", "true");
    pill.append(dot, name);
    pills.push(pill);
  }
  container.replaceChildren(...pills);
}

export function renderStreamDelta(body, payload) {
  const reset = Boolean(payload?.reset);
  const deltaText = typeof payload?.text === "string" ? payload.text : "";
  if (!reset && !deltaText) return;

  let draft = body.querySelector?.(".stream-draft");
  let textNode = draft?.querySelector?.(".stream-draft-text");
  if (!draft || !textNode) {
    if (!deltaText) return;
    draft = element("div", "", "stream-draft");
    const head = element("div", "", "stream-draft-head");
    const badge = element("span", "实时草稿 · 待核对原文", "stream-draft-badge");
    head.append(badge);
    textNode = element("p", "", "stream-draft-text");
    const contentNode = element("span", "", "stream-draft-content");
    const cursor = element("span", "", "stream-cursor");
    cursor.setAttribute("aria-hidden", "true");
    textNode.append(contentNode, cursor);
    draft.append(head, textNode);
    body.append(draft);
  }

  const contentNode = textNode.querySelector?.(".stream-draft-content");
  if (!contentNode) return;
  if (reset) {
    contentNode.textContent = "";
  }
  if (deltaText) {
    contentNode.textContent = `${contentNode.textContent}${deltaText}`;
    const thread = get("thread");
    if (thread && thread.scrollHeight - thread.scrollTop - thread.clientHeight < 96) {
      thread.scrollTop = thread.scrollHeight;
    }
  }
}

export function renderTracePanel(trace) {
  if (!trace) return null;
  const details = element("details", "", "rag-trace");
  const modeLabels = {
    single: "单篇混合检索",
    comparison: "跨篇对比检索",
    study_scope: "实验边界双路检索",
    table_arithmetic: "表格算术快路径",
  };
  const modeLabel = modeLabels[trace.mode] || trace.mode || "混合检索";
  const rerankLabel = trace.reranker_enabled ? " + 精排" : "";
  const totalSec = trace.timings?.total_ms != null
    ? `${(Number(trace.timings.total_ms) / 1000).toFixed(2)}s`
    : "";
  const summaryParts = [
    "检索诊断",
    `${modeLabel}${rerankLabel}`,
    `装入 ${trace.packed_count ?? 0}/${trace.candidate_count ?? 0} 段`,
    totalSec,
  ].filter(Boolean);
  details.append(element("summary", summaryParts.join(" · "), "rag-trace-summary"));

  const panel = element("div", "", "rag-trace-body");
  const metrics = element("div", "", "rag-trace-metrics");
  const addMetric = (label, value, extraClass = "") => {
    if (value === null || value === undefined || value === "") return;
    const chip = element("span", "", `rag-trace-pill ${extraClass}`.trim());
    chip.append(
      element("span", label, "rag-trace-pill-key"),
      element("span", String(value), "rag-trace-pill-val"),
    );
    metrics.append(chip);
  };

  if (trace.translated_query) addMetric("检索查询", trace.translated_query, "rag-trace-pill-wide");
  if (trace.embedding_model) addMetric("向量模型", shortTraceModel(trace.embedding_model));
  if (trace.reranker_enabled) {
    const topN = trace.reranker_top_n ? ` (Top-${trace.reranker_top_n})` : "";
    addMetric("精排模型", `${shortTraceModel(trace.reranker_model)}${topN}`, "is-rerank");
  } else {
    addMetric("精排", "未启用");
  }

  if (trace.tokens?.context_budget) {
    addMetric("上下文", `${trace.tokens.context_tokens ?? 0} / ${trace.tokens.context_budget} tok`);
  }
  if (trace.tokens?.total_tokens != null) {
    addMetric(
      "LLM 用量",
      `${trace.tokens.prompt_tokens ?? 0}+${trace.tokens.completion_tokens ?? 0}=${trace.tokens.total_tokens} tok`,
    );
  }
  if (trace.timings) {
    const t = trace.timings;
    addMetric(
      "耗时",
      `索引 ${Math.round(t.index_ms || 0)}ms · 检索 ${Math.round(t.retrieval_ms || 0)}ms · 生成 ${Math.round(t.generation_ms || 0)}ms`,
    );
  }
  panel.append(metrics);

  if (trace.candidates?.length) {
    const list = element("div", "", "rag-trace-candidates");
    for (const candidate of trace.candidates) {
      const row = element("div", "", "rag-trace-row");
      const rowHead = element("div", "", "rag-trace-row-head");

      rowHead.append(element("span", `#${candidate.final_rank}`, "pill-badge rag-trace-rank"));
      if (
        candidate.initial_rank != null
        && candidate.initial_rank !== candidate.final_rank
      ) {
        const diff = candidate.initial_rank - candidate.final_rank;
        const deltaClass = diff > 0 ? "rag-trace-delta-up" : "rag-trace-delta-down";
        rowHead.append(
          element("span", `${diff > 0 ? "↑" : "↓"}${Math.abs(diff)}`, `pill-badge ${deltaClass}`),
        );
      }
      if (candidate.dense_rank != null) {
        rowHead.append(element("span", `Dense #${candidate.dense_rank}`, "pill-badge"));
      }
      if (candidate.bm25_rank != null) {
        rowHead.append(element("span", `BM25 #${candidate.bm25_rank}`, "pill-badge"));
      }
      if (candidate.rerank_score != null) {
        rowHead.append(element("span", `精排 ${Number(candidate.rerank_score).toFixed(2)}`, "pill-badge"));
      } else {
        rowHead.append(element("span", `RRF ${Number(candidate.score || 0).toFixed(3)}`, "pill-badge"));
      }

      if (candidate.cited) {
        rowHead.append(
          element(
            "span",
            candidate.evidence_id ? `已引用 [${candidate.evidence_id}]` : "已引用",
            "pill-badge pill-badge-emerald",
          ),
        );
      } else if (candidate.packed) {
        rowHead.append(element("span", "已装入上下文", "pill-badge pill-badge-accent"));
      } else {
        rowHead.append(element("span", "未装入", "pill-badge"));
      }

      if (candidate.paper_id && candidate.page_number) {
        const pageLink = paperPdfLink(
          candidate.paper_id,
          `第 ${candidate.page_number} 页`,
          candidate.page_number,
          null,
          {
            split: true,
            paperTitle: candidate.paper_title,
            quote: candidate.preview,
          },
        );
        pageLink.className = "pill-chip rag-trace-page-link";
        rowHead.append(pageLink);
      }

      row.append(rowHead);
      if (candidate.paper_title || candidate.preview) {
        const titlePrefix = candidate.paper_title ? `${candidate.paper_title} · ` : "";
        row.append(element("p", `${titlePrefix}${candidate.preview || ""}`, "rag-trace-preview"));
      }
      list.append(row);
    }
    panel.append(list);
  }

  details.append(panel);
  return details;
}

export function bookmarkControl(historyId, evidenceId) {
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

export function referenceButton(id, details) {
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

export function showCitations(item, citations, historyId) {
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
          citation.paper_id,
          "定位表格行",
          page,
          locationUrl,
          { split: true, paperTitle: title, fallbackText: citation.text || "" },
        ));
      }
      actions.append(paperPdfLink(
        citation.paper_id,
        pdfLabel,
        page,
        null,
        { split: true, paperTitle: title, quote: citation.text || "" },
      ));
      if (historyId) actions.append(bookmarkControl(historyId, id));
      details.append(actions);
    }
    references.set(id, {
      details,
      label,
      page,
      paperId: citation.paper_id,
      paperTitle: title,
      isTable,
      locationUrl,
      text: citation.text || "",
    });
    list.append(details);
  }
  item.append(list);
  return references;
}

export function showAnswer(item, body, result, historyId) {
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
            {
              split: true,
              paperTitle: source.paperTitle,
              quote: quote || "",
              fallbackText: source.text || "",
            },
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

export function showPaperScope(node, papers) {
  node.textContent = `检索范围 · ${papers.map(({ title }) => title).join("、")}`;
}

export function syncLiveQuestions() {
  for (const messageNode of get("messages").children) {
    messageNode.hidden = Boolean(state.askTopic && messageNode.dataset.topicId !== String(state.askTopic.id));
  }
}

export function setTopicConversation(topic) {
  state.askTopic = topic ? { id: topic.id, title: topic.title } : null;
  get("topic-conversation").hidden = !topic;
  get("topic-conversation-title").textContent = topic ? `专题 · ${topic.title}` : "";
  syncLiveQuestions();
}

export function setFollowUp(anchor) {
  state.followUp = anchor;
  get("follow-up-context").hidden = !anchor;
  const label = get("follow-up-label");
  label.textContent = anchor ? `追问自 · ${anchor.question}` : "";
  label.title = anchor?.question || "";
  syncSelection();
}

export function showFollowUpDetails(item, question, result) {
  if (result.topic) {
    item.append(element("p", `专题 · ${result.topic.title}`, "question-papers"));
  }
  if (!result.follow_up) return;
  item.append(element("p", `追问自 · ${result.follow_up.question}`, "question-papers"));
  if (result.resolved_question && result.resolved_question !== question) {
    item.append(element("p", `检索问题 · ${result.resolved_question}`, "question-papers"));
  }
}

export function downloadReading(question, result, date) {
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
    const label = [
      citation.evidence_id,
      title,
      `第 ${citation.page_number} 页`,
      citation.ocr && "OCR 转录",
    ].filter(Boolean).join(" · ");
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

export function addReadingActions(item, question, result, date, historyId) {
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
  const tracePanel = renderTracePanel(result.trace);
  if (tracePanel) item.append(tracePanel);
  item.append(actions);
}

export function renderReading(entry) {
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

export async function loadReadingHistory({ older = false } = {}) {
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
    status.textContent = readingQuery
      ? "没有找到匹配的阅读记录。"
      : state.askTopic ? "这个专题还没有问答。" : "还没有阅读记录。";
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

export function toggleHistory(open) {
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

registerHooks({
  syncSelection,
  setTopicConversation,
  setFollowUp,
  toggleHistory,
});

export function initQaListeners() {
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
    const askAbortController = getAskAbortController();
    if (state.asking && askAbortController) {
      askAbortController.abort();
    }
  });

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
    setAskAbortController(controller);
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
          question,
          paper_ids: paperIds,
          save_to_history: true,
          follow_up_to: followUp?.id,
          topic_id: askTopic?.id,
        }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const errData = await response.json().catch(() => null);
        const errorCode = response.headers?.get?.("X-PaperPilot-Error") ?? null;
        if (response.status === 429) {
          const retryAfter = response.headers.get("Retry-After");
          throw Object.assign(
            new Error(formatRetryAfterMessage(retryAfter)),
            { status: 429, code: errorCode },
          );
        }
        const detail = errData?.detail;
        const errMessage = Array.isArray(detail)
          ? detail.map((entry) => entry.msg).filter(Boolean).join("，")
          : typeof detail === "string" ? detail : "";
        throw Object.assign(
          new Error(errMessage || `请求失败（${response.status}）`),
          { status: response.status, code: errorCode },
        );
      }

      const result = await consumeAskStream(
        response,
        (stageName) => {
          renderStreamStage(body, stageName, seenStages);
        },
        (deltaPayload) => {
          renderStreamDelta(body, deltaPayload);
        },
      );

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
      const showCalculation = result.calculations?.length && !getReadingPanel()
        && get("history-form").hidden && !item.hidden
        && thread.scrollHeight - thread.scrollTop - thread.clientHeight < 24;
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
      } else if (error?.code === "index_model_mismatch") {
        body.textContent = `索引需重建。${error.message} 请在左侧论文库点击「重建索引」或「全部重建」后重试。`;
        body.classList.add("error");
        void refreshPapers();
      } else {
        body.textContent = `提问失败。${error.message}`;
        body.classList.add("error");
      }
      if (!questionInput.value.trim() && !state.followUp && state.askTopic?.id === askTopic?.id) {
        questionInput.value = question;
        if (followUp) setFollowUp(followUp);
      }
    } finally {
      if (getAskAbortController() === controller) {
        setAskAbortController(null);
      }
      state.asking = false;
      syncSelection();
    }
  });
}
