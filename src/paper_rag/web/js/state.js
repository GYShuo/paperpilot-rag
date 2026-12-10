export const get = (id) => document.getElementById(id);
export const selectionLimit = 8;
export const SVG_NS = "http://www.w3.org/2000/svg";

export const state = {
  papers: [],
  displayedPapers: [],
  selected: new Set(),
  loaded: false,
  listError: "",
  uploading: false,
  asking: false,
  followUp: null,
  askTopic: null,
  activeImports: new Set(),
  selectAfterImport: new Set(),
};

export const sourcePaneState = {
  open: false,
  paperId: null,
  title: "",
  page: null,
  pageCount: null,
  url: "",
  isTable: false,
  zoom: 1.0,
  quote: "",
  fallbackText: "",
  box: null,
  quad: null,
  requestId: 0,
  strategy: "none",
  opener: null,
  savingPage: false,
};

export const noteEditors = new Map();
export const topicEditors = new Map();
export const liveHistoryIds = new Set();

export const historyDate = new Intl.DateTimeFormat("zh-CN", {
  dateStyle: "medium",
  timeStyle: "short",
});

export const compact = typeof matchMedia === "function"
  ? matchMedia("(max-width: 740px)")
  : { matches: false, addEventListener() {} };

let readingPanel = null;
let notebookState = null;
let topicSession = null;
let askAbortController = null;

export function getReadingPanel() {
  return readingPanel;
}

export function setReadingPanelState(panel) {
  readingPanel = panel;
}

export function getNotebookState() {
  return notebookState;
}

export function setNotebookState(session) {
  notebookState = session;
}

export function getTopicSession() {
  return topicSession;
}

export function setTopicSession(session) {
  topicSession = session;
}

export function getAskAbortController() {
  return askAbortController;
}

export function setAskAbortController(controller) {
  askAbortController = controller;
}

export const hooks = {};

export function registerHooks(entries) {
  Object.assign(hooks, entries);
}

export function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value) node.textContent = value;
  if (className) node.className = className;
  return node;
}

export function setSvgPaths(svg, specs) {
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
