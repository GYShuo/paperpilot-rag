import json
import re
import shutil
import subprocess
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from paper_rag.api.pdf_location import render_pdf_location
from paper_rag.api.web import app as workspace_app
from paper_rag.schemas import PageRegion

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "src" / "paper_rag" / "web"


def _node_bin() -> str:
    return shutil.which("node") or "/opt/homebrew/bin/node"


JS_FILES = (
    "state.js",
    "api.js",
    "viewer.js",
    "library.js",
    "notebook.js",
    "topics.js",
    "qa.js",
    "main.js",
)


def test_workspace_js_syntax_valid():
    assert not (WEB_DIR / "workspace.js").exists()
    for filename in JS_FILES:
        result = subprocess.run(
            [_node_bin(), "--check", str(WEB_DIR / "js" / filename)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"{filename}: {result.stderr}"


def test_workspace_routes_capsule_css_and_pdf_location_csp():
    client = TestClient(workspace_app)

    html = client.get("/workspace").text
    assert 'id="source-frame"' not in html
    for expected in (
        "PaperPilot",
        "研究专题",
        "搜索专题",
        'data-question="所选论文的用户实验各有多少名参与者？"',
        'accept=".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg"',
        'id="model-health"',
        'id="model-status"',
        'id="retry-model-health"',
        'id="runtime-popover"',
        'id="paper-sort"',
        'id="source-pane"',
        'id="source-viewport"',
        'id="source-canvas-stage"',
        'id="source-page-image"',
        'id="source-highlights"',
        'id="source-prev-page"',
        'id="source-next-page"',
        'id="source-zoom-label"',
        'id="split-set-reading-page"',
        'id="split-open-tab"',
        'id="close-source-pane"',
        'id="toggle-source-pane"',
        'id="reindex-banner"',
        'id="send"',
        "/workspace/css/tokens.css",
        "/workspace/css/layout.css",
        "/workspace/css/library.css",
        "/workspace/css/qa.css",
        "/workspace/css/panels.css",
        "/workspace/css/responsive.css",
        "/workspace/js/main.js",
    ):
        assert expected in html

    css_resp = client.get("/workspace/css/tokens.css")
    assert css_resp.status_code == 200
    assert css_resp.headers["content-type"].startswith("text/css")
    assert client.get("/workspace/css/unknown.css").status_code == 404

    js_resp = client.get("/workspace/js/main.js")
    assert js_resp.status_code == 200
    assert js_resp.headers["content-type"].startswith("application/javascript")
    assert client.get("/workspace/js/unknown.js").status_code == 404
    assert client.get("/workspace/app.js").status_code == 200

    css = client.get("/workspace/styles.css").text
    assert "--radius-pill: 999px;" in css
    assert ".layout.has-source-pane" in css
    assert "@media (max-width: 980px)" in css
    assert "@media (max-width: 540px)" in css
    assert ".runtime-popover" in css
    assert ".model-status.is-ready" in css
    assert ".model-status.is-unavailable" in css
    assert ".send.is-stop" in css
    assert ".paper-reindex-badge" in css
    assert ".paper-reindex-needed" in css
    assert ".reindex-banner" in css

    with pymupdf.open() as document:
        page = document.new_page(width=400, height=300)
        page.insert_text((60, 120), "Row sample")
        pdf_bytes = document.tobytes()

    location_html = render_pdf_location(
        pdf_bytes,
        1,
        PageRegion(left=0.1, top=0.3, right=0.8, bottom=0.5),
        "Capsule Test Paper",
        "/papers/p1/pdf#page=1",
    )
    assert "<script" not in location_html.lower()
    assert "border-radius: 999px;" in location_html
    assert ".btn-primary" in location_html
    assert ".magnify" in location_html
    assert ".page-tag" in location_html


def test_workspace_js_e2e_dom_interactions(tmp_path):
    harness_path = tmp_path / "workspace_e2e.mjs"
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")

    harness = r"""
import assert from "node:assert/strict";
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const htmlPath = process.argv[2];
const mainJsPath = process.argv[3];
const html = fs.readFileSync(htmlPath, "utf8");

class ClassList {
  constructor(el) {
    this.el = el;
    this.set = new Set();
  }
  _syncFromAttr(val) {
    this.set = new Set(String(val || "").trim().split(/\s+/).filter(Boolean));
  }
  _syncToAttr() {
    this.el._attrs.class = [...this.set].join(" ");
  }
  add(...names) {
    for (const n of names) if (n) this.set.add(n);
    this._syncToAttr();
  }
  remove(...names) {
    for (const n of names) this.set.delete(n);
    this._syncToAttr();
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this.set.has(name)) this.set.delete(name);
      else this.set.add(name);
    } else if (force) {
      this.set.add(name);
    } else {
      this.set.delete(name);
    }
    this._syncToAttr();
    return this.set.has(name);
  }
  contains(name) {
    return this.set.has(name);
  }
}

class FakeEvent {
  constructor(type, init = {}) {
    this.type = type;
    this.bubbles = Boolean(init.bubbles);
    this.cancelable = init.cancelable !== false;
    this.defaultPrevented = false;
    this._stopped = false;
    this.target = init.target || null;
    this.currentTarget = null;
    this.key = init.key || "";
    this.keyCode = init.keyCode ?? 0;
    this.shiftKey = Boolean(init.shiftKey);
    this.ctrlKey = Boolean(init.ctrlKey);
    this.metaKey = Boolean(init.metaKey);
    this.altKey = Boolean(init.altKey);
    this.button = init.button ?? 0;
    this.isComposing = Boolean(init.isComposing);
    this.dataTransfer = init.dataTransfer || { files: [] };
  }
  preventDefault() {
    if (this.cancelable) this.defaultPrevented = true;
  }
  stopPropagation() {
    this._stopped = true;
  }
}

class FakeNode {
  constructor(tagName, ownerDocument, ns = null) {
    this.tagName = String(tagName || "").toUpperCase();
    this.ownerDocument = ownerDocument;
    this.namespaceURI = ns;
    this.children = [];
    this.parentNode = null;
    this._attrs = {};
    this.dataset = new Proxy({}, {
      get: (_, prop) => {
        const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
        return this._attrs[attr];
      },
      set: (_, prop, val) => {
        const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
        this._attrs[attr] = String(val);
        return true;
      },
    });
    this.listeners = new Map();
    this.classList = new ClassList(this);
    this._textContent = "";
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.open = false;
    this._value = "";
    this.type = this.tagName === "BUTTON" ? "submit" : "";
    this.tabIndex = -1;
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollHeight = 400;
    this.clientHeight = 400;
    this.clientWidth = 400;
    this._scrollToCalls = [];
    this.maxLength = 20000;
    this.selectionEnd = 0;
    this.validity = { valid: true };
    this.style = {};
    this._href = "";
    this._src = "";
    this.complete = false;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
    this.onload = null;
    this.onerror = null;
  }
  get id() {
    return this._attrs.id || "";
  }
  set id(v) {
    this._attrs.id = String(v);
    if (this.isConnected) this.ownerDocument._indexId(this);
  }
  get className() {
    return this._attrs.class || "";
  }
  set className(v) {
    this.classList._syncFromAttr(v);
    this._attrs.class = String(v || "");
  }
  get value() {
    return this._value;
  }
  set value(v) {
    this._value = v === null || v === undefined ? "" : String(v);
  }
  get valueAsNumber() {
    const n = Number(this._value);
    return this._value === "" || !Number.isFinite(n) ? NaN : n;
  }
  get href() {
    if (this._href) return this._href;
    return this._attrs.href || "";
  }
  set href(v) {
    this._href = String(v);
    this._attrs.href = String(v);
    this._hash = this._href.includes("#") ? "#" + this._href.split("#")[1] : "";
  }
  get hash() {
    return this._hash || "";
  }
  set hash(v) {
    const clean = v ? (String(v).startsWith("#") ? String(v) : `#${v}`) : "";
    this._hash = clean;
    const base = (this._href || "").split("#")[0];
    this._href = base + clean;
    this._attrs.href = this._href;
  }
  get src() {
    return this._src || this._attrs.src || "";
  }
  set src(v) {
    const val = String(v ?? "");
    this._src = val;
    if (val) this._attrs.src = val;
    else delete this._attrs.src;
    if (this.tagName === "IMG") {
      this.complete = false;
      this.naturalWidth = 0;
      this.naturalHeight = 0;
      if (val && val !== "about:blank") {
        const scheduledSrc = val;
        queueMicrotask(() => {
          if (this._src !== scheduledSrc) return;
          if (scheduledSrc.includes("error=1")) {
            this.complete = true;
            this.naturalWidth = 0;
            this.naturalHeight = 0;
            if (typeof this.onerror === "function") this.onerror(new FakeEvent("error"));
            this.dispatchEvent(new FakeEvent("error"));
          } else {
            this.complete = true;
            this.naturalWidth = 1200;
            this.naturalHeight = 1600;
            if (typeof this.onload === "function") this.onload(new FakeEvent("load"));
            this.dispatchEvent(new FakeEvent("load"));
          }
        });
      }
    }
  }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === this.ownerDocument.documentElement) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  get childElementCount() {
    return this.children.length;
  }
  get lastElementChild() {
    return this.children[this.children.length - 1] || null;
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.children = [];
    this._textContent = v === null || v === undefined ? "" : String(v);
  }
  setAttribute(name, val) {
    const k = String(name);
    const v = String(val);
    this._attrs[k] = v;
    if (k === "id") this.id = v;
    else if (k === "class") this.className = v;
    else if (k === "hidden") this.hidden = true;
    else if (k === "disabled") this.disabled = true;
    else if (k === "type") this.type = v;
    else if (k === "value") this._value = v;
    else if (k === "href") this.href = v;
    else if (k === "src") this.src = v;
    else if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = v;
    }
  }
  getAttribute(name) {
    if (name === "src") return this._src || this._attrs.src || null;
    if (name === "href") return this._href || this._attrs.href || null;
    if (name in this._attrs) return this._attrs[name];
    return null;
  }
  removeAttribute(name) {
    delete this._attrs[name];
    if (name === "hidden") this.hidden = false;
    if (name === "disabled") this.disabled = false;
    if (name === "src") {
      this._src = "";
      if (this.tagName === "IMG") {
        this.complete = false;
        this.naturalWidth = 0;
        this.naturalHeight = 0;
      }
    }
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n === null || n === undefined) continue;
      if (typeof n === "string") {
        this._textContent += n;
      } else {
        if (n.parentNode) n.parentNode._removeChild(n);
        n.parentNode = this;
        this.children.push(n);
        this.ownerDocument._reindexSubtree(n);
      }
    }
  }
  prepend(...nodes) {
    const items = [];
    for (const n of nodes) {
      if (typeof n === "string") continue;
      if (n.parentNode) n.parentNode._removeChild(n);
      n.parentNode = this;
      items.push(n);
      this.ownerDocument._reindexSubtree(n);
    }
    this.children.unshift(...items);
  }
  replaceChildren(...nodes) {
    this.children = [];
    this._textContent = "";
    this.append(...nodes);
  }
  _removeChild(node) {
    const idx = this.children.indexOf(node);
    if (idx !== -1) this.children.splice(idx, 1);
    node.parentNode = null;
  }
  remove() {
    if (this.parentNode) this.parentNode._removeChild(this);
  }
  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const list = this.listeners.get(type);
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx !== -1) list.splice(idx, 1);
  }
  dispatchEvent(event) {
    event.target = event.target || this;
    let cur = this;
    let reachedDocEl = false;
    while (cur) {
      if (cur === this.ownerDocument?.documentElement) reachedDocEl = true;
      event.currentTarget = cur;
      const list = cur.listeners.get(event.type) || [];
      for (const fn of [...list]) {
        fn.call(cur, event);
      }
      if (!event.bubbles || event._stopped) break;
      cur = cur.parentNode;
    }
    if (event.bubbles && !event._stopped && reachedDocEl && this.ownerDocument) {
      event.currentTarget = this.ownerDocument;
      const docList = this.ownerDocument.listeners.get(event.type) || [];
      for (const fn of [...docList]) {
        fn.call(this.ownerDocument, event);
      }
    }
    return !event.defaultPrevented;
  }
  click() {
    if (this.disabled) return;
    const ev = new FakeEvent("click", { bubbles: true, cancelable: true });
    this.dispatchEvent(ev);
    if (!ev.defaultPrevented && this.tagName === "BUTTON" && this.type === "submit") {
      const form = this.closest("form");
      if (form) form.requestSubmit();
    }
    if (!ev.defaultPrevented && this.tagName === "INPUT" && this.type === "checkbox") {
      this.checked = !this.checked;
      this.dispatchEvent(new FakeEvent("change", { bubbles: true }));
    }
  }
  requestSubmit() {
    const ev = new FakeEvent("submit", { bubbles: false, cancelable: true });
    this.dispatchEvent(ev);
  }
  focus() {
    this.ownerDocument.activeElement = this;
  }
  select() {}
  setRangeText(text, start, end) {
    const cur = this._value;
    this._value = cur.slice(0, start) + text + cur.slice(end);
    this.selectionEnd = start + text.length;
  }
  scrollTo(optsOrX, y) {
    if (optsOrX && typeof optsOrX === "object") {
      if (Number.isFinite(optsOrX.top)) this.scrollTop = optsOrX.top;
      if (Number.isFinite(optsOrX.left)) this.scrollLeft = optsOrX.left;
      this._scrollToCalls.push(optsOrX);
    } else {
      if (Number.isFinite(optsOrX)) this.scrollLeft = optsOrX;
      if (Number.isFinite(y)) this.scrollTop = y;
      this._scrollToCalls.push({ left: optsOrX, top: y });
    }
  }
  getBoundingClientRect() {
    if (this.classList.contains("source-highlight-mark")) {
      const topPct = parseFloat(this.style.top || "0") || 0;
      const leftPct = parseFloat(this.style.left || "0") || 0;
      const widthPct = parseFloat(this.style.width || "10") || 10;
      const heightPct = parseFloat(this.style.height || "4") || 4;
      const stageW = 1000;
      const stageH = 1400;
      return {
        top: (topPct / 100) * stageH,
        left: (leftPct / 100) * stageW,
        width: (widthPct / 100) * stageW,
        height: (heightPct / 100) * stageH,
      };
    }
    return { top: 0, left: 0, width: 100, height: 24 };
  }
  getClientRects() {
    return this.hidden ? [] : [{ top: 0, left: 0, width: 100, height: 24 }];
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (_matches(cur, selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  querySelectorAll(selector) {
    const trimmed = selector.trim();
    if (trimmed.startsWith(":scope > ")) {
      const rest = trimmed.slice(9).trim();
      return this.children.filter((child) => _matches(child, rest));
    }
    const parts = trimmed.split(/\s+/).filter(Boolean);
    if (parts.length <= 1) {
      const out = [];
      const walk = (node) => {
        for (const child of node.children) {
          if (_matches(child, selector)) out.push(child);
          walk(child);
        }
      };
      walk(this);
      return out;
    }
    const last = parts[parts.length - 1];
    const ancestors = parts.slice(0, -1);
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (_matches(child, last)) {
          let cur = child.parentNode;
          let idx = ancestors.length - 1;
          while (cur && idx >= 0) {
            if (_matches(cur, ancestors[idx])) idx--;
            cur = cur.parentNode;
          }
          if (idx < 0) out.push(child);
        }
        walk(child);
      }
    };
    walk(this);
    return out;
  }
}

function _matches(el, selector) {
  let sel = selector.trim();
  if (sel.startsWith(":scope > ")) sel = sel.slice(9).trim();
  if (sel === ":not([hidden])") return !el.hidden;
  if (sel.startsWith(".")) {
    const [clsPart, attrPart] = sel.slice(1).split("[");
    for (const cls of clsPart.split(".")) {
      if (cls && !el.classList.contains(cls)) return false;
    }
    if (attrPart === "open]") return Boolean(el.open);
    return true;
  }
  const attrMatch = sel.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
  if (attrMatch) {
    const [, attr, val] = attrMatch;
    if (val === undefined) return attr in el._attrs;
    return el.getAttribute(attr) === val;
  }
  return el.tagName === sel.toUpperCase();
}

class FakeDocument {
  constructor() {
    this.title = "";
    this.activeElement = null;
    this.ids = new Map();
    this.listeners = new Map();
    this.documentElement = new FakeNode("html", this);
    this.body = new FakeNode("body", this);
    this.documentElement.append(this.body);
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const list = this.listeners.get(type);
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx !== -1) list.splice(idx, 1);
  }
  dispatchEvent(event) {
    event.target = event.target || this;
    event.currentTarget = this;
    const list = this.listeners.get(event.type) || [];
    for (const fn of [...list]) {
      fn.call(this, event);
    }
    return !event.defaultPrevented;
  }
  _indexId(node) {
    if (node.id) this.ids.set(node.id, node);
  }
  _reindexSubtree(node) {
    this._indexId(node);
    for (const c of node.children) this._reindexSubtree(c);
  }
  getElementById(id) {
    return this.ids.get(id) || null;
  }
  createElement(tag) {
    return new FakeNode(tag, this);
  }
  createElementNS(ns, tag) {
    return new FakeNode(tag, this, ns);
  }
  querySelector(sel) {
    return this.documentElement.querySelector(sel);
  }
  querySelectorAll(sel) {
    return this.documentElement.querySelectorAll(sel);
  }
}

function parseHtmlIntoDocument(markup) {
  const doc = new FakeDocument();
  const bodyMatch = markup.match(/<body>([\s\S]*)<\/body>/i);
  const content = bodyMatch ? bodyMatch[1] : markup;
  const stack = [doc.body];
  const voidTags = new Set(["input", "img", "meta", "link", "br", "hr"]);
  const tokenRe = /<!--[\s\S]*?-->|<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(content)) !== null) {
    if (m[1]) {
      const closing = m[1].toLowerCase();
      while (stack.length > 1 && stack[stack.length - 1].tagName.toLowerCase() !== closing) {
        stack.pop();
      }
      if (stack.length > 1) {
        const popped = stack.pop();
        if (popped.tagName === "SELECT" && !("value" in popped._attrs)) {
          const opts = popped.children.filter((c) => c.tagName === "OPTION");
          const selectedOpt = opts.find((o) => "selected" in o._attrs) || opts[0];
          if (selectedOpt) {
            popped._value = "value" in selectedOpt._attrs ? selectedOpt._attrs.value : selectedOpt.textContent;
          }
        }
      }
    } else if (m[2]) {
      const tag = m[2].toLowerCase();
      if (tag === "script") {
        const endIdx = content.indexOf("</script>", tokenRe.lastIndex);
        if (endIdx !== -1) tokenRe.lastIndex = endIdx + 9;
        continue;
      }
      const rawAttrs = m[3] || "";
      const selfClosing = rawAttrs.trim().endsWith("/") || voidTags.has(tag);
      const ns = tag === "svg" || stack[stack.length - 1].namespaceURI === "http://www.w3.org/2000/svg"
        ? "http://www.w3.org/2000/svg" : null;
      const node = new FakeNode(tag, doc, ns);
      const attrRe = /([a-zA-Z0-9:-]+)(?:="([^"]*)")?/g;
      let am;
      while ((am = attrRe.exec(rawAttrs)) !== null) {
        const name = am[1];
        if (name === "/") continue;
        const val = am[2] !== undefined ? am[2] : "";
        node.setAttribute(name, val);
      }
      stack[stack.length - 1].append(node);
      if (!selfClosing) stack.push(node);
    } else if (m[4]) {
      const text = m[4].replace(/\s+/g, " ");
      if (text.trim()) stack[stack.length - 1]._textContent += m[4];
    }
  }
  return doc;
}

const doc = parseHtmlIntoDocument(html);
const consoleErrors = [];
const uncaughtErrors = [];
const requests = [];

const encoder = new TextEncoder();

function sseResponse(chunks, { delayMs = 0, signal = null, abortMode = "reject" } = {}) {
  let idx = 0;
  const body = {
    getReader() {
      return {
        async read() {
          if (signal?.aborted) {
            throw Object.assign(new Error("Aborted"), { name: "AbortError" });
          }
          if (idx >= chunks.length) {
            return { done: true, value: undefined };
          }
          if (delayMs > 0) {
            await new Promise((resolve, reject) => {
              const t = setTimeout(resolve, delayMs);
              if (signal) {
                signal.addEventListener("abort", () => {
                  clearTimeout(t);
                  if (abortMode === "reject") {
                    reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
                  } else {
                    resolve();
                  }
                }, { once: true });
              }
            });
          }
          if (signal?.aborted) {
            throw Object.assign(new Error("Aborted"), { name: "AbortError" });
          }
          const chunk = chunks[idx++];
          return { done: false, value: encoder.encode(chunk) };
        },
        async cancel() {},
      };
    },
  };
  return {
    ok: true,
    status: 200,
    headers: { get: () => "text/event-stream" },
    body,
  };
}

function jsonResponse(payload, status = 200, headersMap = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (k) => headersMap[k] ?? headersMap[k.toLowerCase()] ?? null },
    async json() {
      return payload;
    },
    async text() {
      return JSON.stringify(payload);
    },
  };
}

let healthSequence = [
  {
    ready: false,
    status: "unavailable",
    model: { name: "mlx-community/Qwen3-32B", connection: "loopback" },
    detail: "模型服务未启动或无法连接",
    hint: "请先在本机启动模型服务后重试",
  },
  {
    ready: true,
    status: "ready",
    model: { name: "mlx-community/Qwen3-32B", connection: "loopback" },
    detail: "模型服务已就绪",
    hint: null,
  },
];
let papersDb = [
  { paper_id: "p1", title: "Portal Reset Study", status: "ready", created_at: "2026-01-01T00:00:00Z", reading_page: null },
  { paper_id: "p2", title: "Archived Study", status: "archived", created_at: "2026-01-01T00:00:00Z", reading_page: 3 },
];
let importsDb = [];
let askMode = "abortable";
let runtimeState = {
  active_profile_id: "default",
  profiles: [
    {
      id: "default",
      label: "默认配置 (.env)",
      filename: ".env",
      model: "mlx-community/Qwen3-32B",
      connection: "loopback",
      api_mode: "mlx",
      configured: true,
      active: true,
      detail: null,
    },
    {
      id: "groq",
      label: "Groq (.env.groq)",
      filename: ".env.groq",
      model: "llama-3.3-70b-versatile",
      connection: "remote",
      api_mode: "openai",
      configured: true,
      active: false,
      detail: null,
    },
  ],
  health: {
    ready: true,
    status: "ready",
    model: { name: "mlx-community/Qwen3-32B", connection: "loopback" },
    detail: "模型服务已就绪",
    hint: null,
  },
  retrieval: {
    embedding_model: "BAAI/bge-base-en-v1.5",
    reranker_enabled: false,
    reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
    reranker_top_n: 12,
    reranker_allow_fallback: true,
    reranker_presets: [
      { id: "cross-encoder/ms-marco-MiniLM-L-6-v2", label: "MiniLM-L-6-v2（轻量快速 · ~90 MB）" },
      { id: "BAAI/bge-reranker-base", label: "bge-reranker-base（高精度 · ~1.1 GB）" },
    ],
  },
};

const fakeFetch = async (url, options = {}) => {
  const method = (options.method || "GET").toUpperCase();
  requests.push({ url, method, body: options.body || null, signal: options.signal || null });

  if (url === "/model/health") {
    const next = healthSequence.length > 1 ? healthSequence.shift() : healthSequence[0];
    return jsonResponse(next);
  }
  if ((url === "/model/runtime" || url === "/model/runtime?probe=true") && method === "GET") {
    return jsonResponse(structuredClone(runtimeState));
  }
  if (url === "/model/runtime" && method === "PUT") {
    const parsed = JSON.parse(options.body);
    if (parsed.profile_id) {
      runtimeState.active_profile_id = parsed.profile_id;
      for (const profile of runtimeState.profiles) {
        profile.active = profile.id === parsed.profile_id;
      }
      const active = runtimeState.profiles.find((p) => p.active);
      if (active) {
        runtimeState.health = {
          ready: true,
          status: "ready",
          model: { name: active.model, connection: active.connection },
          detail: "模型服务已就绪",
          hint: null,
        };
      }
    }
    if (parsed.reranker_enabled !== undefined) {
      runtimeState.retrieval.reranker_enabled = Boolean(parsed.reranker_enabled);
    }
    if (parsed.reranker_model !== undefined) {
      runtimeState.retrieval.reranker_model = parsed.reranker_model;
    }
    if (parsed.reranker_top_n !== undefined) {
      runtimeState.retrieval.reranker_top_n = parsed.reranker_top_n;
    }
    return jsonResponse(structuredClone(runtimeState));
  }
  const locateMatch = url.match(/^\/papers\/([^/]+)\/pages\/(\d+)\/locate(?:\?(.*))?$/);
  if (locateMatch && method === "GET") {
    const paperId = decodeURIComponent(locateMatch[1]);
    const pageNum = Number(locateMatch[2]);
    const params = new URLSearchParams(locateMatch[3] || "");
    const quote = params.get("quote") || "";
    const box = params.get("box") || "";
    let strategy = "none";
    let matches = [];
    if (box) {
      const [left, top, right, bottom] = box.split(",").map(Number);
      strategy = "box";
      matches = [{ left, top, right, bottom }];
    } else if (quote) {
      strategy = "exact";
      matches = quote === "enrolled 28 participants"
        ? [{ left: 0.12, top: 0.60, right: 0.68, bottom: 0.65 }]
        : [{ left: 0.15, top: 0.25, right: 0.72, bottom: 0.30 }];
    }
    return jsonResponse({
      paper_id: paperId,
      page: pageNum,
      page_count: 8,
      width: 612,
      height: 792,
      strategy,
      matches,
    });
  }
  const refreshMetaMatch = url.match(/^\/papers\/([^/]+)\/refresh-metadata$/);
  if (refreshMetaMatch && method === "POST") {
    const paperId = decodeURIComponent(refreshMetaMatch[1]);
    const p = papersDb.find((x) => x.paper_id === paperId);
    if (p) {
      p.title = "Refreshed Paper Title";
      p.authors = "Alice Smith, Bob Lee";
      p.year = 2025;
      p.page_count = 10;
      p.abstract = "Refreshed abstract summarizing the paper.";
    }
    return jsonResponse(structuredClone(p));
  }
  if (url === "/papers?include_archived=true") {
    return jsonResponse(structuredClone(papersDb));
  }
  if (url === "/paper-imports") {
    return jsonResponse(structuredClone(importsDb));
  }
  if (url === "/papers/p3/reindex" && method === "POST") {
    const p = papersDb.find((x) => x.paper_id === "p3");
    if (p) {
      p.needs_reindex = false;
      delete p.active_embedding_model;
      p.embedding_model = "BAAI/bge-base-en-v1.5";
    }
    const job = {
      paper_id: "p3",
      filename: "Legacy Index Paper",
      status: "ready",
      error: null,
      attempts: 1,
      kind: "rebuild",
    };
    importsDb = [job];
    return jsonResponse(job, 202);
  }
  if (url.startsWith("/reading-history")) {
    return jsonResponse({ entries: [], next_before: null });
  }
  if (url === "/papers/p1/reading-position" && method === "PUT") {
    const parsed = JSON.parse(options.body);
    const p = papersDb.find((x) => x.paper_id === "p1");
    if (p) p.reading_page = parsed.page_number;
    return jsonResponse({ page_number: parsed.page_number });
  }
  if (url === "/papers/p1/notebook" && method === "GET") {
    const p = papersDb.find((x) => x.paper_id === "p1");
    return jsonResponse({
      note: { text: "笔记内容", version: 1, updated_at: "2026-01-01T00:00:00Z" },
      bookmarks: [],
      reading_page: p?.reading_page ?? null,
      next_before: null,
    });
  }
  if (url === "/papers/p1" && method === "PATCH") {
    const parsed = JSON.parse(options.body);
    const p = papersDb.find((x) => x.paper_id === "p1");
    p.title = parsed.title;
    return jsonResponse(structuredClone(p));
  }
  if (url === "/papers/p1" && method === "DELETE") {
    papersDb = papersDb.filter((x) => x.paper_id !== "p1");
    return { ok: true, status: 204, headers: { get: () => null }, async json() { return null; } };
  }
  if (url === "/papers/p2" && method === "DELETE") {
    papersDb = papersDb.filter((x) => x.paper_id !== "p2");
    return { ok: true, status: 204, headers: { get: () => null }, async json() { return null; } };
  }
  if (url === "/ask/stream" && method === "POST") {
    if (askMode === "abortable") {
      return sseResponse(
        [
          'event: stage\ndata: {"stage":"翻译查询","index":1}\n\n',
          'event: stage\ndata: {"stage":"检索 1 篇论文","index":2}\n\n',
        ],
        { delayMs: 80, signal: options.signal },
      );
    }
    if (askMode === "success") {
      const result = {
        answerable: true,
        answer: "共招募 28 名参与者 [E1]，表格记录为 112 [E2]。",
        claims: [
          {
            text: "共招募 28 名参与者，表格记录为 112。",
            citations: [
              { evidence_id: "E1", quote: "enrolled 28 participants", precise: true },
              { evidence_id: "E2", quote: "Dev: 112", precise: true },
            ],
          },
        ],
        citations: [
          {
            evidence_id: "E1",
            paper_id: "p1",
            paper_title: "Portal Reset Study",
            page: "p. 2",
            page_number: 2,
            source_url: "/papers/p1/pdf#page=2",
            text: "The study enrolled 28 participants.",
            kind: "text",
            location_url: null,
            ocr: false,
          },
          {
            evidence_id: "E2",
            paper_id: "p1",
            paper_title: "Portal Reset Study",
            page: "p. 5",
            page_number: 5,
            source_url: "/papers/p1/pdf#page=5",
            text: "Fold: Dev | NOINFO: 112",
            kind: "table",
            location_url: "/papers/p1/pdf-location?page=5&box=0.1,0.2,0.8,0.3",
            ocr: false,
          },
        ],
        missing_papers: [],
        model: { name: "mlx-community/Qwen3-32B", connection: "loopback" },
        paper_scope: [{ paper_id: "p1", title: "Portal Reset Study" }],
        history_id: 42,
        follow_up: null,
        topic: null,
        resolved_question: null,
        calculations: [],
        comparison_note: null,
        trace: {
          mode: "single",
          translated_query: "participant count and dev NOINFO",
          embedding_model: "BAAI/bge-base-en-v1.5",
          reranker_enabled: true,
          reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
          reranker_top_n: 25,
          candidate_count: 10,
          packed_count: 4,
          timings: {
            index_ms: 12.0,
            retrieval_ms: 45.0,
            generation_ms: 320.0,
            total_ms: 380.0,
          },
          tokens: {
            context_tokens: 920,
            context_budget: 2048,
            prompt_tokens: 1100,
            completion_tokens: 64,
            total_tokens: 1164,
          },
          candidates: [
            {
              evidence_id: "E1",
              paper_id: "p1",
              paper_title: "Portal Reset Study",
              page_number: 2,
              kind: "text",
              ocr: false,
              final_rank: 1,
              score: 6.42,
              dense_rank: 2,
              bm25_rank: 4,
              initial_rank: 4,
              rerank_score: 6.42,
              packed: true,
              cited: true,
              preview: "The study enrolled 28 participants.",
            },
          ],
        },
      };
      return sseResponse([
        'event: stage\ndata: {"stage":"翻译查询","index":1}\n\n',
        'event: stage\ndata: {"stage":"检索 1 篇论文","index":2}\n\n',
        'event: stage\ndata: {"stage":"生成回答","index":3}\n\n',
        'event: delta\ndata: {"text":"旧草稿碎片","reset":false}\n\n',
        'event: delta\ndata: {"text":"共招募 28 名参与者，","reset":true}\n\n',
        'event: delta\ndata: {"text":"表格记录为 112。","reset":false}\n\n',
        'event: stage\ndata: {"stage":"核对原文引文与数值","index":4}\n\n',
        `event: result\ndata: ${JSON.stringify(result)}\n\n`,
      ]);
    }
    if (askMode === "cross_chunk_crlf") {
      const crlfResult = {
        answerable: true,
        answer: "跨分片 CRLF 测试回答。",
        claims: [
          {
            text: "跨分片 CRLF 测试回答。",
            citations: [{ evidence_id: "E1", quote: "The study enrolled 28 participants.", precise: true }],
          },
        ],
        citations: [
          {
            evidence_id: "E1",
            paper_id: "p1",
            paper_title: "Portal Reset Study",
            page: "p. 2",
            page_number: 2,
            source_url: "/papers/p1/pdf#page=2",
            text: "The study enrolled 28 participants.",
            kind: "text",
            location_url: null,
            ocr: false,
          },
        ],
        missing_papers: [],
        model: { name: "mlx-community/Qwen3-32B", connection: "loopback" },
        paper_scope: [{ paper_id: "p1", title: "Portal Reset Study" }],
        history_id: 43,
        follow_up: null,
        topic: null,
        resolved_question: null,
        calculations: [],
        comparison_note: null,
      };
      return sseResponse([
        'event: stage\r\ndata: {"stage":"核对原文引文与数值","index":1}\r\n\r',
        `\nevent: result\r\ndata: ${JSON.stringify(crlfResult)}\r\n\r\n`,
      ]);
    }
    if (askMode === "eof") {
      return sseResponse([
        'event: stage\ndata: {"stage":"翻译查询","index":1}\n\n',
      ]);
    }
    if (askMode === "rate_limit") {
      return sseResponse([
        'event: error\ndata: {"status":429,"code":"model_rate_limited","detail":"模型服务达到请求限额，请稍后重试。","retry_after":"15"}\n\n',
      ]);
    }
    if (askMode === "index_model_mismatch") {
      const p3 = papersDb.find((x) => x.paper_id === "p3");
      if (p3) {
        p3.needs_reindex = true;
        p3.active_embedding_model = "BAAI/bge-base-en-v1.5";
      }
      return sseResponse([
        'event: error\ndata: {"status":409,"code":"index_model_mismatch","detail":"当前配置的向量模型与论文索引不匹配（sentence-transformers/all-MiniLM-L6-v2 -> BAAI/bge-base-en-v1.5），需重建索引后再提问。"}\n\n',
      ]);
    }
  }
  throw new Error(`Unexpected fetch: ${method} ${url}`);
};

const fakeWindow = {
  location: { href: "http://127.0.0.1:8000/workspace" },
  confirm: () => { throw new Error("window.confirm should not be used for paper delete"); },
  prompt: () => { throw new Error("window.prompt should not be used for paper rename"); },
};

const savedGlobals = new Map();
const origConsoleError = console.error;
function setGlobal(key, value) {
  if (!savedGlobals.has(key)) {
    savedGlobals.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
  }
  Object.defineProperty(globalThis, key, {
    value,
    writable: true,
    configurable: true,
    enumerable: true,
  });
}

setGlobal("window", fakeWindow);
setGlobal("document", doc);
setGlobal("fetch", fakeFetch);
setGlobal("AbortController", AbortController);
setGlobal("FormData", class FormData { append() {} });
setGlobal("Blob", Blob);
setGlobal("URL", URL);
setGlobal("URLSearchParams", URLSearchParams);
setGlobal("TextDecoder", TextDecoder);
setGlobal("Intl", Intl);
setGlobal("matchMedia", () => ({ matches: false, addEventListener() {} }));
console.error = (...args) => consoleErrors.push(args.map(String).join(" "));

const flush = (ms = 20) => new Promise((r) => setTimeout(r, ms));

try {
  await import(pathToFileURL(mainJsPath).href);
  await flush(30);

  // Test unconfigured state -> unavailable -> retry -> ready
  showModelHealthTest: {
    const statusEl = doc.getElementById("model-status");
    const retryBtn = doc.getElementById("retry-model-health");
    const hintEl = doc.getElementById("model-health-hint");
    assert.equal(statusEl.classList.contains("is-unavailable"), true);
    assert.match(statusEl.textContent, /模型服务未启动或无法连接/);
    assert.equal(hintEl.hidden, false);
    assert.equal(retryBtn.hidden, false);

    retryBtn.click();
    await flush(25);
    assert.equal(statusEl.classList.contains("is-ready"), true);
    assert.equal(statusEl.classList.contains("is-unavailable"), false);
    assert.match(statusEl.textContent, /已就绪 · Qwen3-32B/);
    assert.equal(retryBtn.hidden, true);
    assert.equal(hintEl.hidden, true);
  }

  // 2. SSE Streaming + Stop AbortController + Enter Guard
  const qInput = doc.getElementById("question");
  const sendBtn = doc.getElementById("send");
  const sendLabel = doc.getElementById("send-label");
  qInput.value = "有多少名参与者？";
  qInput.dispatchEvent(new FakeEvent("input"));
  assert.equal(sendBtn.disabled, false);

  doc.getElementById("ask").requestSubmit();
  await flush(20);
  assert.equal(sendBtn.type, "button");
  assert.equal(sendBtn.disabled, false);
  assert.equal(sendLabel.textContent, "停止");
  assert.equal(sendBtn.classList.contains("is-stop"), true);

  // Pressing Enter while asking must NOT submit or abort
  qInput.dispatchEvent(new FakeEvent("keydown", { key: "Enter", keyCode: 13 }));
  assert.equal(sendBtn.classList.contains("is-stop"), true);

  // Click Stop -> AbortController aborts and restores question
  sendBtn.click();
  await flush(40);
  assert.equal(sendBtn.type, "submit");
  assert.equal(sendLabel.textContent, "发送");
  assert.equal(qInput.value, "有多少名参与者？");
  assert.match(doc.getElementById("messages").textContent, /已停止生成/);

  // 3. Unexpected SSE EOF restores question & shows error
  askMode = "eof";
  doc.getElementById("ask").requestSubmit();
  await flush(30);
  assert.equal(qInput.value, "有多少名参与者？");
  assert.match(doc.getElementById("messages").textContent, /连接意外中断/);

  // 4. 429 Retry-After error
  askMode = "rate_limit";
  doc.getElementById("ask").requestSubmit();
  await flush(30);
  assert.match(doc.getElementById("messages").textContent, /后可重试/);

  // 4b. Cross-chunk \r\n\r + \n SSE boundary regression test
  askMode = "cross_chunk_crlf";
  qInput.value = "跨分片换行边界测试";
  qInput.dispatchEvent(new FakeEvent("input"));
  doc.getElementById("ask").requestSubmit();
  await flush(40);
  assert.match(doc.getElementById("messages").textContent, /跨分片 CRLF 测试回答/);
  assert.equal(qInput.value, "");

  // 5. Full SSE success with stages -> claims -> citations -> collapsible 3-column split pane
  askMode = "success";
  qInput.value = "有多少名参与者？";
  qInput.dispatchEvent(new FakeEvent("input"));
  doc.getElementById("ask").requestSubmit();
  await flush(40);
  const msgHtml = doc.getElementById("messages").textContent;
  assert.match(msgHtml, /共招募 28 名参与者/);

  const layout = doc.getElementById("workspace-layout");
  const sourcePane = doc.getElementById("source-pane");
  const sourcePageImage = doc.getElementById("source-page-image");
  const sourceHighlights = doc.getElementById("source-highlights");
  const sourceViewport = doc.getElementById("source-viewport");
  const sourceCanvasStage = doc.getElementById("source-canvas-stage");
  assert.equal(sourcePane.hidden, true);
  assert.equal(layout.classList.contains("has-source-pane"), false);

  const lastMsg = doc.getElementById("messages").lastElementChild;
  assert.ok(lastMsg);
  const traceEl = lastMsg.querySelector(".rag-trace");
  assert.ok(traceEl);
  assert.match(traceEl.querySelector(".rag-trace-summary").textContent, /检索诊断.*单篇混合检索 \+ 精排/);
  assert.match(traceEl.textContent, /participant count and dev NOINFO/);
  assert.equal(traceEl.querySelector(".rag-trace-delta-up").textContent, "↑3");
  const tracePageLink = traceEl.querySelector(".rag-trace-page-link");
  assert.ok(tracePageLink);
  const splitLinks = lastMsg.querySelectorAll(".claim-source a");
  assert.equal(splitLinks.length, 2);

  // Modifier click must NOT open split pane
  const modClick = new FakeEvent("click", { bubbles: true, cancelable: true, ctrlKey: true });
  splitLinks[0].dispatchEvent(modClick);
  assert.equal(sourcePane.hidden, true);
  assert.equal(modClick.defaultPrevented, false);

  // Normal click on page 2 citation opens split pane with page image & quote highlight
  splitLinks[0].click();
  assert.equal(sourcePane.hidden, false);
  assert.equal(layout.classList.contains("has-source-pane"), true);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/2/image?scale=2");
  assert.equal(doc.getElementById("source-pane-page").textContent, "第 2 页");
  assert.equal(doc.getElementById("split-open-tab").href, "/papers/p1/pdf#page=2");
  await flush(30);

  const p1Page2Locate = requests.find((r) => r.url.startsWith("/papers/p1/pages/2/locate"));
  assert.ok(p1Page2Locate);
  const p1Page2Params = new URLSearchParams(p1Page2Locate.url.split("?")[1] || "");
  assert.equal(p1Page2Params.get("quote"), "enrolled 28 participants");
  assert.equal(p1Page2Params.get("fallback"), "The study enrolled 28 participants.");
  assert.equal(doc.getElementById("source-page-indicator").textContent, "第 2 / 8 页");
  assert.equal(doc.getElementById("source-locate-status-text").textContent, "已高亮原文引文");
  const firstPageMarks = sourceHighlights.querySelectorAll(".source-highlight-mark");
  assert.equal(firstPageMarks.length, 1);
  assert.equal(firstPageMarks[0].classList.contains("is-table"), false);
  assert.ok(sourceViewport.scrollTop > 0);
  const scrollCallsAfterFirst = sourceViewport._scrollToCalls.length;
  const scrollTopAfterFirst = sourceViewport.scrollTop;

  // Same-page quote switch triggers re-locate & centering scroll without re-fetching image
  const listPageLinks = lastMsg.querySelectorAll(".source-actions a");
  const pdfPage2Link = listPageLinks.find((a) => a.textContent === "第 2 页");
  assert.ok(pdfPage2Link);
  pdfPage2Link.click();
  await flush(30);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/2/image?scale=2");
  assert.ok(sourceViewport._scrollToCalls.length > scrollCallsAfterFirst);
  assert.notEqual(sourceViewport.scrollTop, scrollTopAfterFirst);

  // Click table row citation switches to page 5 box locate & .is-table highlight
  splitLinks[1].click();
  await flush(30);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/5/image?scale=2");
  assert.equal(doc.getElementById("source-pane-kind").textContent, "表格行定位");
  const tableMarks = sourceHighlights.querySelectorAll(".source-highlight-mark.is-table");
  assert.equal(tableMarks.length, 1);
  const p1Page5BoxLocate = requests.find(
    (r) => r.url.startsWith("/papers/p1/pages/5/locate") && r.url.includes("box="),
  );
  assert.ok(p1Page5BoxLocate);
  const p1Page5BoxParams = new URLSearchParams(p1Page5BoxLocate.url.split("?")[1] || "");
  assert.equal(p1Page5BoxParams.get("box"), "0.1,0.2,0.8,0.3");
  assert.equal(p1Page5BoxParams.get("fallback"), "Fold: Dev | NOINFO: 112");

  // Click citation page link in source-list (PDF page 5)
  const pdfPage5Link = listPageLinks.find((a) => a.textContent === "第 5 页");
  assert.ok(pdfPage5Link);
  pdfPage5Link.click();
  await flush(30);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/5/image?scale=2");
  assert.equal(doc.getElementById("split-open-tab").href, "/papers/p1/pdf#page=5");

  // Source toolbar: prev/next page & zoom controls
  doc.getElementById("source-prev-page").click();
  await flush(30);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/4/image?scale=2");
  assert.equal(doc.getElementById("source-page-indicator").textContent, "第 4 / 8 页");

  doc.getElementById("source-next-page").click();
  await flush(30);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/5/image?scale=2");
  assert.equal(doc.getElementById("source-page-indicator").textContent, "第 5 / 8 页");

  doc.getElementById("source-zoom-in").click();
  assert.equal(doc.getElementById("source-zoom-label").textContent, "125%");
  assert.equal(sourceCanvasStage.style.width, "125%");

  // One-click set current reading page syncs library & notebook
  doc.getElementById("split-set-reading-page").click();
  await flush(30);
  assert.equal(doc.getElementById("split-reading-feedback").textContent, "已设为第 5 页");
  assert.match(doc.getElementById("paper-source-p1").textContent, /继续读第 5 页/);

  // Close split pane
  doc.getElementById("close-source-pane").click();
  assert.equal(sourcePane.hidden, true);
  assert.equal(layout.classList.contains("has-source-pane"), false);

  // Library card link: modifier click does NOT open split pane; left-click opens at reading_page (5)
  const p1LibLink = doc.getElementById("paper-source-p1");
  const libModClick = new FakeEvent("click", { bubbles: true, cancelable: true, metaKey: true });
  p1LibLink.dispatchEvent(libModClick);
  assert.equal(sourcePane.hidden, true);
  assert.equal(libModClick.defaultPrevented, false);

  p1LibLink.click();
  await flush(30);
  assert.equal(sourcePane.hidden, false);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p1/pages/5/image?scale=2");

  // Close & re-open split pane via topbar toggle
  doc.getElementById("close-source-pane").click();
  doc.getElementById("toggle-source-pane").click();
  await flush(30);
  assert.equal(sourcePane.hidden, false);
  assert.equal(layout.classList.contains("has-source-pane"), true);

  // Test followUp restoration on AbortError & clearing on DELETE
  const followUpBtn = [...lastMsg.querySelectorAll(".reading-actions button")]
    .find((b) => b.textContent === "继续追问");
  assert.ok(followUpBtn);
  followUpBtn.click();
  assert.equal(doc.getElementById("follow-up-context").hidden, false);
  askMode = "abortable";
  qInput.value = "那另外一组呢？";
  qInput.dispatchEvent(new FakeEvent("input"));
  doc.getElementById("ask").requestSubmit();
  await flush(15);
  assert.equal(doc.getElementById("follow-up-context").hidden, true);
  sendBtn.click();
  await flush(35);
  assert.equal(qInput.value, "那另外一组呢？");
  assert.equal(doc.getElementById("follow-up-context").hidden, false);

  // 6. Paper Rename (PATCH /papers/p1) updates library + source-pane + notebook
  const p1Card = doc.getElementById("papers").querySelector('[data-paper-id="p1"]');
  assert.ok(p1Card);
  // Open notebook for p1 first so we also verify notebook title & cleanup on delete
  const notebookBtn = [...p1Card.querySelectorAll("button")].find((b) => b.textContent === "笔记");
  assert.ok(notebookBtn);
  notebookBtn.click();
  await flush(30);
  assert.equal(doc.getElementById("notebook").hidden, false);
  assert.equal(doc.getElementById("notebook-title").textContent, "Portal Reset Study");

  const renameBtn = p1Card.querySelector(".paper-rename-trigger");
  renameBtn.click();
  const renameForm = p1Card.querySelector(".paper-rename-form");
  const renameInput = renameForm.querySelector(".paper-rename-input");
  renameInput.value = "Renamed Portal Study";
  renameForm.requestSubmit();
  await flush(30);
  assert.equal(doc.getElementById("source-pane-title").textContent, "Renamed Portal Study");
  assert.equal(doc.getElementById("notebook-title").textContent, "Renamed Portal Study");
  assert.match(doc.getElementById("papers").textContent, /Renamed Portal Study/);

  // 7. Permanent Delete (DELETE /papers/p1 & archived /papers/p2) cleans up state
  const p1CardAfter = doc.getElementById("papers").querySelector('[data-paper-id="p1"]');
  p1CardAfter.querySelector(".paper-delete-trigger").click();
  p1CardAfter.querySelector(".paper-delete-confirm-btn").click();
  await flush(30);
  assert.equal(doc.getElementById("papers").querySelector('[data-paper-id="p1"]'), null);
  assert.equal(doc.getElementById("notebook").hidden, true);
  assert.equal(doc.getElementById("follow-up-context").hidden, true);
  assert.equal(sourcePane.hidden, true);
  assert.equal(layout.classList.contains("has-source-pane"), false);
  assert.equal(doc.getElementById("library-total").textContent, "0 篇");
  assert.equal(doc.getElementById("scope").textContent, "请先勾选论文");

  // Also test deleting archived paper
  const showArchived = doc.getElementById("show-archived");
  showArchived.checked = true;
  showArchived.dispatchEvent(new FakeEvent("change"));
  const p2Card = doc.getElementById("papers").querySelector('[data-paper-id="p2"]');
  assert.ok(p2Card);
  p2Card.querySelector(".paper-delete-trigger").click();
  p2Card.querySelector(".paper-delete-confirm-btn").click();
  await flush(30);
  assert.equal(doc.getElementById("papers").querySelector('[data-paper-id="p2"]'), null);

  // 8. Index model mismatch badge, reindex banner, rebuild-all, and QA refreshPapers()
  const { refreshPapers } = await import(new URL("./library.js", pathToFileURL(mainJsPath).href).href);
  papersDb = [
    {
      paper_id: "p3",
      title: "Legacy Index Paper",
      status: "ready",
      created_at: "2026-01-01T00:00:00Z",
      reading_page: null,
      needs_reindex: false,
      embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
    },
  ];
  await refreshPapers();
  const reindexBanner = doc.getElementById("reindex-banner");
  assert.equal(reindexBanner.hidden, true);

  const p3CardInitial = doc.getElementById("papers").querySelector('[data-paper-id="p3"]');
  assert.ok(p3CardInitial);
  assert.equal(p3CardInitial.querySelector(".paper-reindex-badge"), null);
  p3CardInitial.querySelector("input").click();

  askMode = "index_model_mismatch";
  qInput.value = "What is the dataset size?";
  qInput.dispatchEvent(new FakeEvent("input"));
  doc.getElementById("ask").requestSubmit();
  await flush(40);

  assert.match(doc.getElementById("messages").textContent, /索引需重建/);
  assert.equal(reindexBanner.hidden, false);
  assert.match(reindexBanner.textContent, /1 篇论文的索引与当前向量模型不匹配，需重建索引。/);

  const p3CardMismatched = doc.getElementById("papers").querySelector('[data-paper-id="p3"]');
  assert.ok(p3CardMismatched);
  const badge = p3CardMismatched.querySelector(".paper-reindex-badge");
  assert.ok(badge);
  assert.equal(badge.textContent, "需重建索引");
  assert.match(badge.title, /all-MiniLM-L6-v2/);
  assert.match(badge.title, /bge-base-en-v1\.5/);
  const reindexBtn = [...p3CardMismatched.querySelectorAll(".paper-actions button")]
    .find((b) => b.textContent === "重建索引");
  assert.ok(reindexBtn);
  assert.equal(reindexBtn.classList.contains("paper-reindex-needed"), true);
  assert.equal(reindexBtn.classList.contains("paper-secondary-action"), false);

  const rebuildAllBtn = reindexBanner.querySelector(".reindex-banner-action");
  assert.ok(rebuildAllBtn);
  rebuildAllBtn.click();
  await flush(40);

  assert.equal(
    requests.some((req) => req.url === "/papers/p3/reindex" && req.method === "POST"),
    true,
  );
  assert.equal(reindexBanner.hidden, true);
  const p3CardReindexed = doc.getElementById("papers").querySelector('[data-paper-id="p3"]');
  assert.ok(p3CardReindexed);
  assert.equal(p3CardReindexed.querySelector(".paper-reindex-badge"), null);
  const reindexBtnAfter = [...p3CardReindexed.querySelectorAll(".paper-actions button")]
    .find((b) => b.textContent === "重建索引");
  assert.ok(reindexBtnAfter);
  assert.equal(reindexBtnAfter.classList.contains("paper-reindex-needed"), false);
  assert.equal(reindexBtnAfter.classList.contains("paper-secondary-action"), true);

  // 9. Library sorting (#paper-sort), metadata pills, abstract toggle, default reading page 1, and refresh-metadata
  papersDb = [
    {
      paper_id: "p_old",
      title: "Zeta Paper",
      status: "ready",
      created_at: "2026-01-01T00:00:00Z",
      reading_page: null,
      authors: "Bob Lee",
      year: 2021,
      page_count: 12,
      abstract: "Old abstract text.",
    },
    {
      paper_id: "p_new",
      title: "Alpha Paper",
      status: "ready",
      created_at: "2026-01-03T00:00:00Z",
      reading_page: 4,
      authors: "Alice Smith",
      year: 2024,
      page_count: 8,
      abstract: "New abstract text.",
    },
    {
      paper_id: "p_noyear",
      title: "Beta Paper",
      status: "ready",
      created_at: "2026-01-02T00:00:00Z",
      reading_page: null,
      authors: "Carol Wu",
      year: null,
      page_count: 6,
      abstract: "",
    },
  ];
  await refreshPapers();

  const sortSelect = doc.getElementById("paper-sort");
  assert.equal(sortSelect.value, "default");
  const getCardIds = () =>
    doc.getElementById("papers").querySelectorAll(".paper-card").map((c) => c.dataset.paperId);
  assert.deepEqual(getCardIds(), ["p_old", "p_new", "p_noyear"]);

  sortSelect.value = "year_desc";
  sortSelect.dispatchEvent(new FakeEvent("change"));
  assert.deepEqual(getCardIds(), ["p_new", "p_old", "p_noyear"]);

  sortSelect.value = "title_asc";
  sortSelect.dispatchEvent(new FakeEvent("change"));
  assert.deepEqual(getCardIds(), ["p_new", "p_noyear", "p_old"]);

  sortSelect.value = "recent";
  sortSelect.dispatchEvent(new FakeEvent("change"));
  assert.deepEqual(getCardIds(), ["p_new", "p_noyear", "p_old"]);

  // Metadata pills & abstract toggle
  const newCard = doc.getElementById("papers").querySelector('[data-paper-id="p_new"]');
  assert.ok(newCard);
  const metaPills = newCard.querySelectorAll(".paper-meta-row .paper-meta-pill").map((p) => p.textContent);
  assert.deepEqual(metaPills, ["2024", "8 页", "Alice Smith"]);
  const abstractToggle = newCard.querySelector(".paper-abstract-toggle");
  const abstractPreview = newCard.querySelector(".paper-abstract-preview");
  assert.ok(abstractToggle);
  assert.ok(abstractPreview);
  assert.equal(abstractPreview.hidden, true);
  abstractToggle.click();
  assert.equal(abstractPreview.hidden, false);
  assert.equal(abstractToggle.getAttribute("aria-expanded"), "true");
  abstractToggle.click();
  assert.equal(abstractPreview.hidden, true);
  assert.equal(abstractToggle.getAttribute("aria-expanded"), "false");

  // Library card left-click opens split pane at reading_page || 1 (p_old has reading_page: null -> page 1)
  doc.getElementById("close-source-pane").click();
  assert.equal(sourcePane.hidden, true);
  doc.getElementById("paper-source-p_old").click();
  await flush(30);
  assert.equal(sourcePane.hidden, false);
  assert.equal(sourcePageImage.getAttribute("src"), "/papers/p_old/pages/1/image?scale=2");
  assert.equal(doc.getElementById("source-pane-page").textContent, "第 1 页");

  // Refresh metadata updates card & open split-pane title
  const oldCard = doc.getElementById("papers").querySelector('[data-paper-id="p_old"]');
  const refreshMetaBtn = oldCard.querySelector(".paper-refresh-meta-trigger");
  assert.ok(refreshMetaBtn);
  refreshMetaBtn.click();
  await flush(30);
  assert.equal(
    requests.some((r) => r.url === "/papers/p_old/refresh-metadata" && r.method === "POST"),
    true,
  );
  assert.equal(doc.getElementById("source-pane-title").textContent, "Refreshed Paper Title");
  const refreshedCard = doc.getElementById("papers").querySelector('[data-paper-id="p_old"]');
  assert.match(refreshedCard.textContent, /Refreshed Paper Title/);
  assert.deepEqual(
    refreshedCard.querySelectorAll(".paper-meta-row .paper-meta-pill").map((p) => p.textContent),
    ["2025", "10 页", "Alice Smith, Bob Lee"],
  );
  assert.equal(
    refreshedCard.querySelector(".paper-abstract-preview").textContent,
    "Refreshed abstract summarizing the paper.",
  );

  // 10. Topbar #model-status lazy-loads /model/runtime, switches reranker & profile, closes on Escape / outside click
  assert.equal(
    requests.some((r) => r.url.startsWith("/model/runtime")),
    false,
    "refreshModel() on boot must not call /model/runtime before user click",
  );
  const modelStatusBtn = doc.getElementById("model-status");
  const runtimePopover = doc.getElementById("runtime-popover");
  assert.equal(runtimePopover.hidden, true);

  modelStatusBtn.click();
  await flush(30);
  assert.equal(
    requests.some((r) => r.url === "/model/runtime" && r.method === "GET"),
    true,
  );
  assert.equal(runtimePopover.hidden, false);
  assert.equal(modelStatusBtn.getAttribute("aria-expanded"), "true");
  assert.equal(doc.getElementById("runtime-embedding-model").textContent, "bge-base-en-v1.5");
  assert.equal(doc.getElementById("runtime-reranker-toggle").checked, false);

  // Toggle reranker via PUT /model/runtime
  doc.getElementById("runtime-reranker-toggle").click();
  await flush(30);
  assert.equal(
    requests.some(
      (r) =>
        r.url === "/model/runtime" &&
        r.method === "PUT" &&
        JSON.parse(r.body).reranker_enabled === true,
    ),
    true,
  );
  assert.equal(doc.getElementById("runtime-reranker-toggle").checked, true);

  // Switch profile to groq via PUT /model/runtime
  const groqProfileBtn = doc
    .getElementById("runtime-profiles")
    .querySelector('[data-profile-id="groq"]');
  assert.ok(groqProfileBtn);
  groqProfileBtn.click();
  await flush(30);
  assert.equal(
    requests.some(
      (r) =>
        r.url === "/model/runtime" &&
        r.method === "PUT" &&
        JSON.parse(r.body).profile_id === "groq",
    ),
    true,
  );
  assert.match(modelStatusBtn.textContent, /已就绪 · llama-3\.3-70b-versatile/);
  assert.equal(modelStatusBtn.classList.contains("is-remote"), true);

  // Verify zero API keys or secrets anywhere in DOM
  const allDomText = doc.documentElement.textContent;
  assert.equal(/LLM_API_KEY|gsk_|sk-[a-zA-Z0-9]{8,}/.test(allDomText), false);

  // Close via Escape
  runtimePopover.dispatchEvent(new FakeEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  assert.equal(runtimePopover.hidden, true);
  assert.equal(modelStatusBtn.getAttribute("aria-expanded"), "false");

  // Re-open & close via outside click
  modelStatusBtn.click();
  await flush(30);
  assert.equal(runtimePopover.hidden, false);
  doc.getElementById("room").click();
  assert.equal(runtimePopover.hidden, true);
  assert.equal(modelStatusBtn.getAttribute("aria-expanded"), "false");
  // Direct test of incremental delta draft rendering -> reset -> finalize via renderStreamDelta
  const { renderStreamDelta } = await import(new URL("./qa.js", pathToFileURL(mainJsPath).href).href);
  const draftHost = doc.createElement("div");
  renderStreamDelta(draftHost, { text: "草稿第一段", reset: false });
  assert.match(draftHost.textContent, /实时草稿 · 待核对原文/);
  assert.match(draftHost.querySelector(".stream-draft-content").textContent, /草稿第一段/);
  renderStreamDelta(draftHost, { text: "新草稿", reset: true });
  assert.equal(draftHost.querySelector(".stream-draft-content").textContent, "新草稿");
  renderStreamDelta(draftHost, { text: "追加内容", reset: false });
  assert.equal(draftHost.querySelector(".stream-draft-content").textContent, "新草稿追加内容");
} catch (err) {
  uncaughtErrors.push(err?.stack || String(err));
} finally {
  console.error = origConsoleError;
  for (const [key, desc] of savedGlobals.entries()) {
    if (desc) {
      Object.defineProperty(globalThis, key, desc);
    } else {
      delete globalThis[key];
    }
  }
}

assert.deepEqual(consoleErrors, [], `Console errors detected: ${consoleErrors.join("; ")}`);
assert.deepEqual(uncaughtErrors, [], `Uncaught errors detected: ${uncaughtErrors.join("; ")}`);
console.log(JSON.stringify({ ok: true, requests: requests.length }));
"""

    harness_path.write_text(harness, encoding="utf-8")
    proc = subprocess.run(
        [
            _node_bin(),
            str(harness_path),
            str(WEB_DIR / "index.html"),
            str(WEB_DIR / "js" / "main.js"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["requests"] >= 10
    library_js = (WEB_DIR / "js" / "library.js").read_text(encoding="utf-8")
    tokens_css = (WEB_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    all_css = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((WEB_DIR / "css").glob("*.css"))
    )
    assert "showModel" in library_js
    assert "--radius-pill: 999px;" in tokens_css
    assert re.search(r"border-radius:\s*var\(--radius-pill\)", all_css)
    assert "<!doctype html>" in index_html.lower()
