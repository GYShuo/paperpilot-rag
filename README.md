# PaperPilot-RAG

> **隐私优先、证据强核对的本地科研论文研读与跨篇对比工作台（Version `0.99` · Python `3.11+` · MIT License）**

PaperPilot 面向英文学术 PDF、扫描件与科研截图（支持本机 Tesseract OCR），提供**中英跨语言检索、混合检索 + Cross-Encoder 精排、引文/数值确定性防幻觉校验、高清页图四级跨行高亮分屏、Draft-then-Verify Token 流式输出、RAG 检索诊断面板（Trace Inspector）、阅读笔记与跨论文研究专题**。所有原文、SQLite 元数据与向量索引均保存于本地，支持本机 MLX Qwen 模型与 OpenAI 兼容云端 API 一键热切换。

---

## 核心特性概览

- **混合检索 + Cross-Encoder 精排（可配置 512-token 现代英文模型）**：句感知滑动窗口分块结合 BM25 + Dense RRF 融合，可选本地 Cross-Encoder 重排；支持 `all-MiniLM-L6-v2` 与 `BAAI/bge-base-en-v1.5` / `Snowflake/snowflake-arctic-embed-m-v1.5`，自动检测索引模型兼容性并支持后台重建。
- **Draft-then-Verify Token 级流式输出**：`POST /ask/stream` 在主回答生成阶段通过状态机增量抽取 `"text"` / `"answer"` 字段推送 `event: delta` 实时草稿，生成结束后完成逐字引文与数值核对，再平滑定稿为结构化引文卡片。
- **RAG 检索诊断面板（Trace Inspector）**：每条回答可展开查看翻译检索词、向量与精排配置、上下文 Token 预算占比与 LLM 实耗 Token、各阶段毫秒耗时，以及 Top 候选片段的 `Dense #` / `BM25 #` / 精排排位跃升与点击跳原文页图功能。
- **高清页图分屏与四级逐句高亮**：基于 PyMuPDF 渲染高分辨率页面图像（24 页线程安全 LRU + `ETag`/`304`），通过 `box → exact → words（跨行/连字符词流滑窗）→ clause` 四级渐进定位，在可翻页、可缩放的右侧分屏中荧光标出引文句或表格行。
- **智能 PDF 首页元数据提取**：结合首页大字号排版分析与 PDF 元数据质量校验，自动修复 LaTeX 换行丢空格粘连标题、过滤竖排 arXiv 水印、剥离 IEEE/ACM 会员头衔并提取作者、年份、页数与摘要，支持列表多维度排序与轻量 `refresh-metadata`。
- **顶栏 Profile 与 Reranker 零重启热切换**：扫描工作目录白名单 `.env` / `.env.<suffix>`，支持工作台顶栏内存级一键切换本机 MLX 与云端配置、开关 Reranker 与调整 Top-N，零密钥泄露。
- **结构化表格复算与跨论文研究专题**：支持双层表头、同页子表与跨页续表定位及本机确定性数值复算；内置阅读页码记忆、逐篇笔记、证据收藏、追问、跨论文专题检索与 Markdown 导出。

---

## 工作台界面预览

### 1. 三栏胶囊工作台与原文逐句高亮分屏
![PaperPilot 三栏工作台与原文高清页图逐句高亮分屏](docs/assets/workspace-split-highlight.png)

### 2. RAG 检索诊断面板（Trace Inspector）与顶栏配置热切换
![PaperPilot RAG 检索诊断面板与顶栏热切换](docs/assets/workspace-trace-inspector.png)

---

## 系统架构

```mermaid
flowchart TB
  subgraph Client["零构建原生前端（ESM + 分层胶囊 CSS）"]
    Topbar["顶栏健康胶囊 · Profile/Reranker 热切换"]
    Sidebar["论文库 · 排序/元信息 · 后台队列"]
    Thread["SSE 实时草稿 -> 引文卡片 · 检索诊断面板"]
    Viewer["右侧分屏 · 高清页图画布 + 荧光高亮层"]
  end

  subgraph API["FastAPI 模块化服务（APIRouter）"]
    Routers["papers / qa / model / imports / notebooks / topics"]
    Stream["POST /ask/stream（stage + delta + result）"]
    PageAPI["pages/{page}/image（LRU + ETag）& locate"]
  end

  subgraph Core["RAG 引擎与解析层"]
    Parser["PDF 双栏/表格/OCR/首页视觉元数据解析"]
    Retrieval["句感知滑动窗口 -> BM25 + Dense RRF -> Cross-Encoder"]
    Verify["逐字引文校验 · 数值核对 · 确定性算术复算"]
    Trace["Trace 诊断采集器 + SQLite 持久化"]
  end

  Topbar <--> Routers
  Sidebar <--> Routers
  Thread <--> Stream
  Viewer <--> PageAPI
  Routers --> Parser
  Stream --> Retrieval --> Verify --> Trace
```

---

## QASPER Test 检索消融评测（416 篇论文 · 1,309 题）

使用 `scripts/evaluate_qasper_retrieval.py --split test` 在独立 QASPER Test 集上进行离线检索与 `2048` token 上下文装填对比评测：

| Embedding 模型 | 检索模式 | Cross-Encoder Reranker (`top_n=25`) | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Packed Context Hit Rate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `all-MiniLM-L6-v2` (384d, 128 tok) | `dense` | 无 | 0.3728 | 0.8090 | 0.9519 | 0.5502 | 0.8885 |
| `all-MiniLM-L6-v2` (384d, 128 tok) | `bm25` | 无 | 0.3445 | 0.7861 | 0.9175 | 0.5246 | 0.8228 |
| `all-MiniLM-L6-v2` (384d, 128 tok) | `hybrid` (Baseline) | 无 | 0.3934 | 0.8403 | 0.9549 | 0.5748 | 0.8892 |
| `all-MiniLM-L6-v2` (384d, 128 tok) | `hybrid` | `ms-marco-MiniLM-L-6-v2` | **0.4545** | **0.8709** | 0.9710 | 0.6223 | **0.9068** |
| `BAAI/bge-base-en-v1.5` (768d, 512 tok) | `dense` | 无 | 0.4141 | 0.8273 | 0.9626 | 0.5842 | 0.8793 |
| `BAAI/bge-base-en-v1.5` (768d, 512 tok) | `hybrid` | 无 | 0.4163 | 0.8365 | 0.9557 | 0.5920 | 0.8839 |
| `BAAI/bge-base-en-v1.5` (768d, 512 tok) | `hybrid` | `ms-marco-MiniLM-L-6-v2` | **0.4545** | **0.8709** | **0.9717** | **0.6224** | 0.9060 |

> 相比基线 `all-MiniLM-L6-v2` Hybrid，引入 512-token 现代英文模型与 Cross-Encoder 精排后：`Hit@1` 提升 **`+6.11 pp`**、`Hit@5` 提升 **`+3.06 pp`**、`MRR@10` 提升 **`+4.76 pp`**、`Hit@10` 达 **`97.17%`**。

---

## 核心工程设计与权衡

1. **为什么做「Draft-then-Verify Token 流式输出」而不是直接输出纯文本？**
   纯文本流式无法保证引文不张冠李戴、数字不编造；纯同步等待 JSON 校验则 TTFT 过长。`LLMClient` 内置增量 JSON 状态机，在模型流式吐出 JSON 时仅提取回答正文切片作实时草稿流，流结束后执行严格的逐字引文匹配与数值核对，兼顾低延迟体验与可追溯零幻觉约束。
2. **为什么用确定性算术复算而非让 LLM 直接心算？**
   小参数量化模型在跨篇比值与表格差值计算上容易出错。检测到表格算术或两篇数值比较请求时，模型仅负责提取结构化单元格或数值引用，差值与倍数在本机使用 `Decimal` 完成精确计算并保留来源公式。
3. **为什么自研 PyMuPDF 页图 + 四级句定位替代浏览器原生 PDF `<iframe>`？**
   嵌入式 WebView 与跨浏览器对 `#page=` 与文字高亮片段协议支持碎片化，且无法高亮精确引文。后端缓存高清页图并结合 `box → exact → words（含跨行连字符还原）→ clause` 渐进匹配返回归一化坐标框，实现全平台一致的荧光高亮体验。
4. **为什么在本地工具定位上坚持零外部依赖前端与单机 SQLite？**
   零构建原生 ES Modules + 分层 CSS 保持了部署轻量与 ~50KB 级前端交付；单机 SQLite 配合哈希目录快照（`scripts/library_snapshot.py`）与无阻塞队列迁移，最适合个人科研隐私存储与零运维试用。

---

## 快速启动

环境要求：Python `3.11+`、[uv](https://docs.astral.sh/uv/getting-started/installation/)，如需扫描件 OCR 请本机安装 `tesseract-ocr`（macOS: `brew install tesseract`）。

### 方式 1：本地 Python + uv（推荐）

```sh
uv sync --locked

# 场景 A：Apple Silicon 本机 MLX（无需外部 API Key）
cp -n .env.local.example .env
uvx --from mlx-lm mlx_lm.server --host 127.0.0.1 --port 8012 \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit

# 场景 B：云端 OpenAI 兼容服务（Groq / OpenAI / DeepSeek 等）
cp -n .env.example .env
# 在 .env 中填写 LLM_API_KEY、LLM_BASE_URL 与 LLM_MODEL
```

启动工作台并自动打开浏览器：

```sh
uv run --locked paper-rag --open
```

常用 CLI 参数：`--host`（默认 `127.0.0.1`）、`--port`（默认 `8000`）、`--data-dir <目录>`（隔离论文库）、`--open`、`--version`。服务内置轻量健康探针 `GET /healthz`。

### 方式 2：Docker Compose

```sh
cp -n .env.example .env  # 或配置本机地址 host.docker.internal
docker compose up --build
```

打开 [http://127.0.0.1:8000/workspace](http://127.0.0.1:8000/workspace) 即可使用；如果同时在目录放置了 `.env.groq` 等多套配置文件，可在工作台顶栏健康胶囊中一键热切换。

> 完整个人 Beta 试用步骤（含 `paper_pdf/` 示例论文与命令行备份恢复脚本）请参阅 [docs/BETA.md](docs/BETA.md)。

---

## 项目结构

```text
paperpilot-rag/
├── src/paper_rag/
│   ├── api/                 # FastAPI 入口、依赖运行时、配置 Profile、页图定位与模块化 routers/
│   │   └── routers/         # papers、qa、model、imports、notebooks、topics
│   ├── web/                 # 零构建胶囊工作台前端（index.html、css/*.css、js/*.js、pdf-location.html）
│   ├── data/                # PDF 双栏/表格/视觉元数据解析、本地 OCR 与透视矫正、句分块与 SQLite 存储
│   ├── retrieval/           # BM25、512-token Dense、Hybrid RRF、Cross-Encoder Reranker 与版本校验存储
│   ├── generation/          # 增量流式 JSON 提取、Prompt 构建、Token 预算装填、引文与数值校验
│   ├── pipeline/            # 单篇/跨篇问答、追问、实验边界拆分、表格算术复算与后台导入
│   └── evaluation/          # QASPER 检索评测、中文 PDF QA 与 RAGAS 评测模块
├── data/benchmarks/         # 4 套中文问答基准题集（v1、study_scope、acl、tables）
├── paper_pdf/               # 随仓库提供的示例英文论文 PDF（NEPR、MARR）
├── scripts/                 # 索引构建、QASPER/PDF QA 基准评测、库备份恢复与发布验收脚本
├── docs/                    # 架构/优化报告、试用说明与实机截图（docs/assets/）
├── tests/                   # 自动化单测、集成测试与 Node FakeDOM E2E 套件
├── Dockerfile               # 含 Tesseract OCR 与 /healthz 探针的精简镜像定义
├── compose.yaml             # 一键容器化启动编排
├── CHANGELOG.md             # 版本演进记录
└── LICENSE                  # MIT License
```

---

## 开发与基准验证

运行完整静态检查与离线自动化测试套件（包含后端单测/API 契约测试与前端原生 ESM Node E2E 测试，无需外部模型密钥）：

```sh
uv run --locked paper-rag --version
uv run --locked ruff check .
HF_HUB_OFFLINE=1 uv run --locked pytest -q
```

运行真实模型端到端中文 QA 评测与全流程发布验收（需先配置可用的本地或云端模型服务）：

```sh
uv run --locked python scripts/evaluate_pdf_qa.py --revision "$(git rev-parse HEAD)"
uv run --locked --isolated --no-editable python scripts/accept_release.py
```

详细检索优化历史与评测方法见 [检索优化报告](docs/Day7_Retrieval_Optimization_Report.md)。

## License

本项目采用 [MIT License](LICENSE) 开源。
