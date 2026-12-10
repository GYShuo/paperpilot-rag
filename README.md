# PaperPilot-RAG

PaperPilot 是一个在本地运行的论文阅读与证据核对工作台。导入具有文本层的英文 PDF、扫描 PDF 或 PNG/JPEG 截图（通过本机 Tesseract OCR）后，可以用中文或英文对单篇论文提问、对比多篇论文，完成跨篇与单表数值复算，并从引用直接跳回 PDF 原文页与表格行位置，同时支持阅读笔记、页码记忆与跨论文研究专题。

个人 Beta（当前版本 `0.2.0b7`）提供独立论文库、本机 Qwen 配置和两篇样例论文的试读步骤，详见 [个人 Beta 试用说明](docs/BETA.md)。

## 核心能力

- **单篇提问与跨篇对比**：支持中文、中英混合与纯英文提问；中文提问会自动转换为英文查询以检索英文论文索引，回答附带原文摘录与页码回链。
- **结构化表格与本地 OCR**：解析文本层 PDF 与扫描件中的双层表头、同页子表与跨页续表，支持在 `/papers/{paper_id}/pdf-location` 局部预览中标出对应表格行。
- **数值校验与可复算**：回答中的阿拉伯数字、百分比与美元金额需经引用原文核对；支持两篇论文指标差值/倍数对比，以及单表同行多列、同列多行的本机复算。
- **阅读工作台与研究专题**：支持持久化阅读历史、继续追问、逐篇阅读笔记、证据收藏、PDF 阅读页码记忆（继续读第 N 页），以及跨论文「研究专题」、内联证据引用与本机专题检索。
- **离线存储与可迁移备份**：论文原文、SQLite 元数据、导入任务与索引均保存在本地，支持全量备份与哈希校验恢复。

## 快速启动

在项目根目录运行以下命令。项目使用 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

```sh
uv sync --locked
```

按使用场景初始化 `.env`：

- **Apple 芯片 Mac 使用本机 Qwen（推荐）**：直接复制本地模板即可，无需填写外部密钥：

  ```sh
  cp -n .env.local.example .env
  ```

- **使用云端 OpenAI 兼容服务**：复制通用模板后在 `.env` 中填写 `LLM_API_KEY`（评测用的 `EVAL_` 配置仅在运行批量评测时需要）：

  ```sh
  cp -n .env.example .env
  ```

启动工作台服务：

```sh
uv run --locked paper-rag
```

常用启动参数：`--port <端口>`（默认 `8000`）、`--data-dir <目录>`（隔离论文库与索引目录）、`--version`（查看当前版本）。首次导入可能需要下载嵌入模型，首次提问可能需要下载生成模型的分词器数据。论文和索引默认保存在工作目录的 `storage/metadata/` 和 `data/indexes/library/`。启动后打开 [论文工作台](http://127.0.0.1:8000/workspace)。

## 本机 Qwen

Apple 芯片 Mac 可以用 MLX LM 在本机运行 Qwen3 4B Instruct。在一个终端启动模型服务，首次需要下载约 2.3 GB 的模型权重。[MLX LM 服务文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) · [Qwen3 4B Instruct 模型](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)

```sh
uvx --from mlx-lm mlx_lm.server --host 127.0.0.1 --port 8012 \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit
```

直接复制 `.env.local.example` 到 `.env`，或将以下值写入 `.env`，再从项目目录按快速启动运行 PaperPilot。`local` 是客户端占位值，问题和检索到的论文片段通过回环地址发送给本机模型。

```dotenv
LLM_API_MODE=mlx
LLM_API_KEY=local
LLM_BASE_URL=http://127.0.0.1:8012/v1
LLM_MODEL=mlx-community/Qwen3-4B-Instruct-2507-4bit
LLM_TEMPERATURE=0
LLM_MAX_COMPLETION_TOKENS=1536
LLM_REASONING_EFFORT=
LLM_TIMEOUT=60
LLM_MAX_RETRIES=0
```

MLX 模式由提示词要求模型输出 JSON，PaperPilot 会校验 JSON 和引用摘录。非 GPT-OSS 模型使用本地分词估算上下文预算。跨篇答案漏引论文时，MLX 模式会用每篇排序靠前的片段重试。带数值的回答若仍漏引，可再尝试一次先找精确摘录再作答。完整覆盖所选论文的答案才会显示。

## Groq 20B 备用

将备用配置写入 Git 忽略的 `.env.groq`，并填入 Groq 密钥。备用工作台复用本机论文库。使用备用工作台提问时，问题和检索到的原文片段会发送给 Groq。[Groq 免费层限制](https://console.groq.com/docs/rate-limits)

```dotenv
LLM_API_MODE=openai
LLM_API_KEY=
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b
LLM_TEMPERATURE=0.6
LLM_MAX_COMPLETION_TOKENS=1536
LLM_REASONING_EFFORT=low
LLM_TIMEOUT=30
LLM_MAX_RETRIES=0
```

需要使用云端时，启动并打开独立的备用入口。[Groq 备用工作台](http://127.0.0.1:8001/workspace)

```sh
uv run --locked --env-file .env.groq paper-rag --port 8001
```

也可以在备用入口试用 Groq 的 Qwen 3.8 27B。将 `LLM_REASONING_EFFORT` 设为空后，服务会沿用该模型的默认推理设置。[Qwen 3.8 27B 模型文档](https://console.groq.com/docs/model/qwen/qwen3.8-27b)

```sh
LLM_MODEL=qwen/qwen3.8-27b LLM_REASONING_EFFORT= LLM_TEMPERATURE=0 \
  uv run --locked --env-file .env.groq paper-rag --port 8001
```

工作台标题会显示配置的模型和连接方式。成功的回答也会标明该次请求使用的模型，方便在不同工作台之间比较。

## 试用中文问答

1. 上传 `paper_pdf/` 中的两篇示例论文。先选中 *Can't Nobody Stop Me!*，问「这项实验有多少名参与者？男性和女性分别多少人？」可以检查第 6 页是否支持答案。
2. 同时选中两篇论文，问「两篇论文的用户实验各有多少名参与者？请分别给出男女比例。」预期两篇各有 28 人，比例分别为 14:14 和 19:9，来源分别为第 6 页和第 7 页。
3. 仅选择第一篇，问「论文明确给出了原始参与者轨迹日志的 SHA-256 校验和吗？只有明确给出时才回答。」工作台应显示证据不足。

### 论文库、历史与追问

- **检索与范围聚焦**：论文库支持按标题或标题中连续单词的首字母查找，例如输入 `NEPR` 可以找到第一篇示例论文。点击「打开原文」可直接阅读 PDF，无需调用模型服务。筛选后可批量选择可见论文，界面会提示有多少已选论文被筛选隐藏；发出的问题会显示当时选择的论文标题。同时选中多篇论文时，如果问题明确写出其中唯一一篇的完整标题，且没有跨篇提问的措辞，工作台会检索该篇，并在回答上方显示实际采用的检索范围。
- **阅读历史**：工作台会在本机论文库保存已完成的问答、实际检索范围和原文引用，包括证据不足的结果。刷新页面后会显示最近的记录，也可以按问题、回答或论文标题查找更早记录。点击「沿用论文」可为下一次提问选回这条记录涉及的论文；「导出 Markdown」会下载该条问答、原文摘录和引用链接。
- **继续追问**：点击一条已保存问答上的「继续追问」，可以在原论文范围内补问一个相关问题。工作台会显示上一问与转换后的检索问题，并为新答案重新检索和核对原文。追问时，上一问与上一答的片段会发送给当前配置的模型，以便理解指代；可点击「取消追问」恢复独立提问。

### 笔记、阅读页码与研究专题

- **论文笔记与收藏引用**：从论文库点「笔记」可以为每篇论文保存阅读笔记。在已保存的问答里点「收藏引用」，证据会归入原论文，保留来源问题和原文页码；表格引用有坐标时也会保留行定位，重复收藏同一条证据会沿用已有收藏。在两个工作台编辑时，界面会保留发生冲突的草稿，并显示另一处保存的版本供对照。点「导出 Markdown」会下载已保存的笔记和这篇论文的全部收藏，导出的文件可离线阅读（打开原文链接需要在原地址运行工作台）。
- **PDF 阅读页码记忆**：读到一半时，可以在论文笔记里手动保存 PDF 阅读页码。下次在论文库点「继续读第 N 页」就能回到该页。每篇论文保存一个页码，可更新或清除，也会随论文库备份和恢复。
- **跨论文研究专题**：从工作台顶栏打开「研究专题」，新建专题并添加相关论文；展开各篇论文的「阅读笔记与收藏」可以对照原有笔记、证据和原文。专题小结单独保存，一篇论文可以加入多个专题。专题可导出为一份 Markdown，包含已保存的小结、各篇笔记和全部收藏。专题中有 1 至 8 篇可问答论文时，点「用专题论文提问」即可把它们设为本次检索范围。
- **专题引文、搜索与问答**：要给专题小结中的结论加证据，先将光标放在对应文字后，再从该专题的论文收藏中点「引用到小结」；保存专题后，可在预览或导出的 Markdown 中点证据编号打开原文。已经引用的证据保留原文摘录和位置，论文移出专题或原收藏取消后仍可核查，删除小结里的编号即可取消该处引用。点「搜索专题」可在本机查找已保存的小结、专题论文的笔记、收藏引文，以及仍挂在小结里的原文证据（多个关键词用空格分隔）。专题问答会保存到该专题并出现在全局阅读历史中；用「查看专题问答」进入专题记录，可以搜索、继续追问和收藏引用。移出某篇论文后已保存的问答仍可查看，以它为范围的追问需要先把论文重新加入专题；删除专题后，原有问答仍能从全局阅读历史找到。

### 表格定位、数值校验与可复算

- **跨篇数值复算**：勾选两篇论文后，可以提问「两篇论文每位参与者的报酬相差多少美元？第一篇是第二篇的多少倍？」PaperPilot 会核对原文数值，给出两篇论文的出处、公式和可复算结果。差值为绝对差，两个百分数相减以百分点表示；倍数按回答中列出的两个来源顺序相除。单位或表格统计口径无法对齐时，工作台会提示补充信息。
- **单表单元格复算**：只选一篇论文时，可以写明表号，用同一行的两列或同一列的两个分类行计算。例如「表 5 中 APF + MRC_S 与 APF + MRC 的平均重置次数相差多少？APF + MRC_S 是 APF + MRC 的多少倍？」结果会列出两个单元格、公式和原文行定位；单元格选定后，复算在本机完成。
- **结构化表格与行定位**：具有文本层的英文论文会把明确的表头和对齐的数值行按「列名：单元格」入索引。可定位的双层表头保留完整列名，例如 `Overall / Test`；同页纵向排列、具有可识别重复表头的子表会保留各自的表头与行。问题明确写出表号或提到子表时，检索会纳入这些结构化子表行；单篇提问写出表号时，已匹配的表格行会优先进入上下文。点击带坐标的「表格行」引用，可在原文局部预览里看到标记的行，也能打开完整 PDF 对应页。旧索引中的引用直接打开 PDF 对应页，可通过「重建索引」启用行定位；无法对齐的表头和复杂版式仍依赖原有的文本提取效果。
- **跨页续表**：跨页表格会在续表标记、相邻页表号和列边界吻合时沿用表头。续页仅写 `Continued from previous page` 时，前后页仍须有唯一对应的页尾和页首表格，且列边界吻合；续页没有重复表头时，首行数据也会入索引，每条引用指向该行在原 PDF 中的页码和位置（已入库论文可通过「重建索引」启用跨页取证）。
- **原文摘录与数值核对**：工作台会为每条结论显示原文摘录及对应论文标题和页码，点击标题可直接打开 PDF 对应页，点击证据编号可展开完整片段。服务会核对摘录确实出现在引用文本中，摘录无法核对时改为展示来源段落；跨篇上下文缺少某篇论文的证据时，工作台会列出受影响的论文。回答里的阿拉伯数字须能从该结论引用的原文中核对，百分比和美元金额须与原文相应的标记一起匹配（例如「12 美元」可以引用原文中的 `$12`）；短摘录省略数字时，会展示包含这些数字的原文段落。本机模型的跨篇回答若未通过数值校验，会用更多已检索到的原文重新生成一次；仍无法核对时，工作台会提示数值证据不足。

### 检索策略、后台导入与限制

- **检索与语言策略**：中文或中英混合问题会先转换成英文查询，以复用现有的英文论文索引；回答默认使用简体中文，引用保留原文与页码；纯英文问题使用英文回答。单篇 PDF 问答在保留混合排序首位的同时，将 BM25 首条命中保留在前两位，证据目标预算为 2048 token；跨篇对比会在每篇论文内分别做混合检索，按篇交替挑选证据，目标预算为 3840 token。中文提问会多一次模型调用；问答时，问题和检索到的证据片段会发送给配置的模型服务。若问答提示模型服务调用失败，可检查 `.env` 配置和模型服务状态；若界面提示证据不足，可尝试缩小问题或核对所选论文。
- **后台导入与生命周期管理**：上传后，论文会在后台完成解析和索引，期间可以继续提问已入库的论文，刷新页面后也能看到导入状态。索引任务在 SQLite 中保存，服务重启后会接手未完成的任务，失败时可在论文库中重试。论文可以归档和恢复（归档会从可提问列表移除论文，同时保留原文和历史引用链接）；重建索引在后台进行，只有新索引构建成功后才切换，已有可用索引在此期间继续提供问答。
- **输入限制**：单个文件最多 `50 MiB`，PDF 最多 `250` 页，图片最多 `2500 万`像素；每次最多选择 `8` 篇论文；单个问题最多 `4096` 字符。

## 本地 OCR

安装 Tesseract 后，工作台会在本机识别没有文字层的扫描页。也可以直接上传 PNG 或 JPEG 截图，工作台会把图片封装为单页 PDF，方便引用和备份。英文识别使用 `eng`；如果已安装简体中文语言数据，可用 `PAPERPILOT_OCR_LANGUAGES=eng+chi_sim uv run --locked paper-rag` 启用中英识别。

- **安装方式**：macOS 可用 `brew install tesseract`，Debian 或 Ubuntu 可用 `sudo apt install tesseract-ocr`。OCR 在本机进行，回答问题时检索到的转录片段会发给当前配置的模型。
- **OCR 表格与双层表头**：OCR 引用会注明「OCR 转录」。清晰数值表格的列名和多行数据可通过分隔线或文字对齐确定；双层表头的分组清晰时，引用会保留完整列名（例如 `Overall / Test`）并定位到原图的数据行。列归属不明确时，仍可检索可信的 OCR 原文；模糊或低置信度的文字可能被跳过。
- **多表截图与跨页续表**：一张截图中清晰分隔的并排表格和上下表格可以分别引用，各自保留可识别的表号、表头和行坐标；小表的表头可通过局部放大复识别，数值仍需和整图识别在对应位置一致。相邻扫描页上有明确续页提示、至少两行可信数据且列位置吻合时，OCR 可沿用前页表头，并将每条引用定位到对应的扫描页。
- **倾斜、低对比度与拍照透视**：OCR 会尝试扶正轻微倾斜的扫描页；对比度较低时，数字需要在增强前后两次识别中读数一致、位置对应，才会作为证据入库，倾斜表格的引用框跟随原图行方向。拍照时如果完整保留了纸张四边，且纸张与背景反差足够，OCR 会尝试在本机纠正透视，表格引用仍会定位到照片中的原始行（纸张弯曲、边缘被裁掉或细字无法可靠识别时，能提取的结构化证据可能较少）。

## 项目结构

```text
paperpilot-rag/
├── src/paper_rag/
│   ├── api/                 # FastAPI 路由与入口（main.py、web.py、pdf_location.py、uploads.py）
│   ├── web/                 # 模块化前端工作台（index.html、workspace.css、workspace.js、pdf-location.html、workspace.webp）
│   ├── data/                # PDF/表格解析、本地 OCR 与预处理、分块、SQLite 存储/笔记/历史/专题/任务/快照
│   ├── retrieval/           # BM25、Dense、Hybrid 检索与窗口索引存储
│   ├── generation/          # Prompt 构建、上下文装填、答案/数值/算术校验、多模式 LLM 客户端
│   ├── pipeline/            # 单篇/跨篇问答、追问、范围聚焦、表格算术与后台导入流水线
│   └── evaluation/          # 中文 PDF QA、QASPER、RAGAS 评测模块
├── data/benchmarks/         # 4 套中文问答题集（v1、study_scope、acl、tables）
├── paper_pdf/               # 随仓库提供的两篇样例论文 PDF（NEPR、MARR）
├── scripts/                 # 核心评测、窗口索引构建、库备份恢复与发布验收脚本
├── docs/                    # 个人 Beta 指南与检索优化/工程记录文档
└── tests/                   # 自动化单测与集成测试套件
```

## 开发验证

```sh
uv run --locked ruff check .
HF_HUB_OFFLINE=1 uv run --locked pytest -q
node --check src/paper_rag/web/workspace.js
```

测试用临时 PDF 和模拟模型覆盖论文入库、中文单篇问答、跨篇对比、证据不足、PDF 回链与模块化前端静态资源，可以在无模型密钥的环境运行。检索评测和批量问答评测使用 QASPER，实验结果和复现说明见 [检索优化报告](docs/Day7_Retrieval_Optimization_Report.md)。

## 中文问答评测

先导入仓库自带的两篇 PDF，然后运行真实模型评测。默认使用本地配置，无需另开 Web 服务。

```sh
uv run --locked python scripts/evaluate_pdf_qa.py --revision "$(git rev-parse HEAD)"
```

[中文题集 v1](data/benchmarks/pdf_qa_zh_v1.json) 有 19 道题，覆盖单篇、跨篇、可复算的数值比较和证据不足。默认报告写入 `storage/metadata/pdf_qa_zh_v1.report.json`，记录逐题答案、引用、耗时和检查结果。可以用 `--case compare-payment-arithmetic` 只跑指定题目，或用 `--base-url http://127.0.0.1:8000` 评测已启动的服务。

自动检查核对可答性、中文输出、关键字段与原文证据摘录。跨篇题可以为每篇论文设置 `claim_patterns`，要求对应陈述同时匹配论文标识、关键事实和该篇参考来源。自动结果覆盖题集列出的事实，其他陈述仍需复核。两篇 PDF 的结果用于观察回归，发布质量还需要独立题集验证。

[实验边界题集](data/benchmarks/pdf_qa_zh_study_scope_v1.json) 复现了 NEPR 和 MRC 试读里的复合问题。单篇问题同时询问实测结果和研究局限时，工作台会分别检索，并尽量按论文小节边界选取原文。题集检查实测结果、局限与后续工作的出处，也用 `forbidden_answer_patterns` 捕捉已观察到的错误，例如把待验证场景写成实验结论。可用以下命令对已载入样例的本机 Beta 运行专项评测。

```sh
uv run --locked python scripts/evaluate_pdf_qa.py \
  --suite data/benchmarks/pdf_qa_zh_study_scope_v1.json \
  --base-url http://127.0.0.1:8025
```

可用 `--suite` 和 `--pdf-dir` 评测其他论文。仓库提供六道来自两篇 ACL Anthology 论文的独立试用题。将原文分别保存为 `QASPER.pdf` 和 `SciFact.pdf` 并导入待评测的论文库。评测器会核对 PDF 指纹和参考证据所在页。[QASPER 原文](https://aclanthology.org/2021.naacl-main.365.pdf) · [SciFact 原文](https://aclanthology.org/2020.emnlp-main.609.pdf)

```sh
uv run --locked python scripts/evaluate_pdf_qa.py \
  --suite data/benchmarks/pdf_qa_zh_acl_v1.json --pdf-dir /path/to/pdfs
```

如果使用 `PAPERPILOT_DATA_DIR` 隔离评测库，导入和评测时使用同一个目录。自定义题集的默认报告文件名带题集指纹，也可以用 `--report` 指定路径。

[表格题集](data/benchmarks/pdf_qa_zh_tables_v1.json) 覆盖 SciFact、MRC 与 QASPER 的相邻列、重复计数、小数、双层表头和同页子表。将 `SciFact.pdf`、`MARR_arxiv.pdf` 和 `QASPER.pdf` 放到同一个目录并建立新索引后，用 `--suite data/benchmarks/pdf_qa_zh_tables_v1.json --pdf-dir /path/to/pdfs` 验证。

报告会按原因汇总问答请求错误。模型限流返回 `429`，服务提供有效等待时间时会附带 `Retry-After`。模型超时返回 `504`。模型无法连接、输出被截断或引用校验失败时，`X-PaperPilot-Error` 会给出不同的错误码供排查。

工作台会保留请求失败的问题。模型服务提供有效等待时间时，页面会显示本机时间的可重试时刻。

评测会在每题结束后保存报告，遇到模型限流时暂停。模型服务提供有效等待时间时，报告也会记录该时间。服务恢复后，使用相同报告路径和参数加 `--resume` 即可继续。续跑保留已完成的质量检查结果，只重试请求失败或尚未尝试的题目。

成功的问答响应会在 `Server-Timing` 中记录索引加载、问答流程和总耗时，评测报告保留这些数据供排查。

## QASPER 检索评测

如尚未准备标准化后的 QASPER 数据集，可先运行 `uv run --locked python scripts/build_corpus.py` 生成 `data/processed/` 下的拆分文件，再独立运行检索评测。它使用同一份索引比较 Dense、BM25 和 Hybrid，并核对证据是否实际进入 2048 token 的生成上下文。这个流程不调用生成模型。

```sh
uv run --locked python scripts/build_windowed_index.py \
  --input data/processed/test_papers.jsonl --index-dir data/indexes/qasper_test_windowed_v2
uv run --locked python scripts/evaluate_qasper_retrieval.py --split test
```

这次在独立的 Test 集上评估了 1,309 道带可定位正文证据的问题。Hybrid 的 Hit@10 为 95.5%，装入上下文后至少命中一处证据的比例为 88.9%。报告写入 `storage/metadata/qasper_test_retrieval_v2.report.json`，这些指标衡量检索与上下文装填。

## 数据目录与恢复

用 `paper-rag --data-dir 路径` 启动时，论文库、索引和导入文件都写入指定目录。已有安装仍可使用原目录，命令行工具也识别 `PAPERPILOT_DATA_DIR`。

```sh
uv run --locked python scripts/library_snapshot.py backup ./library-backup
uv run --locked python scripts/library_snapshot.py restore ./library-backup ./restored-library
uv run --locked paper-rag --data-dir ./restored-library
```

备份包含论文库、原文、可用索引、导入任务、阅读记录、笔记、收藏引用和研究专题，恢复会核对文件哈希并写入新目录。备份时正在处理的导入任务会在恢复后重新排队。备份包含论文全文、问答和笔记，应保存在合适的私有位置。

## 发布验收

启动已配置的模型服务后，在项目根目录运行验收。命令使用锁定依赖和新建的虚拟环境安装 PaperPilot，再用独立目录和临时端口启动工作台。

```sh
uv run --locked --isolated --no-editable python scripts/accept_release.py
```

验收会导入两篇随仓库提供的 PDF，运行整套中文问答题集，并验证专题内的追问、笔记、原文证据、搜索和 Markdown 导出。随后在另一个目录和端口恢复备份，重新检查两份 PDF 的指纹、专题记录和原文表格行链接。问答使用当前配置的模型服务。

每次运行都会在 `storage/metadata/release-acceptance/` 下创建独立目录，留下 `report.json`、工作台日志和备份。报告记录提交、逐题结果、各阶段用时及失败原因。有阶段失败时命令以非零状态退出。可以用 `--output-dir` 指定报告根目录，或用 `--import-timeout` 增加首次导入等待的秒数。
