# PaperPilot 个人 Beta 0.2.0b7

这个版本面向个人论文阅读。可以用中文提问，核对回答里的 PDF 原文，继续追问，并把多篇论文、笔记和原文证据整理到研究专题。用完可以为每篇论文保存一处 PDF 页码，下次从论文库接着读。

## 安装和启动

下列命令适用于使用本机 Qwen 的 Apple 芯片 Mac。需要安装 Python 3.11 和 uv。首次启动会下载模型和嵌入权重。

1. 解压 `PaperPilot-0.2.0b7.zip`，打开其中的 `PaperPilot-0.2.0b7` 目录。在一个终端启动本机模型。

   ```sh
   uvx --from mlx-lm mlx_lm.server --host 127.0.0.1 --port 8012 \
     --model mlx-community/Qwen3-4B-Instruct-2507-4bit
   ```

2. 保持模型服务运行，在另一个终端安装并启动工作台。命令使用独立的 Beta 论文库目录。

   ```sh
   cp -n .env.local.example .env
   uv sync --locked
   uv run --locked paper-rag --version
   uv run --locked paper-rag --data-dir "$HOME/PaperPilot/beta-library" --port 8025
   ```

3. 打开工作台，确认显示 `本机连接` 和 Qwen。版本命令应返回 `paper-rag 0.2.0b7`。[打开 Beta 工作台](http://127.0.0.1:8025/workspace)

如果使用 OpenAI 兼容的云端模型，可以按项目首页的备用模型说明配置。使用云端模型提问时，问题和检索到的论文原文片段会发给该服务。[模型配置](../README.md#groq-20b-备用)

## 试读两篇论文

1. 从 `paper_pdf/` 先导入 NEPR，再导入 MRC。等论文库显示两篇均可选中。
2. 只选 NEPR，问「NEPR 论文的用户实验共有多少人？男性和女性各多少人？」预期为 28 人，男女各 14 人。打开第 6 页核对。
3. 同时选中两篇，问「两篇论文每位参与者的报酬相差多少美元？第一篇是第二篇的多少倍？」预期为相差 4 美元，NEPR 是 MRC 的 1.5 倍。两处原文分别在第 6 页和第 7 页。
4. 新建一个研究专题并添加两篇论文。用专题论文提问，收藏一条原文引用，然后在小结里点「引用到小结」。保存后用「搜索专题」找回证据，再导出 Markdown。
5. 只选 NEPR，问「如果想把 NEPR 用到有实体障碍物的 VR 场地，论文现有的用户实验能支持什么结论？请分别说明已测出的效果、场地限制和后续验证。」工作台会分别检索实测结果和研究局限。可打开第 7 页核对实测、第 9 页核对场地假设与后续工作。
6. 只选 MRC，问「表 5 中 APF + MRC_S 与 APF + MRC 的平均重置次数相差多少？APF + MRC_S 是 APF + MRC 的多少倍？」预期差值为 657.07，倍数约为 1.3359614。点击引文可在第 8 页定位到 M 行。
7. 打开 MRC 的「笔记」，在「PDF 阅读页码」填入 8，再点「保存页码」。刷新工作台后，从论文库点「继续读第 8 页」。页码以 PDF 阅读器显示的页序为准。

## 保存和迁移试用数据

日常数据保存在所选的 `--data-dir`。复制备份可一并保留 PDF、索引、阅读页码、历史、笔记、收藏和专题。在解压后的项目目录运行以下命令，将备份和恢复目标改成可用的新目录。

```sh
uv run --locked python scripts/library_snapshot.py backup "$HOME/PaperPilot/beta-backup" \
  --db "$HOME/PaperPilot/beta-library/paper_library.sqlite3"
uv run --locked python scripts/library_snapshot.py restore \
  "$HOME/PaperPilot/beta-backup" "$HOME/PaperPilot/beta-restored"
uv run --locked paper-rag --data-dir "$HOME/PaperPilot/beta-restored" --port 8026
```

## 遇到异常时

- 模型连接失败时，检查运行模型的终端和 `.env` 的地址，确认两者使用同一端口。
- 图像和扫描件的文字识别需要本机 Tesseract。倾斜、低清图片或复杂表格的识别效果会随原图质量变化。
- 跨论文数值复算每次使用两篇论文。同篇表格复算需要表号，以及同一行的两列名或同一列的两个分类行名。表头带有分组时，可以写出完整列名。
- 核对实验结论时，可以分两次提问。先问具体指标在真人实验中的结果，再问作者写出的局限和需要继续验证的场景。
- 记录问题时，可附上版本、模型、问题、论文标题与引用页码。涉及私有论文时，可以用自带样例尝试复现，再分享结果。

可用仓库提供的一键流程重新做发布验收，报告会记录安装、导入、中文题集、阅读页码、专题和备份恢复的结果。[发布验收](../README.md#发布验收)
