# PaperPilot-RAG Day 7 开发与实验报告

- 阶段主题：BM25 与 Hybrid RRF 参数优化、上下文预算评估
- 整理日期：2026-11-27
- 项目仓库：`GYShuo/paperpilot-rag`
- 本地路径：`/Users/shuo/Projects/paperpilot-rag`
- 阶段状态：Day 7 已结束；用户确认全量检查通过并结束本阶段

## 1. 开发目标与范围

Day 6 已建立基于 V2 Parent Chunk 的 Dense、BM25 和 Hybrid RRF 三套检索基线。Day 7 的目标是在不改变切分策略、Embedding 模型和 Dense 检索策略的前提下，通过参数搜索改善检索排序，并验证优化效果在不同上下文预算下是否仍然成立。

本阶段仅使用 V2；V0、V1 已被用户明确弃用，不再参与本轮对照。用户明确要求不优化 Dense、不引入新的检索策略，只调整 BM25 与 RRF 参数。若 BM25 最优参数发生变化，则重新搜索 RRF。最终根据 Validation 实验确定默认配置；用户明确决定不开展本阶段的 Test 独立验证。

## 2. 实验基础与控制变量

| 项目 | 设置 |
|---|---|
| 数据集 | QASPER Validation |
| 论文数 / 原始问题数 | 281 / 1005 |
| 有效问题数 | 888 |
| 无可定位正文 Evidence 而排除 | 117 |
| 缺失论文记录 / 索引导致排除 | 0 / 0 |
| Parent Chunks / Embedding Windows | 4974 / 8640 |
| Embedding 模型 | `sentence-transformers/all-MiniLM-L6-v2` |
| 向量维度 | 384 |
| Embedding 最大序列长度 / Window overlap | 256 / 32 tokens |
| 检索范围 | 指定论文内部（within_paper） |
| BM25 IDF 范围 | Validation 全部 Parent Chunks |
| Evidence Threshold | 0.25、0.5、0.75 |
| Context Budget | 1024、2048、4096 tokens |

117 个被排除的问题不等同于全部不可回答问题。所有对照方法使用相同有效问题集、V2 索引和证据评价口径。Dense 完整排序从 Day 6 Hybrid 缓存恢复，并与 Day 6 Dense Top-10 和逐问题指标核对，不重新计算 Query Embedding。

### 2.1 指标说明

- SINGLE：首次有单个 Chunk 覆盖任一已定位 Evidence 达到指定比例时的排名。
- UNION：按顺序累积 Chunk，首次联合覆盖任一已定位 Evidence 达到指定比例时的排名；重叠字符区间不重复计入覆盖。
- Hit@K：首次满足命中条件的排名不超过 K 的问题比例。
- MRR@10：首次命中排名倒数的均值，超过 10 或未命中记为零。
- Context Hit Rate：最终装填的全部上下文是否达到 Evidence 覆盖阈值的问题比例。
- Mean Context Tokens / Mean Selected Chunks / Utilization：平均实际上下文长度、选中块数及预算利用率。

这些指标衡量证据检索与装填，不是最终答案准确率或完整多证据召回率。

## 3. 开发过程与技术原理

### 3.1 Task 1：初始 RRF 参数搜索

RRF（Reciprocal Rank Fusion）通过名次而非原始分数融合两路检索：

$$
S(d)=\frac{w_D}{k+r_D(d)}+\frac{w_B}{k+r_B(d)}
$$

某路没有返回该候选时，该路贡献为零；排名从 1 开始。这样可以避免余弦相似度与 BM25 分数的数值尺度不同导致融合偏差。`k` 越小，靠前排名的相对优势越强；`k` 越大，排名之间的贡献差异越平缓。固定 Dense 权重为 1.0 即可研究相对权重，没必要同时遍历两路绝对权重。

搜索范围：`k ∈ {10,20,40,60,100,200}`；BM25 weight ∈ `{0.25,0.5,0.75,1.0,1.25,1.5,2.0,3.0}`，共 48 组。使用旧 BM25 参数 `k1=1.5, b=0.75`，先复现 Day 6 排名及指标，结果 PASS。

| 候选配置 | k | BM25 weight | Mean UNION MRR@10 | Mean UNION Hit@1 |
|---|---:|---:|---:|---:|
| MRR 最优 | 100 | 0.75 | 0.5526 | 0.3750 |
| Hit@1 最优 | 20 | 0.75 | 0.5523 | 0.3761 |
| Day 6 RRF 配置 | 60 | 1.0 | 0.5495 | 0.3709 |

结论：旧 BM25 下适当减小 BM25 权重有利于排序，k 在较宽范围内影响较小。该结论仅适用于旧 BM25 排名，因此不能直接视为最终 Hybrid 配置。

### 3.2 Task 2：BM25 参数优化

BM25 将词频、逆文档频率与文档长度结合起来。当前实现的单词项得分为：

$$
IDF(t)\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/avgdl)}
$$

其中 $IDF(t)=\log(1+(N-df(t)+0.5)/(df(t)+0.5))$。当前代码还按查询词频对词项贡献加权。`k1` 控制词频饱和，`b` 控制长度归一化强度。`b=0` 不做长度归一化，`b=1` 使用完整长度归一化项。

BM25 的倒排表、词频、IDF 和文档长度不依赖 k1、b，因此本轮只构建一次内存索引，再遍历参数重新评分。索引规模：4974 个文档，词表 22450，平均词项数约 200.498（BM25 分词口径，不是 MiniLM Tokenizer）。

搜索范围：k1 从 0.50 到 3.00，步长 0.25；b 从 0 到 1，步长 0.1，额外包含历史值 0.75。按脚本设计共 132 组（11×12），包含原配置。主目标是三个阈值下 UNION MRR@10 的宏平均，最终脚本依次以 Mean UNION Hit@10、Hit@1 作为次级目标，同分优先历史配置，再考虑参数距离。各组只做排名评价，最后对原参数与最佳参数做完整预算评价。

| 指标 | 原参数 (1.50, 0.75) | 优化参数 (2.25, 0.10) | 绝对变化 |
|---|---:|---:|---:|
| Mean UNION MRR@10 | 0.481168 | 0.506542 | +0.025374 |
| Mean UNION Hit@10 | 0.914039 | 0.915916 | +0.001877 |
| Mean UNION Hit@1 | 0.285661 | 0.319820 | +0.034159 |

MRR 相对提升约 5.27%，Hit@1 提升约 3.42 个百分点，Hit@10 提升约 0.19 个百分点。收益主要体现在相关证据排得更靠前，而非前十名覆盖率的大幅增长。较大的 k1 和较小的 b 可能更适合当前文本块与问题分布，但这不是跨数据集的因果结论。

### 3.3 Task 3：使用优化 BM25 重新搜索 RRF

由于 BM25 最优值已变化，旧 RRF 网格不能直接复用。保持 Dense 冻结，使用 `k1=2.25, b=0.10` 重算 BM25 排名；核验 Dense 与优化 BM25 Top-10、逐问题原始排名指标、问题 ID 和文本、V2 manifest 与 build config。日志均为 PASS。

重新评估相同的 48 组 RRF 参数，主指标仍为三个 Evidence Threshold 下 UNION MRR@10 的宏平均，次指标为 Mean UNION Hit@1，进一步按 0.5 阈值 MRR 等规则排序。

| k | weight=0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 | 3.0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.5287 | 0.5507 | 0.5614 | 0.5633 | 0.5562 | 0.5524 | 0.5414 | 0.5311 |
| 20 | 0.5320 | 0.5548 | 0.5588 | 0.5638 | 0.5580 | 0.5549 | 0.5456 | 0.5360 |
| 40 | 0.5360 | 0.5558 | 0.5608 | 0.5641 | 0.5588 | 0.5570 | 0.5457 | 0.5376 |
| 60 | 0.5369 | 0.5560 | 0.5601 | **0.5644** | 0.5590 | 0.5571 | 0.5464 | 0.5383 |
| 100 | 0.5382 | 0.5560 | 0.5602 | 0.5642 | 0.5588 | 0.5565 | 0.5466 | 0.5389 |
| 200 | 0.5377 | 0.5566 | 0.5608 | 0.5642 | 0.5590 | 0.5565 | 0.5465 | 0.5398 |

表内为 Mean UNION MRR@10，保留日志四位小数。

最终最优配置：`k=60, dense_weight=1.0, bm25_weight=1.0`，Mean UNION MRR@10 = 0.5644002634，Mean UNION Hit@1 = 0.3862612613；0.5 阈值 MRR@10 = 0.5659177034。Hit@1 单独最优为 k=10、BM25 weight=0.75（0.3885）。k=40–200、等权融合结果非常接近，不能声称 k=60 显著领先。旧 BM25 搜索最优 MRR 为 0.5526，新搜索为 0.5644，差约 0.0118。

## 4. Context Budget Evaluation

### 4.1 为什么需要预算实验

Embedding Window 的最大输入长度（256 tokens）与最终生成上下文预算是两个不同概念。Embedding Window 用于向量编码；Parent Chunk 用于排序和上下文组织。当前预算统计使用 MiniLM Tokenizer，设置 `truncation=False`，只做计数，不把 4096 tokens 送进 MiniLM 编码。

预算实验可以衡量有限输入空间内的证据覆盖与排序表现，为后续生成模型的输入长度、推理成本和上下文噪声控制提供依据。但现在使用的是代理 Tokenizer，尚不能确定真实生成模型的最佳预算。将来可以选择更长上下文的生成模型，且无需因此更换 Dense Embedding 模型；确定生成模型后应按其 Tokenizer 重新核算完整 Prompt 和输出预留空间。

装填策略保持 Day 6 口径：按照检索排名贪心选择完整 Parent Chunk，放不下的块跳过，再尝试后续块，不截断文本；最终上下文重新计数。Separator tokens 日志为 0，不代表未来生成模型的分隔符或提示词开销也为零。

### 4.2 六组配置

| 方法 | BM25 k1 / b | RRF k | Dense weight | BM25 weight |
|---|---|---:|---:|---:|
| Dense | — | — | — | — |
| BM25 optimized | 2.25 / 0.10 | — | — | — |
| Hybrid A | 2.25 / 0.10 | 60 | 1.0 | 1.0 |
| Hybrid B | 2.25 / 0.10 | 100 | 1.0 | 1.0 |
| Hybrid C | 2.25 / 0.10 | 10 | 1.0 | 0.75 |
| Hybrid D | 2.25 / 0.10 | 20 | 1.0 | 1.0 |

六种方法分别在三种预算下评估，共 18 个方法—预算组合；全部采用同一批 888 个问题。

### 4.3 实际结果（UNION，Evidence Threshold=0.5）

| 方法 | Budget | Hit@10 | MRR@10 | Context Hit | Mean Tokens | Mean Chunks | Utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1024 | 0.6261 | 0.4519 | 0.6261 | 990.2 | 4.36 | 0.9670 |
| BM25 optimized | 1024 | 0.5890 | 0.4383 | 0.5890 | 984.4 | 3.60 | 0.9613 |
| Hybrid A | 1024 | 0.6610 | 0.5089 | 0.6610 | 994.6 | 3.99 | 0.9713 |
| Hybrid B | 1024 | 0.6599 | 0.5084 | 0.6599 | 994.5 | 3.99 | 0.9712 |
| Hybrid C | 1024 | 0.6543 | 0.5043 | 0.6543 | 992.7 | 4.04 | 0.9694 |
| Hybrid D | 1024 | 0.6610 | 0.5088 | 0.6610 | 994.3 | 3.99 | 0.9710 |
| Dense | 2048 | 0.8446 | 0.5002 | 0.8446 | 1993.9 | 7.72 | 0.9736 |
| BM25 optimized | 2048 | 0.8198 | 0.4944 | 0.8209 | 1974.6 | 6.77 | 0.9641 |
| Hybrid A | 2048 | 0.8514 | 0.5538 | 0.8536 | 2001.0 | 7.28 | 0.9771 |
| Hybrid B | 2048 | 0.8536 | 0.5540 | 0.8559 | 2000.9 | 7.28 | 0.9770 |
| Hybrid C | 2048 | 0.8615 | 0.5525 | 0.8637 | 1999.2 | 7.36 | 0.9761 |
| Hybrid D | 2048 | 0.8559 | 0.5541 | 0.8581 | 2000.8 | 7.28 | 0.9770 |
| Dense | 4096 | 0.9313 | 0.5114 | 0.9718 | 3629.2 | 13.28 | 0.8860 |
| BM25 optimized | 4096 | 0.9189 | 0.5079 | 0.9505 | 3528.3 | 11.95 | 0.8614 |
| Hybrid A | 4096 | 0.9403 | 0.5657 | 0.9786 | 3637.2 | 12.98 | 0.8880 |
| Hybrid B | 4096 | 0.9392 | 0.5654 | 0.9775 | 3637.2 | 12.97 | 0.8880 |
| Hybrid C | 4096 | 0.9414 | 0.5629 | 0.9797 | 3636.7 | 13.01 | 0.8879 |
| Hybrid D | 4096 | 0.9414 | 0.5654 | 0.9797 | 3637.2 | 13.00 | 0.8880 |

原始排序 MRR@10（未受预算限制）：Dense 0.5114、BM25 optimized 0.5078、Hybrid A 0.5659、B 0.5657、C 0.5631、D 0.5654。

### 4.4 与 Day 6 基线的对比及分析

| 指标（UNION / 0.5） | Day 6 Hybrid | Day 7 Hybrid A | 变化 |
|---|---:|---:|---:|
| Raw MRR@10 | 0.5513 | 0.5659 | +0.0146 |
| Raw Hit@1 | 0.3716 | 0.3863 | +0.0147 |
| 1024 Context Hit | 0.6622 | 0.6610 | -0.0012 |
| 2048 Context Hit | 0.8637 | 0.8536 | -0.0101 |
| 4096 Context Hit | 0.9786 | 0.9786 | 0.0000 |
| 1024 MRR@10 | 0.4961 | 0.5089 | +0.0128 |
| 2048 MRR@10 | 0.5410 | 0.5538 | +0.0128 |
| 4096 MRR@10 | 0.5512 | 0.5657 | +0.0145 |

重要结论：Day 7 Hybrid A 在三种预算下均优于本轮 Dense 与优化 BM25 的 MRR 和 Context Hit，但与 Day 6 Hybrid 相比，排序指标改善并不意味着证据覆盖也全面改善。1024、2048 的 Context Hit 略降，4096 持平。优化后的 BM25 在 1024、4096 下 Context Hit 也低于旧 BM25（0.5968、0.9538），说明排名目标与有限预算装填目标存在取舍。

Hybrid A 在 1024、2048、4096 下相对于 Dense 的 MRR 分别增加 0.0570、0.0536、0.0543；Raw MRR 相对 Dense 提升约 10.66%。Hybrid C 在 2048 下具有最高 Context Hit（0.8637），C/D 在 4096 下并列最高（0.9797）。A 仍是原始排序 MRR 最优且各预算排名表现稳定的统一配置候选。

4096 的 Context Hit 高于 Hit@10，是因为最终上下文可包含超过十个 Chunk。预算利用率在 4096 时降低，可能与候选文本总量不足、完整块装填剩余空间有关；当前未做逐问题原因分解，不应断言单一原因。

## 5. 最终配置与技术决策

```python
BM25_K1 = 2.25
BM25_B = 0.10
RRF_K = 60
DENSE_WEIGHT = 1.0
BM25_WEIGHT = 1.0
```

- 保持 Dense V2 和所有 V2 索引不变。
- BM25Retriever 默认参数更新为 2.25 / 0.10；Day 6 评测脚本仍显式使用旧参数，保留历史实验可复现性。
- RRF 保持原本等权、k=60 的配置，无需更改融合策略。
- 2048 tokens 可作为生成阶段初始预算候选，4096 作为高覆盖对照；这不是已冻结的生产默认预算。
- 用户决定直接采用 Validation 最优 BM25 参数，不进行 Test 独立验证。参数最优性仅限已搜索的范围及当前评测集。

## 6. 工程实现与代码文件

| 文件 | 本阶段职责 |
|---|---|
| `scripts/search_bm25_params.py` | 搜索 k1、b；复用一次倒排索引；记录参数和最佳配置的完整预算评测 |
| `scripts/search_hybrid_rrf_params.py` | 初次 RRF 搜索及后续替换为优化 BM25 版本；恢复 Dense 排名、重算 BM25、验证输入一致性、网格搜索 |
| `scripts/evaluate_hybrid_context_budget.py` | 复用排序与上下文装填接口，评价六种方法 |
| `src/paper_rag/retrieval/bm25_retriever.py` | 更新构造器默认参数，检索算法不变 |
| `tests/test_hybrid_rrf_parameter_search.py` | 验证参数网格、排名恢复、BM25 对齐及防覆盖 |
| `tests/test_hybrid_rrf_grid_search.py` | 更新旧接口测试及有效 Evidence 测试数据 |
| `tests/test_hybrid_context_budget.py` | 验证候选集、预算评价、空候选及防覆盖 |
| `tests/test_bm25_retriever.py` | 新默认参数测试及已有 BM25 功能测试 |

文件清单依据本阶段交付与聊天记录；未读取最终本地 Git diff，不能作为精确提交文件列表。

### 6.1 关键调用关系

```text
Day 6 Hybrid 完整候选缓存 ──> prepare_question_records() ──> Dense 排名
V2 Parent Chunks + 新 BM25 参数 ──> attach_optimized_bm25_rankings() ──> BM25 排名
Dense 排名 + BM25 排名 ──> HybridRetriever.fuse() ──> Hybrid 排名
各路排名 ──> evaluate_ranked_chunks() ──> Raw Ranking 指标
各路排名 ──> pack_ranked_chunks() ──> evaluate_packed_context() ──> 预算指标
```

复用已有 `RankedChunk`、证据评价函数和上下文装填逻辑，避免不同方法采用不同评价口径。结果使用新文件名和排他写入模式 `open("x")`，避免覆盖。

## 7. 测试、问题修复与工程经验

| 问题 | 原因 | 处理 |
|---|---|---|
| Ruff TRY004 | 对类型不符使用 ValueError | 类型错误改用 TypeError |
| Ruff format 未通过 | 代码排版不符合项目格式化规则 | 统一格式化并检查 |
| `unexpected keyword argument 'baseline_records'` | 旧测试仍使用已替换的 RRF 排名恢复接口 | 按当前 Dense 恢复 / BM25 重算两阶段接口更新测试 |
| `Evidence locations cannot be empty` | 测试 fixture 缺少真实证据位置，且 Chunk 来源映射不完整 | 构造 EvidenceLocation 和 ChunkSpan，保持评测约束 |

一次全量回归日志为 267 passed、1 failed；随后修复测试并由用户确认专项测试、全量检查全部通过。最终通过测试数量未贴出完整日志，不填造最终数字。默认参数更新后未见单独的完整测试日志，用户已确认 Day 7 结束。

本阶段工程协作需要改进：助手多次交付未经实际 Ruff/pytest 验证的代码，引发二次修改；还曾反复要求用户提供局部代码。后续应一次性读取完整相关文件，优先复用接口，提供完整可粘贴代码，并明确实际检查范围。对简单修改和 Git 操作采用必要且简洁的步骤，不反复索取已知信息。

## 8. 学习要点与关键问答

**为什么不直接加权 Dense 和 BM25 原始分数？** 两者分数尺度和分布不同，直接相加可能造成某路主导；RRF 按排名贡献融合，权重控制两路相对影响。

**没有 BM25 词法匹配的候选为什么仍可能被 Hybrid 返回？** 因为候选还可以来自 Dense，该候选的 BM25 贡献为零，但 Dense 贡献仍然存在。本项目 Dense 对同论文全部 Parent Chunk 排序。

**为什么 BM25 优化后还需要重新优化 RRF？** BM25 参数改变会改变其内部排序，融合输入变化后，旧参数最优性不再成立。本轮最优 BM25 weight 从 0.75 回到 1.0，正体现这一点。

**Dense 是否也有参数？** 有，例如 Embedding 模型、窗口长度和重叠、聚合方式等，但这些涉及表示或排序策略。用户本阶段明确冻结 Dense，因此未开展这些实验。

**为什么 256-token Embedding 模型可以评价 4096-token 上下文？** 前者限制单个 Embedding Window 的编码长度，后者是多个完整 Parent Chunk 的累计计数预算，不需要通过 Embedding 模型处理整段上下文。

**为什么不能仅以 MRR 判定最终答案质量？** MRR 评价证据出现的位置，而答案质量还受上下文噪声、证据充分性、生成模型和 Prompt 影响。当前未接入真实生成模型完成问答评估。

## 9. 实验产物与复现方式

| 结果文件（均位于 `storage/metadata/`） | 用途 |
|---|---|
| `day6_dense_v2_eval_validation.json` | 冻结 Dense 基线 |
| `day6_bm25_v2_eval_validation.json` | 冻结旧 BM25 基线 |
| `day6_hybrid_rrf_v2_eval_validation.json` | 冻结旧 Hybrid 基线及完整 Dense 排名缓存 |
| `day7_rrf_rank_grid_validation.json` | 旧 BM25 下的 48 组 RRF 搜索 |
| `day7_bm25_parameter_grid_validation.json` | BM25 参数网格搜索结果 |
| `day7_bm25_v2_best_eval_validation.json` | 优化 BM25 完整评价 |
| `day7_rrf_rank_grid_validation_bm25_optimized.json` | 新 BM25 下的 48 组 RRF 搜索 |
| `day7_context_budget_eval_validation.json` | 六种方法的完整预算评价 |

以下命令均从项目根目录运行。历史输出已存在时脚本会拒绝覆盖；若需复现，使用不同的新输出文件名。

```bash
# BM25 网格搜索（产生两个新结果文件）
uv run python scripts/search_bm25_params.py --grid-output storage/metadata/day7_bm25_grid_reproduction.json --best-output storage/metadata/day7_bm25_best_reproduction.json

# 优化 BM25 下的 RRF 搜索（读取既有最佳 BM25 结果）
uv run python scripts/search_hybrid_rrf_params.py --output storage/metadata/day7_rrf_optimized_reproduction.json

# 上下文预算评价（读取既有冻结结果）
uv run python scripts/evaluate_hybrid_context_budget.py --output storage/metadata/day7_context_budget_reproduction.json

# 工程质量检查
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

注意：初版 RRF 搜索脚本已被新版替换，旧网格的 JSON 保留，但若需严格复现初版搜索，应使用对应历史源码版本；不能把当前新版脚本直接当作旧版运行入口。

Git 提交约定：`feat: complete Day 7 retrieval optimization`，使用 SSH remote `git@github.com:GYShuo/paperpilot-rag.git` 推送 main。用户已确认阶段结束；最终 commit SHA 与远端状态没有在本报告中独立核验。此前提交命令仅暂存 `src/ scripts/ tests/`，实验 JSON 不属于该命令的暂存范围。

## 10. 阶段结论、限制与后续方向

Day 7 完成了两轮 RRF 搜索、BM25 参数搜索、上下文预算对照与回归测试修复。优化后的 Hybrid 在当前 Validation 的原始排序和不同预算下对本轮 Dense/BM25 对照具有稳定优势。主要收益来自 BM25 参数改善及其与 Dense 的互补性；并非更换模型、调整 V2 或引入新检索算法。

限制：本阶段未进行 Test 独立评估、显著性检验、跨论文检索、真实生成模型问答质量评价或生成延迟/费用测量。预算使用代理 Tokenizer。报告表格以用户运行日志为依据，未读取本地完整 JSON，因此未列出日志未展示的全部 132 组 BM25 结果及预算下 0.25/0.75 阈值的逐项指标。

下一阶段建议（尚未启动）：在已确定的 V2 + Hybrid 检索基础上，设计生成模型接入、证据引用与 Prompt、回答输出结构以及生成质量评价。具体模型和预算在接入时重新确定，不自动启动 Day 8。
