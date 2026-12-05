# RAG Retrieval Evaluation

首次复现：先按 [项目安装说明](../../README.md#本地运行-full) 配置环境。完整 SciFact corpus 与 Chroma 数据都不随仓库分发；开发期 CodingPrompt 仅本地保留。数据来源与许可见 [第三方说明](../../THIRD_PARTY_NOTICES.md#scifact--beir)。

```powershell
# 联网下载 5,183 篇 corpus；保留仓库已审阅的 queries/qrels
uv run python -m evaluation.rag.dataset.prepare_scifact --corpus-only
# 新终端启动空的本地 Chroma，保持运行
uv run python -c "from chromadb.cli.cli import app; app()" run --path ./chroma_db --host 127.0.0.1 --port 8001
# 另一个终端构库：需要实际 Embedding 凭证，会产生向量化费用
uv run python -m scripts.build_vector_db --mode batch --path rag_doc/academic/scifact
# 随后运行下文实验命令
```

仅准备 corpus 时使用 `--corpus-only`；不加该参数会同时重新导出 queries/qrels，可能覆盖本地评测数据，不是正式复现的必要步骤。`--output-root <目录>` 可将数据准备到隔离目录。没有本地语料/collection 时，不能把空检索结果当作完整实验。

本目录用于独立评估 OmniPlanner 当前 RAG 系统的**检索质量**：给定一个 SciFact 查询，OmniPlanner 的 RAG 检索器能否从已构建的 ChromaDB 知识库中召回正确的相关论文。

本实验与 `evaluation/token_optimization` 相互独立：Token Optimization 关注 Agent 全流程的 Token 消耗，本实验只关注 RAG Retrieval 本身的召回与排序质量。

## 1. 文件说明

```text
rag/
├── README.md
├── dataset/
│   ├── dataset.json          # 1109 SciFact queries
│   ├── qrels.json            # 300 queries ground truth (binary relevance)
│   └── prepare_scifact.py    # SciFact 数据准备脚本（非正式实验流程）
├── experiment.py              # 实验入口
├── experiment_scripts/       # 实验入口依赖的辅助脚本
│   ├── __init__.py
│   ├── evaluator.py          # 单 query 评估 + chunk→document 映射
│   ├── metrics.py            # 纯函数 IR metrics
│   ├── progress.py           # 进度展示
│   └── test_metrics.py       # metrics 单元测试
└── results/
│   └── <YYYYMMDD_HHMMSS>/    # 每次运行自动生成
│       ├── raw_results.json
│       ├── summary.json
│       └── summary.csv
```

| 文件 / 目录 | 作用 |
|-------------|------|
| `README.md` | 实验设计、评价指标、运行方式和结果说明 |
| `dataset/dataset.json` | BEIR SciFact Evaluation Queries（1109 条） |
| `dataset/qrels.json` | SciFact Ground Truth Relevance Judgments（300 query 有标注） |
| `experiment.py` | 加载数据、逐 query 检索、聚合指标、保存结果 |
| `experiment_scripts/evaluator.py` | 单 query 评估：embed → ChromaDB top-5 → 提取 doc_id → 计算指标 |
| `experiment_scripts/metrics.py` | Recall@K / Precision@K / MRR / nDCG@K 纯函数实现 |
| `experiment_scripts/progress.py` | 终端进度条（current/total、百分比、elapsed、ETA） |
| `experiment_scripts/test_metrics.py` | metrics 单元测试（13 个用例） |
| `results/<timestamp>/raw_results.json` | 每个 query 的详细检索结果与指标 |
| `results/<timestamp>/summary.json` | 整体实验信息与平均指标 |
| `results/<timestamp>/summary.csv` | 核心指标汇总，便于快速查看 |

## 2. 实验目标

本实验回答一个问题：

> OmniPlanner 当前的 RAG 检索器，在 SciFact 数据集上的检索质量如何？

具体拆解为：

1. Top-K 召回率（Recall@1/3/5）：相关论文有多少被召回？
2. Top-K 精确率（Precision@1/3/5）：召回的论文中有多少是相关的？
3. 排序质量（MRR、nDCG@5）：相关论文在结果中的排位如何？

本实验**不测试** Agent 是否正确选择 RAG Tool——那属于 Agent Evaluation 的范畴。本实验直接调用 RAG Core，隔离 Agent 路由的干扰。

## 3. 实验设计

### 3.1 基本流程

```text
SciFact Query
      ↓
OmniPlanner RAG Core (embed_query + ChromaDB)
      ↓
Top-5 Chunks
      ↓
Chunk → SciFact Document ID 映射 + 去重
      ↓
与 qrels (document-level) 比较
      ↓
IR Metrics
```

### 3.2 关键参数

| 参数 | 值 |
|------|-----|
| Evaluation Queries | 300（dataset.json 与 qrels.json 的交集） |
| Retrieval Top-K | 5（一次检索后截取 Top-1/3/5） |
| LLM 调用 | 0（不经过 Agent / DeepSeek Query Rewrite） |
| Embedding | DashScope TextEmbedding（复用项目真实 RAG Core） |

### 3.3 为什么不经过 Agent

完整 Agent 测试会同时受到 Agent Tool Routing、LLM Function Calling、Prompt 等因素影响。例如 Agent 没有调用 `query_knowledge_base` 时，即使 RAG 检索器本身完全正确，结果也会表现为失败。

因此本实验直接调用 RAG Core，只评价 Retrieval Quality。

## 4. Evaluation Dataset

本实验使用 BEIR SciFact 数据集，数据已预存在 `dataset/` 目录下，运行时不重新下载。

### 4.1 dataset.json

- 1109 条 SciFact queries
- 字段：`{_id, text, title}`

### 4.2 qrels.json

- 300 个 query 有 ground truth
- 格式：`{query_id: {doc_id: relevance_score}}`
- 所有 relevance score = 1（binary relevance）

实验只评估有 qrels 的 300 个 query，不人为增减。

## 5. RAG Core 接口

本实验复用 OmniPlanner 真实 RAG 核心，不重新实现 Retriever。

RAG 核心位于 `tools/rag_tool.py`：

| 函数 | 作用 |
|------|------|
| `embed_query(query: str) -> list[float]` | 调用 DashScope TextEmbedding，将 Query 转为向量 |
| `get_chroma_collection() -> chromadb.Collection` | 获取 ChromaDB Collection |

ChromaDB 配置：

- Collection 名称：`omniplanner_knowledge_base`
- Embedding 模型：由 `EMBEDDING_MODEL` 环境变量指定
- 业务默认 Top-K：`3`（硬编码于 `tools/rag_tool.py`，实验不修改）
- 连接方式：ChromaDB Server 模式（`chromadb.HttpClient`，host/port 由 `CHROMA_HOST` / `CHROMA_PORT` 配置）

### 为什么不直接调用 `query_knowledge_base` Tool

`query_knowledge_base` 内部会调用 `prepare_query()`，其中 `rewrite_query()` 可能触发 DeepSeek LLM 调用（长 Query 重写）。本实验要求 0 次 LLM 调用，因此直接使用：

```python
vector = embed_query(query)
collection = get_chroma_collection()
results = collection.query(
    query_embeddings=[vector], n_results=5, include=["metadatas", "distances"]
)
```

## 6. Document ID 映射（Chunk → Paper）

这是本实验最关键的设计点。

### 6.1 为什么需要映射

OmniPlanner 的 ChromaDB 存储的是 **chunk** 级别的记录：

```text
23,419 chunks  ←  5,183 SciFact papers (每篇论文被切成多个 chunk)
```

而 SciFact qrels 是 **document** 级别的标注：

```text
query_id → {paper_doc_id: relevance}
```

因此必须将检索到的 chunk 映射回所属的 paper document_id，才能与 qrels 比较。

### 6.2 映射方式

ChromaDB metadata 的 `source` 字段存储文件名，例如 `scifact_31715818.md`。SciFact qrels 的 doc_id 是原始论文 ID，例如 `31715818`。

映射逻辑（`evaluator.py` 的 `_extract_doc_id()`）：

```python
source = metadata["source"]  # "scifact_31715818.md"
doc_id = source[len("scifact_") : -len(".md")]  # "31715818"
```

### 6.3 去重

同一篇论文的多个 chunk 可能同时出现在 Top-5 中。`_deduplicate_preserve_order()` 保留每个 paper 首次出现的 rank，确保 `retrieved_ids` 中 doc_id 唯一。

### 6.4 非 SciFact 文档

如果 `source` 不以 `scifact_` 开头（例如其他知识库文档），该 chunk 被跳过，不参与 SciFact 指标计算。

### 6.5 一致性验证

已验证：qrels 中 283 个唯一 doc_id 全部能在 `rag_doc/academic/scifact/` 下找到精确匹配的 `scifact_{doc_id}.md` 文件，0 个不匹配。qrels doc_id 无前导零，映射结果一致。

## 7. Evaluation Metrics

### 7.1 Recall@K

> Ground Truth Relevant Documents 中，有多少被 Top-K Retrieval 召回。

计算：`Recall@1`、`Recall@3`、`Recall@5`

### 7.2 Precision@K

> Top-K Retrieved Documents 中，有多少属于 Ground Truth Relevant Documents。

计算：`Precision@1`、`Precision@3`、`Precision@5`

### 7.3 MRR (Mean Reciprocal Rank)

第一个相关文档在检索结果中的排位的倒数。例如相关文档出现在第 1 位则 RR=1，第 2 位则 RR=1/2。

### 7.4 nDCG@5

Normalized Discounted Cumulative Gain，评价相关文档在排序结果中的位置质量。由于 qrels 是 binary relevance，nDCG 使用二值增益。

### 7.5 推荐关注指标

| 指标 | 关注点 |
|------|--------|
| Recall@3 / Recall@5 | 召回能力 |
| MRR | 首个相关文档的排位 |
| nDCG@5 | 整体排序质量 |

## 8. 实验运行

### 8.1 前置条件

1. ChromaDB Server 已启动：
   ```bash
   uv run python -c "from chromadb.cli.cli import app; app()" run --path ./chroma_db --host 127.0.0.1 --port 8001
   ```
2. 向量库已构建（`scripts/build_vector_db.py`）
3. `EMBEDDING_API_KEY`、`EMBEDDING_MODEL` 环境变量已配置

### 8.2 运行命令

在项目根目录执行：

```bash
# 完整评估（300 queries）
uv run python evaluation/rag/experiment.py

# 快速冒烟测试（限制 query 数量）
uv run python evaluation/rag/experiment.py --smoke --limit 3

# 指定 query 数量
uv run python evaluation/rag/experiment.py --limit 50
```

> 注意：`experiment.py` 顶部会将项目根目录插入 `sys.path`，因此可以直接以脚本方式运行，无需 `python -m`。

### 8.3 运行流程

1. 检查运行环境（dataset、qrels、embedding 配置）
2. 加载 dataset.json 与 qrels.json，取交集得到 300 个评估 query
3. 获取 ChromaDB Collection
4. 逐 query 执行：embed → top-5 检索 → doc_id 映射 → 指标计算
5. 聚合所有 query 的平均指标
6. 保存 `raw_results.json`、`summary.json`、`summary.csv` 到 `results/<timestamp>/`

## 9. 实验结果

### 9.1 结果目录结构

每次运行自动生成独立时间戳目录，不覆盖历史结果：

```text
results/
├── 20261001_120000/
│   ├── raw_results.json
│   ├── summary.json
│   └── summary.csv
└── 20261002_150000/
    ├── raw_results.json
    ├── summary.json
    └── summary.csv
```

### 9.2 raw_results.json

每个 query 的详细结果：

```json
{
  "query_id": "1",
  "query": "...",
  "retrieved_ids": ["31715818", "14717500"],
  "relevant_ids": ["31715818"],
  "retrieved_docs": [
    {"doc_id": "31715818", "rank": 1, "distance": 0.123, "source": "scifact_31715818.md", "chunk_id": "1", "category": "academic"}
  ],
  "recall_at_1": 1.0,
  "recall_at_3": 1.0,
  "recall_at_5": 1.0,
  "precision_at_1": 1.0,
  "precision_at_3": 0.3333,
  "precision_at_5": 0.2,
  "mrr": 1.0,
  "ndcg_at_5": 1.0,
  "error": null
}
```

### 9.3 summary.json

整体实验信息与平均指标：

| 字段 | 说明 |
|------|------|
| `timestamp` | 运行时间 |
| `dataset_name` | "BEIR/SciFact" |
| `query_count` | 评估 query 总数 |
| `successful_count` / `failed_count` | 成功/失败 query 数 |
| `top_k` | 5 |
| `embedding_model` | 使用的 embedding 模型 |
| `collection_name` | "omniplanner_knowledge_base" |
| `duration_seconds` | 总耗时 |
| `recall_at_1/3/5` | 平均召回率 |
| `precision_at_1/3/5` | 平均精确率 |
| `mrr` | 平均 MRR |
| `ndcg_at_5` | 平均 nDCG@5 |

### 9.4 summary.csv

核心指标汇总：

| Metric | Value |
|--------|-------|
| Query Count | |
| Successful Queries | |
| Failed Queries | |
| Top-K | |
| Recall@1 | |
| Recall@3 | |
| Recall@5 | |
| Precision@1 | |
| Precision@3 | |
| Precision@5 | |
| MRR | |
| nDCG@5 | |
| Duration (s) | |

## 10. Error Handling

单个 Query 发生异常时，不中断整个实验：

```text
Query N → Exception → 记录 error 字段 → 继续 Query N+1
```

聚合指标时，**排除** error 非空的 query，不将其计入成功或失败的指标平均。这避免了将"检索执行失败"与"检索返回了不相关结果"混为一谈。

## 11. 结果解读原则

- 指标必须来自实际运行，不预先填写
- 不为提高指标而修改 Query、qrels 或 Retrieval Result
- 如果 Retrieval Quality 较低，应从以下方面分析：Embedding 模型、Chunking 策略、Top-K、相似度度量、Query Rewrite
- 单个失败 query 应查看 `raw_results.json` 中的 `error` 字段定位原因

## 12. 实验复现原则

- 使用固定的 `dataset.json` 和 `qrels.json`
- 不修改 ChromaDB 数据
- 不修改 RAG Core 逻辑
- 每次运行保存独立 Timestamp 结果目录
- 不覆盖历史实验结果

## 13. 与其他 Evaluation 的关系

OmniPlanner Evaluation 包含多个独立实验：

```text
evaluation/
├── token_optimization/  # Token Optimization Evaluation（Agent 全流程 Token 消耗）
├── rag/                 # RAG Retrieval Evaluation（本实验，只测检索质量）
├── agent/               # Agent Routing / Task Completion Evaluation
└── security/            # Agent 安全规则与对抗评测
```

本实验回答"RAG 本身检索得怎么样"，与 Agent Evaluation（"Agent 是否知道什么时候调用 RAG"）相互独立。
