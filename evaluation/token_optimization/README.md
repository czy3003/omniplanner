# Token Optimization Evaluation

首次复现请先完成 [项目配置](../../README.md#本地运行-full) 和 [SciFact 语料与 Chroma 构库](../rag/README.md)。本实验使用真实模型、Embedding 和网络，产生相应费用；历史实验结果不在本轮重跑。开发 Prompt 本地保留、不分发，旧 first_test 试验已移除。

本目录用于评估 OmniPlanner 中 Token Optimization 策略对 LLM Token 消耗的影响，并验证 Token 降低后任务完成质量是否保持稳定。

## 1. 文件说明

```text
token_optimization/
├── README.md
├── dataset.json
├── experiment.py
├── __init__.py
└── results/
    └── <YYYYMMDD_HHMMSS>/          # 每次运行自动生成
        ├── raw_results.json
        └── summary.csv
```

| 文件 / 目录 | 作用 |
|-------------|------|
| `README.md` | 实验设计、评价指标、运行方式和结果说明 |
| `dataset.json` | 固定的 Token Optimization Evaluation Dataset（v2.0，14 Cases） |
| `experiment.py` | 自动执行全部实验组、采集 Token 数据并生成实验结果 |
| `results/` | 实验运行后自动生成的时间戳子目录 |
| `results/<timestamp>/raw_results.json` | 保存每个 Case、每次 LLM 调用以及各实验组的详细结果 |
| `results/<timestamp>/summary.csv` | 保存各实验组的汇总指标，便于进一步分析 |

## 2. 实验目标

本实验主要回答两个问题：

1. 不同 Token Optimization 策略分别能够节省多少 Token？
2. 多种 Token Optimization 策略同时启用后，是否能够在降低 Token 消耗的同时保持任务完成质量？

本实验关注的 Token Optimization 策略包括：

- RAG Context Compression
- Query Rewrite
- Tool Response Compression
- Error Message Compression
- Conversation History Compression

## 3. 实验设计

实验采用固定 Evaluation Dataset，并在相同 Dataset、相同模型和相同运行条件下执行 7 组实验。

### 实验组

| Group | RAG Context Compression | Query Rewrite | Tool Response Compression | Error Message Compression | Conversation History Compression |
|-------|------------------------|---------------|---------------------------|---------------------------|----------------------------------|
| G0 Baseline | OFF | OFF | OFF | OFF | OFF |
| G1 RAG Compression | ON | OFF | OFF | OFF | OFF |
| G2 Query Rewrite | OFF | ON | OFF | OFF | OFF |
| G3 Tool Response | OFF | OFF | ON | OFF | OFF |
| G4 Error Compression | OFF | OFF | OFF | ON | OFF |
| G5 History Compression | OFF | OFF | OFF | OFF | ON |
| G6 All Optimization | ON | ON | ON | ON | ON |

- 1 组 Baseline
- 5 组单策略实验
- 1 组全部开启实验

这样可以分别观察每个策略的独立效果，同时观察全部策略联合启用后的整体效果，在实验规模和信息量之间取得平衡。

## 4. Evaluation Dataset

所有实验组必须使用完全相同的 `dataset.json`。

### 4.1 Dataset 版本与规模

- **版本**：v2.0（相对 v1.0 有结构性扩容，不再使用早期项目模拟知识库 Query）
- **Case 总数**：14
- **分类分布**：

| Category | Case 数量 | 说明 |
|----------|----------:|------|
| agent    | 2  | 普通聊天、自然语言任务整理 |
| rag      | 4  | 全部使用真实 SciFact Query |
| tool     | 3  | Wikipedia × 2、Web Search × 1 |
| error    | 2  | 安全的参数校验失败路径 |
| memory   | 3  | 中等多轮、长多轮、Early Fact Recall |
| **Total**| **14** |  |

### 4.2 普通 Agent 请求（agent，2 Cases）

- **TO-001** 普通聊天
- **TO-008** 普通任务理解 / 信息整理

不调用 Tool、不依赖 RAG、不依赖外部网络、不涉及邮件发送、不涉及 HITL。

目的：验证 Token Optimization 在普通 Agent 请求上的额外开销。普通 Agent Case 不应被设计成 Token Optimization 的主要收益来源。

### 4.3 RAG 请求（rag，4 Cases）

RAG Case 全部改为使用已经构建完成的 **SciFact + ChromaDB**，不再使用项目早期模拟知识库 Query。

| Case ID | 类型 | SciFact Query ID |
|---------|------|------------------|
| TO-009  | Short Query              | 14  |
| TO-010  | Medium Query             | 22  |
| TO-011  | Long / Complex Query     | 043 |
| TO-012  | Multi-turn Contextual    | 10  |

RAG Case 必须通过 OmniPlanner 现有 Agent + `query_knowledge_base` Tool 完成：

```text
Test Case
    ↓
run_agent()
    ↓
Agent 判断需要知识检索
    ↓
query_knowledge_base
    ↓
ChromaDB
    ↓
SciFact Corpus
    ↓
Top-K Retrieval
    ↓
RAG Context Compression（G1/G6）
    ↓
Agent 最终回答
```

`experiment.py` 严禁绕过 Agent 直接调用 ChromaDB、Hugging Face 或 SciFact 数据集。

### 4.4 Tool 请求（tool，3 Cases）

- **TO-004** Wikipedia 查询（Python 主题）
- **TO-005** DuckDuckGo Web 搜索（2026 AI 进展）
- **TO-013** Wikipedia 长文本查询（World War II）

后两个 Case 故意设计为返回较长 Tool Response，让 Tool Response Compression（G3/G6）的 Token 差异更明显。

**外部网络依赖**：TO-004、TO-005、TO-013 依赖外网。网络不可用时如实记录为 `failure_type=network`，不视为 Agent Tool Failure。

### 4.5 Error 请求（error，2 Cases）

- **TO-006** 无效邮箱账户 xyz 触发 read_email 参数校验失败
- **TO-014** 无效邮箱账户 outlook 触发同路径但不同输入

两者均通过 OmniPlanner 现有的参数校验失败路径触发，安全可控，不真实连接外部邮箱服务。该路径会进入：

```text
Tool → 失败 → Error Compression（G4/G6）→ Agent
```

RAG Tool 的正常检索结果不属于 Error Case；只有 Tool 真正返回 `[工具执行失败]` 才计入 Error 统计。

### 4.6 Multi-turn Conversation（memory，3 Cases）

- **TO-016** 中等多轮（5 turns）
- **TO-017** 长多轮（8 turns）
- **TO-018** Early Fact Recall（7 turns，第 1 轮告知关键事实，最后一轮要求回忆）

这三个 Case 让 Conversation History Compression（G5/G6）有足够的 Token 优化空间。多轮 Case 必须保持语义自然，不能为了增加 Token 而无意义重复文本。

Memory Case 必须继续使用：

```text
get_chat_history()
get_memory_snapshot()
get_chat_history_for_llm()
run_agent()
update_memory_snapshot()
```

不能简单改成 `run_agent(...)`，否则会绕过 Memory Context Selection，从而无法正确测试 Conversation History Compression。

## 5. 为什么使用自建 Dataset？

本实验采用 OmniPlanner 项目专属 Evaluation Dataset，而不是直接使用通用 NLP Benchmark。

原因是 Token Optimization 策略与 OmniPlanner 的实际工作流高度相关，包括：

- RAG Context Compression
- Query Rewrite
- Tool Response Compression
- Error Message Compression
- Conversation History Compression

这些策略需要在 OmniPlanner 自身的：

- RAG
- Agent
- Tool
- Error Recovery
- Session Memory

场景下才能得到有意义的评估。

RAG Case 中的 Query 必须来自 `evaluation/rag/dataset/dataset.json`（SciFact Queries）。Token Optimization Experiment 不负责 SciFact 数据准备，也不重新构建 ChromaDB，只复用 OmniPlanner 当前已经存在的 RAG Tool 链路。

## 6. Evaluation Metrics

本实验同时记录 Token 消耗、任务质量和执行时间。

### 6.1 Token Metrics

每个 Case 记录：

- Input Tokens
- Output Tokens
- Total Tokens

最终统计：

- Total Tokens（按 Group 汇总）
- Average Tokens / Case

Token 数据来自真实 DeepSeek API `usage_metadata`，由 `core.graph.TokenUsageCallback` 累计。严禁手工填写、伪造或修改 `token_usage`。

### 6.2 Token Reduction Rate

以 Baseline 作为比较基准：

```text
Token Reduction Rate
= (Baseline Total Tokens - Experiment Total Tokens)
  / Baseline Total Tokens
  × 100%
```

计算公式不得修改（不得改分母、不得只统计 Input Token、不得删除失败 Case）。所有 Group 必须使用完全相同 Dataset。

如果出现负 Reduction Rate（某策略反而增加 Token），必须保留。这表示该策略在当前场景下产生了额外 LLM 调用或当前 Case 未真正触发对应优化路径。这是实验结果，不是错误。

### 6.3 Task Success Rate

Token 节省不能以任务质量下降为代价。

```text
Task Success Rate
= 成功完成的 Case 数
  / 总 Case 数
  × 100%
```

`success` 表示 Case 是否按照预期完成，不等于 Token Optimization 是否有效。例如 Tool Case 网络断开时 `success=false` 必须如实记录，不能因为 G3/G6 的 Reduction Rate 好看而把 `success=false` 改成 `success=true`。

### 6.4 Execution Time

每个 Case、每个 Group 与整个 Experiment 都会记录 `duration_seconds`：

- `case_results[*].duration_seconds`
- `group_summaries[*].duration_seconds`
- `experiment.duration_seconds`

运行时间只作为观察指标，不得：
- 删除运行较慢的结果
- 只保留运行时间较短的 Group
- 为了减少时间修改 Case
- 因为某次 API 网络波动而直接删除整次实验

### 6.5 Failure Type

每个 Case 记录 `failure_type`：

| failure_type | 说明 |
|--------------|------|
| none         | 成功 |
| network      | 外部网络问题（Wikipedia / Web Search 不可达等） |
| validation   | Tool 参数校验失败（如不支持的邮箱账户） |
| tool         | Tool 业务执行失败 |
| agent        | Agent 自身失败 |
| environment  | 环境问题（Redis / ChromaDB 不可用） |
| unknown      | 其他未知失败 |

`failure_type` 用于区分 Agent 本身失败和测试环境失败，不影响 `success` 判断逻辑。

## 7. 实验控制变量

为了保证实验可比较，7 组实验应尽量保持以下条件一致：

- 使用相同的 Dataset
- 使用相同的模型
- 使用相同的模型参数
- 使用相同的知识库（SciFact + ChromaDB）
- 使用相同的 Tool 配置
- 使用相同的测试顺序
- 使用相同的 Session Case
- 除 Token Optimization 开关外，不主动修改其他业务配置

实验脚本负责自动切换五个 Token Optimization 开关，避免手工修改 `.env` 导致实验条件不一致。

## 8. 实验运行

在 OmniPlanner 项目根目录执行：

```bash
uv run python -m evaluation.token_optimization.experiment
```

运行后脚本应：

1. 检查实验环境（DeepSeek API Key、Dataset、Redis）
2. 加载 `dataset.json`
3. 生成本次 Run Timestamp（`YYYYMMDD_HHMMSS`）
4. 生成 `results/<timestamp>/` 独立结果目录
5. 按顺序执行 G0～G6
6. 自动设置对应 Token Optimization 配置（通过 `setattr` 临时切换，不修改 `.env`）
7. 执行全部 Dataset Case
8. 收集真实 Token Usage
9. 记录 Task Success
10. 记录 Failure Type 与 Case / Group / Experiment Duration
11. 计算各实验组汇总结果
12. 将详细结果保存到 `results/<timestamp>/raw_results.json`
13. 将汇总结果保存到 `results/<timestamp>/summary.csv`
14. 在终端输出核心实验结果与 Experiment Duration
15. 恢复原始 Token Optimization Config

### 8.1 外部网络依赖

- TO-004、TO-005、TO-013 需要正常外网访问 Wikipedia / DuckDuckGo
- 网络不可用时，实验仍可运行，但上述 Case 必须如实记录 `failure_type=network`
- 不允许因为网络问题删除 Tool Case，下次网络恢复后重新运行即可
- 当前阶段优先使用真实 Tool，不使用 Mock Tool Response

### 8.2 Redis 依赖

Memory Case 与 Session 隔离依赖 Redis。运行实验前必须启动 Redis（默认 `localhost:6379`）。

## 9. 实验结果

### 9.1 结果目录结构

每次运行自动生成独立时间戳目录，不覆盖历史实验结果：

```text
evaluation/token_optimization/
└── results/
    ├── 20260916_023015/
    │   ├── raw_results.json
    │   └── summary.csv
    │
    ├── 20260916_104523/
    │   ├── raw_results.json
    │   └── summary.csv
    │
    └── 20260917_011205/
        ├── raw_results.json
        └── summary.csv
```

### 9.2 summary.csv 字段

`summary.csv` 顶层以 `#` 开头的行写入 experiment metadata，随后是各 Group 的指标行：

| 字段 | 说明 |
|------|------|
| group | G0～G6 |
| input_tokens | Group 内所有 Case 累计 Input Token |
| output_tokens | Group 内所有 Case 累计 Output Token |
| total_tokens | Group 内所有 Case 累计 Total Token |
| average_tokens_per_case | Group 平均 Token / Case |
| token_reduction_rate | 相对 G0 的 Token Reduction Rate |
| task_success_rate | Group 成功率 |
| successful_cases | 成功 Case 数 |
| total_cases | 总 Case 数 |
| duration_seconds | Group 执行时长（秒） |

### 9.3 raw_results.json 字段

`raw_results.json` 包含：

```json
{
  "experiment": {
    "timestamp": "...",
    "run_id": "YYYYMMDD_HHMMSS",
    "dataset_name": "...",
    "dataset_version": "2.0",
    "model": "...",
    "case_count": 14,
    "group_count": 7,
    "duration_seconds": 1234.56,
    "baseline_total_tokens": ...,
    "groups_config": [...]
  },
  "results": [
    {
      "group": "G0",
      "name": "Baseline",
      "input_tokens": ...,
      "output_tokens": ...,
      "total_tokens": ...,
      "average_tokens_per_case": ...,
      "successful_cases": ...,
      "total_cases": ...,
      "task_success_rate": ...,
      "duration_seconds": ...,
      "case_results": [
        {
          "case_id": "...",
          "category": "...",
          "name": "...",
          "session_id": "...",
          "input_tokens": ...,
          "output_tokens": ...,
          "total_tokens": ...,
          "success": ...,
          "expected_tools": [...],
          "actual_tools": [...],
          "tool_selection_correct": ...,
          "turns": [...],
          "error": "...",
          "failure_type": "...",
          "duration_seconds": ...
        }
      ]
    }
  ]
}
```

## 10. 结果解读原则

### 10.1 两个独立指标

`Task Success Rate` 和 `Token Reduction Rate` 是两个独立指标。

> **Token Reduction Rate 更高不代表一定更好。**

需要同时观察：

```text
Token + Task Success + Execution Time
```

### 10.2 单策略效果

比较：

- G1 vs G0（RAG Compression）
- G2 vs G0（Query Rewrite）
- G3 vs G0（Tool Response Compression）
- G4 vs G0（Error Compression）
- G5 vs G0（History Compression）

### 10.3 整体效果

比较：

- G6 vs G0

不要求 G6 必须最高。五种优化同时开启可能产生「优化收益 + 额外优化成本」的 trade-off。真实结果可能 `G1 > G6`，也可能 `G6 > G1`，两种都合法。

### 10.4 不伪造 Token / Success 的原则

- Token 必须继续来自真实的 DeepSeek API `usage_metadata`，不得手工填写或修改
- 不得根据预期结果修改 Token 数量
- 不得人工制造假的 Tool Response
- 不得虚构 LLM usage
- 不得修改 `token_usage`
- 不得删除不利于结果的 Case
- 不得修改 Success 判断让失败 Case 强行变成成功
- 不得删除负 Reduction Rate
- 不得为了提高 Reduction Rate 故意制造异常数据

如果合理扩容后某个策略仍然收益较小甚至为负，必须保留真实结果。

## 11. 实验复现原则

为了保证结果可复现：

- 不修改 `dataset.json`（如需调整 Case，升级版本号到 2.1、2.2 …）
- 不在实验过程中手工修改 Token Optimization 配置
- 不使用不同的测试数据比较不同实验组
- 不删除原始实验结果（每次运行都生成新的时间戳目录）
- 实验配置变化应由 `experiment.py` 自动完成

如果需要重新进行完整实验，可以删除或备份某个 `results/<timestamp>/` 子目录后重新运行。

### 11.1 不同 Run 的可比性

不同实验 Run 如果要比较，必须记录：

```text
Dataset Version
Model
Model Parameters
Token Optimization Configuration
Knowledge Base
Tool Environment
Timestamp
```

特别是 Dataset Version。例如 Run A（Dataset 1.0）与 Run B（Dataset 2.0）不能直接把两个 Run 的 Reduction Rate 当成严格 A/B 结果进行比较。

## 12. 注意事项

本实验会实际调用 OmniPlanner 的 LLM、RAG 和部分 Tool 能力，因此可能产生：

- LLM API 调用（DeepSeek API Key 必须配置）
- API Token 消耗
- 第三方 Tool 请求（Wikipedia / DuckDuckGo）
- Redis 读写（Memory 与 Session 隔离）

实验 Dataset 中涉及高风险外部操作时（如 `send_email`），继续遵守现有 HITL 安全机制，不得因为 Evaluation 自动绕过确认流程向真实邮箱发送邮件。本次 Dataset 不包含真实邮件发送 Case。

实验结果应以实际运行结果为准，README 中不得预先填写未经实验验证的 Token Reduction Rate 或 Task Success Rate。

## 13. 与 RAG Evaluation 的关系

`evaluation/rag/dataset/dataset.json` 和 `evaluation/rag/dataset/qrels.json` 不作为 Token Optimization 实验的直接检索后端：

- `dataset.json`（SciFact Queries）：用于从 SciFact Queries 中选择 Token Optimization 的测试 Query
- `qrels.json`（SciFact Qrels）：不参与 Token Optimization 的 Token 统计

正式的 RAG Recall@K / Precision@K / MRR / nDCG 等指标属于独立的 RAG Evaluation，不属于本次 Token Optimization Evaluation。

## 14. Dataset Version 升级记录

| 版本 | 日期 | 变更说明 |
|------|------|----------|
| 1.0 | 2026-09-16 | 初始版本，7 Cases，包含早期项目模拟知识库 Query |
| 2.0 | 2026-09-17 | 扩充至 14 Cases；RAG Case 全部改为使用真实 SciFact Query；新增长 Wikipedia、长多轮 Memory、Early Fact Recall；experiment.py 改造为时间戳结果目录 + Duration + failure_type；废弃餐补/报销模拟查询 |

---
