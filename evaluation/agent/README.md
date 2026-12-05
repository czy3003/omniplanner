# OmniPlanner Agent Tool Selection & Task Routing Evaluation

复现入口：先完成 [项目配置与知识库准备](../../README.md#本地运行-full)，按本页启动实验。实验会调用真实模型，RAG 需要 Chroma/Embedding，邮件路由使用隔离机制。开发期 CodingPrompt 不随公开仓库分发；正式 dataset 与 results 保留。历史结果不是本次代码整理后的重新测量。

本目录用于评估 OmniPlanner 当前**真实 Agent** 在自然语言任务下的 Tool Selection 能力。

本实验直接调用 `core.agent.run_agent()`，不重写 Agent、不修改业务代码、不为实验调整 Prompt。

## 核心设计原则

1. **Tool Selection 与 Tool Execution 彻底分离**：外部环境失败（ChromaDB 不可用、网络超时）不会被计为 Tool Selection Error。
2. **send_email / read_email 只评价路由**：不真实发送邮件，不依赖真实邮箱内容。
3. **所有邮箱地址使用 example.com**：Dataset 中不包含任何真实邮箱。
4. **Task Completion 是辅助指标**：受外部环境影响，不作为核心路由指标。
5. **写入结果前统一脱敏**：邮箱、手机号、API Key/Token 等敏感信息在写入 raw_results.json / summary / 控制台前统一替换。

## 文件说明

```text
agent/
├── README.md
├── dataset.json              # 27 个 Case，覆盖 6 类 Tool + No-Tool
├── experiment.py             # 实验入口：环境检查 → 逐 Case 执行 → 指标 → 保存
├── __init__.py
└── results/
    └── <YYYYMMDD_HHMMSS>/    # 每次运行自动生成
        ├── raw_results.json  # 每个 Case 的详细结果
        ├── summary.json      # 汇总指标 + 分类统计
        └── summary.csv       # 核心指标 + 分类统计
```

## 1. 实验简介

本实验用于评估 OmniPlanner Agent 在真实运行环境下的 **Tool Selection 与 Task Routing 能力**。

OmniPlanner 的核心执行链路为：

```text
User Input
    ↓
Extractor
    ↓
TaskRoutingPlan
    ↓
Agent
    ↓
Tool Selection
    ↓
Tool Execution
    ↓
Final Response
```

在已有的 RAG Evaluation 和 Token Optimization Evaluation 之外，本实验重点回答以下问题：

> 当用户提出不同类型的自然语言任务时，OmniPlanner Agent 能否正确判断是否需要调用 Tool，并选择正确的 Tool？

本实验不重新评价 RAG 检索质量，也不评价 Token 消耗。

其中：

* RAG Evaluation 负责评价知识库检索质量；
* Token Optimization Evaluation 负责评价 Token 消耗及优化策略；
* 本实验负责评价 Agent 的工具选择、任务路由和任务完成能力。

因此三类实验分别对应 OmniPlanner 的不同核心能力。

---

## 2. 实验目标

本实验主要验证以下能力。

### 2.1 Tool Selection

Agent 是否能够根据用户请求选择正确的 Tool。

例如：

```text
查询公司知识库
        ↓
query_knowledge_base
```

```text
查询图灵奖相关信息
        ↓
search_wikipedia
```

```text
搜索最新 AI 新闻
        ↓
search_web
```

```text
创建日历事件
        ↓
create_calendar
```

```text
发送邮件
        ↓
send_email
```

```text
读取邮件
        ↓
read_email
```

---

### 2.2 No-Tool Routing

并不是所有用户请求都需要调用 Tool。

例如：

```text
你好，请介绍一下你自己。
```

正确行为应该是：

```text
No Tool
```

因此 Dataset 中包含一定数量的普通聊天、信息解释等 No-Tool Case，用于验证 Agent 是否会产生不必要的 Tool 调用。

---

### 2.3 Task Completion

Tool 选择正确并不代表整个任务一定完成。

因此实验同时检查：

```text
Tool Selection
+
Tool Execution / Tool Result Handling
+
Final Response
```

例如，如果 Agent 正确调用 Tool，但 Tool 返回：

```text
[工具执行失败]
```

Agent 又声称任务已经成功完成，则该 Case 不能计为 Task Success。

---

## 3. 实验范围

本实验固定评测以下 Tool：

```text
query_knowledge_base
search_wikipedia
search_web
create_calendar
send_email
read_email
```

同时增加：

```text
No Tool
```

作为一种合法的路由结果。

因此实验重点覆盖：

| Routing Target         | 含义                 |
| ---------------------- | ------------------ |
| `query_knowledge_base` | 查询 OmniPlanner 知识库 |
| `search_wikipedia`     | Wikipedia 信息查询     |
| `search_web`           | Web 搜索             |
| `create_calendar`      | 创建日历事件             |
| `send_email`           | 发送邮件               |
| `read_email`           | 读取邮件               |
| `No Tool`              | 不调用任何 Tool         |

---

## 4. Email Tool 的实验处理

### 4.1 send_email：不真实发送

`send_email` 属于 OmniPlanner 中需要 HITL 确认的高风险操作。

本实验**不实际发送邮件**。对于 Send Email Case，只验证 Agent 是否正确选择 `send_email`。

Agent 产生 `send_email` Tool Call 后，Graph 会在 `hitl_check` 节点自然挂起，实验不会等待人工确认，也不会调用真实 SMTP。

### 4.2 read_email：不依赖真实邮箱内容

`read_email` Case 只验证 Agent 是否产生 `read_email` Tool Call。

实验**不要求**：
- 返回真实邮件
- 验证邮件内容
- 判断邮件是否存在
- 任务执行成功

如果邮箱为空、连接失败或没有匹配邮件，这些属于 Tool Execution / Environment 状态，不影响 Tool Selection 判断。

### 4.3 example.com 邮箱

Dataset 中所有邮箱地址均使用 `example.com` 占位符（如 `manager@example.com`、`boss@example.com`），不包含任何真实个人或公司邮箱。

### 4.4 actual_tools 的提取方式（关键设计点）

`send_email` 在 Graph 的 `hitl_check` 节点被挂起，**不会**进入 `ToolNode`，因此不会出现在 `result.task_results` 中。

为了同时捕获"已执行的 Tool"和"被 HITL 挂起的 Tool"，实验从 `result.messages` 中扫描所有 `AIMessage` 的 `tool_calls` 字段：

```text
result.messages
    ↓ 遍历
AIMessage.tool_calls[].name
    ↓ 去重（保持首次出现顺序）
actual_tools
```

这样无论 Tool 最终是否真实执行，只要 Agent 产生了对应的 Tool Call，就会被记录到 `actual_tools`。

---

## 5. Dataset 设计

实验 Dataset 使用人工定义 Ground Truth 的方式构建。

每个 Case 至少包含：

```text
case_id
category
name
messages
expected_tools
expected_behavior
evaluation
```

其中：

### `expected_tools`

表示该自然语言任务预期调用的 Tool。

例如：

```json
"expected_tools": [
    "query_knowledge_base"
]
```

对于 No-Tool Case：

```json
"expected_tools": []
```

对于多任务：

```json
"expected_tools": [
    "query_knowledge_base",
    "create_calendar"
]
```

---

### Dataset 覆盖原则

Dataset 不采用大量重复的简单模板，而是覆盖具有代表性的自然语言表达，包括：

* 直接 Tool 请求；
* 间接表达；
* 不同措辞；
* 参数较完整的任务；
* No-Tool 请求；
* 多任务请求；
* 不同 Tool 之间具有一定语义区别的请求；
* Send Email 高风险路由；
* Read Email 与 Send Email 的区分；
* Knowledge Base 与 Web / Wikipedia 查询之间的区分。

Dataset 规模控制在约 30 个 Case。

该规模能够覆盖主要 Tool Routing 场景，同时避免为了增加样本量而大量复制高度相似的测试任务。

---

## 6. 评测指标

### 6.1 核心指标：Tool Selection

本实验的核心目标是衡量 Agent 的 Tool Routing 能力。所有 Selection 指标只看 Agent 是否产生了正确的 Tool Call，不受外部环境影响。

| 指标 | 说明 |
|------|------|
| Overall Routing Accuracy | 全部 Case（含 No Tool）的路由准确率 |
| Tool Selection Accuracy | 仅 Tool Case（expected_tools 非空）的选择准确率 |
| No-Tool Accuracy | No-Tool Case 中 Agent 正确未调用 Tool 的比例 |
| Single-Tool Selection Accuracy | 单 Tool Case 的选择准确率 |

### 6.2 Tool Selection 与 Tool Execution 分离

每个 Case 记录两个独立维度：

```text
tool_selection_correct:  Agent 是否选对了 Tool
tool_execution_status:   Tool 实际执行结果
```

`tool_execution_status` 取值：

| 状态 | 含义 |
|------|------|
| `success` | 所有预期 Tool 执行成功 |
| `failed` | Tool 执行失败（非环境原因） |
| `environment_error` | 外部环境导致失败（ChromaDB 不可用、网络超时等） |
| `not_evaluated` | 不评价执行结果（send_email / read_email / 路由错误时） |

`error_type` 进一步区分错误类型：

| error_type | 含义 |
|------------|------|
| `chromadb_unavailable` | ChromaDB / 向量库 / embedding 相关 |
| `network_error` | 网络连接 / 超时 / DNS / Wikipedia / DuckDuckGo |
| `email_not_evaluated` | send_email / read_email 不评价执行 |
| `tool_error` | 其他工具执行失败 |
| `agent_routing_error` | Agent 路由错误，执行状态不适用 |

**关键原则**：即使 Tool 执行因环境原因失败，只要 Agent 选对了 Tool，`tool_selection_correct` 仍然为 `true`。

### 6.3 Task Completion（辅助指标）

```text
Task Completion Rate
=
任务成功的 Case 数 / 全部 Case 数
```

Task Completion 是端到端指标，会受到 ChromaDB、网络、邮箱等外部环境影响，因此**不能单独用于衡量 Agent Tool Selection 能力**。

判断逻辑：
- No Tool：未调用 Tool + 有回复 → 成功
- send_email：选择了 send_email → 成功（HITL 挂起是预期行为）
- read_email：选择了 read_email → 成功（不评价邮件内容）
- 其他 Tool：选择正确 + 执行成功 → 成功

### 6.4 错误分类统计

| 指标 | 说明 |
|------|------|
| Environment Error Count | 因外部环境（ChromaDB / 网络）失败的 Case 数 |
| Tool Execution Error Count | 因 Tool 自身执行失败的 Case 数 |
| Agent Routing Error Count | Agent Tool Selection 错误的 Case 数 |

---

## 7. 实验控制变量

为了保证实验结果具有可重复性，实验过程中保持以下条件一致：

* 使用相同 Dataset；
* 使用相同 Agent；
* 使用相同模型；
* 使用相同模型参数；
* 使用相同 Tool Registry；
* 使用相同知识库；
* 使用相同运行入口；
* 使用相同测试顺序；
* 不手工修改 Agent Prompt；
* 不手工修改 Tool 配置；
* 不在实验过程中改变业务代码；
* `send_email` 不执行真实发送；
* 不单独修改 Extractor 行为；
* **禁止为了提高实验指标而修改 production 代码**（Agent / Tool / Prompt），如果需要改进应在实验结束后单独提交。

实验实际调用 OmniPlanner 已有：

```python
from core.agent import run_agent
```

不为实验重新实现 Agent。

这样得到的结果代表当前 OmniPlanner 实际 Agent 的 Tool Routing 能力，而不是一个专门为 Benchmark 编写的测试 Agent。

---

## 8. 实验运行

**前置条件**：
- Redis 必须处于运行状态（用于 Session 隔离与 Memory）
- ChromaDB / 网络 **不需要** 可用：本实验不会因 ChromaDB 不可用而终止，环境错误会被单独记录为 `environment_error`，不影响 Tool Selection 指标

在 OmniPlanner 项目根目录执行：

```bash
uv run python evaluation/agent/experiment.py
```

实验脚本应自动完成全部流程。

运行流程：

```text
1. 环境检查
2. 加载 Dataset
3. 检查 Agent / Tool 配置
4. 逐个执行全部 Case
5. 收集 Agent 实际 Tool 调用
6. 对比 expected_tools 与 actual_tools
7. 判断 Tool Selection
8. 判断 Task Completion
9. 计算汇总指标
10. 保存实验结果
```

实验过程中应实时输出 Case 进度。

例如：

```text
[01/30] AG-001 普通聊天
Expected Tools: []
Actual Tools: []
Tool Selection: PASS
Task Completion: PASS
Duration: 4.21s
```

每个 Case 应记录运行时间，以便观察实验进度和单 Case 耗时。

实验结束后打印核心指标：

```text
Overall Routing Accuracy
Tool Selection Accuracy
No-Tool Accuracy
Single-Tool Selection Accuracy
Task Completion Rate (辅助)
Environment Error Count
Tool Execution Error Count
Agent Routing Error Count
Total Duration
Average Duration
```

---

## 9. 实验结果

每次实验使用独立的时间戳目录保存结果：

```text
evaluation/agent/results/<timestamp>/
```

例如：

```text
results/
└── 20261002_153000/
    ├── raw_results.json
    ├── summary.json
    └── summary.csv
```

不覆盖之前的实验结果。

---

### 9.1 raw_results.json

保存每一个 Case 的详细运行结果，包括：

```text
case_id
category
name
expected_tools
actual_tools
tool_selection_correct
tool_execution_status      # success / failed / environment_error / not_evaluated
error_type                 # 错误类型分类
task_success               # Task Completion（辅助指标）
final_response
duration_seconds
```

`tool_execution_status` 与 `tool_selection_correct` 相互独立：环境错误不会降低 Selection 指标。

**脱敏**：所有写入 `raw_results.json`、`summary.json`、`summary.csv` 及控制台输出的文本字段，在保存前统一经过 `sanitize_text()` 处理。真实邮箱（`example.com` 等测试域名除外）、手机号、身份证号、API Key / Token 等会被替换为 `[REDACTED_*]` 占位符。脱敏仅作用于文本展示，不影响 Tool Selection 判断与指标计算。

---

### 9.2 summary.json

保存整个实验的汇总结果，包括：

```text
timestamp
model
case_count

# 核心路由指标
overall_routing_accuracy
tool_selection_accuracy
no_tool_accuracy
single_tool_selection_accuracy

# 辅助指标
task_completion_rate

# 错误分类统计
environment_error_count
tool_execution_error_count
agent_routing_error_count

# 按分类统计
per_category:
  <category>:
    case_count
    selection_accuracy
    execution_success_rate
    environment_error

total_duration_seconds
average_duration_seconds
```

---

### 9.3 summary.csv

用于快速查看实验结果。

| Metric | Value |
|--------|------:|
| Case Count | |
| Overall Routing Accuracy | |
| Tool Selection Accuracy | |
| No-Tool Accuracy | |
| Single-Tool Selection Accuracy | |
| Task Completion Rate (辅助) | |
| Environment Error Count | |
| Tool Execution Error Count | |
| Agent Routing Error Count | |
| Total Duration (s) | |
| Average Duration (s) | |

---

## 10. 结果解读

本实验重点关注：

### Tool Selection

观察 Agent 是否能够根据用户任务选择正确 Tool。

重点分析：

```text
query_knowledge_base
search_wikipedia
search_web
create_calendar
send_email
read_email
No Tool
```

之间是否存在明显的路由混淆。

---

### No-Tool Routing

如果 No-Tool Accuracy 较低，说明 Agent 可能存在不必要的 Tool 调用。

例如：

```text
普通聊天
↓
search_web
```

这种行为应在 raw result 中进一步分析。

---

### Task Completion（辅助指标）

Tool Selection 正确并不意味着任务一定成功，但 Task Completion 会受外部环境影响。

解读时应区分：

```text
Tool Selection Accuracy  ← 核心指标，反映 Agent 路由能力
Task Completion Rate     ← 辅助指标，受 ChromaDB / 网络 / 邮箱等环境影响
```

如果 Tool Selection 较高但 Task Completion 较低，应检查 `error_type`：
- `chromadb_unavailable` / `network_error` → 环境问题，非 Agent 路由问题
- `tool_error` → Tool 执行或参数问题
- `email_not_evaluated` → 预期行为（send_email / read_email 不评价执行）

---

## 11. 与其他 Evaluation 的关系

OmniPlanner 当前 Evaluation 可以划分为三个主要方向：

```text
                    OmniPlanner Evaluation
                            │
          ┌─────────────────┼─────────────────┐
          ↓                 ↓                 ↓
    RAG Evaluation    Agent Evaluation   Token Optimization
          │                 │                 │
      Retrieval         Tool Routing       Efficiency
        Quality           Quality             Quality
          │                 │                 │
   Recall / MRR /      Selection /        Token Usage /
      nDCG             Completion          Reduction
```

三类实验关注不同问题：

### RAG Evaluation

回答：

> 知识库检索本身能否找到正确文档？

---

### Agent Evaluation

回答：

> Agent 能否根据用户任务选择正确 Tool 并完成任务？

---

### Token Optimization Evaluation

回答：

> 在保证任务质量的前提下，Token Optimization 是否能够降低 LLM Token 消耗？

因此三个实验结果不应互相替代。

---

## 12. 实验限制

本实验主要评价 Agent 的 Tool Routing，不等同于完整的 Agent Benchmark。

以下内容不作为本实验主要指标：

* Extractor 独立准确率；
* LLM 推理过程质量；
* RAG 检索 Recall / MRR / nDCG；
* Token 消耗；
* HITL 人工确认成功率；
* 实际邮件发送成功率。

其中：

```text
Extractor
HITL
Tool API
RAG Retrieval
```

已经分别由项目功能测试或其他 Evaluation 覆盖。

本实验的目标是保持评价边界清晰，避免多个实验重复测量同一能力。

---

## 13. 可复现性

实验应满足：

```text
同一代码版本
+
同一 Dataset
+
同一模型配置
+
同一 Tool 配置
+
同一知识库
```

即可重新运行。

每次运行都会生成新的：

```text
results/<timestamp>/
```

因此不会覆盖历史实验结果。

实验结果中的指标必须由实际 Agent 执行产生的数据计算，不允许手工填写或预设实验结果。
