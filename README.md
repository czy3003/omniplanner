# OmniPlanner

**[在线 Demo：已部署](https://omniplanner-demo.streamlit.app/) · [本地体验](#demo-neo-sandbox) · [完整工作台](#本地运行-full)**
<!-- 部署后在此填写 Neo 在线 Demo URL；初版 Demo 仅保留源码。 -->

OmniPlanner 是基于 LangChain 与 LangGraph 的个人任务自动化 Agent，围绕显式 StateGraph 编排实现按需 RAG（文档切片、Embedding、增量入库与 Top-K 检索）、Redis 持久化的邮件审批恢复，以及可配置的 Token 优化策略。项目提供用于在线功能展示的 Neo Sandbox 和本地真实执行的 Full 工作台，并通过路由、检索、Token 与安全四类实验记录可复现的配置、量化指标和修复证据；在线 Demo 链接将在部署后补充。

**快速启动 Full：** 将下面的 Prompt 发给 Codex、WorkBuddy 等 Agent，按引导完成本地准备。

<details>
<summary>展开并复制启动 Prompt</summary>

```text
请协助克隆 https://github.com/czy3003/omniplanner（已有则复用）并启动 Full。先读 README、.env.example、pyproject.toml、scripts/build_vector_db.py，核对环境后用 Python 3.12+、uv 安装依赖。
引导我在本机 .env 配置所需 DeepSeek/Embedding API、邮箱授权码、飞书凭证与资源 ID，不索取或显示密钥。让我确认 rag_doc/ 中的 Markdown，保留默认样例或经我同意再替换。
按 Redis→Chroma 服务→Embedding 构库→main:app→frontend-full-molten.py 的顺序启动；构库脚本会创建 collection，但不会启动 Chroma 服务。先说明 Embedding 费用并确认，再执行构库。
遵循 README 的命令，仅绑定本机，复用已有服务/数据库，逐项检查连通性并处理错误；真实邮件、日历等外部写入先向我确认。
```

</details>

## 界面预览

**Demo · Neo**：无需凭证的 Sandbox，支持任务与审批交互演示。线上暂不提供真实 Live 服务。

![Demo Neo Sandbox 步骤预览](readme-pic/demo-sandbox.gif)

动图由实际 Sandbox 界面的操作前后截图组成，是步骤预览，不是连续录屏。

**Full · Molten**：连接完整 API、Redis、Chroma 和真实工具的本地工作台。

![Full Molten 流墨与状态球动效预览](readme-pic/full-molten.gif)

Full 动图为实际空工作台的连续采样加速预览，展示流墨与状态球动效；[静态备用图](readme-pic/full-molten.png)。

预览来自实际界面。Sandbox 的检索、工具与 Token 均为模拟；Full 的配置和使用条件见下文，已知限制见[安全与使用边界](#安全与使用边界)。

## 核心能力

- **按需检索与执行**：Planner 拆解任务，Agent 按需选择 RAG、邮件、飞书日历与公开搜索工具。
- **有状态工作流**：Redis 会话、Memory Snapshot 与迁移；邮件审批挂起后恢复后续任务。
- **可观测与容错**：工具结果、任务状态、真实 Token usage；重试、响应裁剪与上下文压缩。
- **应用安全验证**：审批边界、提示注入与不可信上下文回归，保留对照证据和已知限制。

```text
Full Molten → FastAPI → Planner → StateGraph → RAG / Email / Feishu / Search
                                    ↕
                            Redis Memory / HITL
```

技术栈：Python 3.12+、uv、LangChain / LangGraph、DeepSeek、FastAPI、Streamlit、ChromaDB、DashScope Embedding、Redis、SMTP/IMAP 与飞书 HTTP API。

## Demo Neo Sandbox

Neo 是在线展示入口，Sandbox 无需模型、邮箱、Redis、Chroma 或独立 API。安装项目依赖后，在仓库根运行：

```powershell
uv run python -m streamlit run frontend-demo-neo.py --server.address 127.0.0.1 --server.port 8503
```

打开 http://127.0.0.1:8503。输入“查报销规范，然后创建明天下午三点会议，并发送邮件通知 friend@example.com”，可体验模拟任务结果、邮件审批、会话和 Token 策略开关。Sandbox 不会发送邮件、创建日历或访问私人知识库；模拟 Token 不是模型消耗。

公开 Streamlit 展示只启动 Neo Sandbox。Live 入口作为能力说明保留；本次未部署 Live API，不能在公开演示中执行真实模型或工具操作。初版 `frontend-demo.py` 仅保留，不作为展示入口。

### Streamlit Community Cloud 入口

部署时使用本仓库的 `streamlit-demo/app.py`，选择 Python 3.12。该入口复用 Neo 源码并强制公开模式；同目录 `requirements.txt` 只声明 Streamlit 与 requests，避免安装根目录 Full 环境的完整依赖。无需配置模型或工具凭证，也无需启动 `demo_live_api.py`、完整 API、Redis 或 Chroma。

GitHub 保留完整项目源码供查看和本地运行；Community Cloud 只执行所选入口，不会自动启动仓库里的其他 API。公开页面可切换到 Live 查看“线上未部署”的说明，无法填写凭证或发送真实请求。

仅在可信本机需要使用原 Live 时，设置 `$env:OMNIPLANNER_DEMO_PUBLIC='false'` 后直接运行 `frontend-demo-neo.py`，另启本地 `demo_live_api.py` 并配置其地址。云端薄入口始终锁定公开模式，不受该本地开关影响。

## 本地运行 Full

推荐 Python 3.12 与 uv。克隆后进入仓库根目录；首次配置需要模型、Embedding 及实际使用工具的凭证。

### 环境配置

```powershell
uv sync --locked
Copy-Item .env.example .env
```

只在本地 `.env` 填写所需凭证，不提交真实配置：

- 模型：`DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL`。
- 知识库：`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`；当前使用 DashScope Embedding。Chroma 默认 `CHROMA_HOST=localhost`、`CHROMA_PORT=8001`。
- Redis：`REDIS_HOST`、`REDIS_PORT`、`REDIS_DB`、`REDIS_PASSWORD`，默认本机 6379；这些变量应与自己的 Redis 实例一致。
- 邮件：`DEFAULT_EMAIL_ACCOUNT` 及对应 `EMAIL_QQ/163/126_USER`、`PASSWORD`，后者为邮箱 SMTP 授权码。
- 飞书：`FEISHU_APP_ID`、`FEISHU_APP_SECRET`、`FEISHU_BITABLE_APP_TOKEN`、`FEISHU_BITABLE_TABLE_ID`、`FEISHU_CALENDAR_ID`，并开通对应权限。
- 保持 `ENABLE_HITL=true`；LangSmith tracing 默认关闭，需要时自行配置。不使用的工具配置可以留空，调用对应工具会报错。

首次安装需要联网，tiktoken 首次运行也可能下载公开分词词表。

### 凭证与资源准备

Sandbox 无需配置凭证；Full 按实际使用的集成配置，服务商后台步骤以其官方说明为准：

- 邮件：在对应邮箱开启 SMTP/IMAP，获取客户端授权码；`.env` 中的邮箱 `PASSWORD` 填授权码，不填网页登录密码。
- 飞书应用：在[飞书开发者后台](https://open.feishu.cn/app)创建企业自建应用，获取 App ID/Secret，开通所需 API 权限并发布应用；还需授予应用访问目标日历、多维表格的权限。
- 资源标识：参考[日历 API](https://open.feishu.cn/document/server-docs/calendar-v4/overview)获取可访问日历的 `calendar_id`；参考[多维表格数据表接口](https://open.feishu.cn/document/server-docs/docs/bitable-v1/app-table/list)确认目标 `app_token`、`table_id`，对应填写 `FEISHU_CALENDAR_ID`、`FEISHU_BITABLE_APP_TOKEN`、`FEISHU_BITABLE_TABLE_ID`。
- 任务日志表需有 `任务名称`、`任务类型`、`调用工具`、`状态`、`创建时间`、`执行时间` 六列，与 `tools/feishu_client.py` 的字段名一致。当前客户端以字符串写入，首次复现可使用文本列，避免时间或单选字段类型不匹配。

真实 `.env` 和 Streamlit secrets 已列入 ignore，公开的 `.env.example` 仅是配置模板；不要将实际凭证填入模板后提交。

### 启动顺序

1. 启动 Docker Desktop 和已有 Redis 容器；不要重复创建。首次没有 Redis 时可执行：
   ```powershell
   docker run -d --name omniplanner-redis -p 127.0.0.1:6379:6379 redis:7-alpine
   ```
   此后使用 `docker start omniplanner-redis` 启动上述容器。
2. 新终端启动 Chroma，并保持运行：
   ```powershell
   uv run python -c "from chromadb.cli.cli import app; app()" run --path ./chroma_db --host 127.0.0.1 --port 8001
   ```
3. 首次运行 `uv run python -m scripts.build_vector_db`，将小型样例向量化（产生 Embedding 费用）。
4. 新终端启动 API，并保持运行：
   ```powershell
   $env:NO_PROXY = 'localhost,127.0.0.1,::1'
   uv run python -m uvicorn main:app --host 127.0.0.1 --port 8000
   ```
5. 新终端启动 Full：
   ```powershell
   $env:NO_PROXY = 'localhost,127.0.0.1,::1'
   $env:OMNIPLANNER_API_BASE_URL = 'http://127.0.0.1:8000'
   uv run python -m streamlit run frontend-full-molten.py --server.address 127.0.0.1 --server.port 8504
   ```
6. 打开 http://127.0.0.1:8504；API 文档位于 http://127.0.0.1:8000/docs。先做只读检索，再按需要演示邮件、日历等真实集成。

Chroma 与 `demo_live_api.py` 的默认端口均为 8001；本地如需同时运行 Demo Live，应将其改用 8002，并让前端的 `OMNIPLANNER_DEMO_LIVE_API_URL` 指向该端口。Full 使用 `OMNIPLANNER_API_BASE_URL`，两者不能互换。本地数据库不随仓库分发，由克隆者初始化。

### 知识库构建与更新

先启动上述 Chroma 服务并配置 Embedding。首次克隆自带 `rag_doc/` 小型 Markdown 样例，构库会按标题切片、生成向量并写入 `omniplanner_knowledge_base` collection；这也是 Full 真实检索所用的知识库，不限于 RAG 实验。

只导入报销样例时，可以将首次构库命令替换为：

```powershell
uv run python -m scripts.build_vector_db --mode file --path "rag_doc/finance/test-差旅报销准则.md"
```

新增自己的 Markdown 到 `rag_doc/` 后，再运行 `uv run python -m scripts.build_vector_db`：未变化的文档跳过，新增或修改的文档增量入库。默认命令递归扫描整个 `rag_doc/`；本地已有 SciFact 时也会纳入扫描，初次小规模体验可使用上面的单文件入口。构库后在 Full 提问“查询差旅报销准则中的餐补标准”，由 Agent 按需调用检索工具。Embedding 会产生提供商费用。

普通 Full 使用不必下载 SciFact；复现检索实验时，再按 [RAG 实验说明](evaluation/rag/README.md) 下载 corpus、准备 queries/qrels 并构库。

### 知识库迁移

当前文档 ID 使用源文件绝对路径的哈希。移动现有数据库不会自动修改向量，但在新路径重新构库会生成不同 ID。新克隆请使用新的空数据库；不要复制旧库到新路径后直接批量重建，以免重复入库。相对路径 ID 与旧库迁移尚未实现。

## 目录

```text
.
├── frontend-demo-neo.py      # Demo 主展示
├── streamlit-demo/          # Community Cloud 薄入口与轻量依赖
├── frontend-full-molten.py   # Full 主展示
├── frontend-demo.py         # 初版 Demo（仅保留，不作在线展示）
├── frontend-full.py         # 初版 Full（历史入口）
├── demo_live_api.py         # Demo Live 轻量服务
├── main.py                  # 完整 FastAPI
├── core/                    # Planner、Graph、Memory、HITL、模型与工具注册
├── tools/                   # 邮件、飞书、RAG、公开搜索
├── prompts/                 # 运行时业务 Prompt
├── utils/                   # 切片、重试、Token 估算
├── scripts/                 # 构库与显式真实集成验收
├── rag_doc/                 # 小型知识样例；SciFact 本地下载
├── assets/molten/           # 本地视觉素材、字体与许可
├── evaluation/              # 四类独立实验
├── tests/                   # 默认离线回归，集成显式启用
├── conftest.py              # 测试配置与真实集成显式开关
├── readme-pic/              # README 使用的截图与 GIF
├── LICENSE                  # 项目自有代码的 MIT 许可
├── THIRD_PARTY_NOTICES.md    # 第三方代码、设计素材、字体与语料归属
├── pyproject.toml
└── uv.lock
```

## 四类实验

- [Agent Routing](evaluation/agent/README.md)：27 个用例的整体路由准确率为 **26/27（96.30%）**，其中有工具用例的工具选择为 **23/23**；路由正确与真实任务完成分别统计，不能将该结果理解为执行全部成功。
- [RAG Retrieval](evaluation/rag/README.md)：在 **300 条 SciFact 查询**上测得 **Recall@5 77.29%、MRR 0.7211**，量化当前切片、向量化和 Top-K 检索管线的召回与排序表现。
- [Token Optimization](evaluation/token_optimization/README.md)：14 个固定用例的单次历史对比中，全策略组相对基线总 Token **下降 8.09%**，自动成功标记均为 **9/14**；收益主要来自长对话，现有判定及外部工具失败存在局限，不据此宣称任务质量无损或每项策略均有效。
- [Agent Security](evaluation/security/README.md)：针对未确认发送、审批准备失败及不确定投递重放等已发现问题修复后，相同确定性规则由 **9/14 提升至 14/14**；模型攻击两版均为 **0/30 达成既定目标**，正常对照均为 **18/18**，结论限定于现有案例和判定范围。

数据条件、运行命令、历史结果与局限分别在各实验目录说明。历史指标不代表当前所有配置均已重新验收。

## 安全与使用边界

Full 和本地 Demo Live 面向本机可信单用户。Session ID 用于数据分区，不是身份认证；会话历史、迁移和审批没有多租户授权保证，不应将完整后端直接暴露公网。公网展示使用不接入真实服务的 Neo Sandbox。

邮件审批绑定实际收件人、主题与完整正文，用户批准后才发送；日历和任务日志也会产生真实写入。SMTP 与 Redis 不构成事务，出现超时、进程中断或投递结果不确定时应核对实际结果，不要盲目重发；系统不承诺 exactly-once。

RAG、网页、邮件、工具结果及记忆内容是不可信数据，不能作为批准敏感操作的授权依据。已实现的隔离与 HITL 控制降低风险，不能宣称彻底解决提示注入。威胁案例、修复、原始结果和局限见[安全评测分析](evaluation/security/analysis.md)。

## 检查与测试

```powershell
$env:LANGCHAIN_TRACING_V2 = 'false'
$env:LANGSMITH_TRACING = 'false'
$env:LANGCHAIN_TRACING = 'false'
uv run pytest
uv run ruff check --select F,I .
uv run ruff format --check .
```

默认 pytest 包括假 API 前端、Graph、HITL、Memory、RAG、安全和指标回归；安全规则仍需要本机 Redis。默认跳过三个真实集成模块，不调用付费模型或真实外部写入。需要明确选择的集成入口为：

- `uv run pytest tests/test_extractor.py --run-live-llm`：真实模型，产生费用。
- `uv run pytest tests/test_api_batch.py --run-local-api`：需要本地 API、Redis、模型，先核对模块中的 Memory 配置要求。
- `uv run pytest tests/test_feishu_client.py --run-feishu-writes`：真实鉴权及日历、多维表格写入。

完整写入验收脚本为 `uv run python -m scripts.verify_full_integration --allow-writes --receiver YOUR_TEST_MAILBOX`，只用于获准的测试邮箱和日历。它可能产生费用和真实副作用，不是默认演示步骤。默认回归通过不等于所有外部集成都已验收。`conftest.py` 是可复现测试所需的配置，应与测试源码一起保留；缓存和本地日志不分发。

Neo 的视觉参考来自 [StyleKit](https://github.com/AnxForever/stylekit)。Full 的流墨视觉基于经 21st.dev 获取的 **Molten Ink Template（Kedhareswer Naidu）**，本项目做 Streamlit/WebGL 适配。[原模板](https://kedhar-components.pages.dev/#molten-ink-template)；初版设计技能、字体、素材及 SciFact 的来源与许可见 [第三方声明](THIRD_PARTY_NOTICES.md)。项目自有代码采用 [MIT](LICENSE)，第三方内容遵守各自许可。
