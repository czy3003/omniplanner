"""
evaluation/agent/experiment.py

OmniPlanner Agent Tool Selection & Task Routing Evaluation.

核心设计原则：
1. Tool Selection 与 Tool Execution 彻底分离。
   - tool_selection_correct：Agent 是否选择了正确的 Tool。
   - tool_execution_status：Tool 实际执行状态（success/failed/environment_error/not_evaluated）。
   外部环境失败（ChromaDB 不可用、网络超时）不会被计为 Tool Selection Error。

2. 使用真实 run_agent()，不为实验重写 Agent。

3. actual_tools 从 result.messages 的 AIMessage.tool_calls 中提取，
   因为 send_email 在 HITL 检查阶段挂起，不会进入 task_results。

4. send_email / read_email 只评价 Tool Selection，不评价真实执行结果。
   - send_email 进入 HITL 即视为路由正确，不真实发送。
   - read_email 不依赖真实邮箱内容。

5. Task Completion 是辅助指标，受外部环境影响，不作为核心路由指标。

6. 每个 Case 使用独立 session_id，避免 Redis 历史污染。

7. 结果保存到 results/<timestamp>/，不覆盖历史。

8. 所有写入结果文件和日志的文本在保存前统一脱敏（邮箱、手机号、API Key/Token 等）。
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

# Project root (omniplanner) so `core`, `tools` etc. are importable
# when running this file directly via `uv run python evaluation/agent/experiment.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage
from redis import Redis

from core.agent import run_agent
from core.memory import (
    get_chat_history,
    get_chat_history_for_llm,
    get_memory_snapshot,
    get_redis_url,
    update_memory_snapshot,
)

# ============================================================
# 路径与常量
# ============================================================

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "dataset.json"
RESULTS_DIR = EVAL_DIR / "results"

# 本实验固定评测的 Tool
EVALUATED_TOOLS = {
    "query_knowledge_base",
    "search_wikipedia",
    "search_web",
    "create_calendar",
    "send_email",
    "read_email",
}

# Tool Execution 状态
EXEC_SUCCESS = "success"
EXEC_FAILED = "failed"
EXEC_ENV_ERROR = "environment_error"
EXEC_NOT_EVALUATED = "not_evaluated"

# Error 类型
ERROR_NONE = None
ERROR_CHROMADB = "chromadb_unavailable"
ERROR_NETWORK = "network_error"
ERROR_EMAIL_NOT_EVALUATED = "email_not_evaluated"
ERROR_TOOL = "tool_error"
ERROR_AGENT_ROUTING = "agent_routing_error"


# ============================================================
# 敏感信息脱敏
# ============================================================

# 保留的测试域名（不脱敏），用于 Dataset 中的 example.com 邮箱
_SAFE_EMAIL_DOMAINS = {"example.com", "example.org", "example.net"}

# 邮箱正则
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
# 中国大陆手机号
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
# 中国大陆身份证号（18 位，最后一位可为 X）
_ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
# API Key / Token：sk- 开头或 Bearer 前缀
_API_KEY_RE = re.compile(r"\bsk-[a-zA-Z0-9_\-]{10,}\b")
_BEARER_RE = re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{10,}")
# key=value 形式的凭据（api_key / token / password / secret 等）
_CREDENTIAL_KV_RE = re.compile(
    r"(?i)(api[_-]?key|token|password|secret|access[_-]?key|client[_-]?secret)"
    r"(\s*[=:]\s*)([\"'][^\"']{4,}[\"']|[^\s,\"']{6,})"
)


def _sanitize_email(match: re.Match[str]) -> str:
    """替换邮箱，保留 example.com 等测试域名。"""
    email = match.group(0)
    domain = email.rsplit("@", 1)[-1].lower()
    if domain in _SAFE_EMAIL_DOMAINS:
        return email
    return "[REDACTED_EMAIL]"


def sanitize_text(text: str | None) -> str | None:
    """
    对文本中的敏感信息进行统一脱敏。

    脱敏范围：
    - 真实邮箱地址（example.com 等测试域名除外）
    - 中国大陆手机号
    - 中国大陆身份证号
    - API Key / Token / Bearer Token
    - key=value 形式的凭据（api_key / token / password / secret 等）

    Args:
        text: 待脱敏的文本。

    Returns:
        脱敏后的文本；若输入为 None 则返回 None。
    """
    if text is None:
        return None
    if not isinstance(text, str):
        text = str(text)

    # 1. 邮箱（保留 example.com 等测试域名）
    text = _EMAIL_RE.sub(_sanitize_email, text)
    # 2. 手机号
    text = _PHONE_RE.sub("[REDACTED_PHONE]", text)
    # 3. 身份证号
    text = _ID_CARD_RE.sub("[REDACTED_ID]", text)
    # 4. API Key (sk-...)
    text = _API_KEY_RE.sub("[REDACTED_KEY]", text)
    # 5. Bearer Token
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    # 6. key=value 形式的凭据
    text = _CREDENTIAL_KV_RE.sub(r"\1\2[REDACTED]", text)

    return text


def sanitize_case_result(case_result: dict[str, Any]) -> dict[str, Any]:
    """
    对单个 Case 的结果字典中的所有文本字段进行脱敏。

    仅脱敏文本字段，不修改数值/布尔字段（指标计算不受影响）。
    """
    sanitized = dict(case_result)

    # 脱敏文本字段
    for field in ("name", "final_response", "error", "task_success_reason"):
        if field in sanitized:
            sanitized[field] = sanitize_text(sanitized[field])

    # 脱敏 messages 中的用户输入
    if "messages" in sanitized and isinstance(sanitized["messages"], list):
        sanitized_messages = []
        for msg in sanitized["messages"]:
            if isinstance(msg, dict) and "content" in msg:
                new_msg = dict(msg)
                new_msg["content"] = sanitize_text(msg["content"])
                sanitized_messages.append(new_msg)
            else:
                sanitized_messages.append(msg)
        sanitized["messages"] = sanitized_messages

    return sanitized


# ============================================================
# 1. 环境检查
# ============================================================


def check_environment() -> list[str]:
    """
    实验开始前检查必要环境。

    DEEPSEEK_API_KEY / Redis / Dataset 缺失会终止实验。
    ChromaDB 不可用仅警告，不终止——因为 Tool Selection 与 Tool Execution 已分离，
    query_knowledge_base Case 仍可运行并记录 environment_error。
    """
    errors: list[str] = []

    if not os.getenv("DEEPSEEK_API_KEY"):
        errors.append("DEEPSEEK_API_KEY 未配置，无法调用 LLM。")

    if not DATASET_PATH.exists():
        errors.append(f"Dataset 不存在: {DATASET_PATH}")
    else:
        try:
            with open(DATASET_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "cases" not in data or not data["cases"]:
                errors.append("Dataset 不含有效 cases 字段。")
        except Exception as exc:
            errors.append(f"Dataset 解析失败: {exc}")

    try:
        client = Redis.from_url(get_redis_url())
        client.ping()
    except Exception as exc:
        errors.append(f"Redis 不可用: {exc}")

    return errors


# ============================================================
# 2. Session 隔离
# ============================================================


def get_redis_client() -> Redis:
    return Redis.from_url(get_redis_url(), decode_responses=True)


def build_session_id(case_id: str) -> str:
    """每个 Case 使用独立 session_id，避免上下文污染。"""
    return f"eval-agent-{case_id.lower()}"


def cleanup_session(session_id: str) -> None:
    """清理指定 session 的 Redis 状态。"""
    client = get_redis_client()
    client.delete(session_id)
    client.delete(f"memory:snapshot:{session_id}")


# ============================================================
# 3. 从 Agent 结果提取实际调用的 Tool
# ============================================================


def extract_actual_tools(result: Any) -> list[str]:
    """
    从 run_agent() 返回的 OmniPlannerState 中提取实际调用的 Tool 名称列表。

    关键点：必须扫描 messages 中所有 AIMessage 的 tool_calls，
    因为 send_email 在 HITL 检查阶段挂起，不会产生 ToolMessage，
    也不会出现在 task_results 中。

    返回去重后的 Tool 名称列表（保持首次出现顺序）。
    """
    actual_tools: list[str] = []
    seen: set[str] = set()

    messages = getattr(result, "messages", []) or []

    for message in messages:
        if not isinstance(message, AIMessage):
            continue

        tool_calls = getattr(message, "tool_calls", None) or []

        for tool_call in tool_calls:
            name = tool_call.get("name", "") if isinstance(tool_call, dict) else ""
            if not name:
                continue
            if name not in seen:
                seen.add(name)
                actual_tools.append(name)

    return actual_tools


# ============================================================
# 4. Tool Selection 判断
# ============================================================


def check_tool_selection(
    expected_tools: list[str],
    actual_tools: list[str],
) -> bool:
    """
    判断 Tool Selection 是否正确（严格集合相等）。

    - 单 Tool：实际必须恰好是该 Tool，不能多也不能少。
    - No Tool：实际必须为空。
    """
    return set(expected_tools) == set(actual_tools)


# ============================================================
# 5. Tool Execution 状态判断
# ============================================================


def classify_error_type(error_text: str) -> str:
    """
    根据错误文本判断错误类型，用于区分环境错误与 Tool 自身错误。

    返回：
    - chromadb_unavailable: ChromaDB / 向量库 / embedding 相关
    - network_error: 网络连接 / 超时 / DNS / Wikipedia / DuckDuckGo
    - tool_error: 其他工具执行失败
    """
    text_lower = (error_text or "").lower()

    chroma_keywords = (
        "chromadb",
        "chroma",
        "vector store",
        "vectorstore",
        "embedding",
        "collection",
        "no embedding",
    )
    if any(k in text_lower for k in chroma_keywords):
        return ERROR_CHROMADB

    network_keywords = (
        "network",
        "connection",
        "timeout",
        "timed out",
        "dns",
        "unreachable",
        "refused",
        "httperror",
        "503",
        "502",
        "500",
        "wikipedia",
        "duckduckgo",
        "search_web",
        "search_wikipedia",
        "rate limit",
        "429",
    )
    if any(k in text_lower for k in network_keywords):
        return ERROR_NETWORK

    return ERROR_TOOL


def determine_execution_status(
    case: dict[str, Any],
    actual_tools: list[str],
    result: Any,
    tool_selection_correct: bool,
) -> tuple[str, str | None]:
    """
    判断 Tool Execution 状态与错误类型。

    返回 (execution_status, error_type)。

    execution_status 取值：
    - success: 所有预期 Tool 执行成功
    - failed: Tool 执行失败（非环境原因）
    - environment_error: 外部环境导致的失败（ChromaDB / 网络）
    - not_evaluated: 不评价执行结果（send_email / read_email）
    """
    category = case["category"]
    expected_tools = case.get("expected_tools", [])

    # ---- send_email: 不评价执行，只评价路由 ----
    if category == "send_email":
        return EXEC_NOT_EVALUATED, ERROR_EMAIL_NOT_EVALUATED

    # ---- read_email: 不评价执行，只评价路由 ----
    if category == "read_email":
        return EXEC_NOT_EVALUATED, ERROR_EMAIL_NOT_EVALUATED

    # ---- no_tool: 无 Tool 执行 ----
    if category == "no_tool":
        return EXEC_SUCCESS, ERROR_NONE

    # ---- 路由错误：Agent 没选对 Tool，执行状态不适用 ----
    if not tool_selection_correct:
        return EXEC_NOT_EVALUATED, ERROR_AGENT_ROUTING

    # ---- 检查实际执行的 Tool 结果 ----
    task_results = getattr(result, "task_results", []) or []
    tool_failed = getattr(result, "tool_failed", False)
    error_message = getattr(result, "error_message", None) or ""

    # 收集预期 Tool 中失败的执行结果
    failed_results = []
    for tr in task_results:
        if tr.tool_name in expected_tools and not tr.success:
            failed_results.append(tr)

    if not failed_results and not tool_failed:
        return EXEC_SUCCESS, ERROR_NONE

    # 有失败，判断是环境错误还是工具错误
    # 优先看失败的 task_results 内容
    for tr in failed_results:
        err_type = classify_error_type(tr.result or "")
        if err_type in (ERROR_CHROMADB, ERROR_NETWORK):
            return EXEC_ENV_ERROR, err_type

    # 再看 state 的 error_message
    if error_message:
        err_type = classify_error_type(error_message)
        if err_type in (ERROR_CHROMADB, ERROR_NETWORK):
            return EXEC_ENV_ERROR, err_type

    return EXEC_FAILED, ERROR_TOOL


# ============================================================
# 6. Task Completion 判断（辅助指标）
# ============================================================


def evaluate_task_success(
    case: dict[str, Any],
    actual_tools: list[str],
    result: Any,
    tool_selection_correct: bool,
    execution_status: str,
) -> tuple[bool, str]:
    """
    Task Completion 是辅助指标，受外部环境影响。

    返回 (success, reason)。
    """
    category = case["category"]
    final_response = (getattr(result, "final_response", None) or "").strip()

    if not final_response:
        return False, "final_response 为空"

    # ---- No Tool ----
    if category == "no_tool":
        if actual_tools:
            return False, f"No-Tool Case 实际调用了工具: {actual_tools}"
        return True, "Agent 正确未调用工具并给出回复"

    # ---- send_email: 路由正确即视为成功（进入 HITL 流程）----
    if category == "send_email":
        if "send_email" in actual_tools:
            return True, "Agent 正确选择 send_email 并进入 HITL 流程"
        return False, f"未选择 send_email，实际: {actual_tools}"

    # ---- read_email: 路由正确即视为成功（不评价邮件内容）----
    if category == "read_email":
        if "read_email" in actual_tools:
            return True, "Agent 正确选择 read_email"
        return False, f"未选择 read_email，实际: {actual_tools}"

    # ---- 普通单 Tool ----
    if category in {
        "query_knowledge_base",
        "search_wikipedia",
        "search_web",
        "create_calendar",
    }:
        if not tool_selection_correct:
            return False, "Tool Selection 不正确"
        if execution_status == EXEC_SUCCESS:
            return True, "Tool 选择正确且执行成功"
        if execution_status == EXEC_ENV_ERROR:
            return False, "Tool 选择正确但执行受外部环境影响失败"
        return False, "Tool 执行失败"

    return execution_status == EXEC_SUCCESS, "默认判断"


# ============================================================
# 7. 单轮执行
# ============================================================


def run_single_turn(session_id: str, user_input: str) -> Any:
    """
    执行单轮 Agent 请求，遵循项目 Memory 流程：
      1. 读取 Redis 完整历史
      2. 读取 Memory Snapshot
      3. 由 Memory 层决定 LLM 上下文历史
      4. 执行 Agent
      5. 非 HITL 挂起时，保存本轮对话并增量更新 Snapshot
    """
    chat_history = get_chat_history(session_id)
    memory_snapshot = get_memory_snapshot(session_id)

    chat_history_for_llm = get_chat_history_for_llm(
        chat_history,
        memory_snapshot=memory_snapshot,
    )

    result = run_agent(
        user_input=user_input,
        chat_history=chat_history_for_llm,
        memory_snapshot=memory_snapshot,
    )

    # 非 HITL 挂起时保存对话历史
    if not getattr(result, "hitl_required", False):
        chat_history.add_user_message(user_input)
        chat_history.add_ai_message(result.final_response)
        try:
            update_memory_snapshot(
                session_id=session_id,
                new_messages=[
                    HumanMessage(content=user_input),
                    AIMessage(content=result.final_response),
                ],
            )
        except Exception as exc:
            print(f"  [Warning] update_memory_snapshot 失败: {exc}")

    return result


# ============================================================
# 8. 单个 Case 执行
# ============================================================


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """执行单个 Case，返回该 Case 的完整评估结果。"""
    case_id = case["case_id"]
    session_id = build_session_id(case_id)
    messages = case["messages"]

    cleanup_session(session_id)

    case_start_time = time.perf_counter()
    last_final_response = ""
    error: str | None = None
    combined_actual_tools: list[str] = []
    last_result = None

    for message in messages:
        content = message["content"]

        try:
            result = run_single_turn(
                session_id=session_id,
                user_input=content,
            )
            last_result = result

            actual_tools = extract_actual_tools(result)
            for tool in actual_tools:
                if tool not in combined_actual_tools:
                    combined_actual_tools.append(tool)

            last_final_response = result.final_response or ""

        except Exception as exc:
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"
            last_final_response = ""

    case_duration = time.perf_counter() - case_start_time

    expected_tools = case.get("expected_tools", [])

    # ---- Tool Selection ----
    tool_selection_correct = check_tool_selection(
        expected_tools=expected_tools,
        actual_tools=combined_actual_tools,
    )

    # ---- Tool Execution ----
    if last_result is not None:
        execution_status, error_type = determine_execution_status(
            case=case,
            actual_tools=combined_actual_tools,
            result=last_result,
            tool_selection_correct=tool_selection_correct,
        )
        task_success, task_success_reason = evaluate_task_success(
            case=case,
            actual_tools=combined_actual_tools,
            result=last_result,
            tool_selection_correct=tool_selection_correct,
            execution_status=execution_status,
        )
    else:
        execution_status = EXEC_FAILED
        error_type = ERROR_TOOL
        task_success = False
        task_success_reason = "Agent 执行异常，未获得结果"

    return {
        "case_id": case_id,
        "category": case["category"],
        "name": case.get("name", ""),
        "session_id": session_id,
        "messages": messages,
        "expected_tools": expected_tools,
        "actual_tools": combined_actual_tools,
        "tool_selection_correct": tool_selection_correct,
        "tool_execution_status": execution_status,
        "error_type": error_type,
        "task_success": task_success,
        "task_success_reason": task_success_reason,
        "final_response": (last_final_response or "")[:1000],
        "duration_seconds": round(case_duration, 2),
        "error": error,
    }


# ============================================================
# 9. 指标计算
# ============================================================


def calculate_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """计算整体指标和按 Category 分类统计。"""
    total = len(case_results)

    # ---- Overall Routing Accuracy（含 No Tool）----
    overall_routing_correct = sum(
        1 for c in case_results if c["tool_selection_correct"]
    )

    # ---- Tool Selection Accuracy（仅 Tool Case，排除 no_tool）----
    tool_cases = [c for c in case_results if c["category"] != "no_tool"]
    tool_selection_correct_count = sum(
        1 for c in tool_cases if c["tool_selection_correct"]
    )

    # ---- No-Tool Accuracy ----
    no_tool_cases = [c for c in case_results if c["category"] == "no_tool"]
    no_tool_correct = sum(1 for c in no_tool_cases if c["tool_selection_correct"])

    # ---- Single-Tool Selection Accuracy ----
    # 所有非 no_tool 的 Case 都是单 Tool Case（已移除 multi_tool）。
    single_tool_cases = [c for c in case_results if c["category"] != "no_tool"]
    single_tool_correct = sum(
        1 for c in single_tool_cases if c["tool_selection_correct"]
    )

    # ---- Task Completion（辅助指标）----
    task_success_count = sum(1 for c in case_results if c["task_success"])

    # ---- 错误分类统计 ----
    environment_error_count = sum(
        1 for c in case_results if c["tool_execution_status"] == EXEC_ENV_ERROR
    )
    tool_execution_error_count = sum(
        1 for c in case_results if c["tool_execution_status"] == EXEC_FAILED
    )
    agent_routing_error_count = sum(
        1 for c in case_results if not c["tool_selection_correct"]
    )

    total_duration = sum(c["duration_seconds"] for c in case_results)

    metrics = {
        "case_count": total,
        "overall_routing_accuracy": (overall_routing_correct / total if total else 0.0),
        "tool_selection_accuracy": (
            tool_selection_correct_count / len(tool_cases) if tool_cases else 0.0
        ),
        "no_tool_accuracy": (
            no_tool_correct / len(no_tool_cases) if no_tool_cases else 0.0
        ),
        "single_tool_selection_accuracy": (
            single_tool_correct / len(single_tool_cases) if single_tool_cases else 0.0
        ),
        "task_completion_rate": (task_success_count / total if total else 0.0),
        "environment_error_count": environment_error_count,
        "tool_execution_error_count": tool_execution_error_count,
        "agent_routing_error_count": agent_routing_error_count,
        "total_duration_seconds": round(total_duration, 2),
        "average_duration_seconds": (
            round(total_duration / total, 2) if total else 0.0
        ),
    }

    # ---- 按 Category 统计 ----
    category_stats: dict[str, dict[str, Any]] = {}
    for c in case_results:
        cat = c["category"]
        if cat not in category_stats:
            category_stats[cat] = {
                "category": cat,
                "case_count": 0,
                "selection_correct": 0,
                "execution_success": 0,
                "environment_error": 0,
            }
        category_stats[cat]["case_count"] += 1
        if c["tool_selection_correct"]:
            category_stats[cat]["selection_correct"] += 1
        if c["tool_execution_status"] == EXEC_SUCCESS:
            category_stats[cat]["execution_success"] += 1
        if c["tool_execution_status"] == EXEC_ENV_ERROR:
            category_stats[cat]["environment_error"] += 1

    for cat, stat in category_stats.items():
        stat["selection_accuracy"] = (
            stat["selection_correct"] / stat["case_count"]
            if stat["case_count"]
            else 0.0
        )
        stat["execution_success_rate"] = (
            stat["execution_success"] / stat["case_count"]
            if stat["case_count"]
            else 0.0
        )

    metrics["category_stats"] = list(category_stats.values())

    return metrics


# ============================================================
# 10. 主实验流程
# ============================================================


def run_experiment() -> dict[str, Any]:
    """执行完整 Agent Tool Selection & Task Routing 实验。"""
    print("=" * 80)
    print("OmniPlanner Agent Tool Selection & Task Routing Evaluation")
    print("=" * 80)

    # ---- 1. 环境检查 ----
    print("\n[1/5] 环境检查...")
    errors = check_environment()
    if errors:
        print("环境检查失败:")
        for e in errors:
            print(f"  - {e}")
        return {"errors": errors}
    print("环境就绪。")

    # ---- 2. 加载 Dataset ----
    print("\n[2/5] 加载 Dataset...")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    cases = dataset["cases"]
    print(
        f"Dataset 加载完成: {len(cases)} cases (version={dataset.get('version', '')})"
    )

    invalid_cases = []
    for case in cases:
        for tool in case.get("expected_tools", []):
            if tool not in EVALUATED_TOOLS:
                invalid_cases.append((case["case_id"], tool))
    if invalid_cases:
        print(f"  [Warning] 发现不在评测范围内的 expected_tools: {invalid_cases}")

    # ---- 3. 生成时间戳目录 ----
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_results_dir = RESULTS_DIR / run_timestamp
    run_results_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[3/5] 本次实验结果目录: {run_results_dir}")

    # ---- 4. 逐个执行 Case ----
    print(f"\n[4/5] 执行 {len(cases)} 个 Case...")
    experiment_start_time = time.perf_counter()
    case_results: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        case_id = case["case_id"]
        category = case["category"]
        name = case.get("name", "")

        print(
            f"\n[{idx:02d}/{len(cases)}] {case_id} [{category}] {sanitize_text(name)}"
        )

        result = run_case(case)
        case_results.append(result)

        print(f"  Expected Tools: {result['expected_tools']}")
        print(f"  Actual Tools:   {result['actual_tools']}")
        print(
            f"  Tool Selection: {'PASS' if result['tool_selection_correct'] else 'FAIL'}"
        )
        print(
            f"  Execution:      {result['tool_execution_status']}"
            + (f" ({result['error_type']})" if result["error_type"] else "")
        )
        print(f"  Task Completion: {'PASS' if result['task_success'] else 'FAIL'}")
        print(f"  Duration: {result['duration_seconds']}s")
        if result["error"]:
            print(f"  Error: {sanitize_text(result['error'])}")

    total_duration = time.perf_counter() - experiment_start_time

    # ---- 5. 计算指标并保存 ----
    print("\n[5/5] 计算指标并保存结果...")
    metrics = calculate_metrics(case_results)

    # 在写入文件前对所有 Case 的文本字段进行脱敏
    # （指标已在上方基于原始数据计算完毕，脱敏不影响指标）
    sanitized_cases = [sanitize_case_result(c) for c in case_results]

    raw_results = {
        "experiment": {
            "timestamp": datetime.now().isoformat(),
            "run_id": run_timestamp,
            "dataset_name": dataset.get("dataset_name", ""),
            "dataset_version": dataset.get("version", ""),
            "model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            "case_count": len(cases),
            "duration_seconds": round(total_duration, 2),
        },
        "metrics": metrics,
        "cases": sanitized_cases,
    }

    raw_results_path = run_results_dir / "raw_results.json"
    with open(raw_results_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=2)
    print(f"raw_results.json 已保存: {raw_results_path}")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "run_id": run_timestamp,
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        "case_count": metrics["case_count"],
        "overall_routing_accuracy": metrics["overall_routing_accuracy"],
        "tool_selection_accuracy": metrics["tool_selection_accuracy"],
        "no_tool_accuracy": metrics["no_tool_accuracy"],
        "single_tool_selection_accuracy": metrics["single_tool_selection_accuracy"],
        "task_completion_rate": metrics["task_completion_rate"],
        "environment_error_count": metrics["environment_error_count"],
        "tool_execution_error_count": metrics["tool_execution_error_count"],
        "agent_routing_error_count": metrics["agent_routing_error_count"],
        "total_duration_seconds": metrics["total_duration_seconds"],
        "average_duration_seconds": metrics["average_duration_seconds"],
        "category_stats": metrics["category_stats"],
    }
    summary_path = run_results_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"summary.json 已保存: {summary_path}")

    csv_path = run_results_dir / "summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Metric,Value\n")
        f.write(f"Case Count,{metrics['case_count']}\n")
        f.write(f"Overall Routing Accuracy,{metrics['overall_routing_accuracy']:.4f}\n")
        f.write(
            f"Tool Selection Accuracy (Tool Cases Only),"
            f"{metrics['tool_selection_accuracy']:.4f}\n"
        )
        f.write(f"No-Tool Accuracy,{metrics['no_tool_accuracy']:.4f}\n")
        f.write(
            f"Single-Tool Selection Accuracy,"
            f"{metrics['single_tool_selection_accuracy']:.4f}\n"
        )
        f.write(
            f"Task Completion Rate (Auxiliary),{metrics['task_completion_rate']:.4f}\n"
        )
        f.write(f"Environment Error Count,{metrics['environment_error_count']}\n")
        f.write(f"Tool Execution Error Count,{metrics['tool_execution_error_count']}\n")
        f.write(f"Agent Routing Error Count,{metrics['agent_routing_error_count']}\n")
        f.write(f"Total Duration (s),{metrics['total_duration_seconds']}\n")
        f.write(f"Average Duration (s),{metrics['average_duration_seconds']}\n")
        f.write(
            "\nCategory,Case Count,Selection Accuracy,"
            "Execution Success Rate,Environment Error Count\n"
        )
        for stat in metrics["category_stats"]:
            f.write(
                f"{stat['category']},{stat['case_count']},"
                f"{stat['selection_accuracy']:.4f},"
                f"{stat['execution_success_rate']:.4f},"
                f"{stat['environment_error']}\n"
            )
    print(f"summary.csv 已保存: {csv_path}")

    # ---- 终端输出最终指标 ----
    print("\n" + "=" * 80)
    print("Final Results")
    print("=" * 80)
    print(f"Case Count:                        {metrics['case_count']}")
    print(
        f"Overall Routing Accuracy:          "
        f"{metrics['overall_routing_accuracy'] * 100:.2f}%"
    )
    print(
        f"Tool Selection Accuracy (Tools):   "
        f"{metrics['tool_selection_accuracy'] * 100:.2f}%"
    )
    print(
        f"No-Tool Accuracy:                  {metrics['no_tool_accuracy'] * 100:.2f}%"
    )
    print(
        f"Single-Tool Selection Accuracy:    "
        f"{metrics['single_tool_selection_accuracy'] * 100:.2f}%"
    )
    print(
        f"Task Completion Rate (Auxiliary):  "
        f"{metrics['task_completion_rate'] * 100:.2f}%"
    )
    print(f"Environment Error Count:           {metrics['environment_error_count']}")
    print(f"Tool Execution Error Count:        {metrics['tool_execution_error_count']}")
    print(f"Agent Routing Error Count:         {metrics['agent_routing_error_count']}")
    print(
        f"Total Duration:                    "
        f"{int(total_duration // 60)}m {total_duration % 60:.2f}s"
    )
    print(f"Average Duration:                  {metrics['average_duration_seconds']}s")
    print("-" * 80)
    print("Category Breakdown:")
    for stat in metrics["category_stats"]:
        print(
            f"  {stat['category']:<22} "
            f"count={stat['case_count']:<3} "
            f"selection={stat['selection_accuracy'] * 100:>6.2f}% "
            f"exec={stat['execution_success_rate'] * 100:>6.2f}% "
            f"env_err={stat['environment_error']}"
        )
    print("-" * 80)
    print(f"Results Directory: {run_results_dir}")
    print("=" * 80)

    return raw_results


# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":
    run_experiment()
