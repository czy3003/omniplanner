"""
evaluation/token_optimization/experiment.py

OmniPlanner Token Optimization Evaluation Experiment.

执行 G0~G6 共 7 组实验，量化评估 5 种 Token Optimization 策略
对 Token 消耗和任务完成质量的影响。

设计要点：
1. 不修改 .env，通过在 Python 运行过程中临时设置 token_optimization_config 字段实现 Group 切换。
2. 每个 (group, case) 使用独立 session_id，避免 Redis 历史污染。
3. 复用 core.agent.run_agent / core.memory 的对外接口，不重写业务逻辑。
4. Token 数据来源于 run_agent 返回的 token_usage（由 core.graph.TokenUsageCallback 累计）。
5. 不伪造无法获得的 Token 数据；如某 Group 未触发对应优化策略，结果如实记录。
6. 每次运行生成独立时间戳目录 results/<YYYYMMDD_HHMMSS>/，不覆盖历史结果。
7. 记录 experiment duration、case duration 与 failure_type（none/network/tool/...）。

运行：
  uv run python -m evaluation.token_optimization.experiment
"""

from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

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
from core.token_config import token_optimization_config

# ============================================================
# 路径与常量
# ============================================================

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "dataset.json"
RESULTS_DIR = EVAL_DIR / "results"


# ============================================================
# Group 配置
# ============================================================

GROUPS: list[dict[str, Any]] = [
    {
        "group": "G0",
        "name": "Baseline",
        "rag_context_compression": False,
        "query_rewrite": False,
        "tool_response_compression": False,
        "error_message_compression": False,
        "conversation_history_compression": False,
    },
    {
        "group": "G1",
        "name": "RAG Compression",
        "rag_context_compression": True,
        "query_rewrite": False,
        "tool_response_compression": False,
        "error_message_compression": False,
        "conversation_history_compression": False,
    },
    {
        "group": "G2",
        "name": "Query Rewrite",
        "rag_context_compression": False,
        "query_rewrite": True,
        "tool_response_compression": False,
        "error_message_compression": False,
        "conversation_history_compression": False,
    },
    {
        "group": "G3",
        "name": "Tool Response",
        "rag_context_compression": False,
        "query_rewrite": False,
        "tool_response_compression": True,
        "error_message_compression": False,
        "conversation_history_compression": False,
    },
    {
        "group": "G4",
        "name": "Error Compression",
        "rag_context_compression": False,
        "query_rewrite": False,
        "tool_response_compression": False,
        "error_message_compression": True,
        "conversation_history_compression": False,
    },
    {
        "group": "G5",
        "name": "History Compression",
        "rag_context_compression": False,
        "query_rewrite": False,
        "tool_response_compression": False,
        "error_message_compression": False,
        "conversation_history_compression": True,
    },
    {
        "group": "G6",
        "name": "All Optimization",
        "rag_context_compression": True,
        "query_rewrite": True,
        "tool_response_compression": True,
        "error_message_compression": True,
        "conversation_history_compression": True,
    },
]

# 触发 Token Optimization 各策略的环境变量名（仅用于原始配置保存/恢复）
CONFIG_FIELDS = [
    "rag_context_compression",
    "query_rewrite",
    "tool_response_compression",
    "error_message_compression",
    "conversation_history_compression",
]


# ============================================================
# 1. 环境检查
# ============================================================


def check_environment() -> list[str]:
    """
    实验开始前检查必要环境，返回错误信息列表（空表示就绪）。
    """
    errors: list[str] = []

    # DeepSeek API
    if not os.getenv("DEEPSEEK_API_KEY"):
        errors.append("DEEPSEEK_API_KEY 未配置，无法调用 LLM。")

    # Dataset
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

    # Redis
    try:
        client = Redis.from_url(get_redis_url())
        client.ping()
    except Exception as exc:
        errors.append(f"Redis 不可用: {exc}")

    return errors


# ============================================================
# 2. 配置切换
# ============================================================


def snapshot_config() -> dict[str, bool]:
    """保存当前 token_optimization_config 的全部字段值。"""
    return {field: getattr(token_optimization_config, field) for field in CONFIG_FIELDS}


def restore_config(snapshot: dict[str, bool]) -> None:
    """恢复 token_optimization_config 的字段值。"""
    for field, value in snapshot.items():
        setattr(token_optimization_config, field, value)


def apply_group_config(group: dict[str, Any]) -> None:
    """
    在 Python 运行过程中临时设置 Token Optimization 配置。
    不修改 .env 文件。
    """
    for field in CONFIG_FIELDS:
        setattr(token_optimization_config, field, group[field])


# ============================================================
# 3. Session 隔离
# ============================================================


def get_redis_client() -> Redis:
    return Redis.from_url(get_redis_url(), decode_responses=True)


def build_session_id(group: str, case_id: str) -> str:
    """每个 (group, case) 使用独立 session_id，避免污染。"""
    return f"eval-{group.lower()}-{case_id.lower()}"


def cleanup_session(session_id: str) -> None:
    """
    清理指定 session 的 Redis 状态：
    - Chat History（RedisChatMessageHistory 默认以 session_id 为 key）
    - Memory Snapshot（memory:snapshot:{session_id}）
    """
    client = get_redis_client()
    client.delete(session_id)
    client.delete(f"memory:snapshot:{session_id}")


# ============================================================
# 4. 单轮执行
# ============================================================


def run_single_turn(session_id: str, user_input: str) -> dict[str, Any]:
    """
    执行单轮 Agent 请求，遵循 main.py 的 Memory 流程：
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

    if not result.hitl_required:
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
            # Snapshot 更新失败不阻塞实验，但需记录
            print(f"  [Warning] update_memory_snapshot 失败: {exc}")

    return {
        "final_response": result.final_response or "",
        "token_usage": {
            "input": result.token_usage.input,
            "output": result.token_usage.output,
            "total": result.token_usage.total,
        },
        "hitl_required": result.hitl_required,
        "tool_failed": result.tool_failed,
        "error_message": result.error_message,
        "task_results": [
            {
                "task_index": t.task_index,
                "task_type": t.task_type,
                "tool_name": t.tool_name,
                "success": t.success,
                "result": (t.result or "")[:500],  # 截断超长结果，仅用于 raw_results
            }
            for t in result.task_results
        ],
    }


# ============================================================
# 5. Case 执行（支持多轮）
# ============================================================


def run_case(group: str, case: dict[str, Any]) -> dict[str, Any]:
    """
    执行单个 Case（可能多轮）。返回该 Case 的累计 Token、成功状态、
    执行时长与失败类型。
    """
    case_id = case["case_id"]
    session_id = build_session_id(group, case_id)
    messages = case["messages"]

    cleanup_session(session_id)

    turn_results: list[dict[str, Any]] = []
    total_input = 0
    total_output = 0
    total_total = 0
    actual_tools: list[str] = []
    last_final_response = ""
    last_error: str | None = None
    last_tool_failed = False
    case_start_time = time.perf_counter()

    for turn_index, message in enumerate(messages, start=1):
        content = message["content"]
        preview = content[:50] + ("..." if len(content) > 50 else "")
        print(f"  [Turn {turn_index}/{len(messages)}] {preview}")

        try:
            turn = run_single_turn(session_id=session_id, user_input=content)
        except Exception as exc:
            traceback.print_exc()
            turn = {
                "final_response": "",
                "token_usage": {"input": 0, "output": 0, "total": 0},
                "hitl_required": False,
                "tool_failed": True,
                "error_message": str(exc),
                "task_results": [],
            }

        turn_results.append(turn)
        total_input += turn["token_usage"]["input"]
        total_output += turn["token_usage"]["output"]
        total_total += turn["token_usage"]["total"]

        for t in turn["task_results"]:
            if t["tool_name"] and t["tool_name"] not in actual_tools:
                actual_tools.append(t["tool_name"])

        last_final_response = turn["final_response"]
        last_error = turn["error_message"]
        last_tool_failed = turn["tool_failed"]

    case_duration = time.perf_counter() - case_start_time

    success = evaluate_task_success(
        case=case,
        turn_results=turn_results,
        actual_tools=actual_tools,
        last_final_response=last_final_response,
        last_tool_failed=last_tool_failed,
    )

    expected_tools = case.get("expected_tools", [])
    tool_selection_correct = check_tool_selection(
        expected_tools=expected_tools,
        actual_tools=actual_tools,
    )

    failure_type = classify_failure_type(
        case=case,
        success=success,
        last_error=last_error,
        last_tool_failed=last_tool_failed,
        last_final_response=last_final_response,
    )

    return {
        "group": group,
        "case_id": case_id,
        "category": case["category"],
        "name": case.get("name", ""),
        "session_id": session_id,
        "input_tokens": total_input,
        "output_tokens": total_output,
        "total_tokens": total_total,
        "success": success,
        "expected_tools": expected_tools,
        "actual_tools": actual_tools,
        "tool_selection_correct": tool_selection_correct,
        "turns": turn_results,
        "error": last_error,
        "failure_type": failure_type,
        "duration_seconds": round(case_duration, 2),
    }


# ============================================================
# 6. Task Success 评估
# ============================================================


def evaluate_task_success(
    case: dict[str, Any],
    turn_results: list[dict[str, Any]],
    actual_tools: list[str],
    last_final_response: str,
    last_tool_failed: bool,
) -> bool:
    """
    根据 Case 类型和实际执行结果判断 Task Success。
    不能简单使用 HTTP 200 作为成功标准。
    """
    category = case["category"]

    if not last_final_response:
        return False

    if "Traceback" in last_final_response:
        return False

    if category == "agent":
        # 普通聊天：不应调用任何工具
        return len(actual_tools) == 0

    if category == "rag":
        # RAG：必须调用 query_knowledge_base
        return "query_knowledge_base" in actual_tools

    if category == "tool":
        # Tool：必须调用预期工具且不失败
        expected = case.get("expected_tools", [])
        if not expected:
            return not last_tool_failed
        return any(t in actual_tools for t in expected) and not last_tool_failed

    if category == "error":
        # Error：工具应被调用并返回失败，Agent 应将失败告知用户
        return last_tool_failed and (
            "[工具执行失败]" in last_final_response
            or "失败" in last_final_response
            or "不支持" in last_final_response
        )

    if category == "memory":
        # Multi-turn：所有 turn 应完成，最后一轮应回答用户问题
        if len(turn_results) != len(case["messages"]):
            return False
        # 检查最后一轮是否提及用户告诉的偏好（Python）
        last_response = turn_results[-1]["final_response"]
        return "Python" in last_response

    return not last_tool_failed


def check_tool_selection(
    expected_tools: list[str],
    actual_tools: list[str],
) -> bool:
    """检查 Agent 是否调用了全部预期工具。"""
    if not expected_tools:
        return True
    return all(t in actual_tools for t in expected_tools)


def classify_failure_type(
    case: dict[str, Any],
    success: bool,
    last_error: str | None,
    last_tool_failed: bool,
    last_final_response: str,
) -> str:
    """
    根据 Case 类别、错误信息和最终回复推断 failure_type。

    可选值：
      - none        成功
      - network     外部网络问题（如 Wikipedia / Web Search 不可达）
      - validation  Tool 参数校验失败（如不支持的邮箱账户）
      - tool        Tool 业务执行失败
      - agent       Agent 自身失败
      - environment 环境问题（如 Redis / ChromaDB 不可用）
      - unknown     其他未知失败

    注意：此函数仅用于结果归类，不用于修改 success 判断。
    """
    if success:
        return "none"

    category = case.get("category", "")
    error_text = (last_error or "") + " " + (last_final_response or "")
    error_text_lower = error_text.lower()

    # 网络相关关键字
    network_keywords = (
        "network",
        "connection",
        "timeout",
        "dns",
        "unreachable",
        "refused",
        "httperror",
        "503",
        "502",
        "wikipedia",
        "duckduckgo",
        "search_web",
        "search_wikipedia",
    )
    if any(k in error_text_lower for k in network_keywords):
        return "network"

    # 参数校验失败（如不支持的邮箱账户 xyz / outlook）
    validation_keywords = ("不支持", "unsupported", "invalid", "validation")
    if category == "error" or any(k in error_text_lower for k in validation_keywords):
        return "validation"

    # 环境问题
    env_keywords = ("redis", "chromadb", "chroma", "vector store", "embedding")
    if any(k in error_text_lower for k in env_keywords):
        return "environment"

    # Tool 失败
    if last_tool_failed:
        return "tool"

    # Agent 失败（Traceback / 空响应）
    if "traceback" in error_text_lower or not last_final_response:
        return "agent"

    return "unknown"


# ============================================================
# 7. 主实验流程
# ============================================================


def run_experiment() -> dict[str, Any]:
    """执行完整 7 组实验。"""
    print("=" * 80)
    print("OmniPlanner Token Optimization Evaluation")
    print("=" * 80)

    # ---- 1. 环境检查 ----
    print("\n[1/6] 环境检查...")
    errors = check_environment()
    if errors:
        print("环境检查失败:")
        for e in errors:
            print(f"  - {e}")
        return {"errors": errors}
    print("环境就绪。")

    # ---- 2. 加载 Dataset ----
    print("\n[2/6] 加载 Dataset...")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    cases = dataset["cases"]
    print(
        f"Dataset 加载完成: {len(cases)} cases (version={dataset.get('version', '')})"
    )

    # ---- 3. 生成本次运行时间戳目录 ----
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_results_dir = RESULTS_DIR / run_timestamp
    run_results_dir.mkdir(parents=True, exist_ok=True)
    raw_results_path = run_results_dir / "raw_results.json"
    summary_csv_path = run_results_dir / "summary.csv"
    print(f"\n[3/6] 本次实验结果目录: {run_results_dir}")

    # 保存原始配置
    original_config = snapshot_config()

    # ---- 4. 执行 7 个 Group ----
    print("\n[4/6] 执行实验组...")
    experiment_start_time = time.perf_counter()
    group_summaries: list[dict[str, Any]] = []

    for group in GROUPS:
        group_id = group["group"]
        group_name = group["name"]
        print(f"\n--- {group_id} {group_name} ---")

        apply_group_config(group)
        print(
            f"  Token Optimization: rag={group['rag_context_compression']}, "
            f"rewrite={group['query_rewrite']}, "
            f"tool={group['tool_response_compression']}, "
            f"error={group['error_message_compression']}, "
            f"hist={group['conversation_history_compression']}"
        )

        case_results: list[dict[str, Any]] = []
        for case in cases:
            print(f"\n  Case {case['case_id']} ({case['category']}): {case['name']}")
            result = run_case(group_id, case)
            case_results.append(result)
            print(
                f"    -> Total Tokens: {result['total_tokens']}, "
                f"Success: {result['success']}, "
                f"Failure: {result['failure_type']}, "
                f"Duration: {result['duration_seconds']}s"
            )

        # Group 汇总
        group_total_input = sum(c["input_tokens"] for c in case_results)
        group_total_output = sum(c["output_tokens"] for c in case_results)
        group_total_total = sum(c["total_tokens"] for c in case_results)
        group_success_count = sum(1 for c in case_results if c["success"])
        group_total_cases = len(case_results)
        group_duration = sum(c["duration_seconds"] for c in case_results)

        group_summary = {
            "group": group_id,
            "name": group_name,
            "input_tokens": group_total_input,
            "output_tokens": group_total_output,
            "total_tokens": group_total_total,
            "average_tokens_per_case": (
                group_total_total / group_total_cases if group_total_cases else 0
            ),
            "successful_cases": group_success_count,
            "total_cases": group_total_cases,
            "task_success_rate": (
                group_success_count / group_total_cases if group_total_cases else 0
            ),
            "duration_seconds": round(group_duration, 2),
            "case_results": case_results,
        }
        group_summaries.append(group_summary)

        print(
            f"\n  [{group_id}] Total Tokens: {group_total_total}, "
            f"Success: {group_success_count}/{group_total_cases}, "
            f"Duration: {group_duration:.2f}s"
        )

    experiment_duration = time.perf_counter() - experiment_start_time

    # ---- 5. 恢复原始配置 ----
    print("\n[5/6] 恢复原始 Token Optimization 配置...")
    restore_config(original_config)
    print("配置已恢复。")

    # ---- 6. 计算 Reduction Rate ----
    print("\n[6/6] 计算 Token Reduction Rate...")
    baseline_total = group_summaries[0]["total_tokens"]
    for s in group_summaries:
        if baseline_total > 0:
            s["token_reduction_rate"] = (
                baseline_total - s["total_tokens"]
            ) / baseline_total
        else:
            s["token_reduction_rate"] = 0.0

    # ---- 保存 raw_results.json ----
    raw_results = {
        "experiment": {
            "timestamp": datetime.now().isoformat(),
            "run_id": run_timestamp,
            "dataset_name": dataset.get("dataset_name", ""),
            "dataset_version": dataset.get("version", ""),
            "model": os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
            "case_count": len(cases),
            "group_count": len(GROUPS),
            "duration_seconds": round(experiment_duration, 2),
            "baseline_total_tokens": baseline_total,
            "groups_config": GROUPS,
        },
        "results": group_summaries,
    }
    with open(raw_results_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=2)
    print(f"\nraw_results.json 已保存: {raw_results_path}")

    # ---- 保存 summary.csv ----
    # 顶层写入 experiment metadata 行，便于在 CSV 中直接看到本次运行的关键信息。
    with open(summary_csv_path, "w", encoding="utf-8") as f:
        f.write(
            "# experiment_metadata\n"
            f"# timestamp={datetime.now().isoformat()}\n"
            f"# run_id={run_timestamp}\n"
            f"# dataset_version={dataset.get('version', '')}\n"
            f"# model={os.getenv('DEEPSEEK_MODEL', 'deepseek-v4-flash')}\n"
            f"# case_count={len(cases)}\n"
            f"# group_count={len(GROUPS)}\n"
            f"# experiment_duration_seconds={experiment_duration:.2f}\n"
            f"# baseline_total_tokens={baseline_total}\n"
            "\n"
        )
        f.write(
            "group,input_tokens,output_tokens,total_tokens,"
            "average_tokens_per_case,token_reduction_rate,"
            "task_success_rate,successful_cases,total_cases,"
            "duration_seconds\n"
        )
        for s in group_summaries:
            f.write(
                f"{s['group']},{s['input_tokens']},{s['output_tokens']},"
                f"{s['total_tokens']},{s['average_tokens_per_case']:.2f},"
                f"{s['token_reduction_rate']:.4f},"
                f"{s['task_success_rate']:.4f},"
                f"{s['successful_cases']},{s['total_cases']},"
                f"{s['duration_seconds']}\n"
            )
    print(f"summary.csv 已保存: {summary_csv_path}")

    # ---- 终端输出最终对比表 ----
    print("\n" + "=" * 80)
    print("Final Comparison")
    print("=" * 80)
    header = (
        f"{'Group':<28} {'Total Tokens':>14} {'Reduction':>12} "
        f"{'Success':>10} {'Duration':>10}"
    )
    print(header)
    print("-" * 80)
    for s in group_summaries:
        reduction_pct = s["token_reduction_rate"] * 100
        success_pct = s["task_success_rate"] * 100
        label = f"{s['group']} {s['name']}"
        print(
            f"{label:<28} {s['total_tokens']:>14} "
            f"{reduction_pct:>11.2f}% {success_pct:>9.2f}% "
            f"{s['duration_seconds']:>9.2f}s"
        )
    print("-" * 80)
    print(
        f"Experiment Duration: "
        f"{int(experiment_duration // 60)}m {experiment_duration % 60:.2f}s"
    )
    print(f"Results Directory: {run_results_dir}")
    print("=" * 80)

    return raw_results


# ============================================================
# Entry
# ============================================================


if __name__ == "__main__":
    run_experiment()
