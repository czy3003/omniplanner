"""
core/agent.py

OmniPlanner Agent 入口。

职责：
1. 提供 Agent 对外运行入口 run_agent()
2. 调用 LangGraph 工作流
3. 提供 CLI 调试入口

Tool 定义、Tool Registry、Tool Response Compression
统一由 core.tools 管理。
"""

from __future__ import annotations

from datetime import datetime

from core.graph import run_graph
from core.tools import TOOLS


def run_agent(
    user_input: str,
    chat_history=None,
    memory_snapshot=None,
    session_id: str | None = None,
):
    """
    执行 OmniPlanner Agent。

    参数：
        user_input:
            当前用户请求。

        chat_history:
            Memory 层根据配置提供的当前 LLM History。

        memory_snapshot:
            Memory 层提供的当前完整 Memory Snapshot。

        session_id:
            当前请求所属的 Redis Session ID。
            仅用于 HITL 恢复执行时定位 Session，不改变原有执行流程。
    """

    current_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    history_messages = chat_history or []

    result = run_graph(
        user_input=user_input,
        chat_history=history_messages,
        memory_snapshot=memory_snapshot,
        current_date=current_date,
        tools=TOOLS,
        session_id=session_id,
    )

    # --------------------------------------------------------
    # 最终回复兜底
    # --------------------------------------------------------

    if not result.final_response and result.messages:
        result.final_response = str(result.messages[-1].content)

    if not result.final_response:
        result.final_response = "任务执行完成，但系统没有生成最终回复。"

    return result


if __name__ == "__main__":
    print("=" * 80)
    print("OmniPlanner Agent")
    print("输入 quit / exit 退出")
    print("=" * 80)

    while True:
        user_input = input("\n[OmniPlanner] 请输入请求：").strip()

        if user_input.lower() in {
            "quit",
            "exit",
        }:
            print("系统关闭。")
            break

        if not user_input:
            continue

        try:
            result = run_agent(user_input)

            print("\n========== 最终结果 ==========")
            print(result.final_response)

        except Exception as e:
            print("\n========== 执行异常 ==========")
            print(f"{type(e).__name__}: {e}")
