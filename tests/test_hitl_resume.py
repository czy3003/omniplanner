"""
tests/test_hitl_resume.py

第三版后端修复的针对性测试。

覆盖三个后端问题：

1. HITL 确认后恢复 Graph 工作流，继续执行剩余任务，且不重复副作用。
2. HITL 挂起轮次的对话历史写入 Redis（挂起时写用户输入 + 挂起回复）。
3. Memory Snapshot 的 LLM Token 计入本次请求的 Token Usage。

全部使用 Mock，不调用真实 DeepSeek / 飞书 / 邮箱 / Redis。
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage

from core.extractor import IntentEnum, TaskItem, TaskRoutingPlan
from core.graph import (
    OmniPlannerState,
    TaskExecutionResult,
    TokenUsage,
    TokenUsageCallback,
    build_graph,
    create_agent_node,
    extractor_node,
    hitl_check_node,
)
from core.hitl_manager import HITLTask

# ============================================================
# 测试夹具
# ============================================================


def _plan(
    *task_types: IntentEnum, segments: list[str] | None = None
) -> TaskRoutingPlan:
    segments = segments or [f"任务{i + 1}" for i in range(len(task_types))]
    return TaskRoutingPlan(
        has_task=True,
        tasks=[
            TaskItem(task_type=t, order=i + 1, raw_segment=segments[i])
            for i, t in enumerate(task_types)
        ],
    )


def _email_tool_call() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "send_email",
                "args": {
                    "receiver": "leader@example.com",
                    "subject": "通知",
                    "content": "内容",
                },
                "id": "call_email_001",
                "type": "tool_call",
            }
        ],
    )


# ============================================================
# 1. Extractor 恢复：is_resume 时复用 routing_plan，不再调用 Planner
# ============================================================


def test_extractor_resume_reuses_plan(monkeypatch):
    planner = Mock(side_effect=AssertionError("恢复执行不应重新调用 Planner"))
    monkeypatch.setattr("core.graph.build_task_routing_plan", planner)

    plan = _plan(IntentEnum.CREATE_CALENDAR, IntentEnum.SEND_EMAIL)

    state = OmniPlannerState(
        user_input="创建会议并发邮件",
        current_date="2026-08-28 10:00",
        routing_plan=plan,
        is_resume=True,
    )

    result = extractor_node(state)

    assert result["routing_plan"] == plan
    planner.assert_not_called()


# ============================================================
# 2. Agent 续跑：仍有剩余任务时使用执行提示词（含计划）
# ============================================================


def test_agent_continues_when_tasks_remain():
    captured: dict = {}

    model = Mock()
    model.bind_tools.return_value = model

    def _invoke(messages):
        captured["messages"] = messages
        return AIMessage(content="继续执行")

    model.invoke.side_effect = _invoke

    agent = create_agent_node(tools=[Mock()], model=model)

    plan = _plan(
        IntentEnum.CREATE_CALENDAR,
        IntentEnum.SEND_EMAIL,
        segments=["创建会议", "发送邮件给领导"],
    )

    state = OmniPlannerState(
        routing_plan=plan,
        current_task_index=1,
        task_results=[
            TaskExecutionResult(
                task_index=0,
                task_type=IntentEnum.CREATE_CALENDAR.value,
                tool_name="create_calendar",
                success=True,
                result="会议已创建",
            )
        ],
    )

    agent(state)

    system_content = captured["messages"][0].content

    # 续跑提示词必须包含原始计划（含待执行任务的原文），
    # 且明确要求不要重复已完成任务。
    assert "发送邮件给领导" in system_content
    assert "不要重复" in system_content or "请勿重复" in system_content


def test_agent_summarizes_when_all_tasks_done():
    captured: dict = {}

    model = Mock()
    model.bind_tools.return_value = model

    def _invoke(messages):
        captured["messages"] = messages
        return AIMessage(content="全部完成")

    model.invoke.side_effect = _invoke

    agent = create_agent_node(tools=[Mock()], model=model)

    plan = _plan(IntentEnum.CREATE_CALENDAR, segments=["创建会议"])

    state = OmniPlannerState(
        routing_plan=plan,
        current_task_index=1,  # 已等于任务总数
        task_results=[
            TaskExecutionResult(
                task_index=0,
                task_type=IntentEnum.CREATE_CALENDAR.value,
                tool_name="create_calendar",
                success=True,
                result="会议已创建",
            )
        ],
    )

    agent(state)

    system_content = captured["messages"][0].content

    # 全部完成时应走总结提示词，不再包含原始任务原文。
    assert "创建会议" not in system_content


# ============================================================
# 3. resume 状态构建 + confirm 恢复（使用 main 的辅助函数）
# ============================================================


def _resume_task(**overrides) -> HITLTask:
    plan = _plan(IntentEnum.CREATE_CALENDAR, IntentEnum.SEND_EMAIL)
    resume_state = {
        "session_id": "sess_resume",
        "user_input": "创建会议并发邮件",
        "current_date": "2026-08-28 10:00",
        "current_task_index": 1,
        "task_record_ids": ["rec_0"],
        "routing_plan": plan.model_dump(mode="json"),
        "task_results": [
            TaskExecutionResult(
                task_index=0,
                task_type=IntentEnum.CREATE_CALENDAR.value,
                tool_name="create_calendar",
                success=True,
                result="会议已创建",
            ).model_dump(mode="json")
        ],
    }
    base = {
        "task_id": "hitl_resume_001",
        "record_id": "rec_email",
        "tool_name": "send_email",
        "sender_account": "default",
        "sender_email": "sender@example.com",
        "receiver": "leader@example.com",
        "subject": "通知",
        "content": "内容",
        "preview": "内容",
        "created_at": "2026-08-28 10:00:00+00:00",
        "session_id": "sess_resume",
        "resume_state": resume_state,
    }
    base.update(overrides)
    return HITLTask(**base)


def test_build_hitl_resume_state_injects_email_result():
    from main import _build_hitl_resume_state

    task = _resume_task()

    state = _build_hitl_resume_state(task)

    assert state is not None
    assert state.is_resume is True
    assert state.session_id == "sess_resume"
    assert state.current_task_index == 2
    assert len(state.task_results) == 2

    email_result = state.task_results[-1]
    assert email_result.tool_name == "send_email"
    assert email_result.success is True
    assert email_result.task_index == 1


def test_build_hitl_resume_state_without_context_returns_none():
    from main import _build_hitl_resume_state

    task = _resume_task(resume_state=None)

    assert _build_hitl_resume_state(task) is None


def test_confirm_resumes_remaining_tasks(monkeypatch):
    from main import HITLConfirmRequest, confirm_hitl_task

    task = _resume_task()

    monkeypatch.setattr("main.hitl_manager.get_task", Mock(return_value=task))
    delete_mock = Mock()
    monkeypatch.setattr("main.hitl_manager.delete_task", delete_mock)

    gateway = Mock()
    gateway.send_email.return_value = {"success": True}
    monkeypatch.setattr("main.EmailClientGateway", Mock(return_value=gateway))

    manager = Mock()
    manager.mark_as_completed.return_value = {"success": True}
    monkeypatch.setattr("main.TaskManager", Mock(return_value=manager))

    # 历史 / Snapshot 写入使用 Mock，避免真实 Redis
    monkeypatch.setattr("main.get_chat_history", Mock(return_value=Mock()))
    monkeypatch.setattr("main.update_memory_snapshot", Mock())

    captured: dict = {}

    def _fake_resume(state):
        captured["state"] = state
        return Mock(
            final_response="全部任务完成",
            task_results=[
                TaskExecutionResult(
                    task_index=1,
                    task_type=IntentEnum.SEND_EMAIL.value,
                    tool_name="send_email",
                    success=True,
                    result="邮件发送成功",
                )
            ],
            token_usage=TokenUsage(input=1, output=2, total=3),
        )

    monkeypatch.setattr("main.resume_graph", _fake_resume)

    resp = confirm_hitl_task(
        HITLConfirmRequest(task_id=task.task_id, user_action="approved")
    )

    assert resp["status"] == "COMPLETED"
    assert resp["message"] == "全部任务完成"

    # 恢复执行使用的 State 必须携带原始计划与已完成任务
    assert captured["state"].is_resume is True
    assert captured["state"].current_task_index == 2
    assert captured["state"].task_results[-1].tool_name == "send_email"

    # 邮件已发送后删除待确认任务，防止重复确认重复发信
    delete_mock.assert_called_once_with(task.task_id)
    gateway.send_email.assert_called_once()


def test_confirm_without_resume_context_only_sends_email(monkeypatch):
    from main import HITLConfirmRequest, confirm_hitl_task

    task = _resume_task(resume_state=None)

    monkeypatch.setattr("main.hitl_manager.get_task", Mock(return_value=task))
    monkeypatch.setattr("main.hitl_manager.delete_task", Mock())

    gateway = Mock()
    gateway.send_email.return_value = {"success": True}
    monkeypatch.setattr("main.EmailClientGateway", Mock(return_value=gateway))

    manager = Mock()
    manager.mark_as_completed.return_value = {"success": True}
    monkeypatch.setattr("main.TaskManager", Mock(return_value=manager))

    monkeypatch.setattr("main.get_chat_history", Mock(return_value=Mock()))
    monkeypatch.setattr("main.update_memory_snapshot", Mock())

    resume_mock = Mock()
    monkeypatch.setattr("main.resume_graph", resume_mock)

    resp = confirm_hitl_task(
        HITLConfirmRequest(task_id=task.task_id, user_action="approved")
    )

    assert resp["status"] == "COMPLETED"
    resume_mock.assert_not_called()


def test_confirm_repeat_after_cleared_returns_404(monkeypatch):
    from main import HITLConfirmRequest, confirm_hitl_task

    # 任务已被删除 / 过期
    monkeypatch.setattr("main.hitl_manager.get_task", Mock(return_value=None))

    with pytest.raises(HTTPException) as exc_info:
        confirm_hitl_task(
            HITLConfirmRequest(task_id="hitl_gone", user_action="approved")
        )

    assert exc_info.value.status_code == 404


def test_confirm_email_failure_does_not_resume(monkeypatch):
    from main import HITLConfirmRequest, confirm_hitl_task

    task = _resume_task()

    monkeypatch.setattr("main.hitl_manager.get_task", Mock(return_value=task))
    delete_mock = Mock()
    monkeypatch.setattr("main.hitl_manager.delete_task", delete_mock)

    gateway = Mock()
    gateway.send_email.return_value = {"success": False, "error": "SMTP 异常"}
    monkeypatch.setattr("main.EmailClientGateway", Mock(return_value=gateway))

    manager = Mock()
    manager.mark_as_cancelled.return_value = {"success": True}
    monkeypatch.setattr("main.TaskManager", Mock(return_value=manager))

    resume_mock = Mock()
    monkeypatch.setattr("main.resume_graph", resume_mock)

    resp = confirm_hitl_task(
        HITLConfirmRequest(task_id=task.task_id, user_action="approved")
    )

    assert resp["status"] == "FAILED"
    # 发送失败不恢复、不删除任务（允许用户重试确认）
    resume_mock.assert_not_called()
    delete_mock.assert_not_called()


def test_confirm_resume_failure_reports_partial(monkeypatch):
    from main import HITLConfirmRequest, confirm_hitl_task

    task = _resume_task()

    monkeypatch.setattr("main.hitl_manager.get_task", Mock(return_value=task))
    monkeypatch.setattr("main.hitl_manager.delete_task", Mock())

    gateway = Mock()
    gateway.send_email.return_value = {"success": True}
    monkeypatch.setattr("main.EmailClientGateway", Mock(return_value=gateway))

    manager = Mock()
    manager.mark_as_completed.return_value = {"success": True}
    monkeypatch.setattr("main.TaskManager", Mock(return_value=manager))

    monkeypatch.setattr("main.get_chat_history", Mock(return_value=Mock()))
    monkeypatch.setattr("main.update_memory_snapshot", Mock())

    monkeypatch.setattr(
        "main.resume_graph",
        Mock(side_effect=RuntimeError("恢复执行失败")),
    )

    resp = confirm_hitl_task(
        HITLConfirmRequest(task_id=task.task_id, user_action="approved")
    )

    # 邮件已成功但恢复失败 → 不得宣称全部完成
    assert resp["status"] == "PARTIAL"


# ============================================================
# 4. HITL 挂起时保存恢复上下文
# ============================================================


def test_hitl_check_saves_resume_context(monkeypatch):
    manager = Mock()
    manager.create_task.return_value = {
        "success": True,
        "record_id": "rec_hitl_002",
    }
    manager.mark_as_waiting_confirm.return_value = {"success": True}
    monkeypatch.setattr("core.graph.TaskManager", Mock(return_value=manager))

    gateway = Mock()
    gateway.resolve_receiver.return_value = "leader@example.com"
    monkeypatch.setattr(
        "tools.email_client.EmailClientGateway", Mock(return_value=gateway)
    )

    fake_task = Mock(
        task_id="hitl_save_001",
        sender_email="sender@example.com",
        receiver="leader@example.com",
        subject="通知",
        preview="邮件预览",
    )
    create_email = Mock(return_value=fake_task)
    monkeypatch.setattr(
        "core.graph.hitl_manager",
        Mock(create_email_task=create_email),
    )

    plan = _plan(IntentEnum.SEND_EMAIL, IntentEnum.CREATE_CALENDAR)

    state = OmniPlannerState(
        user_input="发邮件并创建会议",
        current_date="2026-08-28 10:00",
        session_id="sess_save",
        routing_plan=plan,
        current_task_index=0,
        messages=[_email_tool_call()],
    )

    result = hitl_check_node(state)

    assert result["hitl_required"] is True

    kwargs = create_email.call_args.kwargs
    assert kwargs["session_id"] == "sess_save"

    resume_state = kwargs["resume_state"]
    assert resume_state["session_id"] == "sess_save"
    assert resume_state["current_task_index"] == 0
    assert resume_state["routing_plan"]["tasks"][0]["task_type"] == (
        IntentEnum.SEND_EMAIL.value
    )
    assert resume_state["task_results"] == []


# ============================================================
# 5. Graph 端到端恢复：确认后继续执行剩余任务
# ============================================================


def test_graph_resume_continues_remaining_tasks(monkeypatch):
    manager = Mock()
    manager.create_task.return_value = {
        "success": True,
        "record_id": "rec_resume_graph",
    }
    manager.mark_as_in_progress.return_value = {"success": True}
    manager.mark_as_completed.return_value = {"success": True}
    monkeypatch.setattr("core.graph.TaskManager", Mock(return_value=manager))

    plan = _plan(IntentEnum.CREATE_CALENDAR, IntentEnum.SEND_EMAIL)

    from langchain_core.tools import tool

    @tool
    def mock_tool() -> str:
        """测试用工具。"""
        return "[工具执行成功] 测试成功"

    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "mock_tool",
                    "args": {},
                    "id": "call_resume_001",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="全部任务完成"),
    ]

    graph = build_graph(tools=[mock_tool], model=model)

    # 模拟：任务 0 已完成，挂起在任务 1（邮件），确认后恢复
    resume_state = OmniPlannerState(
        user_input="创建会议并发邮件",
        current_date="2026-08-28 10:00",
        session_id="sess_graph",
        routing_plan=plan,
        current_task_index=1,
        task_results=[
            TaskExecutionResult(
                task_index=0,
                task_type=IntentEnum.CREATE_CALENDAR.value,
                tool_name="create_calendar",
                success=True,
                result="会议已创建",
            ),
            TaskExecutionResult(
                task_index=1,
                task_type=IntentEnum.SEND_EMAIL.value,
                tool_name="send_email",
                success=True,
                result="邮件发送成功",
            ),
        ],
        is_resume=True,
    )

    result = graph.invoke(resume_state)
    state = OmniPlannerState.model_validate(result)

    # 剩余任务（索引 1）继续执行完成，索引推进到 2
    assert state.current_task_index == 2
    assert len(state.task_results) == 3
    assert state.hitl_required is False


# ============================================================
# 6. 后端 #2：挂起轮次写入历史
# ============================================================


def _run_request(session_id: str = "sess_persist"):
    from main import AgentRunRequest

    return AgentRunRequest(session_id=session_id, instruction="发邮件给领导")


def test_suspend_persists_history_and_skips_snapshot(monkeypatch):
    from main import run_agent_endpoint

    history = Mock()
    history.messages = []
    monkeypatch.setattr("main.get_chat_history", Mock(return_value=history))
    monkeypatch.setattr("main.get_memory_snapshot", Mock(return_value=None))
    monkeypatch.setattr("main.is_session_limit_reached", Mock(return_value=False))
    monkeypatch.setattr("main.get_chat_history_for_llm", Mock(return_value=[]))
    monkeypatch.setattr(
        "main.get_session_memory_status",
        Mock(
            return_value={
                "long_term_memory_enabled": True,
                "current_turns": 0,
                "max_session_turns": 20,
                "session_limit_reached": False,
            }
        ),
    )

    suspend_result = Mock(
        hitl_required=True,
        hitl_task_id="hitl_persist_001",
        final_response="邮件待确认，请回复确认。",
        token_usage=TokenUsage(input=0, output=0, total=0),
        task_results=[],
        hitl_preview="预览",
        hitl_receiver="leader@example.com",
        hitl_subject="通知",
        hitl_sender_email="sender@example.com",
    )
    monkeypatch.setattr("main.run_agent", Mock(return_value=suspend_result))

    snapshot_mock = Mock()
    monkeypatch.setattr("main.update_memory_snapshot", snapshot_mock)

    resp = run_agent_endpoint(_run_request())

    assert resp.status == "SUSPENDED"

    # 挂起轮次：用户输入 + 挂起回复写入历史
    history.add_user_message.assert_called_once_with("发邮件给领导")
    history.add_ai_message.assert_called_once_with("邮件待确认，请回复确认。")

    # 挂起不代表完成，不更新 Snapshot
    snapshot_mock.assert_not_called()


# ============================================================
# 7. 后端 #3：Snapshot Token 计入本次请求
# ============================================================


def test_run_merges_snapshot_tokens(monkeypatch):
    from main import run_agent_endpoint

    history = Mock()
    history.messages = []
    monkeypatch.setattr("main.get_chat_history", Mock(return_value=history))
    monkeypatch.setattr("main.get_memory_snapshot", Mock(return_value=None))
    monkeypatch.setattr("main.is_session_limit_reached", Mock(return_value=False))
    monkeypatch.setattr("main.get_chat_history_for_llm", Mock(return_value=[]))
    monkeypatch.setattr(
        "main.get_session_memory_status",
        Mock(
            return_value={
                "long_term_memory_enabled": True,
                "current_turns": 1,
                "max_session_turns": 20,
                "session_limit_reached": False,
            }
        ),
    )

    completed_result = Mock(
        hitl_required=False,
        hitl_task_id=None,
        final_response="完成",
        token_usage=TokenUsage(input=10, output=20, total=30),
        task_results=[],
        hitl_preview=None,
        hitl_receiver=None,
        hitl_subject=None,
        hitl_sender_email=None,
    )
    monkeypatch.setattr("main.run_agent", Mock(return_value=completed_result))

    def _fake_update(session_id, new_messages, usage_callback=None):
        # 模拟 Snapshot 的 LLM 调用被独立回调统计到
        if usage_callback is not None:
            usage_callback.calls.append(TokenUsage(input=1, output=2, total=3))
        return None

    monkeypatch.setattr("main.update_memory_snapshot", _fake_update)

    resp = run_agent_endpoint(_run_request("sess_token"))

    assert resp.status == "COMPLETED"
    # Graph Token + Snapshot Token 合并
    assert resp.token_usage.input == 11
    assert resp.token_usage.output == 22
    assert resp.token_usage.total == 33


def test_merge_token_usage_no_calls_keeps_original():
    from main import _merge_token_usage

    result = Mock()
    result.token_usage = TokenUsage(input=5, output=7, total=12)

    _merge_token_usage(result, TokenUsageCallback())

    assert result.token_usage.total == 12
    assert result.token_usage.input == 5
    assert result.token_usage.output == 7
