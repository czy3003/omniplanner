"""
tests/test_graph.py

OmniPlanner StateGraph 工作流测试（合并自旧 test_graph.py / test_graph2.py）。

覆盖当前 core/graph.py 的核心契约：
1. extractor_node 生成 TaskRoutingPlan
2. route_after_extractor 三分支：chat / unsupported / agent
3. unsupported_node 兜底回复
4. create_agent_node 的 bind_tools 接线与消息返回
5. route_after_agent：有 tool_call → tool，无 → END
6. hitl_check_node：send_email 高风险挂起 + route_after_hitl 分支
7. task_log_node：Tool 结果入账、索引推进、飞书日志生命周期
8. inspect_tool_result_node：成功/失败/无 ToolMessage 识别
9. route_after_tool：成功 → agent，失败 → recovery
10. recovery_node：首次恢复与重复恢复熔断
11. build_graph 端到端：Planner → Agent → HITL放行 → Tool → TaskLog → Agent → END

全部使用 Mock，不调用真实 DeepSeek / 飞书 / 邮箱 / Redis。
"""

from __future__ import annotations

from unittest.mock import Mock

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from core.extractor import (
    IntentEnum,
    TaskItem,
    TaskRoutingPlan,
)
from core.graph import (
    OmniPlannerState,
    TaskExecutionResult,
    build_graph,
    create_agent_node,
    extractor_node,
    hitl_check_node,
    inspect_tool_result_node,
    recovery_node,
    route_after_agent,
    route_after_extractor,
    route_after_hitl,
    route_after_tool,
    task_log_node,
    unsupported_node,
)


@tool
def mock_tool() -> str:
    """测试用工具。"""
    return "[工具执行成功] 测试成功"


def _single_task_plan(
    task_type: IntentEnum = IntentEnum.CREATE_CALENDAR,
    raw_segment: str = "创建测试会议",
) -> TaskRoutingPlan:
    return TaskRoutingPlan(
        has_task=True,
        tasks=[
            TaskItem(
                task_type=task_type,
                order=1,
                raw_segment=raw_segment,
            )
        ],
    )


# ============================================================
# 1. Extractor Node
# ============================================================


def test_extractor_node_generates_routing_plan(monkeypatch):
    """extractor_node 调用 Planner 并把计划写入 State。"""

    plan = _single_task_plan()

    planner = Mock(return_value=plan)
    monkeypatch.setattr("core.graph.build_task_routing_plan", planner)

    state = OmniPlannerState(
        user_input="创建测试会议",
        current_date="2026-08-28 10:00",
    )

    result = extractor_node(state)

    assert result["routing_plan"] == plan
    planner.assert_called_once_with(
        user_input="创建测试会议",
        current_date="2026-08-28 10:00",
    )


# ============================================================
# 2. Planner 条件路由
# ============================================================


def test_route_after_extractor_branches():
    """无计划 → chat；other 任务 → unsupported；可执行任务 → agent。"""

    assert route_after_extractor(OmniPlannerState(routing_plan=None)) == "chat"

    other_plan = _single_task_plan(
        task_type=IntentEnum.OTHER,
        raw_segment="帮我做一个PPT",
    )
    assert (
        route_after_extractor(OmniPlannerState(routing_plan=other_plan))
        == "unsupported"
    )

    assert (
        route_after_extractor(OmniPlannerState(routing_plan=_single_task_plan()))
        == "agent"
    )


# ============================================================
# 3. Unsupported Node
# ============================================================


def test_unsupported_node_replies_without_tools():
    """无对应工具的明确任务，回复中说明原因且不转交其他工具。"""

    plan = _single_task_plan(
        task_type=IntentEnum.OTHER,
        raw_segment="帮我做一个PPT",
    )

    result = unsupported_node(OmniPlannerState(routing_plan=plan))

    assert "帮我做一个PPT" in result["final_response"]
    assert "暂时无法直接完成" in result["final_response"]


# ============================================================
# 4. Agent Node
# ============================================================


def test_agent_node_generates_tool_call():
    """Agent Node 绑定工具后调用 LLM，并原样返回 AIMessage。"""

    ai_response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "mock_tool",
                "args": {},
                "id": "call_001",
                "type": "tool_call",
            }
        ],
    )

    model = Mock()
    bound_model = Mock()
    bound_model.invoke.return_value = ai_response
    model.bind_tools.return_value = bound_model

    agent = create_agent_node(tools=[mock_tool], model=model)

    result = agent(
        OmniPlannerState(
            user_input="创建会议",
            current_date="2026-08-28 10:00",
            routing_plan=_single_task_plan(),
        )
    )

    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)
    assert result["messages"][0].tool_calls[0]["name"] == "mock_tool"

    model.bind_tools.assert_called_once_with([mock_tool])
    bound_model.invoke.assert_called_once()


# ============================================================
# 5. Agent 条件路由
# ============================================================


def test_route_after_agent():
    """有 tool_call 进入工具链；普通回复直接结束。

    多任务续跑不走这里：Tool 完成后经 task_log/inspect 回流 agent，
    由 Agent 依据更新后的 current_task_index 自行决定下一步。
    """

    tool_state = OmniPlannerState(
        messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "mock_tool",
                        "args": {},
                        "id": "call_001",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    assert route_after_agent(tool_state) == "tool"

    final_state = OmniPlannerState(messages=[AIMessage(content="所有任务已完成")])
    assert route_after_agent(final_state) == "__end__"


# ============================================================
# 6. HITL 风险检查
# ============================================================


def test_hitl_check_suspends_email(monkeypatch):
    """send_email 工具调用被拦截：建日志、建 Redis 待确认任务并挂起。"""

    # 飞书任务日志
    manager = Mock()
    manager.create_task.return_value = {
        "success": True,
        "record_id": "rec_hitl_001",
    }
    manager.mark_as_waiting_confirm.return_value = {"success": True}
    monkeypatch.setattr(
        "core.graph.TaskManager",
        Mock(return_value=manager),
    )

    # receiver 语义解析
    gateway = Mock()
    gateway.resolve_receiver.return_value = "leader@example.com"
    monkeypatch.setattr(
        "tools.email_client.EmailClientGateway",
        Mock(return_value=gateway),
    )

    # Redis HITL 任务
    fake_task = Mock(
        task_id="hitl_test_001",
        sender_email="sender@example.com",
        receiver="leader@example.com",
        subject="通知",
        preview="邮件预览",
    )
    monkeypatch.setattr(
        "core.graph.hitl_manager",
        Mock(create_email_task=Mock(return_value=fake_task)),
    )

    state = OmniPlannerState(
        routing_plan=_single_task_plan(
            task_type=IntentEnum.SEND_EMAIL,
            raw_segment="发邮件给领导",
        ),
        messages=[
            AIMessage(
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
        ],
    )

    result = hitl_check_node(state)

    assert result["hitl_required"] is True
    assert result["hitl_task_id"] == "hitl_test_001"
    assert result["hitl_receiver"] == "leader@example.com"
    assert result["hitl_subject"] == "通知"
    assert result["task_record_ids"] == ["rec_hitl_001"]
    assert "hitl_test_001" in result["final_response"]

    # 条件边映射
    assert route_after_hitl(OmniPlannerState(hitl_required=True)) == "suspend"
    assert route_after_hitl(OmniPlannerState(hitl_required=False)) == "tool"


# ============================================================
# 7. Task Log Node
# ============================================================


def test_task_log_node_updates_task_state(monkeypatch):
    """成功 Tool 结果入账：索引推进、record_id 保存、日志走完成生命周期。"""

    manager = Mock()
    manager.create_task.return_value = {
        "success": True,
        "record_id": "rec_test_001",
    }
    manager.mark_as_in_progress.return_value = {"success": True}
    manager.mark_as_completed.return_value = {"success": True}
    monkeypatch.setattr(
        "core.graph.TaskManager",
        Mock(return_value=manager),
    )

    state = OmniPlannerState(
        routing_plan=_single_task_plan(raw_segment="创建测试会议"),
        current_task_index=0,
        messages=[
            ToolMessage(
                content="[工具执行成功] 测试成功",
                name="mock_tool",
                tool_call_id="call_001",
            )
        ],
    )

    result = task_log_node(state)

    assert result["current_task_index"] == 1
    assert result["task_record_ids"] == ["rec_test_001"]
    assert result["tool_failed"] is False
    assert result["task_log_failed"] is False

    task_result = result["task_results"][0]
    assert isinstance(task_result, TaskExecutionResult)
    assert task_result.success is True
    assert task_result.tool_name == "mock_tool"

    manager.create_task.assert_called_once_with(
        task_name="创建测试会议",
        task_type="create_calendar",
        tool_name="mock_tool",
    )
    manager.mark_as_in_progress.assert_called_once_with("rec_test_001")
    manager.mark_as_completed.assert_called_once_with("rec_test_001")


# ============================================================
# 8. Tool Result 检查
# ============================================================


def test_inspect_tool_result_node():
    """失败标记 → 失败；成功标记 → 成功；无 ToolMessage → 空更新。"""

    failure = inspect_tool_result_node(
        OmniPlannerState(
            messages=[
                ToolMessage(
                    content="[工具执行失败] 飞书权限不足",
                    name="create_calendar",
                    tool_call_id="call_001",
                )
            ]
        )
    )
    assert failure["tool_failed"] is True
    assert "飞书权限不足" in failure["error_message"]

    success = inspect_tool_result_node(
        OmniPlannerState(
            messages=[
                ToolMessage(
                    content="[工具执行成功] 查询完成",
                    name="query_knowledge_base",
                    tool_call_id="call_002",
                )
            ]
        )
    )
    assert success == {"tool_failed": False, "error_message": None}

    assert inspect_tool_result_node(OmniPlannerState()) == {}


# ============================================================
# 9. Tool 条件路由
# ============================================================


def test_route_after_tool():
    """Tool 成功回流 Agent 继续；失败进入 Recovery。"""

    assert route_after_tool(OmniPlannerState(tool_failed=False)) == "agent"
    assert (
        route_after_tool(
            OmniPlannerState(
                tool_failed=True,
                error_message="[工具执行失败] 测试失败",
            )
        )
        == "recovery"
    )


# ============================================================
# 10. Recovery Node
# ============================================================


def test_recovery_node_first_and_repeated():
    """首次恢复给出排查建议；再次失败熔断，避免无限循环。"""

    first = recovery_node(
        OmniPlannerState(
            error_message="[工具执行失败] 飞书权限不足",
            recovery_count=0,
        )
    )
    assert first["recovery_count"] == 1
    assert "飞书权限不足" in first["final_response"]
    assert "请检查" in first["final_response"]

    repeated = recovery_node(
        OmniPlannerState(
            error_message="[工具执行失败] 飞书权限不足",
            recovery_count=1,
        )
    )
    assert repeated["recovery_count"] == 2
    assert "停止继续执行" in repeated["final_response"]


# ============================================================
# 11. 完整 Graph 端到端
# ============================================================


def test_graph_invoke_completes_task(monkeypatch):
    """完整链路：Planner → Agent(工具调用) → HITL放行 → Tool
    → TaskLog → Inspect → Agent(最终回复) → END。"""

    plan = _single_task_plan(raw_segment="创建测试会议")
    monkeypatch.setattr(
        "core.graph.build_task_routing_plan",
        Mock(return_value=plan),
    )

    manager = Mock()
    manager.create_task.return_value = {
        "success": True,
        "record_id": "rec_graph_001",
    }
    manager.mark_as_in_progress.return_value = {"success": True}
    manager.mark_as_completed.return_value = {"success": True}
    monkeypatch.setattr(
        "core.graph.TaskManager",
        Mock(return_value=manager),
    )

    # 第一次调用产生 Tool Call，Tool 完成后第二次调用给出最终回复
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "mock_tool",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="会议已创建完成"),
    ]

    graph = build_graph(tools=[mock_tool], model=model)

    result = graph.invoke(
        OmniPlannerState(
            user_input="创建测试会议",
            current_date="2026-08-28 10:00",
        )
    )
    state = OmniPlannerState.model_validate(result)

    assert state.routing_plan == plan
    assert state.current_task_index == 1
    assert state.tool_failed is False
    assert state.hitl_required is False
    assert state.task_record_ids == ["rec_graph_001"]
    assert len(state.task_results) == 1
    assert state.task_results[0].success is True

    manager.create_task.assert_called_once()
    manager.mark_as_in_progress.assert_called_once_with("rec_graph_001")
    manager.mark_as_completed.assert_called_once_with("rec_graph_001")
