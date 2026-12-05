"""
tests/test_planner.py

TaskRoutingPlan / TaskItem 数据模型与序列化测试。

说明：
- run_agent 联通测试（旧 test 5/6）已删除：core/agent.py 重构后
  run_agent 直接委托 run_graph，旧测试 mock 的 core.agent.agent /
  build_task_routing_plan 已不存在，该行为由 test_graph.py 全链路用例覆盖。
- 纯 Pydantic 序列化 roundtrip（旧 test 7）已删除：model_dump 是
  Pydantic 自身功能，不需要重复测试。
"""

from core.extractor import (
    IntentEnum,
    TaskItem,
    TaskRoutingPlan,
)


def test_task_routing_plan_structure():
    """多任务 Plan：混合意图、排序、enum 值一致性。"""

    plan = TaskRoutingPlan(
        has_task=True,
        tasks=[
            TaskItem(
                task_type=IntentEnum.RAG_SEARCH,
                order=1,
                raw_segment="查报销规范",
                parameters={"search_query": "报销规范"},
            ),
            TaskItem(
                task_type=IntentEnum.CREATE_CALENDAR,
                order=2,
                raw_segment="创建飞书日历",
                parameters={
                    "title": "会议",
                    "start_time": "2026-08-14 15:00",
                },
            ),
            TaskItem(
                task_type=IntentEnum.SEND_EMAIL,
                order=3,
                raw_segment="发送邮件",
                parameters={"receiver": "test@example.com"},
            ),
        ],
    )

    assert plan.has_task is True
    assert [t.order for t in plan.tasks] == [1, 2, 3]
    assert [t.task_type.value for t in plan.tasks] == [
        "knowledge_search",
        "create_calendar",
        "send_email",
    ]


def test_plan_with_no_task():
    """无任务 Plan 的 has_task=False 边界。"""

    plan = TaskRoutingPlan(has_task=False, tasks=[])

    assert plan.has_task is False
    assert plan.tasks == []
