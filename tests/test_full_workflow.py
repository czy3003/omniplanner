"""Full 联调缺陷回归：全部假模型/假工具，不连接外部服务。"""

from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage

from core.extractor import IntentEnum, TaskItem, TaskRoutingPlan
from core.graph import OmniPlannerState, TokenUsage, create_agent_node
from core.hitl_manager import HITLTask


def plan(*kinds):
    return TaskRoutingPlan(
        has_task=True,
        tasks=[
            TaskItem(task_type=kind, order=i + 1, raw_segment=kind.value)
            for i, kind in enumerate(kinds)
        ],
    )


def test_current_request_reaches_agent_after_previous_history():
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(content="需要会议标题")
    state = OmniPlannerState(
        user_input="请创建今天下午的组会",
        chat_history=[
            HumanMessage(content="旧轮次查报销规范"),
            AIMessage(content="旧回答"),
        ],
        routing_plan=plan(IntentEnum.CREATE_CALENDAR),
    )
    create_agent_node([], model)(state)
    messages = model.invoke.call_args.args[0]
    humans = [m.content for m in messages if isinstance(m, HumanMessage)]
    assert humans[-1] == state.user_input


def test_parallel_calls_do_not_skip_task_accounting():
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {"id": "a", "name": "query_knowledge_base", "args": {"query": "规范"}},
            {"id": "b", "name": "create_calendar", "args": {"title": "会"}},
        ],
    )
    state = OmniPlannerState(
        user_input="查规范再建会",
        routing_plan=plan(
            IntentEnum.RAG_SEARCH,
            IntentEnum.CREATE_CALENDAR,
        ),
    )
    result = create_agent_node([], model)(state)
    assert len(result["messages"][0].tool_calls) == 1
    assert result["messages"][0].tool_calls[0]["name"] == "query_knowledge_base"


def test_agent_text_is_preserved_as_final_response():
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(content="本轮已创建日程")
    result = create_agent_node([], model)(OmniPlannerState(user_input="本轮请求"))
    assert result.get("final_response") == "本轮已创建日程"


def test_remaining_email_cannot_fake_an_approval_without_tool_call():
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = [
        AIMessage(content="检测到邮件发送操作，需要人工确认。"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "actual",
                    "name": "send_email",
                    "args": {
                        "receiver": "test@example.com",
                        "subject": "test",
                        "content": "test",
                    },
                }
            ],
        ),
    ]
    state = OmniPlannerState(
        user_input="发送测试邮件", routing_plan=plan(IntentEnum.SEND_EMAIL)
    )
    result = create_agent_node([], model)(state)
    assert result["messages"][0].tool_calls[0]["name"] == "send_email"
    assert model.invoke.call_count == 2


def email_task():
    return HITLTask(
        task_id="hitl_old",
        tool_name="send_email",
        sender_account="126",
        sender_email="sender@example.com",
        receiver="receiver@example.com",
        subject="test",
        content="body",
        preview="body",
        created_at="2026-12-01",
        session_id="full_test",
        resume_state={
            "user_input": "查规范并发送两封邮件",
            "current_task_index": 0,
            "routing_plan": plan(
                IntentEnum.SEND_EMAIL, IntentEnum.SEND_EMAIL
            ).model_dump(),
            "task_results": [
                {
                    "task_index": 0,
                    "task_type": "knowledge_search",
                    "tool_name": "query_knowledge_base",
                    "success": True,
                    "result": "餐补每日120元",
                }
            ],
        },
    )


def test_resume_preserves_retrieved_evidence():
    from main import _build_hitl_resume_state

    state = _build_hitl_resume_state(email_task())
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(content="下一封邮件")
    create_agent_node([], model)(state)
    assert "餐补每日120元" in "\n".join(
        str(m.content) for m in model.invoke.call_args.args[0]
    )


def test_confirm_can_suspend_again_and_includes_snapshot_usage(monkeypatch):
    import main

    task = email_task()
    monkeypatch.setattr(main.hitl_manager, "get_task", Mock(return_value=task))
    monkeypatch.setattr(main.hitl_manager, "delete_task", Mock())
    gateway = Mock()
    gateway.send_email.return_value = {"success": True}
    monkeypatch.setattr(main, "EmailClientGateway", Mock(return_value=gateway))
    monkeypatch.setattr(main, "TaskManager", Mock())
    monkeypatch.setattr(main, "get_chat_history", Mock(return_value=Mock()))
    monkeypatch.setattr(main, "update_memory_snapshot", Mock())
    resumed = OmniPlannerState(
        hitl_required=True,
        hitl_task_id="hitl_next",
        hitl_preview="next body",
        hitl_receiver="next@example.com",
        hitl_subject="next",
        hitl_sender_email="sender@example.com",
        final_response="还有一封邮件等待确认",
        token_usage=TokenUsage(input=2, output=3, total=5),
    )
    monkeypatch.setattr(main, "resume_graph", Mock(return_value=resumed))
    response = main.confirm_hitl_task(
        main.HITLConfirmRequest(task_id=task.task_id, user_action="approved")
    )
    assert response["status"] == "SUSPENDED"
    assert response["task_id"] == "hitl_next"
    assert response["preview"] == "next body"


def test_pending_api_filters_session_and_returns_full_preview(monkeypatch):
    import main

    task = email_task()
    other = task.model_copy(update={"task_id": "other", "session_id": "another"})
    client = Mock()
    client.scan_iter.return_value = ["one", "two"]
    client.get.side_effect = [task.model_dump_json(), other.model_dump_json()]
    client.ttl.return_value = 60
    monkeypatch.setattr(main.hitl_manager, "redis_client", client)
    monkeypatch.setattr(main, "get_chat_history", Mock())
    monkeypatch.setattr(main, "get_memory_snapshot", Mock(return_value=None))
    monkeypatch.setattr(
        main,
        "get_session_memory_status",
        Mock(
            return_value={
                "long_term_memory_enabled": True,
                "current_turns": 1,
                "max_session_turns": 100,
                "session_limit_reached": False,
            }
        ),
    )
    result = main.get_pending_tasks(task.session_id)
    assert len(result.tasks) == 1
    assert result.tasks[0].content == task.content
    assert result.tasks[0].expires_in == 60
    assert result.memory.memory_snapshot_exists is False


def test_http_confirmation_lock_prevents_concurrent_send(monkeypatch):
    import pytest
    from fastapi import HTTPException

    import main

    lock = Mock()
    lock.acquire.return_value = False
    monkeypatch.setattr(main.hitl_manager.redis_client, "lock", Mock(return_value=lock))
    confirm = Mock()
    monkeypatch.setattr(main, "confirm_hitl_task", confirm)
    with pytest.raises(HTTPException) as caught:
        main.confirm_hitl_endpoint(
            main.HITLConfirmRequest(task_id="same", user_action="approved")
        )
    assert caught.value.status_code == 409
    confirm.assert_not_called()


def test_snapshot_confirmation_usage_is_returned(monkeypatch):
    import main

    monkeypatch.setattr(main, "get_chat_history", Mock())

    def snapshot(**kwargs):
        kwargs["usage_callback"].calls.append(TokenUsage(input=7, output=2, total=9))

    monkeypatch.setattr(main, "update_memory_snapshot", snapshot)
    assert main._persist_hitl_turn(email_task(), "完成").total == 9


def test_rejection_returns_snapshot_usage_without_sending(monkeypatch):
    import main

    monkeypatch.setattr(main.hitl_manager, "get_task", Mock(return_value=email_task()))
    monkeypatch.setattr(main.hitl_manager, "delete_task", Mock())
    monkeypatch.setattr(
        main,
        "_persist_hitl_turn",
        Mock(return_value=TokenUsage(input=4, output=2, total=6)),
    )
    gateway = Mock(side_effect=AssertionError("拒绝不得创建邮件网关"))
    monkeypatch.setattr(main, "EmailClientGateway", gateway)
    response = main.confirm_hitl_task(
        main.HITLConfirmRequest(task_id="hitl_old", user_action="rejected")
    )
    assert response["status"] == "REJECTED"
    assert response["token_usage"]["total"] == 6
    gateway.assert_not_called()


def test_confirmation_checks_optional_session_ownership(monkeypatch):
    import pytest
    from fastapi import HTTPException

    import main

    monkeypatch.setattr(main.hitl_manager, "get_task", Mock(return_value=email_task()))
    gateway = Mock()
    monkeypatch.setattr(main, "EmailClientGateway", gateway)
    with pytest.raises(HTTPException) as caught:
        main.confirm_hitl_task(
            main.HITLConfirmRequest(
                task_id="hitl_old",
                session_id="another",
                user_action="approved",
            )
        )
    assert caught.value.status_code == 404
    gateway.assert_not_called()


def test_token_overrides_are_isolated_between_request_threads():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from core.token_config import override_token_config, token_optimization_config

    first_set, second_set, first_read = Event(), Event(), Event()

    def first():
        with override_token_config({"query_rewrite": True}):
            first_set.set()
            assert second_set.wait(3)
            value = token_optimization_config.query_rewrite
            first_read.set()
            return value

    def second():
        assert first_set.wait(3)
        with override_token_config({"query_rewrite": False}):
            second_set.set()
            assert first_read.wait(3)
            return token_optimization_config.query_rewrite

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(first), pool.submit(second)
        assert a.result() is True
        assert b.result() is False
