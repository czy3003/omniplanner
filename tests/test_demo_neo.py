"""Offline UI regression for the Neo Demo. No real HTTP, LLM, email or Feishu."""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "frontend-demo-neo.py"


@pytest.fixture(autouse=True)
def block_external_requests(monkeypatch):
    # These existing cases exercise the explicitly enabled, trusted local mode.
    monkeypatch.setenv("OMNIPLANNER_DEMO_PUBLIC", "false")
    monkeypatch.setenv("OMNIPLANNER_DEMO_MODE", "sandbox")
    monkeypatch.setenv("OMNIPLANNER_DEMO_LIVE_API_URL", "http://demo.invalid:8001")

    def blocked(*args, **kwargs):
        raise AssertionError("Real network access is forbidden in Demo UI tests")

    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)


def app():
    result = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not result.exception
    return result


def send(at, instruction):
    at.text_area(key="chat_input").set_value(instruction).run()
    at.button(key="send_btn").click().run()
    assert not at.exception


def response(data=None, *, status=200, raw=None):
    result = requests.Response()
    result.status_code = status
    result._content = (raw if raw is not None else json.dumps(data)).encode("utf-8")
    result.encoding = "utf-8"
    return result


def live_app(monkeypatch, replies):
    calls = []
    queue = list(replies)
    monkeypatch.setattr(
        requests, "get", lambda *args, **kwargs: response({"status": "ok"})
    )

    def fake_post(url, *, json, timeout):
        calls.append((url, deepcopy(json)))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, requests.Response) else response(reply)

    monkeypatch.setattr(requests, "post", fake_post)
    at = app()
    at.radio(key="mode_selector").set_value("live").run()
    assert not at.exception
    at.text_input(key="live_deepseek_key").set_value("test-only-key").run()
    at.button(key="save_live_config").click().run()
    assert not at.exception
    return at, calls


def test_business_definitions_match_original():
    old = ast.parse((ROOT / "frontend-demo.py").read_text(encoding="utf-8"))
    new = ast.parse(APP.read_text(encoding="utf-8"))
    definitions = (ast.FunctionDef, ast.ClassDef)
    a = {node.name: node for node in old.body if isinstance(node, definitions)}
    b = {node.name: node for node in new.body if isinstance(node, definitions)}
    presentation = {
        "main",
        "hitl_dialog",
        "_badge",
        "_section_title",
        "_section_desc",
        "_flow_node",
        "_flow_arrow",
    }
    protected = [
        name
        for name in a
        if not name.startswith("render_") and name not in presentation
    ]
    assert len(protected) == 27
    for name in protected:
        candidate = deepcopy(b[name])
        if name in {"_post", "api_health_check"}:
            # The only authorized business-body additions are fail-closed
            # public-deployment gates, exercised independently in public tests.
            gate = candidate.body.pop(1 if name == "api_health_check" else 0)
            assert isinstance(gate, ast.If)
            assert isinstance(gate.test, ast.Name)
            assert gate.test.id == "PUBLIC_DEMO"
        assert ast.dump(a[name], include_attributes=False) == ast.dump(
            candidate, include_attributes=False
        ), name


@pytest.mark.parametrize("index", range(9))
def test_examples_only_fill_input(index):
    at = app()
    at.button(key=f"try_{index}").click().run()
    assert not at.exception
    assert at.text_area(key="chat_input").value
    assert at.session_state.messages == []
    assert at.session_state.integrations == []


@pytest.mark.parametrize(
    ("instruction", "expected_types"),
    [
        ("今天心情不错", set()),
        ("查询报销规范", {"knowledge_search"}),
        ("查看最近的邮件", {"read_email"}),
        ("查询 Wikipedia 中关于 LangGraph 的介绍", {"wikipedia_lookup"}),
        ("搜索最近关于 AI Agent 的相关信息", {"web_search"}),
        ("创建一个明天下午3点的项目会议", {"create_calendar"}),
        ("搜索 AI Agent 最新信息并记录到飞书任务", {"web_search", "task_log"}),
    ],
)
def test_sandbox_send_and_tool_routes(instruction, expected_types):
    at = app()
    send(at, instruction)
    assert at.text_area(key="chat_input").value == ""
    assert len(at.session_state.messages) == 2
    assert at.session_state.agent_state == "TASK COMPLETED"
    assert {
        item["任务类型"] for item in at.session_state.integrations
    } == expected_types
    assert at.session_state.token_source == "sandbox"


@pytest.mark.parametrize(
    ("button", "expected_status"),
    [("hitl_approve", "COMPLETED"), ("hitl_reject", "REJECTED")],
)
def test_sandbox_hitl_with_calendar(button, expected_status):
    at = app()
    send(at, "创建明天下午3点的项目会议，并发送邮件通知 example@123.com")
    assert at.session_state.hitl_task_id
    assert at.session_state.hitl_receiver == "example@123.com"
    assert at.session_state.agent_state == "HITL APPROVAL REQUIRED"
    assert any("Sandbox 模拟操作：" in item.value for item in at.markdown)
    at.button(key=button).click().run()
    assert not at.exception
    assert at.session_state.hitl_task_id is None
    records = at.session_state.integrations
    assert (
        next(r for r in records if r["任务类型"] == "send_email")["状态"]
        == expected_status
    )
    assert (
        next(r for r in records if r["任务类型"] == "create_calendar")["状态"]
        == "COMPLETED"
    )


def test_token_switches_change_simulated_rag_path():
    at = app()
    at.button(key="opt_all_off").click().run()
    assert not any(at.session_state.token_opts.values())
    assert all(not toggle.value for toggle in at.toggle)
    send(at, "查询报销规范")
    assert "RAW CONTEXT" in at.session_state.trace
    assert "QUERY REWRITE" not in at.session_state.trace
    at.toggle(key="opt_query_rewrite").set_value(True).run()
    send(at, "查询报销规范")
    assert "QUERY REWRITE" in at.session_state.trace
    assert "CONTEXT COMPRESSION" not in at.session_state.trace
    at.button(key="opt_all_on").click().run()
    assert all(at.session_state.token_opts.values())
    send(at, "查询报销规范")
    assert "CONTEXT COMPRESSION" in at.session_state.trace
    assert at.session_state.opt_data["rag_context"] == {"retrieved": 3, "compressed": 2}


def test_session_new_open_and_delete():
    at = app()
    send(at, "查询报销规范")
    old_sid = at.session_state.session_id
    old_messages = deepcopy(at.session_state.messages)
    at.button(key="new_session_btn").click().run()
    assert not at.exception
    assert at.session_state.session_id != old_sid
    assert at.session_state.messages == []
    at.button(key=f"open_{old_sid}").click().run()
    assert not at.exception
    assert at.session_state.session_id == old_sid
    assert at.session_state.messages == old_messages
    at.button(key=f"del_{old_sid}").click().run()
    assert not at.exception
    assert at.session_state.messages == []
    assert all(item["id"] != old_sid for item in at.session_state.session_history)


def test_mode_switch_resets_runtime_and_live_has_no_token_widgets(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response({"ok": True}))
    at = app()
    send(at, "查询报销规范")
    at.radio(key="mode_selector").set_value("live").run()
    assert not at.exception
    assert at.session_state.mode == "live"
    assert at.session_state.messages == []
    assert not at.toggle
    assert not any(button.key.startswith("try_") for button in at.button)
    at.radio(key="mode_selector").set_value("sandbox").run()
    assert not at.exception
    assert len(at.toggle) == 5


@pytest.mark.parametrize("outcome", ["COMPLETED", "REJECTED", "FAILED"])
def test_live_payload_and_tool_history_after_approval(monkeypatch, outcome):
    first = {
        "status": "SUSPENDED",
        "output": "等待确认",
        "task_id": "fake-task",
        "preview": "测试正文",
        "receiver": "example@123.com",
        "subject": "测试主题",
        "token_usage": {"input": 10, "output": 5, "total": 15},
        "tool_calls": [
            {
                "id": "call-1",
                "name": "send_email",
                "args": {"receiver": "example@123.com", "subject": "测试主题"},
                "result": "[SUSPENDED]",
            }
        ],
    }
    at, calls = live_app(
        monkeypatch,
        [
            first,
            {"status": outcome, "message": "fake outcome"},
            {"status": "COMPLETED", "output": "后续回答", "tool_calls": []},
        ],
    )
    send(at, "发送测试邮件")
    assert calls[0][0] == "http://demo.invalid:8001/agent/run"
    assert set(calls[0][1]) == {"session_id", "instruction", "messages", "config"}
    assert calls[0][1]["messages"] == []
    assert calls[0][1]["config"]["llm"]["api_key"] == "test-only-key"
    password_input = at.text_input(key="live_deepseek_key").proto
    assert password_input.type == password_input.PASSWORD
    assert at.session_state.hitl_preview == "测试正文"
    assert any("此操作将真实发送邮件。" in item.value for item in at.markdown)
    at.button(
        key="hitl_reject" if outcome == "REJECTED" else "hitl_approve"
    ).click().run()
    assert not at.exception
    assert calls[1][0].endswith("/email/send-confirm")
    assert set(calls[1][1]) == {"task_id", "user_action", "config"}
    assert calls[1][1]["user_action"] == (
        "rejected" if outcome == "REJECTED" else "approved"
    )
    send(at, "刚才邮件的结果是什么？")
    history = calls[2][1]["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert history[1]["tool_calls"][0]["id"] == "call-1"
    assert history[2]["tool_call_id"] == "call-1"
    expected = {
        "COMPLETED": "[HITL_CONFIRMED]",
        "REJECTED": "[HITL_REJECTED]",
        "FAILED": "[HITL_FAILED]",
    }[outcome]
    assert expected in history[2]["content"]
    assert "[SUSPENDED]" not in history[2]["content"]
    assert all(m.get("content") != "刚才邮件的结果是什么？" for m in history)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (requests.ConnectionError("fake offline"), "BACKEND OFFLINE"),
        (requests.Timeout("fake timeout"), "REQUEST TIMEOUT"),
        (response({"detail": "fake bad request"}, status=422), "422"),
        (response({"detail": "fake server error"}, status=500), "500"),
        (response(raw="not JSON"), "无效 JSON"),
        ({"status": "FAILED", "output": "fake legacy error"}, "fake legacy error"),
        (
            {
                "status": "FAILED",
                "output": "error",
                "diagnosis": {
                    "error_category": "CONFIGURATION_ERROR",
                    "error_stage": "llm_init",
                    "error_message": "fake diagnosis",
                    "suggestions": ["检查测试配置"],
                },
            },
            "fake diagnosis",
        ),
    ],
)
def test_live_errors_render_without_mock_fallback(monkeypatch, reply, message):
    at, calls = live_app(monkeypatch, [reply])
    send(at, "测试失败状态")
    assert at.session_state.agent_state == "FAILED"
    assert message in at.session_state.messages[-1]["content"]
    assert len(calls) == 1
    assert at.session_state.integrations == []


def test_live_missing_config_preserves_backend_validation(monkeypatch):
    at, calls = live_app(
        monkeypatch, [{"status": "FAILED", "output": "fake missing configuration"}]
    )
    at.session_state.live_config = None
    send(at, "你好")
    assert calls[0][1]["config"]["llm"]["api_key"] == ""
    assert at.session_state.agent_state == "FAILED"
    assert "fake missing configuration" in at.session_state.messages[-1]["content"]


def test_long_conversation_keeps_all_messages():
    at = app()
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"long-message-{i}"}
        for i in range(60)
    ]
    at.session_state.messages = messages
    at.run()
    assert not at.exception
    assert len(at.chat_message) == 60
    assert at.session_state.messages == messages
