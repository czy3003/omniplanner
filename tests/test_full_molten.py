"""Offline Full UI contracts. Every HTTP request is intercepted."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "frontend-full-molten.py"

_spec = importlib.util.spec_from_file_location("frontend_full_molten", APP)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
ApiClient, ApiError, Reply, Usage, Workspace = (
    _module.ApiClient,
    _module.ApiError,
    _module.Reply,
    _module.Usage,
    _module.Workspace,
)


def response(payload, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


@pytest.fixture
def wire(monkeypatch):
    calls = []
    replies = []
    pending = []
    history = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs.get("json")))
        if url.endswith("/capabilities"):
            return response({
                "tools": ["create_calendar", "send_email", "search_web"],
                "token_defaults": {},
            })
        if url.endswith("/sessions"):
            return response({
                "sessions": [
                    {"session_id": "existing", "message_count": 2, "turn_count": 1}
                ]
            })
        if url.endswith("/messages"):
            return response({"session_id": "existing", "messages": history})
        if url.endswith("/pending"):
            return response({"session_id": "existing", "tasks": pending})
        if method == "POST":
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return response(reply)
        raise AssertionError(url)

    monkeypatch.setattr(requests, "request", request)
    return calls, replies, pending, history


def app():
    at = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not at.exception
    return at


def send(at, text):
    at.text_area(key="draft").set_value(text)
    [b for b in at.button if b.label == "发送"][0].click().run()
    assert not at.exception


def test_workspace_snapshots_config_and_prevents_duplicate_enqueue():
    state = Workspace()
    state.enqueue("查规范")
    state.options.query_rewrite = True
    state.enqueue("重复提交")
    assert state.queued.request.token_config.query_rewrite is False
    assert len(state.messages) == 1


def test_confirmation_accumulates_real_usage_and_resuspends():
    state = Workspace(usage=Usage(input=10, output=2, total=12))
    state.apply(
        Reply(
            status="SUSPENDED",
            message="下一封",
            task_id="next",
            token_usage=Usage(input=3, output=1, total=4),
        ),
        1,
        confirmation=True,
    )
    assert state.usage.total == 16
    assert state.approvals[0].task_id == "next"
    state.apply(Reply(status="REJECTED", message="已拒绝"), 1, confirmation=True)
    assert state.status == "REJECTED"
    assert not state.approvals


def test_missing_usage_does_not_reuse_previous_request():
    state = Workspace(usage=Usage(input=1, output=1, total=2))
    state.apply(Reply(status="COMPLETED", output="新回复"), 1)
    assert state.usage is None


def test_timeouts_are_uncertain_and_never_automatically_retried(monkeypatch):
    call = Mock(side_effect=requests.Timeout())
    monkeypatch.setattr(requests, "request", call)
    with pytest.raises(ApiError) as caught:
        ApiClient("http://fake").run(Mock(model_dump=lambda **kw: {}))
    assert caught.value.uncertain
    call.assert_called_once()


def test_page_boots_all_switches_and_tools(wire):
    at = app()
    assert len(at.toggle) == 6
    assert any("发送邮件" in m.value for m in at.markdown)
    assert not [c for c in wire[0] if c[0] == "POST"]


def test_single_file_reruns_keep_typed_state_and_orb_avatar(wire):
    _, replies, _, _ = wire
    replies.extend([
        {
            "status": "COMPLETED",
            "output": "第一轮",
            "token_usage": {"input": 2, "output": 1, "total": 3},
        },
        {"status": "COMPLETED", "output": "第二轮"},
    ])
    at = app()
    send(at, "第一条请求")
    at.toggle(key="motion_enabled").set_value(False).run()
    send(at, "第二条请求")
    assert not at.exception
    assert len(at.session_state.workspace.messages) == 4
    assistants = [message for message in at.chat_message if message.name == "assistant"]
    assert all(
        message.avatar.startswith("data:image/svg+xml;base64,")
        for message in assistants
    )
    assert not (APP.parent / "full_ui.py").exists()


def test_example_fills_input_without_sending(wire):
    at = app()
    [b for b in at.button if b.label == "读取126邮箱"][0].click().run()
    assert "126" in at.text_area(key="draft").value
    assert not [c for c in wire[0] if c[0] == "POST"]


def test_send_payload_and_rerun_no_duplicate(wire):
    calls, replies, _, _ = wire
    replies.append({
        "status": "COMPLETED",
        "output": "本轮完成",
        "token_usage": {"input": 4, "output": 2, "total": 6},
    })
    at = app()
    at.toggle(key="option_query_rewrite").set_value(True).run()
    send(at, "当前用户请求")
    at.run()
    posts = [c for c in calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][2]["instruction"] == "当前用户请求"
    assert posts[0][2]["token_config"]["query_rewrite"] is True
    assert at.session_state.workspace.usage.total == 6
    assert len(at.session_state.workspace.messages) == 2


def test_timeout_preserves_message_and_blocks_unsafe_resubmit(wire):
    _, replies, _, _ = wire
    replies.append(requests.Timeout())
    at = app()
    send(at, "创建日程")
    assert at.session_state.workspace.status == "UNKNOWN"
    assert at.session_state.workspace.messages[0].content == "创建日程"
    assert [b for b in at.button if b.label == "发送"][0].disabled
    [b for b in at.button if b.label == "刷新会话与审批"][0].click().run()
    assert at.session_state.workspace.status == "UNKNOWN"


def test_history_switch_and_pending_approval_restore(wire):
    _, _, pending, history = wire
    history.extend([
        {"role": "user", "content": "发邮件"},
        {"role": "assistant", "content": "等待确认"},
    ])
    pending.append({
        "task_id": "hitl_restore",
        "subject": "恢复邮件",
        "preview": "正文",
    })
    at = app()
    at.button(key="session_existing").click().run()
    assert not at.exception
    state = at.session_state.workspace
    assert state.session_id == "existing"
    assert state.status == "SUSPENDED"
    assert state.approvals[0].task_id == "hitl_restore"
    assert at.button(key="approve_hitl_restore")


def test_approval_uses_real_endpoint_and_updates_tokens(wire):
    calls, replies, pending, history = wire
    history.extend([
        {"role": "user", "content": "发邮件"},
        {"role": "assistant", "content": "待审批"},
    ])
    pending.append({"task_id": "hitl_test", "preview": "正文"})
    at = app()
    at.button(key="session_existing").click().run()
    pending.clear()
    replies.append({
        "status": "COMPLETED",
        "message": "已发送",
        "token_usage": {"input": 5, "output": 2, "total": 7},
    })
    at.button(key="approve_hitl_test").click().run()
    assert not at.exception
    assert calls[-2][2] == {
        "task_id": "hitl_test",
        "session_id": "existing",
        "user_action": "approved",
    }
    assert at.session_state.workspace.usage.total == 7
    assert not at.session_state.workspace.approvals


def test_migration_is_explicit_and_new_session_has_no_history(wire):
    calls, replies, _, _ = wire
    at = app()
    old_sid = at.session_state.workspace.session_id
    [b for b in at.button if b.label == "新建会话"][0].click().run()
    assert at.session_state.workspace.session_id != old_sid
    assert not at.session_state.workspace.messages
    assert not [c for c in calls if c[0] == "POST"]
    replies.append({
        "status": "COMPLETED",
        "message": "迁移完成",
        "target_memory_snapshot_exists": True,
    })
    at.text_input(key="migration_source").set_value("source").run()
    [b for b in at.button if b.label == "迁移到当前会话"][0].click().run()
    assert not at.exception
    assert [c for c in calls if c[0] == "POST"][-1][1].endswith(
        "/api/v1/session/migrate"
    )
