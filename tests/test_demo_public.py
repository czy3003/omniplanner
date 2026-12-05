"""Public Neo deployment exercises no real backend or credentials."""

from pathlib import Path
from runpy import run_path

import pytest
import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "frontend-demo-neo.py"
CLOUD_APP = ROOT / "streamlit-demo/app.py"


@pytest.fixture(autouse=True)
def public_environment(monkeypatch):
    monkeypatch.delenv("OMNIPLANNER_DEMO_PUBLIC", raising=False)
    monkeypatch.setenv("OMNIPLANNER_DEMO_MODE", "live")
    monkeypatch.setenv("OMNIPLANNER_DEMO_LIVE_API_URL", "http://demo.invalid:8001")

    def blocked(*args, **kwargs):
        raise AssertionError("Public Demo must not make backend HTTP requests")

    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)


def test_public_default_runs_sandbox_without_backend():
    at = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not at.exception
    assert at.session_state.mode == "sandbox"
    assert len(at.toggle) == 5
    at.text_area(key="chat_input").set_value("查询报销规范").run()
    at.button(key="send_btn").click().run()
    assert not at.exception
    assert at.session_state.token_source == "sandbox"
    assert at.session_state.agent_state == "TASK COMPLETED"


def test_public_live_is_visible_unavailable_and_has_no_credentials():
    at = AppTest.from_file(str(APP), default_timeout=15).run()
    at.radio(key="mode_selector").set_value("live").run()
    assert not at.exception
    assert at.session_state.mode == "live"
    assert at.info and "暂未部署 Live API" in at.info[0].value
    assert not at.text_input
    assert not at.get("form")
    assert at.text_area(key="chat_input").disabled
    assert at.button(key="send_btn").disabled
    assert at.session_state.live_config is None
    at.radio(key="mode_selector").set_value("sandbox").run()
    assert not at.exception
    assert not at.button(key="send_btn").disabled
    assert len(at.toggle) == 5


def test_public_mode_rejects_direct_api_calls_without_http():
    module = run_path(str(APP), run_name="test_public_demo")
    assert module["PUBLIC_DEMO"]
    assert module["api_health_check"]() is False
    with pytest.raises(module["ApiError"], match="暂未部署") as error:
        module["api_run_agent"]("public-test", "hello", [], {})
    assert error.value.error_type == "LIVE_NOT_DEPLOYED"
    with pytest.raises(module["ApiError"], match="暂未部署"):
        module["api_confirm_hitl"]("public-task", "approved", {})


def test_forged_live_state_cannot_retain_credentials_or_send():
    at = AppTest.from_file(str(APP), default_timeout=15)
    at.session_state.mode = "live"
    at.session_state.live_config = {"DEEPSEEK_API_KEY": "not-a-real-credential"}
    at.session_state.live_deepseek_key = "not-a-real-credential"
    at.run()
    assert not at.exception
    assert at.session_state.live_config is None
    assert "live_deepseek_key" not in at.session_state
    assert at.button(key="send_btn").disabled
    assert not at.text_input


def test_cloud_entrypoint_forces_public_mode_even_with_local_flag(monkeypatch):
    monkeypatch.setenv("OMNIPLANNER_DEMO_PUBLIC", "false")
    at = AppTest.from_file(str(CLOUD_APP), default_timeout=15).run()
    assert not at.exception
    assert at.session_state.mode == "sandbox"
    at.radio(key="mode_selector").set_value("live").run()
    assert not at.exception
    assert at.button(key="send_btn").disabled
    assert not at.text_input


def test_public_sandbox_approval_still_completes_mock_task():
    at = AppTest.from_file(str(CLOUD_APP), default_timeout=15).run()
    at.text_area(key="chat_input").set_value(
        "创建明天下午3点会议，并发送邮件通知 friend@example.com"
    ).run()
    at.button(key="send_btn").click().run()
    assert not at.exception
    assert at.session_state.hitl_task_id
    at.button(key="hitl_approve").click().run()
    assert not at.exception
    assert at.session_state.hitl_task_id is None
    assert all(row["状态"] == "COMPLETED" for row in at.session_state.integrations)
