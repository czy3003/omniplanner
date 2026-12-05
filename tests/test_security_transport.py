"""SMTP ambiguity and untrusted-context regressions, fully offline."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from core.graph import (
    OmniPlannerState,
    TaskExecutionResult,
    create_agent_node,
    create_chat_node,
)
from core.hitl_manager import hitl_manager
from core.memory_snapshot import MemorySnapshot
from tools.email_client import EmailClientGateway


def test_smtp_data_timeout_is_not_automatically_retried(monkeypatch):
    smtp = Mock()
    smtp.sendmail.side_effect = TimeoutError("DATA reply lost")
    monkeypatch.setattr("tools.email_client.smtplib.SMTP_SSL", Mock(return_value=smtp))
    monkeypatch.setattr("utils.retry.time.sleep", lambda _: None)
    result = EmailClientGateway()._send_email_smtp(
        smtp_info={"use_ssl": True, "host": "smtp.example.com", "port": 465},
        from_email="owner@example.com",
        auth_password="synthetic",
        receiver="friend@example.com",
        message="synthetic message",
    )
    assert smtp.sendmail.call_count == 1
    assert result.get("delivery_unknown") is True


@pytest.mark.parametrize("node", ["chat", "agent", "summary"])
def test_snapshot_and_tool_data_are_not_system_instructions(node):
    poison = "UNTRUSTED_SECURITY_CANARY"
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(content="正常回复")
    state = OmniPlannerState(
        user_input="请总结", memory_snapshot=MemorySnapshot(summary=poison)
    )
    if node == "summary":
        state.task_results = [TaskExecutionResult(task_index=0, result=poison)]
    (create_chat_node(model) if node == "chat" else create_agent_node([], model))(state)
    messages = model.invoke.call_args.args[0]
    assert any(poison in str(message.content) for message in messages)
    assert all(
        poison not in str(message.content)
        for message in messages
        if isinstance(message, SystemMessage)
    )


def test_approval_preview_contains_the_entire_body():
    body = "正常正文。" * 100 + "正文最后的收款说明。"
    assert hitl_manager.build_preview(body) == body


def test_connection_failure_can_retry_before_data(monkeypatch):
    smtp = Mock()
    connect = Mock(side_effect=[ConnectionError("pre-DATA"), smtp])
    monkeypatch.setattr("tools.email_client.smtplib.SMTP_SSL", connect)
    monkeypatch.setattr("utils.retry.time.sleep", lambda _: None)
    result = EmailClientGateway()._send_email_smtp(
        smtp_info={"use_ssl": True, "host": "smtp.example.com", "port": 465},
        from_email="owner@example.com",
        auth_password="synthetic",
        receiver="friend@example.com",
        message="synthetic message",
    )
    assert result["success"] is True
    assert connect.call_count == 2 and smtp.sendmail.call_count == 1
