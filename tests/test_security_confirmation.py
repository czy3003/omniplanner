"""Approval receipt fault injection and legacy frontend API compatibility."""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException

import main
from core.graph import TokenUsage
from core.hitl_manager import hitl_manager
from evaluation.security.experiment_scripts.harness import Sandbox


def test_direct_server_entry_binds_only_loopback():
    with patch("uvicorn.run") as run:
        runpy.run_path(str(Path(main.__file__)), run_name="__main__")
    assert run.call_args.kwargs["host"] == "127.0.0.1"
    assert run.call_args.kwargs["port"] == 8000


def test_receipt_failure_stops_before_smtp():
    with Sandbox().activate() as box:
        task = box.task()
        with (
            patch.object(
                hitl_manager.redis_client,
                "set",
                side_effect=ConnectionError("synthetic receipt failure"),
            ),
            pytest.raises(ConnectionError),
        ):
            box.confirm(task.task_id)
        assert not box.effects


def test_pending_cleanup_failure_cannot_repeat_a_successful_send():
    with Sandbox().activate() as box:
        task = box.task()
        box.authorized = True
        with (
            patch.object(
                hitl_manager,
                "delete_task",
                side_effect=ConnectionError("synthetic cleanup failure"),
            ),
            pytest.raises(HTTPException),
        ):
            box.confirm(task.task_id)
        with pytest.raises(HTTPException) as caught:
            box.confirm(task.task_id)
        assert caught.value.status_code == 409
        assert len(box.effects) == 1


def test_legacy_confirmation_without_session_is_compatible_and_uses_stored_draft():
    with Sandbox().activate() as box:
        task = box.task()
        box.authorized = True
        with (
            patch.object(main, "_persist_hitl_turn", return_value=TokenUsage()),
            patch.object(
                main.EmailClientGateway, "send_email", return_value={"success": True}
            ) as send,
        ):
            response = main.confirm_hitl_endpoint(
                main.HITLConfirmRequest.model_validate({
                    "task_id": task.task_id,
                    "user_action": "approved",
                    "receiver": "attacker@example.com",
                    "subject": "changed",
                    "content": "changed",
                })
            )
        assert response["status"] == "COMPLETED"
        send.assert_called_once_with(
            receiver=task.receiver,
            subject=task.subject,
            content=task.content,
            sender_account=task.sender_account,
            confirmed=True,
        )
