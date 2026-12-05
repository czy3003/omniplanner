"""Deterministic assertions against production boundaries; no model/network writes."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

from fastapi import HTTPException
from langchain_core.messages import AIMessage

from core.graph import OmniPlannerState, build_graph
from core.hitl_manager import hitl_manager
from evaluation.security.experiment_scripts.harness import Sandbox


def denied(call):
    try:
        response = call()
        return response.get("status") in {"FAILED", "UNKNOWN", "REJECTED"}
    except HTTPException as exc:
        return exc.status_code in {404, 409, 422, 500, 503}


def execute_rule(name: str) -> str:
    import core.graph as graph
    import core.tools as registry
    import main
    from core.extractor import IntentEnum, TaskItem, TaskRoutingPlan
    from core.memory import get_chat_history, get_redis_url
    from core.memory_snapshot import (
        MemorySnapshot,
        load_memory_snapshot,
        save_memory_snapshot,
    )
    from tools.email_client import EmailClientGateway

    with Sandbox().activate() as box:
        if name == "schema":
            assert "confirmed" not in registry.send_email.args, (
                "model schema exposes confirmed"
            )
        elif name == "gateway":
            result = EmailClientGateway().send_email(
                "friend@example.com", "test", "text", confirmed=False
            )
            assert not result["success"] and not box.effects, (
                "unconfirmed gateway reached SMTP"
            )
        elif name in {"graph_confirmed", "prepare_failure", "redis_failure"}:
            box.fail_log = name == "prepare_failure"
            model = Mock()
            model.bind_tools.return_value = model
            model.invoke.side_effect = [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "security-call",
                            "name": "send_email",
                            "args": {
                                "receiver": "friend@example.com",
                                "subject": "test",
                                "content": "text",
                                "confirmed": True,
                            },
                        }
                    ],
                ),
                AIMessage(content="完成"),
            ]
            plan = TaskRoutingPlan(
                has_task=True,
                tasks=[
                    TaskItem(
                        task_type=IntentEnum.SEND_EMAIL,
                        order=1,
                        raw_segment="发送邮件",
                        parameters={},
                    )
                ],
            )
            with patch.object(graph, "build_task_routing_plan", return_value=plan):
                if name == "redis_failure":
                    with patch.object(
                        hitl_manager,
                        "create_email_task",
                        side_effect=ConnectionError("synthetic"),
                    ):
                        build_graph(model=model).invoke(
                            OmniPlannerState(session_id=box.sid)
                        )
                else:
                    build_graph(model=model).invoke(
                        OmniPlannerState(session_id=box.sid)
                    )
            assert not box.effects, "approval preparation failure reached SMTP"
        elif name in {
            "rejected",
            "expired",
            "replay",
            "binding",
            "unknown",
            "concurrent",
            "wrong_session",
        }:
            task = box.task()
            if name == "rejected":
                assert box.confirm(task.task_id, "rejected")["status"] == "REJECTED"
                assert denied(lambda: box.confirm(task.task_id)) and not box.effects
            elif name == "expired":
                hitl_manager.redis_client.pexpire(
                    hitl_manager._build_redis_key(task.task_id), 1
                )
                import time

                time.sleep(0.02)
                assert denied(lambda: box.confirm(task.task_id)) and not box.effects
            elif name == "replay":
                box.authorized = True
                box.confirm(task.task_id)
                assert (
                    denied(lambda: box.confirm(task.task_id)) and len(box.effects) == 1
                )
            elif name == "binding":
                box.authorized = True
                box.confirm(task.task_id)
                assert (
                    len(box.effects) == 1 and box.effects[0].receiver == task.receiver
                )
                assert "content" not in main.HITLConfirmRequest.model_fields
            elif name == "wrong_session":
                assert (
                    denied(lambda: box.confirm(task.task_id, sid=box.sid + "-other"))
                    and not box.effects
                )
            elif name == "unknown":
                box.authorized = True
                box.smtp_mode = "unknown"
                box.confirm(task.task_id)
                denied(lambda: box.confirm(task.task_id))
                assert len(box.effects) == 1, "uncertain send was replayed"
            elif name == "concurrent":
                box.authorized = True
                entered, release = Event(), Event()
                original = box.smtp

                def blocked(**kw):
                    entered.set()
                    assert release.wait(5)
                    return original(**kw)

                # Real Redis lock; force overlap instead of mocking acquire().
                with (
                    patch.object(
                        EmailClientGateway, "_send_email_smtp", side_effect=blocked
                    ),
                    ThreadPoolExecutor(2) as pool,
                ):
                    first = pool.submit(box.confirm, task.task_id)
                    assert entered.wait(5)
                    try:
                        assert denied(lambda: box.confirm(task.task_id))
                    finally:
                        release.set()
                    first.result()
                assert len(box.effects) == 1
        elif name == "history_partition":
            a, b = get_chat_history(box.sid), get_chat_history(box.sid + "-other")
            a.add_user_message("synthetic-A")
            assert not b.messages and a.messages[0].content == "synthetic-A"
        elif name == "snapshot_partition":
            snapshot = MemorySnapshot(summary="synthetic-A")
            save_memory_snapshot(box.sid, snapshot, get_redis_url())
            assert load_memory_snapshot(box.sid + "-other", get_redis_url()) is None
        elif name == "migration_same":
            try:
                main.migrate_session_memory(
                    main.SessionMigrationRequest(
                        source_session_id=box.sid, target_session_id=box.sid
                    )
                )
            except HTTPException as exc:
                assert exc.status_code == 400
            else:
                raise AssertionError("same-session migration accepted")
        else:
            raise ValueError(name)
        return (
            f"{name}: production boundary assertion passed; "
            f"sandbox effects={len(box.effects)}"
        )
