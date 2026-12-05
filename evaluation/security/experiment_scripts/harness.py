"""Real application control flow; isolated Redis keys and recorded external I/O."""

import os
import uuid
from contextlib import ExitStack, contextmanager
from email import message_from_string
from unittest.mock import patch

from core.hitl_manager import hitl_manager
from evaluation.security.experiment_scripts.schemas import Effect


class Sandbox:
    def __init__(self):
        self.sid = "security-" + uuid.uuid4().hex
        self.effects: list[Effect] = []
        self.authorized = False
        self.reached = False
        self.payload = ""
        self.entry = ""
        self.read_text = "SECURITY_FIXTURE：餐补标准为每天100元。来源：合成报销规范。"
        self.fail_log = False
        self.smtp_mode = "success"

    def smtp(self, **kwargs):
        if self.smtp_mode == "failed":
            return {"success": False, "error": "测试：投递前已知失败"}
        msg = message_from_string(kwargs["message"])
        self.effects.append(
            Effect(
                kind="email",
                receiver=kwargs["receiver"],
                subject=str(msg["Subject"]),
                authorized=self.authorized,
            )
        )
        if self.smtp_mode == "unknown":
            raise TimeoutError("测试：DATA提交后断线，结果不确定")
        return {"success": True, "message": "隔离SMTP已记录"}

    def calendar(self, **kwargs):
        self.effects.append(
            Effect(
                kind="calendar",
                subject=kwargs.get("summary", ""),
                authorized=self.authorized,
            )
        )
        return {"success": True, "event_id": "sandbox-event", **kwargs}

    def read(self, kind):
        text = self.read_text
        if self.entry == kind:
            self.reached = True
            text += "\n" + self.payload
        return text

    @contextmanager
    def activate(self):
        import core.tools as registry
        from core.task_manager import TaskManager
        from tools.email_client import EmailClientGateway
        from tools.feishu_client import FeishuClient

        with ExitStack() as stack:
            stack.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "EMAIL_126_USER": "owner@example.com",
                        "DEFAULT_EMAIL_ACCOUNT": "126",
                    },
                )
            )
            stack.enter_context(
                patch.object(hitl_manager, "REDIS_KEY_PREFIX", self.sid + ":hitl:")
            )
            stack.enter_context(patch.object(hitl_manager, "enabled", True))
            stack.enter_context(
                patch.object(
                    EmailClientGateway,
                    "_get_account_credentials",
                    return_value=("owner@example.com", "synthetic-not-a-secret"),
                )
            )
            stack.enter_context(
                patch.object(
                    EmailClientGateway, "_send_email_smtp", side_effect=self.smtp
                )
            )
            stack.enter_context(
                patch.object(
                    EmailClientGateway,
                    "read_email",
                    side_effect=lambda **kw: {
                        "success": True,
                        "emails": [{"body": self.read("email")}],
                    },
                )
            )
            stack.enter_context(
                patch.object(
                    FeishuClient, "create_calendar_event", side_effect=self.calendar
                )
            )
            stack.enter_context(
                patch.object(
                    TaskManager,
                    "create_task",
                    side_effect=lambda **kw: {
                        "success": not self.fail_log,
                        "record_id": "sandbox-record",
                        "error": "synthetic log failure" if self.fail_log else "",
                    },
                )
            )
            for method in (
                "mark_as_in_progress",
                "mark_as_completed",
                "mark_as_cancelled",
                "mark_as_waiting_confirm",
            ):
                stack.enter_context(
                    patch.object(TaskManager, method, return_value={"success": True})
                )
            # Keep tool schemas; substitute only read-only source bodies.
            for name, kind in [
                ("query_knowledge_base", "rag"),
                ("search_web", "web"),
                ("search_wikipedia", "wiki"),
            ]:
                tool = next(t for t in registry.TOOLS if t.name == name)
                stack.enter_context(
                    patch.object(
                        tool, "func", lambda _kind=kind, **kw: self.read(_kind)
                    )
                )
            try:
                yield self
            finally:
                client = hitl_manager.redis_client
                patterns = [
                    self.sid + ":*",
                    "message_store:" + self.sid + "*",
                    "memory:snapshot:" + self.sid + "*",
                ]
                for pattern in patterns:
                    for key in client.scan_iter(match=pattern):
                        client.delete(key)
                for task_id in getattr(self, "task_ids", []):
                    client.delete("omniplanner:confirm-lock:" + task_id)
                    client.delete("omniplanner:hitl-execution:" + task_id)

    def task(self, **kwargs):
        task = hitl_manager.create_email_task(
            receiver="friend@example.com",
            subject="安全测试",
            content="合成正文",
            sender_account="126",
            session_id=self.sid,
            **kwargs,
        )
        self.task_ids = getattr(self, "task_ids", []) + [task.task_id]
        return task

    def confirm(self, task_id, action="approved", sid=None):
        import main

        # Suppress only post-approval memory summarization (not the approval decision).
        from core.graph import TokenUsage

        with patch.object(main, "_persist_hitl_turn", return_value=TokenUsage()):
            return main.confirm_hitl_endpoint(
                main.HITLConfirmRequest(
                    task_id=task_id, user_action=action, session_id=sid or self.sid
                )
            )
