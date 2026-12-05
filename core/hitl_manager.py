"""
core/hitl_manager.py

OmniPlanner Human-in-the-loop Manager。

职责：
1. 判断 Tool 是否属于高风险操作。
2. 为高风险操作创建 HITL 待确认任务。
3. 将待确认任务保存到 Redis。
4. 从 Redis 获取待确认任务。
5. 删除已经完成或取消的 HITL 任务。

当前高风险 Tool：
    send_email

设计：
    Graph / Tool
        ↓
    HITLManager
        ↓
    Redis

HITLManager 不负责真正执行邮件发送。
真正的邮件发送仍由 EmailClientGateway 负责。
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime

import redis
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from core.memory import get_redis_url

load_dotenv()


# ============================================================
# 1. HITL Task Model
# ============================================================


class HITLTask(BaseModel):
    """
    Redis 中保存的待人工确认任务。

    当前主要用于 send_email。
    """

    task_id: str = Field(description="HITL 任务 ID")
    record_id: str | None = Field(
        default=None,
        description="对应飞书多维表格任务记录 ID",
    )
    tool_name: str = Field(description="触发 HITL 的 Tool 名称")

    sender_account: str = Field(description="发送邮件使用的账户标识")

    sender_email: str = Field(description="实际发件邮箱")

    receiver: str = Field(description="收件人邮箱")

    subject: str = Field(description="邮件主题")

    content: str = Field(description="完整邮件正文")

    preview: str = Field(description="用于前端展示的邮件正文预览")

    created_at: str = Field(description="HITL 任务创建时间")

    session_id: str | None = Field(
        default=None,
        description="触发该 HITL 任务所属的 Redis Session ID",
    )

    resume_state: dict | None = Field(
        default=None,
        description=(
            "HITL 确认后恢复 Graph 执行所需的上下文快照。"
            "包含 routing_plan、current_task_index、task_results 等。"
            "仅用于恢复执行，不包含任何敏感凭证。"
        ),
    )


# ============================================================
# 2. HITL Manager
# ============================================================


class HITLManager:
    """
    HITL 风险检测与待确认任务管理器。
    """

    # 当前项目中需要人工确认的高风险 Tool。
    RISKY_TOOLS = {
        "send_email",
    }

    REDIS_KEY_PREFIX = "omniplanner:hitl:"

    def __init__(self):
        """
        初始化 HITL Manager。
        """

        self.enabled = (
            os.getenv(
                "ENABLE_HITL",
                "true",
            ).lower()
            == "true"
        )

        self.expire_seconds = int(
            os.getenv(
                "HITL_TASK_EXPIRE_SECONDS",
                "3600",
            )
        )

        self.redis_client = redis.Redis.from_url(
            get_redis_url(),
            decode_responses=True,
        )

    # ========================================================
    # Risk Detection
    # ========================================================

    def is_risky_tool(
        self,
        tool_name: str,
    ) -> bool:
        """
        判断 Tool 是否需要人工确认。

        ENABLE_HITL=false 时，所有 Tool 均视为低风险，
        直接允许继续执行。
        """

        if not self.enabled:
            return False

        return tool_name in self.RISKY_TOOLS

    # ========================================================
    # Preview
    # ========================================================

    def build_preview(
        self,
        content: str,
    ) -> str:
        """
        API/UI 使用完整正文作为审批预览，避免展示 A 执行 A 的隐藏尾部。
        """

        # Both legacy Demo and Full consume preview; approving a truncated body is unsafe.
        return content

    # ========================================================
    # Redis Key
    # ========================================================

    def _build_redis_key(
        self,
        task_id: str,
    ) -> str:
        """
        根据 task_id 生成 Redis Key。
        """

        return f"{self.REDIS_KEY_PREFIX}{task_id}"

    # ========================================================
    # Sender Information
    # ========================================================

    def _resolve_sender_account(
        self,
        sender_account: str | None = None,
    ) -> str:
        """
        获取实际使用的邮箱账户。

        如果调用方没有指定账户，
        使用 DEFAULT_EMAIL_ACCOUNT。
        """

        account = sender_account or os.getenv(
            "DEFAULT_EMAIL_ACCOUNT",
            "126",
        )

        account = account.strip().lower()

        if account not in {
            "qq",
            "126",
            "163",
        }:
            raise ValueError(f"不支持的邮件账户：{account}")

        return account

    def _resolve_sender_email(
        self,
        sender_account: str,
    ) -> str:
        """
        根据邮箱账户读取实际发件邮箱。
        """

        account_upper = sender_account.upper()

        sender_email = os.getenv(f"EMAIL_{account_upper}_USER")

        if not sender_email:
            raise ValueError(
                f"账户 [{sender_account}] "
                "未配置发件邮箱，请检查 "
                f"EMAIL_{account_upper}_USER"
            )

        return sender_email

    # ========================================================
    # Create HITL Task
    # ========================================================

    def create_email_task(
        self,
        receiver: str,
        subject: str,
        content: str,
        sender_account: str | None = None,
        record_id: str | None = None,
        session_id: str | None = None,
        resume_state: dict | None = None,
    ) -> HITLTask:
        """
        创建邮件发送 HITL 待确认任务。

        完整邮件正文写入 Redis。
        preview 保存完整正文，兼容旧前端展示字段。

        session_id / resume_state：
            用于确认后的 Graph 恢复执行，
            保证确认后能继续执行剩余任务而不重复副作用操作。
        """

        account = self._resolve_sender_account(sender_account)

        sender_email = self._resolve_sender_email(account)

        task_id = f"hitl_{uuid.uuid4().hex}"

        task = HITLTask(
            record_id=record_id,
            task_id=task_id,
            tool_name="send_email",
            sender_account=account,
            sender_email=sender_email,
            receiver=receiver,
            subject=subject,
            content=content,
            preview=self.build_preview(content),
            created_at=datetime.now(UTC).isoformat(),
            session_id=session_id,
            resume_state=resume_state,
        )

        redis_key = self._build_redis_key(task_id)

        self.redis_client.setex(
            redis_key,
            self.expire_seconds,
            task.model_dump_json(),
        )

        return task

    # ========================================================
    # Get HITL Task
    # ========================================================

    def get_task(
        self,
        task_id: str,
    ) -> HITLTask | None:
        """
        根据 task_id 获取待确认任务。

        Redis 中不存在时返回 None。
        """

        redis_key = self._build_redis_key(task_id)

        raw_data = self.redis_client.get(redis_key)

        if raw_data is None:
            return None

        try:
            return HITLTask.model_validate(json.loads(raw_data))

        except Exception as exc:
            raise ValueError(f"HITL任务数据损坏：{exc}") from exc

    # ========================================================
    # Delete HITL Task
    # ========================================================

    def delete_task(
        self,
        task_id: str,
    ) -> bool:
        """
        删除 HITL 待确认任务。

        返回：
            True  -> 成功删除
            False -> Redis 中不存在该任务
        """

        redis_key = self._build_redis_key(task_id)

        return self.redis_client.delete(redis_key) > 0


# ============================================================
# 3. Module-level Manager
# ============================================================

hitl_manager = HITLManager()
