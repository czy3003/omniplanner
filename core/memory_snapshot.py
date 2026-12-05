# core/memory_snapshot.py

from __future__ import annotations

"""
Memory Snapshot 模块。

职责：
1. 定义独立于 Raw Session History 的 MemorySnapshot 数据结构。
2. 将 Snapshot 持久化到 Redis。
3. 根据旧 Snapshot + 本轮 Human/AI 消息增量更新 Snapshot。
4. 根据完整 Raw History 生成 Migration Snapshot。
5. 将 Migration Snapshot 独立保存到目标 Session。
6. 使用项目统一的 get_llm() 获取 DeepSeek。
"""

import json

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field
from redis import Redis

from core.llm import get_llm
from prompts.memory.snapshot_incremental import SNAPSHOT_INCREMENTAL_PROMPT
from prompts.memory.snapshot_migration import SNAPSHOT_MIGRATION_PROMPT

# ============================================================
# Redis Key
# ============================================================

MEMORY_SNAPSHOT_KEY_PREFIX = "memory:snapshot:"


def get_memory_snapshot_key(session_id: str) -> str:
    """
    根据 session_id 生成 Memory Snapshot 的 Redis Key。
    """
    if not session_id or not session_id.strip():
        raise ValueError("session_id 不能为空")

    return f"{MEMORY_SNAPSHOT_KEY_PREFIX}{session_id}"


# ============================================================
# Memory Snapshot 数据模型
# ============================================================


class MemorySnapshot(BaseModel):
    """
    Session 的长期压缩记忆。

    Snapshot 与 Raw Session History 独立保存。

    summary:
        当前 Session 的整体摘要。

    important_facts:
        对后续对话仍有价值的重要事实。

    key_decisions:
        用户已经做出的关键决定、偏好或约定。

    current_task:
        当前仍在持续推进的主要任务。
    """

    summary: str = Field(
        default="",
        description="当前 Session 的整体对话摘要",
    )

    important_facts: list[str] = Field(
        default_factory=list,
        description="后续对话仍有价值的重要事实",
    )

    key_decisions: list[str] = Field(
        default_factory=list,
        description="已经形成的关键决策、约定或偏好",
    )

    current_task: str = Field(
        default="",
        description="当前仍在持续推进的主要任务",
    )


# ============================================================
# Redis Snapshot 存取
# ============================================================


def _get_redis(redis_url: str) -> Redis:
    """
    创建 Redis 客户端。

    使用与 core.memory.py 相同的 REDIS_URL 配置来源。
    """
    return Redis.from_url(
        redis_url,
        decode_responses=True,
    )


def save_memory_snapshot(
    session_id: str,
    snapshot: MemorySnapshot,
    redis_url: str,
) -> MemorySnapshot:
    """
    保存 Session 的最新 Memory Snapshot。

    Snapshot 使用独立 Redis Key：
        memory:snapshot:{session_id}

    不修改 RedisChatMessageHistory。
    """
    redis_client = _get_redis(redis_url)

    key = get_memory_snapshot_key(session_id)

    redis_client.set(
        key,
        snapshot.model_dump_json(),
    )

    return snapshot


def load_memory_snapshot(
    session_id: str,
    redis_url: str,
) -> MemorySnapshot | None:
    """
    读取当前 Session 最新的完整 Memory Snapshot。

    Redis 中不存在 Snapshot 时返回 None。
    """
    redis_client = _get_redis(redis_url)

    key = get_memory_snapshot_key(session_id)

    raw_snapshot = redis_client.get(key)

    if raw_snapshot is None:
        return None

    if isinstance(raw_snapshot, bytes):
        raw_snapshot = raw_snapshot.decode("utf-8")

    try:
        return MemorySnapshot.model_validate_json(raw_snapshot)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Memory Snapshot 数据格式错误，session_id={session_id}"
        ) from exc


# ============================================================
# Message 格式化
# ============================================================


def _message_to_text(message: BaseMessage) -> str | None:
    """
    将 HumanMessage / AIMessage 转换为压缩 Prompt 所需的文本。

    其他类型的 LangChain Message 不参与 Memory Snapshot 更新。
    """
    if isinstance(message, HumanMessage):
        role = "Human"
    elif isinstance(message, AIMessage):
        role = "AI"
    else:
        return None

    content = message.content

    if not isinstance(content, str):
        content = str(content)

    return f"{role}: {content}"


def _messages_to_text(messages: list[BaseMessage]) -> str:
    """
    将消息列表转换为结构化文本。
    """
    texts: list[str] = []

    for message in messages:
        text = _message_to_text(message)

        if text:
            texts.append(text)

    return "\n".join(texts)


# ============================================================
# LLM Snapshot 更新
# ============================================================


def _get_snapshot_llm():
    """
    获取支持 MemorySnapshot 结构化输出的 LLM。
    """
    llm = get_llm()

    return llm.with_structured_output(MemorySnapshot)


def _build_incremental_prompt(
    old_snapshot: MemorySnapshot | None,
    new_messages: list[BaseMessage],
) -> str:
    """
    构造增量 Memory Snapshot Prompt。

    核心策略：

        Old Snapshot
              +
        New Human/AI Messages
              ↓
        New Snapshot
    """

    if old_snapshot is None:
        old_snapshot_text = """
当前没有历史 Memory Snapshot。
这是该 Session 第一次建立长期记忆。
""".strip()
    else:
        old_snapshot_text = old_snapshot.model_dump_json(
            indent=2,
        )

    new_messages_text = _messages_to_text(new_messages)

    return SNAPSHOT_INCREMENTAL_PROMPT.format(
        old_snapshot_text=old_snapshot_text,
        new_messages_text=new_messages_text,
    )


def update_memory_snapshot(
    session_id: str,
    new_messages: list[BaseMessage],
    redis_url: str,
    usage_callback: BaseCallbackHandler | None = None,
) -> MemorySnapshot:
    """
    增量更新 Session Memory Snapshot。

    流程：

        Redis Old Snapshot
                +
        本轮 Human/AI Messages
                ↓
              LLM
                ↓
        New MemorySnapshot
                ↓
              Redis

    不重新压缩完整 Raw History。

    usage_callback:
        可选。传入 Token Usage 回调后，
        Snapshot 的 LLM 调用会被纳入该回调统计，
        从而计入本次请求的 Token Usage。
        （仅在确实发生 LLM 调用时触发）
    """
    if not new_messages:
        existing_snapshot = load_memory_snapshot(
            session_id=session_id,
            redis_url=redis_url,
        )

        if existing_snapshot is not None:
            return existing_snapshot

        return MemorySnapshot()

    old_snapshot = load_memory_snapshot(
        session_id=session_id,
        redis_url=redis_url,
    )

    prompt = _build_incremental_prompt(
        old_snapshot=old_snapshot,
        new_messages=new_messages,
    )

    llm = _get_snapshot_llm()

    if usage_callback is not None:
        new_snapshot = llm.invoke(
            prompt,
            config={"callbacks": [usage_callback]},
        )
    else:
        new_snapshot = llm.invoke(prompt)

    if not isinstance(new_snapshot, MemorySnapshot):
        new_snapshot = MemorySnapshot.model_validate(new_snapshot)

    return save_memory_snapshot(
        session_id=session_id,
        snapshot=new_snapshot,
        redis_url=redis_url,
    )


# ============================================================
# Migration Snapshot
# ============================================================


def _build_migration_prompt(
    source_session_id: str,
    messages: list[BaseMessage],
) -> str:
    """
    根据源 Session 的完整 Raw History 构造 Migration Snapshot Prompt。
    """
    history_text = _messages_to_text(messages)

    return SNAPSHOT_MIGRATION_PROMPT.format(
        source_session_id=source_session_id,
        history_text=history_text,
    )


def build_migration_snapshot(
    session_id: str,
    messages: list[BaseMessage],
    redis_url: str,
) -> MemorySnapshot:
    """
    根据源 Session 的完整 Raw History 生成 Migration Snapshot。

    注意：
        该函数只生成 Snapshot。
        它不会修改 source Session 的 Raw History，
        也不会修改 source Session 原有 Snapshot。
    """
    if not messages:
        return MemorySnapshot()

    prompt = _build_migration_prompt(
        source_session_id=session_id,
        messages=messages,
    )

    llm = _get_snapshot_llm()

    migration_snapshot = llm.invoke(prompt)

    if not isinstance(migration_snapshot, MemorySnapshot):
        migration_snapshot = MemorySnapshot.model_validate(migration_snapshot)

    return migration_snapshot


def migrate_snapshot(
    source_session_id: str,
    target_session_id: str,
    messages: list[BaseMessage],
    redis_url: str,
) -> MemorySnapshot:
    """
    执行 Session Memory Migration。

    流程：

        Session A Raw History
                ↓
        完整历史重新压缩
                ↓
        Migration Snapshot
                ↓
        Session B Snapshot

    Session A：
        Raw History 不变
        原 Snapshot 不变

    Session B：
        获得独立 Snapshot
        后续可以基于 B 的 Snapshot 增量更新
    """
    if source_session_id == target_session_id:
        raise ValueError("source_session_id 与 target_session_id 不能相同")

    migration_snapshot = build_migration_snapshot(
        session_id=source_session_id,
        messages=messages,
        redis_url=redis_url,
    )

    return save_memory_snapshot(
        session_id=target_session_id,
        snapshot=migration_snapshot,
        redis_url=redis_url,
    )
