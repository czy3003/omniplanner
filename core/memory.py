# core/memory.py

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.messages import BaseMessage
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.token_config import token_optimization_config


class MemorySettings(BaseSettings):
    """
    Session Memory 配置。

    ENABLE_LONG_TERM_MEMORY:
        True  -> 当前请求使用 Session 的完整 Redis History。
        False -> 当前请求只使用最近 MEMORY_MAX_TURNS 轮。

    MEMORY_MAX_TURNS:
        短期 Memory 模式下，LLM 每次最多读取的对话轮数。

    MEMORY_MAX_SESSION_TURNS:
        单个 Session 允许完成的最大对话轮数。
        达到上限后保留完整 Redis History，并拒绝新的对话请求。
    """

    enable_long_term_memory: bool = False

    memory_max_turns: int = Field(
        default=4,
        ge=1,
        le=20,
    )

    memory_max_session_turns: int = Field(
        default=100,
        gt=0,
    )

    compressed_recent_turns: int = Field(
        default=2,
        ge=1,
        le=10,
        description=(
            "Conversation History Compression 模式下保留的最近对话轮数。"
            "Snapshot 提供长期上下文，此参数控制保留多少轮原始对话作为精确短期记忆。"
        ),
    )

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


_settings = MemorySettings()


def get_memory_settings() -> MemorySettings:
    """
    获取当前 Memory 配置。
    """
    return _settings


def get_redis_url() -> str:
    """
    根据环境变量构造 Redis 连接 URL。
    """
    host = os.getenv("REDIS_HOST", "localhost")
    port = os.getenv("REDIS_PORT", "6379")
    db = os.getenv("REDIS_DB", "0")
    password = os.getenv("REDIS_PASSWORD", "")

    if password:
        return f"redis://:{password}@{host}:{port}/{db}"

    return f"redis://{host}:{port}/{db}"


def get_chat_history(session_id: str) -> RedisChatMessageHistory:
    """
    根据 session_id 获取独立的 Redis 对话历史。

    Redis 保存 Session 的完整历史。
    当前请求实际提供给 LLM 的上下文由 get_chat_history_for_llm()
    根据 Memory 配置决定。
    """
    if not session_id or not session_id.strip():
        raise ValueError("session_id 不能为空")

    return RedisChatMessageHistory(
        session_id=session_id,
        url=get_redis_url(),
    )


def get_memory_snapshot(session_id: str):
    """
    获取当前 Session 最新的完整 Memory Snapshot。

    Snapshot 与 Redis Raw History 独立存储。
    普通新 Session 没有 Snapshot 时返回 None。
    """
    from core.memory_snapshot import load_memory_snapshot

    if not session_id or not session_id.strip():
        raise ValueError("session_id 不能为空")

    return load_memory_snapshot(
        session_id=session_id,
        redis_url=get_redis_url(),
    )


def update_memory_snapshot(
    session_id: str,
    new_messages: list[BaseMessage],
    usage_callback=None,
):
    """
    根据当前 Session 已有 Snapshot 和本轮 Human/AI 消息，
    增量生成并保存新的 Memory Snapshot。

    new_messages 应当只包含本轮新增的 HumanMessage / AIMessage。

    usage_callback:
        可选。传入 Token Usage 回调后，
        Snapshot 的 LLM 调用会被纳入该回调统计。
    """
    from core.memory_snapshot import update_memory_snapshot as _update

    if not session_id or not session_id.strip():
        raise ValueError("session_id 不能为空")

    return _update(
        session_id=session_id,
        new_messages=new_messages,
        redis_url=get_redis_url(),
        usage_callback=usage_callback,
    )


def build_migration_snapshot(
    session_id: str,
):
    """
    根据 Session 的完整 Raw History 重新生成一次可迁移 Snapshot。

    该操作只读取源 Session，不修改源 Session 的 Raw History。
    """
    from core.memory_snapshot import build_migration_snapshot as _build

    if not session_id or not session_id.strip():
        raise ValueError("session_id 不能为空")

    chat_history = get_chat_history(session_id)

    return _build(
        session_id=session_id,
        messages=chat_history.messages,
        redis_url=get_redis_url(),
    )


def migrate_memory(
    source_session_id: str,
    target_session_id: str,
):
    """
    将 source Session 的完整历史压缩为独立 Migration Snapshot，
    并保存到 target Session。

    source Session 的 Raw History 和原 Snapshot 均保持不变。
    """
    from core.memory_snapshot import migrate_snapshot

    if not source_session_id or not source_session_id.strip():
        raise ValueError("source_session_id 不能为空")

    if not target_session_id or not target_session_id.strip():
        raise ValueError("target_session_id 不能为空")

    if source_session_id == target_session_id:
        raise ValueError("source_session_id 与 target_session_id 不能相同")

    source_history = get_chat_history(source_session_id)

    return migrate_snapshot(
        source_session_id=source_session_id,
        target_session_id=target_session_id,
        messages=source_history.messages,
        redis_url=get_redis_url(),
    )


def get_chat_history_for_llm(
    chat_history: RedisChatMessageHistory,
    memory_snapshot: "object | None" = None,
) -> list[BaseMessage]:
    """
    根据当前 Memory 配置获取提供给 LLM 的聊天历史。

    ENABLE_LONG_TERM_MEMORY=True:
        返回当前 Session 的全部历史。

    ENABLE_LONG_TERM_MEMORY=False:
        返回最近 MEMORY_MAX_TURNS 轮历史。

    Conversation History Compression=True 且 memory_snapshot 存在:
        只返回最近 COMPRESSED_RECENT_TURNS 轮历史，
        长期上下文由 Memory Snapshot 提供（在 graph.py 注入 SystemMessage）。
        无 Snapshot 时回退到原有行为。

    注意：
        Redis 中的完整历史不会因为上下文截取而删除。
    """
    settings = get_memory_settings()
    compression_enabled = token_optimization_config.conversation_history_compression
    messages = chat_history.messages

    if compression_enabled and memory_snapshot is not None:
        recent_messages = settings.compressed_recent_turns * 2
        return messages[-recent_messages:]

    if settings.enable_long_term_memory:
        return messages

    max_messages = settings.memory_max_turns * 2

    return messages[-max_messages:]


def get_session_turns(
    chat_history: RedisChatMessageHistory,
) -> int:
    """
    获取当前 Session 已完成的对话轮数。

    一轮对话定义为：
        HumanMessage + AIMessage

    因此：
        2 messages = 1 turn
        4 messages = 2 turns
        ...

    对于正常的 Human/AI 交替历史，按消息数量计算。
    """
    return len(chat_history.messages) // 2


def is_session_limit_reached(
    chat_history: RedisChatMessageHistory,
) -> bool:
    """
    判断当前 Session 是否已经达到最大对话轮数。
    """
    settings = get_memory_settings()

    return get_session_turns(chat_history) >= settings.memory_max_session_turns


def get_session_memory_status(
    chat_history: RedisChatMessageHistory,
) -> dict[str, bool | int]:
    """
    返回当前 Session 的 Memory 状态。

    该状态供 API 层使用，前端可以据此判断
    Session 是否已经达到最大对话轮数。
    """
    settings = get_memory_settings()
    current_turns = get_session_turns(chat_history)

    return {
        "long_term_memory_enabled": settings.enable_long_term_memory,
        "current_turns": current_turns,
        "max_session_turns": settings.memory_max_session_turns,
        "session_limit_reached": (current_turns >= settings.memory_max_session_turns),
    }
