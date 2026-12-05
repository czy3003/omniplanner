"""
tests/test_memory.py

OmniPlanner Memory 体系测试（合并自旧 test_memory.py / test_memory_snapshot.py）。

覆盖两部分：
A. Session Raw History（core/memory.py，真实 Redis 集成测试）：
   1. 不同 session_id 的历史隔离
   2. 短期 Memory：只给 LLM 最近 N 轮，Redis 保留完整历史
   3. 长期 Memory：LLM 获取完整历史
   4. MEMORY_MAX_TURNS 合法边界 / 非法配置拒绝
   5. Session 最大轮数上限：拒绝新请求但完整历史保留
   6. facade 入参守卫（空 session_id、source==target）
B. Memory Snapshot / Migration（core/memory_snapshot.py，FakeRedis + FakeLLM）：
   7. Snapshot 保存 / 读取 / 不存在返回 None
   8. 增量更新：旧 Snapshot + 本轮消息 → 新 Snapshot
   9. Migration 基于完整 Raw History 生成
  10. Migration 后 Source 不变、Target 获得独立 Snapshot

运行前提：
- A 部分需要本地 Redis 可连接（与旧 test_memory.py 相同）。
- B 部分完全使用 Fake，不依赖真实 Redis / DeepSeek。
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from core import memory
from core.memory import (
    get_chat_history,
    get_chat_history_for_llm,
    get_session_memory_status,
    get_session_turns,
    is_session_limit_reached,
    migrate_memory,
)
from core.memory_snapshot import (
    MemorySnapshot,
    build_migration_snapshot,
    load_memory_snapshot,
    migrate_snapshot,
    save_memory_snapshot,
    update_memory_snapshot,
)

# ============================================================
# 辅助
# ============================================================


def _add_turn(history, user_content: str, ai_content: str) -> None:
    """向测试 Session 写入一轮 Human + AI 对话。"""
    history.add_user_message(user_content)
    history.add_ai_message(ai_content)


class FakeRedis:
    """最小内存 Redis，仅实现 Snapshot 测试用到的 get/set。"""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value: str):
        self.data[key] = value
        return True


class FakeStructuredLLM:
    """按预设顺序返回 MemorySnapshot，并记录收到的 Prompt。"""

    def __init__(self, snapshots: list[MemorySnapshot]) -> None:
        self.snapshots = snapshots
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        if not self.snapshots:
            raise AssertionError("FakeStructuredLLM 没有可返回的 Snapshot")
        return self.snapshots.pop(0)


def _setup_fake_redis(monkeypatch) -> FakeRedis:
    fake_redis = FakeRedis()
    monkeypatch.setattr(
        "core.memory_snapshot._get_redis",
        lambda redis_url: fake_redis,
    )
    return fake_redis


def _setup_fake_llm(
    monkeypatch,
    snapshots: list[MemorySnapshot],
) -> FakeStructuredLLM:
    fake_llm = FakeStructuredLLM(snapshots=snapshots)
    monkeypatch.setattr(
        "core.memory_snapshot._get_snapshot_llm",
        lambda: fake_llm,
    )
    return fake_llm


# ============================================================
# A. Session Raw History（真实 Redis）
# ============================================================


def test_redis_chat_history_session_isolation():
    """不同 session_id 的 Redis 对话历史相互隔离。"""
    session_a = f"test-memory-a-{uuid4()}"
    session_b = f"test-memory-b-{uuid4()}"

    history_a = get_chat_history(session_a)
    history_b = get_chat_history(session_b)

    try:
        _add_turn(history_a, "我是张三", "你好，张三")
        _add_turn(history_b, "我是李四", "你好，李四")

        assert [m.content for m in history_a.messages] == [
            "我是张三",
            "你好，张三",
        ]
        assert [m.content for m in history_b.messages] == [
            "我是李四",
            "你好，李四",
        ]
    finally:
        history_a.clear()
        history_b.clear()


def test_short_term_memory_returns_recent_n_turns(monkeypatch):
    """ENABLE_LONG_TERM_MEMORY=false：LLM 只见最近 N 轮，Redis 仍是完整历史。"""
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "false")
    monkeypatch.setenv("MEMORY_MAX_TURNS", "2")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())

    session_id = f"test-short-memory-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(4):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        assert get_session_turns(history) == 4

        llm_messages = get_chat_history_for_llm(history)

        assert [m.content for m in llm_messages] == [
            "用户消息3",
            "AI消息3",
            "用户消息4",
            "AI消息4",
        ]
    finally:
        history.clear()


def test_long_term_memory_returns_full_session_history(monkeypatch):
    """ENABLE_LONG_TERM_MEMORY=true：MEMORY_MAX_TURNS 不参与截取，返回全部历史。"""
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")
    monkeypatch.setenv("MEMORY_MAX_TURNS", "1")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())

    session_id = f"test-long-memory-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(4):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        llm_messages = get_chat_history_for_llm(history)

        assert len(llm_messages) == 8
        assert llm_messages[0].content == "用户消息1"
        assert llm_messages[-1].content == "AI消息4"
    finally:
        history.clear()


@pytest.mark.parametrize("max_turns", [1, 20])
def test_memory_max_turns_boundary(monkeypatch, max_turns):
    """MEMORY_MAX_TURNS=1 和 20 均为合法边界值。"""
    monkeypatch.setenv("MEMORY_MAX_TURNS", str(max_turns))

    assert memory.MemorySettings().memory_max_turns == max_turns


@pytest.mark.parametrize(
    "invalid_value",
    [
        "0",  # 低于下界 ge=1
        "21",  # 高于上界 le=20
        "a",  # 非整数
    ],
)
def test_invalid_memory_max_turns_rejected(monkeypatch, invalid_value):
    """非法 MEMORY_MAX_TURNS 必须在 Settings 加载阶段被拒绝。"""
    monkeypatch.setenv("MEMORY_MAX_TURNS", invalid_value)

    with pytest.raises(ValueError):
        memory.MemorySettings()


def test_session_turn_limit_preserves_full_history(monkeypatch):
    """达到 Session 最大轮数：识别上限并暴露状态，但绝不删除历史。"""
    monkeypatch.setenv("MEMORY_MAX_SESSION_TURNS", "3")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())

    session_id = f"test-session-limit-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(3):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        assert is_session_limit_reached(history) is True

        status = get_session_memory_status(history)
        assert status["current_turns"] == 3
        assert status["max_session_turns"] == 3
        assert status["session_limit_reached"] is True

        # 完整历史仍然保留，没有通过删旧消息实现上限。
        assert len(history.messages) == 6
    finally:
        history.clear()


def test_memory_facade_rejects_invalid_session_args():
    """facade 守卫：空 session_id 与相同的源/目标 Session 必须被拒绝。"""
    with pytest.raises(ValueError):
        get_chat_history("")

    with pytest.raises(ValueError):
        migrate_memory("session-a", "session-a")


# ============================================================
# A.2 Conversation History Compression（真实 Redis）
# ============================================================


def test_compressed_long_term_memory_uses_snapshot_and_recent_turns(monkeypatch):
    """压缩 + 长期 Memory：只返回最近 COMPRESSED_RECENT_TURNS 轮，Redis 保留完整历史。"""
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")
    monkeypatch.setenv("COMPRESSED_RECENT_TURNS", "2")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())
    monkeypatch.setattr(
        "core.memory.token_optimization_config.conversation_history_compression",
        True,
    )

    session_id = f"test-compress-long-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(4):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        snapshot = MemorySnapshot(
            summary="测试 Snapshot",
            important_facts=[],
            key_decisions=[],
            current_task="测试",
        )

        llm_messages = get_chat_history_for_llm(
            history,
            memory_snapshot=snapshot,
        )

        assert len(llm_messages) == 4
        assert llm_messages[0].content == "用户消息3"
        assert llm_messages[-1].content == "AI消息4"
        assert len(history.messages) == 8
    finally:
        history.clear()


def test_compressed_short_term_memory_uses_snapshot_and_recent_turns(monkeypatch):
    """压缩 + 短期 Memory：压缩优先于 MEMORY_MAX_TURNS 截取。"""
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "false")
    monkeypatch.setenv("MEMORY_MAX_TURNS", "4")
    monkeypatch.setenv("COMPRESSED_RECENT_TURNS", "1")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())
    monkeypatch.setattr(
        "core.memory.token_optimization_config.conversation_history_compression",
        True,
    )

    session_id = f"test-compress-short-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(3):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        snapshot = MemorySnapshot(
            summary="测试 Snapshot",
            important_facts=[],
            key_decisions=[],
            current_task="测试",
        )

        llm_messages = get_chat_history_for_llm(
            history,
            memory_snapshot=snapshot,
        )

        assert len(llm_messages) == 2
        assert llm_messages[0].content == "用户消息3"
        assert llm_messages[-1].content == "AI消息3"
    finally:
        history.clear()


def test_compression_without_snapshot_falls_back(monkeypatch):
    """压缩开启但无 Snapshot 时回退到原有行为。"""
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())
    monkeypatch.setattr(
        "core.memory.token_optimization_config.conversation_history_compression",
        True,
    )

    session_id = f"test-compress-nosnap-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(3):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        llm_messages = get_chat_history_for_llm(
            history,
            memory_snapshot=None,
        )

        assert len(llm_messages) == 6
    finally:
        history.clear()


def test_compression_disabled_preserves_existing_behavior(monkeypatch):
    """压缩关闭时即使有 Snapshot 也走原有逻辑。"""
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "false")
    monkeypatch.setenv("MEMORY_MAX_TURNS", "2")
    monkeypatch.setattr(memory, "_settings", memory.MemorySettings())
    monkeypatch.setattr(
        "core.memory.token_optimization_config.conversation_history_compression",
        False,
    )

    session_id = f"test-nocompress-{uuid4()}"
    history = get_chat_history(session_id)

    try:
        for i in range(3):
            _add_turn(history, f"用户消息{i + 1}", f"AI消息{i + 1}")

        snapshot = MemorySnapshot(
            summary="测试 Snapshot",
            important_facts=[],
            key_decisions=[],
            current_task="测试",
        )

        llm_messages = get_chat_history_for_llm(
            history,
            memory_snapshot=snapshot,
        )

        assert len(llm_messages) == 4
        assert llm_messages[0].content == "用户消息2"
    finally:
        history.clear()


# ============================================================
# B. Memory Snapshot / Migration（FakeRedis + FakeLLM）
# ============================================================


def test_save_and_load_memory_snapshot(monkeypatch):
    """Snapshot 可序列化存取；不存在时返回 None。"""
    _setup_fake_redis(monkeypatch)

    assert (
        load_memory_snapshot(
            session_id="session-missing",
            redis_url="redis://fake",
        )
        is None
    )

    snapshot = MemorySnapshot(
        summary="OmniPlanner Session",
        important_facts=["使用 Redis"],
        key_decisions=["保持 Session 隔离"],
        current_task="Memory Migration",
    )

    save_memory_snapshot(
        session_id="session-a",
        snapshot=snapshot,
        redis_url="redis://fake",
    )

    loaded = load_memory_snapshot(
        session_id="session-a",
        redis_url="redis://fake",
    )

    assert loaded == snapshot


def test_incremental_memory_update(monkeypatch):
    """增量更新：旧 Snapshot 与本轮新消息必须同时进入 LLM 上下文。"""
    _setup_fake_redis(monkeypatch)

    save_memory_snapshot(
        session_id="session-a",
        snapshot=MemorySnapshot(
            summary="用户正在开发 OmniPlanner。",
            important_facts=["项目使用 Redis。"],
            key_decisions=["Session 保持隔离。"],
            current_task="Day17.6",
        ),
        redis_url="redis://fake",
    )

    new_snapshot = MemorySnapshot(
        summary="用户正在开发 OmniPlanner，当前正在完成 Session Migration。",
        important_facts=["项目使用 Redis。", "Memory Snapshot 独立保存。"],
        key_decisions=["Session 保持隔离。", "Migration 使用完整 Raw History。"],
        current_task="完成 Day17.6 Migration",
    )

    fake_llm = _setup_fake_llm(monkeypatch, [new_snapshot])

    result = update_memory_snapshot(
        session_id="session-a",
        new_messages=[
            HumanMessage(content="我决定 Migration 时根据完整 Raw History 重新生成。"),
            AIMessage(content="好的，Migration 会生成独立 Snapshot。"),
        ],
        redis_url="redis://fake",
    )

    assert result == new_snapshot
    assert (
        load_memory_snapshot(
            session_id="session-a",
            redis_url="redis://fake",
        )
        == new_snapshot
    )

    prompt = fake_llm.prompts[0]
    assert "用户正在开发 OmniPlanner" in prompt
    assert "项目使用 Redis" in prompt
    assert "完整 Raw History" in prompt


def test_migration_uses_full_raw_history(monkeypatch):
    """Migration Snapshot 必须基于完整 Raw History，而非近期截取。"""
    _setup_fake_redis(monkeypatch)

    migration_snapshot = MemorySnapshot(
        summary="完整迁移后的 Session 上下文",
        important_facts=["用户正在开发 OmniPlanner。"],
        key_decisions=["继续使用 Session Migration。"],
        current_task="继续开发 Day17.6",
    )

    fake_llm = _setup_fake_llm(monkeypatch, [migration_snapshot])

    full_history = [
        HumanMessage(content="我正在开发 OmniPlanner。"),
        AIMessage(content="好的。"),
        HumanMessage(content="我已经完成 Day17.5。"),
        AIMessage(content="可以继续 Day17.6。"),
    ]

    result = build_migration_snapshot(
        session_id="session-a",
        messages=full_history,
        redis_url="redis://fake",
    )

    assert result == migration_snapshot

    prompt = fake_llm.prompts[0]
    assert "我正在开发 OmniPlanner" in prompt
    assert "我已经完成 Day17.5" in prompt
    assert "可以继续 Day17.6" in prompt


def test_migration_source_target_isolation(monkeypatch):
    """Migration 后 Source Snapshot 不变，Target 获得独立 Snapshot。"""
    _setup_fake_redis(monkeypatch)

    source_snapshot = MemorySnapshot(
        summary="Source Session 原始 Snapshot",
        important_facts=["Source Session 的重要事实"],
        key_decisions=["Source Session 的关键决策"],
        current_task="Source 当前任务",
    )

    save_memory_snapshot(
        session_id="session-a",
        snapshot=source_snapshot,
        redis_url="redis://fake",
    )

    target_snapshot = MemorySnapshot(
        summary="Target Session Migration Snapshot",
        important_facts=["从 Source Session 迁移的重要事实"],
        key_decisions=["迁移后的关键决策"],
        current_task="Target 当前任务",
    )

    _setup_fake_llm(monkeypatch, [target_snapshot])

    # 相同源/目标必须被直接拒绝。
    with pytest.raises(ValueError):
        migrate_snapshot(
            source_session_id="session-a",
            target_session_id="session-a",
            messages=[],
            redis_url="redis://fake",
        )

    result = migrate_snapshot(
        source_session_id="session-a",
        target_session_id="session-b",
        messages=[
            HumanMessage(content="Source Session 第一轮。"),
            AIMessage(content="Source Session 第一轮回复。"),
        ],
        redis_url="redis://fake",
    )

    assert result == target_snapshot

    source_after = load_memory_snapshot(
        session_id="session-a",
        redis_url="redis://fake",
    )
    target_after = load_memory_snapshot(
        session_id="session-b",
        redis_url="redis://fake",
    )

    assert source_after == source_snapshot
    assert target_after == target_snapshot
    assert target_after is not source_after
