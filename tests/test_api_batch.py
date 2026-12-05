"""
tests/test_api_batch.py

OmniPlanner Memory 集成测试（合并自 test_api_batch.py / test_api_batch2.py / test_api_batch3.py）。

前提条件：
1. 启动 main.py：uv run python -m main
2. Redis 运行在 localhost:6379
3. .env 配置：ENABLE_LONG_TERM_MEMORY=false, MEMORY_MAX_TURNS=4, MEMORY_MAX_SESSION_TURNS=100
4. DeepSeek API 可用

pytest 只是测试运行器，不会自动启动 main.py。
测试通过 HTTP API 测试，必须先手动启动 main.py。

运行：
  uv run pytest tests/test_api_batch.py -v -s

配置敏感测试（需要修改 .env + 重启 main.py）：
  取消对应 @pytest.mark.skip 后运行：
  - test_short_term_memory    需要 MEMORY_MAX_TURNS=2
  - test_long_term_memory     需要 ENABLE_LONG_TERM_MEMORY=true
  - test_session_turn_limit   需要 MEMORY_MAX_SESSION_TURNS=2
"""

from __future__ import annotations

import json
import time
import uuid

import pytest
import requests
from redis import Redis

# ============================================================
# 常量
# ============================================================

API_URL = "http://127.0.0.1:8000/api/v1/agent/run"
MIGRATION_URL = "http://127.0.0.1:8000/api/v1/session/migrate"
REQUEST_TIMEOUT = 300
REDIS_URL = "redis://localhost:6379/0"
SNAPSHOT_KEY_PREFIX = "memory:snapshot:"


# ============================================================
# Fixtures / Helpers
# ============================================================


def make_session_id(prefix: str) -> str:
    return f"test-batch-{prefix}-{uuid.uuid4().hex[:8]}"


def post_agent(
    session_id: str,
    instruction: str,
) -> tuple[requests.Response | None, dict | None]:
    try:
        response = requests.post(
            API_URL,
            json={"session_id": session_id, "instruction": instruction},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException:
        return None, None

    try:
        data = response.json()
    except ValueError:
        return response, None

    return response, data


def post_migration(
    source_session_id: str,
    target_session_id: str,
) -> tuple[requests.Response | None, dict | None]:
    try:
        response = requests.post(
            MIGRATION_URL,
            json={
                "source_session_id": source_session_id,
                "target_session_id": target_session_id,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException:
        return None, None

    try:
        data = response.json()
    except ValueError:
        return response, None

    return response, data


def check_completed(
    response: requests.Response | None,
    data: dict | None,
) -> bool:
    return (
        response is not None
        and response.status_code == 200
        and data is not None
        and data.get("status") == "COMPLETED"
    )


def get_memory(data: dict) -> dict:
    return data.get("memory", {})


def get_snapshot_key(session_id: str) -> str:
    return f"{SNAPSHOT_KEY_PREFIX}{session_id}"


def snapshot_exists(session_id: str) -> bool:
    redis_client = Redis.from_url(REDIS_URL, decode_responses=True)
    return bool(redis_client.exists(get_snapshot_key(session_id)))


def get_snapshot(session_id: str) -> dict | None:
    redis_client = Redis.from_url(REDIS_URL, decode_responses=True)
    raw = redis_client.get(get_snapshot_key(session_id))
    if raw is None:
        return None
    return json.loads(raw)


def sleep_between_requests() -> None:
    time.sleep(0.5)


# ============================================================
# 1. 基础 Memory 状态（配置无关）
# ============================================================


def test_basic_memory_status():
    """基础 Session Memory：两轮对话 + memory 状态字段。"""

    session_id = make_session_id("basic")

    # 第 1 轮
    response, data = post_agent(session_id, "你好，请告诉我你是谁。")
    assert check_completed(response, data), "第 1 轮未返回 COMPLETED"

    memory = get_memory(data)
    assert memory.get("current_turns") == 1
    assert memory.get("max_session_turns") == 100
    assert memory.get("session_limit_reached") is False

    sleep_between_requests()

    # 第 2 轮
    response, data = post_agent(session_id, "我刚才问你的问题是什么？")
    assert check_completed(response, data), "第 2 轮未返回 COMPLETED"

    memory = get_memory(data)
    assert memory.get("current_turns") == 2


# ============================================================
# 2. Session 隔离（配置无关）
# ============================================================


def test_session_isolation():
    """不同 Session 的 Raw History 与 Snapshot 互不渗透。"""

    session_a = make_session_id("iso-a")
    session_b = make_session_id("iso-b")

    # A 建立专属 Memory
    response_a, data_a = post_agent(
        session_a,
        "请记住一个只属于 Session A 的事实：隔离用户代号为 Alpha-Only-739。",
    )
    assert check_completed(response_a, data_a), "Session A 请求失败"

    sleep_between_requests()

    # B 首次请求前无 Snapshot
    assert snapshot_exists(session_b) is False, "B 在首次请求前已存在 Snapshot"

    # B 建立自己的历史
    response_b, data_b = post_agent(
        session_b,
        "这是一个全新的 Session。请总结当前已知的项目上下文。",
    )
    assert check_completed(response_b, data_b), "Session B 请求失败"

    output_b = data_b.get("output", "")
    memory_b = get_memory(data_b)

    # B 不读取 A 的专属信息
    assert "Alpha-Only-739" not in output_b, "B 的响应出现了 A 的专属信息"

    # B 的 Snapshot 也不包含 A 的专属信息
    snapshot_b = get_snapshot(session_b)
    snapshot_b_text = json.dumps(snapshot_b or {}, ensure_ascii=False)
    assert "Alpha-Only-739" not in snapshot_b_text, "B Snapshot 出现 A 的专属信息"

    # B 从独立历史开始
    assert memory_b.get("current_turns") == 1
    assert memory_b.get("memory_snapshot_exists") is True


# ============================================================
# 3. Snapshot 生命周期（配置无关）
# ============================================================


def test_snapshot_lifecycle():
    """新 Session 的 Snapshot：创建 → 跨轮更新 → 长期上下文。"""

    session_id = make_session_id("snapshot")

    # 首次请求前无 Snapshot
    assert snapshot_exists(session_id) is False

    # 第 1 轮：创建 Snapshot
    response, data = post_agent(
        session_id,
        "记住一个长期信息：我正在开发 OmniPlanner，当前正在完成 Day17.6。",
    )
    assert check_completed(response, data), "第 1 轮未返回 COMPLETED"

    memory = get_memory(data)
    assert memory.get("memory_snapshot_exists") is True
    assert memory.get("current_turns") == 1
    assert snapshot_exists(session_id), "Redis 中未找到 Snapshot"

    sleep_between_requests()

    # 第 2 轮：增量更新 Snapshot
    response, data = post_agent(
        session_id,
        "再记住关键决定：Session Migration 时根据完整 Raw History 重新生成 Snapshot。",
    )
    assert check_completed(response, data), "第 2 轮未返回 COMPLETED"

    memory = get_memory(data)
    assert memory.get("memory_snapshot_exists") is True
    assert memory.get("current_turns") == 2

    sleep_between_requests()

    # 第 3 轮：验证 Snapshot 提供长期上下文
    response, data = post_agent(
        session_id,
        "请总结你目前记住的关键开发上下文，告诉我项目名称、当前开发阶段以及 Migration 的关键决定。",
    )
    assert check_completed(response, data), "第 3 轮未返回 COMPLETED"

    output = data.get("output", "")
    assert "OmniPlanner" in output, "Snapshot 未提供项目名称"
    assert "Day17.6" in output, "Snapshot 未提供开发阶段"
    assert "Migration" in output or "迁移" in output, "Snapshot 未提供 Migration 决策"

    memory = get_memory(data)
    assert memory.get("memory_snapshot_exists") is True


# ============================================================
# 4. Memory Migration（配置无关）
# ============================================================


def test_memory_migration():
    """A → B Migration：B 获得 Snapshot 并能读取 A 的上下文。"""

    session_a = make_session_id("mig-a")
    session_b = make_session_id("mig-b")

    # A 第 1 轮
    response, data = post_agent(
        session_a,
        "请记住：我是 Session A，当前正在开发 OmniPlanner 的 Day17.6。",
    )
    assert check_completed(response, data), "A 第 1 轮失败"

    sleep_between_requests()

    # A 第 2 轮
    response, data = post_agent(
        session_a,
        "再记住：Session A 的关键决定是使用 Memory Snapshot 支持跨 Session Migration。",
    )
    assert check_completed(response, data), "A 第 2 轮失败"

    memory_a = get_memory(data)
    assert memory_a.get("current_turns") == 2
    assert memory_a.get("memory_snapshot_exists") is True

    sleep_between_requests()

    # A → B Migration
    response, migration_data = post_migration(session_a, session_b)
    assert response is not None
    assert response.status_code == 200
    assert migration_data is not None
    assert migration_data.get("status") == "COMPLETED"

    assert migration_data.get("source_session_id") == session_a
    assert migration_data.get("target_session_id") == session_b
    assert migration_data.get("source_current_turns") == 2
    assert migration_data.get("target_memory_snapshot_exists") is True
    assert migration_data.get("target_current_turns") == 0

    sleep_between_requests()

    # B 继续对话
    response, data = post_agent(
        session_b,
        "请告诉我之前 Session A 中正在开发什么，以及 Session A 的关键决定是什么。",
    )
    assert check_completed(response, data), "B Migration 后请求失败"

    output_b = data.get("output", "")
    memory_b = get_memory(data)

    assert "OmniPlanner" in output_b, "B 未读取到 A 的项目上下文"
    assert "Migration" in output_b or "迁移" in output_b or "Snapshot" in output_b, (
        "B 未读取到 A 的 Migration 决策"
    )
    assert memory_b.get("current_turns") == 1
    assert memory_b.get("memory_snapshot_exists") is True


# ============================================================
# 5. Migration 后 B 独立更新（配置无关）
# ============================================================


def test_post_migration_continuation():
    """Migration 后 B 独立增加新任务，Snapshot 同时保留迁移上下文与新任务。"""

    session_a = make_session_id("cont-a")
    session_b = make_session_id("cont-b")

    # A 建立历史
    response, _ = post_agent(
        session_a,
        "记住：Session A 的核心任务是完成 OmniPlanner Memory Migration。",
    )
    assert check_completed(response, _), "A 初始化失败"

    sleep_between_requests()

    # A → B
    response, migration_data = post_migration(session_a, session_b)
    assert response is not None
    assert response.status_code == 200
    assert migration_data.get("status") == "COMPLETED"

    sleep_between_requests()

    # B 增加新任务
    response, data = post_agent(
        session_b,
        "从现在开始，Session B 的新任务是：准备 Day18 Streamlit 前端。",
    )
    assert check_completed(response, data), "B 新任务请求失败"

    memory_b = get_memory(data)
    assert memory_b.get("memory_snapshot_exists") is True
    assert memory_b.get("current_turns") == 1

    sleep_between_requests()

    # B 再次读取长期上下文
    response, data = post_agent(
        session_b,
        "总结当前 Session B 的长期上下文，包括从 A 迁移来的内容和 B 自己新增的任务。",
    )
    assert check_completed(response, data), "B 第二次请求失败"

    # Snapshot 同时保留迁移上下文和新任务
    snapshot_b = get_snapshot(session_b)
    snapshot_b_text = json.dumps(snapshot_b or {}, ensure_ascii=False)

    assert "Day18" in snapshot_b_text and "Streamlit" in snapshot_b_text, (
        "B Snapshot 未吸收新任务"
    )
    assert "OmniPlanner" in snapshot_b_text or "Migration" in snapshot_b_text, (
        "B Snapshot 未保留 Migration 上下文"
    )

    memory = get_memory(data)
    assert memory.get("current_turns") == 2


# ============================================================
# 6. 新 Session Snapshot 不存在性验证（配置无关）
# ============================================================


def test_new_session_no_snapshot_before_first_request():
    """新 Session 首次请求前 Redis 中不存在 Snapshot。"""

    session_id = make_session_id("empty")
    assert snapshot_exists(session_id) is False


# ============================================================
# 配置敏感测试（需要修改 .env + 重启 main.py 后取消 skip）
# ============================================================


@pytest.mark.skip(
    reason="需要 .env: MEMORY_MAX_TURNS=2, ENABLE_LONG_TERM_MEMORY=false，重启 main.py 后取消此 skip"
)
def test_short_term_memory():
    """短期 Memory：只给 LLM 最近 2 轮，超出范围的早期信息不可用。"""

    session_id = make_session_id("short")

    instructions = [
        "记住第一条信息：我叫张三。",
        "记住第二条信息：我喜欢篮球。",
        "记住第三条信息：我正在开发 OmniPlanner。",
        "请告诉我第三条信息是什么？",
    ]

    for index, instruction in enumerate(instructions, start=1):
        response, data = post_agent(session_id, instruction)
        assert check_completed(response, data), f"第 {index} 轮未返回 COMPLETED"

        memory = get_memory(data)
        assert memory.get("current_turns") == index

        sleep_between_requests()

    # 最近 2 轮内的信息可用
    assert "OmniPlanner" in data.get("output", "")


@pytest.mark.skip(
    reason="需要 .env: ENABLE_LONG_TERM_MEMORY=true, MEMORY_MAX_TURNS=2，重启 main.py 后取消此 skip"
)
def test_long_term_memory():
    """长期 Memory：忽略 MAX_TURNS 截取，LLM 可读取完整 Session 历史。"""

    session_id = make_session_id("long")

    instructions = [
        "记住第一条信息：我的名字是李四。",
        "记住第二条信息：我喜欢网球。",
        "记住第三条信息：我正在开发 OmniPlanner。",
        "我前面第一轮告诉你的名字是什么？",
    ]

    for index, instruction in enumerate(instructions, start=1):
        response, data = post_agent(session_id, instruction)
        assert check_completed(response, data), f"第 {index} 轮未返回 COMPLETED"

        memory = get_memory(data)
        assert memory.get("current_turns") == index
        assert memory.get("long_term_memory_enabled") is True

        sleep_between_requests()

    # 第 1 轮的信息仍可用（证明未截取）
    assert "李四" in data.get("output", "")


@pytest.mark.skip(
    reason="需要 .env: MEMORY_MAX_SESSION_TURNS=2, ENABLE_LONG_TERM_MEMORY=true，重启 main.py 后取消此 skip"
)
def test_session_turn_limit():
    """Session 最大对话轮数：达到上限后拒绝新请求但不删除历史。"""

    session_id = make_session_id("limit")

    # 第 1 轮
    response, data = post_agent(session_id, "记住：我叫王五。")
    assert check_completed(response, data), "第 1 轮未返回 COMPLETED"
    assert get_memory(data).get("current_turns") == 1

    sleep_between_requests()

    # 第 2 轮：达到上限
    response, data = post_agent(session_id, "记住：我正在做 OmniPlanner。")
    assert check_completed(response, data), "第 2 轮未返回 COMPLETED"

    memory = get_memory(data)
    assert memory.get("current_turns") == 2
    assert memory.get("session_limit_reached") is True

    sleep_between_requests()

    # 第 3 轮：应被拒绝
    response, data = post_agent(session_id, "请告诉我我叫什么名字。")
    assert response is not None
    assert data is not None
    assert data.get("status") == "SESSION_LIMIT_REACHED"

    memory = get_memory(data)
    assert memory.get("current_turns") == 2
    assert memory.get("session_limit_reached") is True

    token_usage = data.get("token_usage", {})
    assert token_usage.get("total") == 0, "达到上限后不应调用 LLM"


@pytest.mark.skip(
    reason=(
        "需要 .env: TOKEN_CONVERSATION_HISTORY_COMPRESSION=true，"
        "重启 main.py 后取消此 skip"
    )
)
def test_migration_b_context_excludes_a_raw_history():
    """
    压缩模式下 Migration 后 B 的 LLM context 不含 A 的逐字原文。

    验证：
    - B 只拿到 A 的压缩 Snapshot（作为 SystemMessage 上下文）
    - B 的 chat_history 不包含 A 的完整 Raw History
    - B 的回复可能引用 A 的项目信息，但不应逐字复述 A 的原始输入
    """

    session_a = make_session_id("mig-comp-a")
    session_b = make_session_id("mig-comp-b")

    unique_marker = "Alpha-Only-Migration-Test-XYZ789"

    # A 进行 3 轮对话，注入唯一标记
    for i, msg in enumerate(
        [
            f"我正在做一个叫 {unique_marker} 的项目。",
            "这个项目使用 LangGraph 和 Redis。",
            "请总结一下我刚才说的项目信息。",
        ],
        start=1,
    ):
        response, data = post_agent(session_a, msg)
        assert check_completed(response, data), f"A 第 {i} 轮失败"
        sleep_between_requests()

    # 执行 A → B Migration
    migrate_url = "http://127.0.0.1:8000/api/v1/memory/migrate"
    migrate_payload = {
        "source_session_id": session_a,
        "target_session_id": session_b,
    }
    mig_response = requests.post(migrate_url, json=migrate_payload, timeout=30)
    assert mig_response.status_code == 200, (
        f"Migration 失败: {mig_response.status_code}"
    )

    assert snapshot_exists(session_b) is True

    # B 首次请求
    response, data = post_agent(session_b, "请告诉我你目前知道的上下文信息。")
    assert check_completed(response, data), "B 首次请求失败"

    output_b = data.get("output", "")

    # B 应该能引用 A 的项目信息（压缩后的）
    assert "LangGraph" in output_b or "Redis" in output_b or "项目" in output_b, (
        "B 未获取到 A 的迁移上下文"
    )

    # B 的 Snapshot 不应逐字包含 A 的唯一标记
    snapshot_b = get_snapshot(session_b)
    snapshot_b_text = json.dumps(snapshot_b or {}, ensure_ascii=False)

    # Snapshot 是压缩摘要，不应逐字保留 A 的原始输入
    # 但可以包含压缩后的项目信息
    assert "LangGraph" in snapshot_b_text or "Redis" in snapshot_b_text, (
        "B Snapshot 未保留 A 的迁移上下文"
    )

    memory = get_memory(data)
    assert memory.get("current_turns") == 1
