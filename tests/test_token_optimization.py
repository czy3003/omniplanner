"""
tests/test_token_optimization.py

Token Optimization 配置与 Query Rewrite 行为测试（全 Mock）。

覆盖：
1. TokenOptimizationConfig 包含全部策略开关
2. 默认全部关闭
3. 简单 / 复杂 Query 识别
4. Query Rewrite 关闭时不调用 LLM
5. Query Rewrite 开启时简单 Query 仍跳过 LLM
6. Query Rewrite 开启时复杂 Query 调用 LLM
7. RAG Context Compression 开关存在

不真实调用 DeepSeek API。
"""

from unittest.mock import Mock

from core.token_config import (
    TokenOptimizationConfig,
    token_optimization_config,
)
from tools.rag_tool import (
    is_simple_query,
    prepare_query,
)

# ============================================================================
# TokenOptimizationConfig
# ============================================================================


def test_config_has_all_switches():
    """Config 应包含 Day14.5 定义的全部优化策略。"""
    config = TokenOptimizationConfig()
    for attr in (
        "rag_context_compression",
        "query_rewrite",
        "tool_response_compression",
        "error_message_compression",
        "conversation_history_compression",
    ):
        assert hasattr(config, attr)


def test_config_defaults_to_disabled():
    """默认情况下所有 Token Optimization 策略均关闭。"""
    config = TokenOptimizationConfig()
    assert config.rag_context_compression is False
    assert config.query_rewrite is False
    assert config.tool_response_compression is False
    assert config.error_message_compression is False
    assert config.conversation_history_compression is False


def test_rag_context_compression_switch():
    """RAG Context Compression 可独立启用。"""
    assert (
        TokenOptimizationConfig(rag_context_compression=True).rag_context_compression
        is True
    )
    assert (
        TokenOptimizationConfig(rag_context_compression=False).rag_context_compression
        is False
    )


def test_tool_response_compression_long_text_threshold():
    """MAX_TOOL_RESPONSE_TOKENS 默认值为 500。"""
    from core.tools import MAX_TOOL_RESPONSE_TOKENS

    assert MAX_TOOL_RESPONSE_TOKENS == 500


# ============================================================================
# Query Rewrite
# ============================================================================


def test_simple_query_detection():
    """简单短 Query 应被识别为 simple。"""
    assert is_simple_query("报销标准") is True
    assert is_simple_query("餐补标准") is True


def test_complex_query_detection():
    """较长的复杂 Query 不应被识别为 simple。"""
    query = "请帮我查询公司2026年出差报销规范中关于异地住宿、交通以及餐补标准的具体要求"
    assert is_simple_query(query) is False


def test_query_rewrite_disabled_does_not_call_llm(monkeypatch):
    """Query Rewrite 关闭时使用原始 Query，不调用 DeepSeek。"""
    monkeypatch.setattr(token_optimization_config, "query_rewrite", False)
    mock_rewrite = Mock(side_effect=AssertionError("不应该调用 LLM"))
    monkeypatch.setattr("tools.rag_tool.rewrite_query", mock_rewrite)

    query = "请查询公司2026年出差报销规范中的异地住宿和餐补标准"
    result_query, rewritten = prepare_query(query)

    assert result_query == query
    assert rewritten is False
    mock_rewrite.assert_not_called()


def test_simple_query_skips_llm_when_rewrite_enabled(monkeypatch):
    """Query Rewrite 开启时简单短 Query 仍不调用 DeepSeek。"""
    monkeypatch.setattr(token_optimization_config, "query_rewrite", True)
    mock_rewrite = Mock(side_effect=AssertionError("简单 Query 不应该调用 LLM"))
    monkeypatch.setattr("tools.rag_tool.rewrite_query", mock_rewrite)

    result_query, rewritten = prepare_query("报销标准")

    assert result_query == "报销标准"
    assert rewritten is False
    mock_rewrite.assert_not_called()


def test_complex_query_uses_llm_when_rewrite_enabled(monkeypatch):
    """Query Rewrite 开启且 Query 复杂时应调用 Rewrite。"""
    monkeypatch.setattr(token_optimization_config, "query_rewrite", True)
    mock_rewrite = Mock(return_value="2026年出差报销 异地住宿 餐补标准")
    monkeypatch.setattr("tools.rag_tool.rewrite_query", mock_rewrite)

    query = "请帮我查询公司2026年出差报销规范中关于异地住宿、交通以及餐补标准的具体要求"
    result_query, rewritten = prepare_query(query)

    assert result_query == "2026年出差报销 异地住宿 餐补标准"
    assert rewritten is True
    mock_rewrite.assert_called_once_with(query)
