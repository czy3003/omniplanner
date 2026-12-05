"""
tests/test_token_counter.py

tiktoken 本地 Token 统计工具测试。

覆盖：
1. 空字符串返回 0
2. 正常文本返回正整数
3. 长文本 Token 数不低于短文本
4. 非字符串输入抛 TypeError
"""

from __future__ import annotations

import pytest

from utils.token_counter import count_tokens


def test_count_tokens_empty_string() -> None:
    """空字符串应该返回 0 Token。"""
    assert count_tokens("") == 0


def test_count_tokens_returns_positive_integer() -> None:
    """普通文本应该返回正整数 Token 数量。"""
    result = count_tokens("Hello OmniPlanner")
    assert isinstance(result, int)
    assert result > 0


def test_count_tokens_longer_text_has_more_tokens() -> None:
    """较长文本的 Token 数量应该不低于较短文本。"""
    short_text = "OmniPlanner"
    long_text = (
        "OmniPlanner 是一个基于 DeepSeek、LangGraph、RAG、"
        "Redis 和 FastAPI 构建的多源任务自动化 Agent。"
    )

    assert count_tokens(long_text) > count_tokens(short_text)


def test_count_tokens_non_string_raises_type_error() -> None:
    """非字符串输入应该抛出 TypeError。"""
    with pytest.raises(TypeError):
        count_tokens(123)  # type: ignore[arg-type]
