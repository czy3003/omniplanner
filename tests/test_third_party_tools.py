"""
tests/test_third_party_tools.py

第三方社区 Tool 封装测试（全 Mock）。

覆盖：
1. Tool Registry 加载
2. Tool 名称与描述
3. Wikipedia / DuckDuckGo 正常调用
4. Wikipedia / DuckDuckGo 异常处理
5. 空结果处理
6. Long Text Compression（长文本压缩 / 短文本不压缩 / 开关关闭 / 失败回退）
"""

from unittest.mock import patch

from tools.third_party_tools import (
    get_third_party_tools,
    search_web,
    search_wikipedia,
)

# ============================================================
# 1. Tool Registry
# ============================================================


def test_get_third_party_tools():
    """应返回 search_wikipedia 和 search_web 两个 Tool。"""
    tools = get_third_party_tools()

    assert len(tools) == 2
    names = {t.name for t in tools}
    assert "search_wikipedia" in names
    assert "search_web" in names


# ============================================================
# 2. Tool Description
# ============================================================


def test_tool_descriptions():
    """Tool description 应包含中文说明与 query_knowledge_base 引导。"""
    assert search_wikipedia.name == "search_wikipedia"
    assert search_web.name == "search_web"
    assert "Wikipedia" in search_wikipedia.description
    assert "互联网" in search_web.description
    # 两个第三方 Tool 都应引导用户：私有知识用 query_knowledge_base
    assert "query_knowledge_base" in search_wikipedia.description
    assert "query_knowledge_base" in search_web.description


# ============================================================
# 3. 正常调用
# ============================================================


@patch("tools.third_party_tools._wikipedia_tool._run")
def test_search_wikipedia(mock_run):
    """Wikipedia 正常查询返回统一格式。"""
    mock_run.return_value = "图灵奖是计算机领域的重要奖项。"

    result = search_wikipedia.invoke({"query": "图灵奖是什么？"})

    assert "'success': True" in result
    assert "Wikipedia" in result
    assert "图灵奖" in result
    mock_run.assert_called_once_with("图灵奖是什么？")


@patch("tools.third_party_tools._web_search_tool._run")
def test_search_web(mock_run):
    """DuckDuckGo 正常查询返回统一格式。"""
    mock_run.return_value = "搜索结果：OpenAI 发布了新的模型。"

    result = search_web.invoke({"query": "OpenAI 最新消息"})

    assert "'success': True" in result
    assert "DuckDuckGo 互联网搜索" in result
    assert "OpenAI" in result
    mock_run.assert_called_once_with("OpenAI 最新消息")


# ============================================================
# 4. 异常处理
# ============================================================


@patch("tools.third_party_tools._wikipedia_tool._run")
def test_search_wikipedia_error(mock_run):
    """Wikipedia 网络异常时返回结构化失败信息。"""
    mock_run.side_effect = Exception("Wikipedia network error")

    result = search_wikipedia.invoke({"query": "图灵奖"})

    assert "工具执行失败" in result
    assert "Wikipedia network error" in result


@patch("tools.third_party_tools._web_search_tool._run")
def test_search_web_error(mock_run):
    """DuckDuckGo 网络异常时返回结构化失败信息。"""
    mock_run.side_effect = Exception("DuckDuckGo network error")

    result = search_web.invoke({"query": "AI 新闻"})

    assert "工具执行失败" in result
    assert "DuckDuckGo network error" in result


# ============================================================
# 5. 空结果
# ============================================================


@patch("tools.third_party_tools._wikipedia_tool._run")
def test_search_wikipedia_empty_result(mock_run):
    """Wikipedia 返回空字符串时判定为失败。"""
    mock_run.return_value = ""

    result = search_wikipedia.invoke({"query": "不存在的问题"})

    assert "工具执行失败" in result


# ============================================================
# 6. Long Text Compression
# ============================================================

_LONG_TEXT = "人工智能是计算机科学的一个分支，" * 100  # 远超 500 tokens


@patch("core.tools._compress_long_text")
@patch("tools.third_party_tools._wikipedia_tool._run")
def test_long_wikipedia_result_compressed(mock_run, mock_compress):
    """tool_response_compression 开启时，长文本应被压缩。"""
    mock_run.return_value = _LONG_TEXT
    mock_compress.return_value = "压缩后的摘要"

    from core.token_config import token_optimization_config

    with patch.object(token_optimization_config, "tool_response_compression", True):
        result = search_wikipedia.invoke({"query": "人工智能"})

    mock_compress.assert_called_once()
    assert "压缩后的摘要" in result
    assert "'compressed': True" in result


@patch("core.tools._compress_long_text")
@patch("tools.third_party_tools._wikipedia_tool._run")
def test_short_wikipedia_result_not_compressed(mock_run, mock_compress):
    """短文本不触发 LLM 压缩。"""
    mock_run.return_value = "图灵奖是计算机领域的重要奖项。"
    mock_compress.side_effect = AssertionError("短文本不应该调用压缩")

    from core.token_config import token_optimization_config

    with patch.object(token_optimization_config, "tool_response_compression", True):
        result = search_wikipedia.invoke({"query": "图灵奖"})

    mock_compress.assert_not_called()
    assert "图灵奖" in result


@patch("core.tools._compress_long_text")
@patch("tools.third_party_tools._wikipedia_tool._run")
def test_compression_disabled_preserves_content(mock_run, mock_compress):
    """tool_response_compression 关闭时保留原始内容，不调用压缩。"""
    mock_run.return_value = _LONG_TEXT
    mock_compress.side_effect = AssertionError("关闭压缩时不应该调用 LLM")

    from core.token_config import token_optimization_config

    with patch.object(token_optimization_config, "tool_response_compression", False):
        result = search_wikipedia.invoke({"query": "人工智能"})

    mock_compress.assert_not_called()
    assert "人工智能是计算机科学的一个分支" in result


@patch("core.tools._compress_long_text")
@patch("tools.third_party_tools._wikipedia_tool._run")
def test_compression_failure_fallback(mock_run, mock_compress):
    """压缩失败时应保留原始 content，不崩溃。"""
    mock_run.return_value = _LONG_TEXT
    mock_compress.side_effect = Exception("DeepSeek 不可用")

    from core.token_config import token_optimization_config

    with patch.object(token_optimization_config, "tool_response_compression", True):
        result = search_wikipedia.invoke({"query": "人工智能"})

    assert "人工智能是计算机科学的一个分支" in result
