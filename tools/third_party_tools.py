"""
tools/third_party_tools.py

第三方社区 Tool 封装。

职责：
1. 封装 LangChain Community Tools。
2. 明确公开知识与私有知识库的职责边界。
3. 统一第三方 Tool 返回格式。
4. 复用 core.tools 中已有的 Tool Response Compression。
5. 为 Agent 提供稳定的 Tool 名称和 Docstring。

知识来源边界：

- query_knowledge_base：
    查询 OmniPlanner 私有知识库，例如公司制度、报销规范、
    内部文档、个人私有资料。

- search_wikipedia：
    查询稳定的公开百科知识。

- search_web：
    查询实时互联网公开信息，例如新闻、网页、网站信息。

第三方公开知识 Tool 不用于查询公司内部私有文档。
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from html import unescape
from typing import Any
from urllib import request as urllib_request

import requests
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

# ============================================================
# 1. Tool 参数模型
# ============================================================


class PublicKnowledgeQuery(BaseModel):
    """公开知识查询参数。"""

    query: str = Field(description="需要查询的公开知识问题")


# ============================================================
# 2. 第三方 Tool 实例
# ============================================================


class PublicSearchOutput(BaseModel):
    """Transport result with its actual provider, before existing compression."""

    source: str
    content: str


_HTTP_TIMEOUT = (4, 12)
_USER_AGENT = "OmniPlanner/0.1 (personal knowledge assistant)"


def _public_proxies(url: str) -> dict[str, str]:
    """Keep Windows system proxies when NO_PROXY alone masks registry discovery."""
    if requests.utils.should_bypass_proxies(
        url, no_proxy=os.getenv("NO_PROXY") or os.getenv("no_proxy")
    ):
        return {}
    settings = urllib_request.getproxies()
    schemes = {"http", "https", "all"}
    registry = getattr(urllib_request, "getproxies_registry", None)
    if not schemes.intersection(settings) and registry is not None:
        settings = {**registry(), **settings}
    return {name: value for name, value in settings.items() if name in schemes}


class _WikipediaHTTPS:
    def _run(self, query: str) -> PublicSearchOutput:
        # Avoid the legacy wikipedia package's global HTTP endpoint and unbounded GET.
        lang = os.getenv("WIKIPEDIA_LANGUAGE", "zh")
        if not re.fullmatch(r"[a-z][a-z-]{0,11}", lang):
            raise ValueError("WIKIPEDIA_LANGUAGE 格式无效")
        term = re.sub(r"\s*(是什么|的简介|简介)[？?。]*$", "", query).strip() or query
        response = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": term,
                "gsrlimit": 3,
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 1200,
                "inprop": "url",
                "format": "json",
                "formatversion": 2,
            },
            headers={"User-Agent": _USER_AGENT},
            timeout=_HTTP_TIMEOUT,
            proxies=_public_proxies(f"https://{lang}.wikipedia.org/w/api.php"),
        )
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise ValueError(
                f"Wikipedia API 错误：{data['error'].get('code', 'unknown')}"
            )
        pages = sorted(
            data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0)
        )
        content = "\n\n".join(
            f"{page.get('title', '')}\n链接：{page['fullurl']}\n{page['extract']}"
            for page in pages
            if page.get("fullurl") and page.get("extract")
        )
        if not content:
            raise ValueError("Wikipedia 没有返回匹配的百科条目，请调整关键词")
        return PublicSearchOutput(source="Wikipedia", content=content)


class _WebSearch:
    def _run(self, query: str) -> PublicSearchOutput:
        from ddgs import DDGS

        try:
            # DDGS auto is metasearch: it may select Wikipedia. Pin this attempt.
            settings = _public_proxies("https://html.duckduckgo.com/html/")
            proxy = (
                os.getenv("DDGS_PROXY")
                or settings.get("https")
                or settings.get("all")
                or settings.get("http")
            )
            with DDGS(proxy=proxy, timeout=8, verify=True) as search:
                results = search.text(query, backend="duckduckgo", max_results=3)
            content = "\n\n".join(
                f"{item.get('title', '')}\n链接：{item['href']}\n{item.get('body', '')}"
                for item in results
                if item.get("href")
            )
            if content:
                return PublicSearchOutput(
                    source="DuckDuckGo 互联网搜索", content=content
                )
            raise ValueError("没有有效搜索结果")
        except Exception as primary_error:
            # Standard HTTPS transport avoids the failing primp fingerprint/TLS path.
            # RSS is parsed as search data; challenge pages never become results.
            try:
                news = bool(re.search(r"新闻|快讯|\bnews\b", query, re.IGNORECASE))
                endpoint = (
                    "https://www.bing.com/news/search"
                    if news
                    else "https://www.bing.com/search"
                )
                response = requests.get(
                    endpoint,
                    params={"q": query, "format": "rss"},
                    headers={"User-Agent": _USER_AGENT},
                    timeout=_HTTP_TIMEOUT,
                    proxies=_public_proxies(endpoint),
                )
                response.raise_for_status()
                items = ET.fromstring(response.content).findall("./channel/item")[:3]
                content = "\n\n".join(
                    f"{item.findtext('title', '')}\n链接：{item.findtext('link', '')}\n"
                    + unescape(re.sub("<[^>]+>", "", item.findtext("description", "")))
                    + (
                        f"\n搜索源日期：{item.findtext('pubDate')}"
                        if item.findtext("pubDate")
                        else ""
                    )
                    for item in items
                    if item.findtext("link", "").startswith(("http://", "https://"))
                )
                if not content:
                    raise ValueError("没有有效搜索条目")
                return PublicSearchOutput(
                    source=(
                        "Bing 新闻（DuckDuckGo 暂不可用时的备用源）"
                        if news
                        else "Bing（DuckDuckGo 暂不可用时的备用搜索源）"
                    ),
                    content=content,
                )
            except Exception as fallback_error:
                raise RuntimeError(
                    "公开搜索暂不可用：DuckDuckGo "
                    f"{type(primary_error).__name__}；"
                    f"Bing {type(fallback_error).__name__}。"
                    "请检查网络或代理配置。"
                ) from fallback_error


_wikipedia_tool = _WikipediaHTTPS()
_web_search_tool = _WebSearch()


# ============================================================
# 3. 统一返回辅助函数
# ============================================================


def _format_public_result(
    *,
    source: str,
    query: str,
    content: Any,
) -> str:
    """
    将第三方 Tool 结果转换为 OmniPlanner 统一格式。

    注意：
    这里采用延迟导入，避免 third_party_tools 与
    core.tools 在模块初始化阶段产生循环导入。
    """

    from core.tools import _format_tool_result

    if content is None:
        content = ""

    if not isinstance(content, str):
        content = str(content)

    if not content.strip():
        return _format_tool_result({
            "success": False,
            "error": (f"{source} 未返回有效结果"),
        })

    return _format_tool_result({
        "success": True,
        "message": (f"公开知识查询完成。来源：{source}"),
        "data": [
            {
                "source": source,
                "query": query,
                "content": content,
            }
        ],
    })


# ============================================================
# 4. Wikipedia
# ============================================================


def _search_wikipedia(query: str) -> str:
    """
    执行 Wikipedia 公开百科查询。
    """

    try:
        # 修改点：.run() → ._run()
        result = _wikipedia_tool._run(query)

        return _format_public_result(
            source=result.source
            if isinstance(result, PublicSearchOutput)
            else "Wikipedia",
            query=query,
            content=result.content
            if isinstance(result, PublicSearchOutput)
            else result,
        )

    except Exception as exc:
        # 修改点：异常直接返回 [工具执行失败]，不再经过 _format_public_result
        from core.tools import _format_tool_result

        return _format_tool_result({
            "success": False,
            "error": f"Wikipedia 查询失败：{exc}",
        })


search_wikipedia = StructuredTool.from_function(
    func=_search_wikipedia,
    name="search_wikipedia",
    description=(
        "使用 Wikipedia（维基百科）查询稳定的公开百科知识。"
        "适用于人物、历史事件、科学概念、奖项、"
        "国家地区、文化知识等公开百科类问题。"
        "只查询公开百科信息。"
        "当用户询问公司内部制度、内部文档、"
        "报销规范、个人私有资料时，必须使用 "
        "query_knowledge_base，而不是本工具。"
        "当用户要求最新新闻、实时网页或近期互联网信息时，"
        "优先使用 search_web。"
    ),
    args_schema=PublicKnowledgeQuery,
)


# ============================================================
# 5. DuckDuckGo Internet Search
# ============================================================


def _search_web(query: str) -> str:
    """
    执行 DuckDuckGo 互联网公开搜索。
    """

    try:
        # 修改点：.run() → ._run()
        result = _web_search_tool._run(query)

        return _format_public_result(
            source=(
                result.source
                if isinstance(result, PublicSearchOutput)
                else "DuckDuckGo 互联网搜索"
            ),
            query=query,
            content=result.content
            if isinstance(result, PublicSearchOutput)
            else result,
        )

    except Exception as exc:
        # 修改点：异常直接返回 [工具执行失败]，不再经过 _format_public_result
        from core.tools import _format_tool_result

        return _format_tool_result({
            "success": False,
            "error": f"DuckDuckGo 互联网搜索失败：{exc}",
        })


search_web = StructuredTool.from_function(
    func=_search_web,
    name="search_web",
    description=(
        "搜索实时互联网公开信息。"
        "适用于新闻、近期事件、网站内容、"
        "最新公开信息以及需要互联网检索的问题。"
        "只查询公开互联网信息。"
        "当用户询问公司内部制度、内部文档、"
        "报销规范、个人私有资料时，必须使用 "
        "query_knowledge_base，而不是本工具。"
        "对于稳定的百科知识，可以优先使用 search_wikipedia。"
    ),
    args_schema=PublicKnowledgeQuery,
)


# ============================================================
# 6. 第三方 Tool Registry
# ============================================================


def get_third_party_tools() -> list[BaseTool]:
    """
    返回 OmniPlanner 当前启用的第三方社区 Tool。

    Returns:
        第三方 Tool 列表。
    """

    return [
        search_wikipedia,
        search_web,
    ]
