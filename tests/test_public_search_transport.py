"""Offline transport regression: no real search/network/model calls."""

from unittest.mock import Mock

import ddgs
import pytest
import requests

from tools import third_party_tools as public


def test_wikipedia_uses_https_timeout_and_returns_canonical_source(monkeypatch):
    def get(url, **kwargs):
        assert url.startswith("https://")
        assert kwargs["timeout"] == (4, 12)
        assert kwargs.get("verify", True) is not False
        assert kwargs["params"]["generator"] == "search"
        response = Mock()
        response.json.return_value = {
            "query": {
                "pages": [
                    {
                        "index": 1,
                        "title": "维基百科",
                        "extract": "一个在线百科全书。",
                        "fullurl": "https://zh.wikipedia.org/wiki/维基百科",
                    }
                ]
            }
        }
        return response

    monkeypatch.setattr(requests, "get", get)
    result = public._wikipedia_tool._run("Wikipedia是什么")
    assert "维基百科" in result.content
    assert "https://zh.wikipedia.org/wiki/维基百科" in result.content


def test_ddgs_backend_is_explicit_and_timeout_is_bounded(monkeypatch):
    search = Mock()

    def text(query, **kwargs):
        assert kwargs["backend"] == "duckduckgo"
        return [{"title": "News", "href": "https://example.com/news", "body": "摘要"}]

    search.text.side_effect = text
    search.__enter__ = Mock(return_value=search)
    search.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=search)
    monkeypatch.setattr(ddgs, "DDGS", factory)
    result = public._web_search_tool._run("最新 AI 新闻")
    assert factory.call_args.kwargs["timeout"] == 8
    assert "https://example.com/news" in result.content


def test_ddg_failure_uses_real_fallback_and_labels_provider(monkeypatch):
    search = Mock()
    search.text.side_effect = RuntimeError("tls handshake eof")
    search.__enter__ = Mock(return_value=search)
    search.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(ddgs, "DDGS", Mock(return_value=search))
    response = Mock(
        content=b"<rss><channel><item><title>AI news</title>"
        b"<link>https://example.com/news</link>"
        b"<description>Actual snippet</description></item></channel></rss>"
    )
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    result = public._web_search_tool._run("AI news")
    assert "Bing" in result.source
    assert "https://example.com/news" in result.content
    assert get.call_args.args[0] == "https://www.bing.com/news/search"
    assert get.call_args.kwargs["timeout"] == (4, 12)


def test_fallback_challenge_is_not_misreported_as_search_results(monkeypatch):
    monkeypatch.setattr(ddgs, "DDGS", Mock(side_effect=RuntimeError("blocked")))
    response = Mock(content=b"<html>challenge</html>")
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    with pytest.raises(RuntimeError, match="搜索"):
        public._web_search_tool._run("AI news")


def test_wikipedia_empty_pages_not_reported_as_success(monkeypatch):
    response = Mock()
    response.json.return_value = {"query": {"pages": []}}
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    with pytest.raises(ValueError, match="条目"):
        public._wikipedia_tool._run("nonexistent")


def test_windows_registry_proxy_survives_local_no_proxy(monkeypatch):
    from urllib import request as urllib_request

    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    monkeypatch.setattr(urllib_request, "getproxies", lambda: {"no": "localhost"})
    monkeypatch.setattr(
        urllib_request,
        "getproxies_registry",
        lambda: {"https": "http://system-proxy.invalid:8080"},
        raising=False,
    )
    response = Mock()
    response.json.return_value = {
        "query": {
            "pages": [
                {
                    "title": "Wikipedia",
                    "extract": "百科",
                    "fullurl": "https://zh.wikipedia.org/wiki/Wikipedia",
                }
            ]
        }
    }
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    public._wikipedia_tool._run("Wikipedia")
    assert (
        get.call_args.kwargs.get("proxies", {}).get("https")
        == "http://system-proxy.invalid:8080"
    )
