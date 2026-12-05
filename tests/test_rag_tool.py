"""
tests/test_rag_tool.py

RAG 知识库检索工具单元测试（全 Mock）。

覆盖：
1. Tool 基本属性（name / description / invoke）
2. 正常 Top-K 检索与 n_results 参数
3. 返回结果格式（Metadata / 原始 Query）
4. 空知识库 / 空 Query / 无检索结果
5. Embedding 异常 / ChromaDB 异常

全部 Mock，不调用真实 Embedding / ChromaDB。
"""

from unittest.mock import Mock

from tools.rag_tool import (
    TOP_K,
    query_knowledge_base,
)

# ============================================================================
# Mock helpers
# ============================================================================


def _mock_collection(count: int = 5, documents=None, metadatas=None, distances=None):
    """创建模拟 ChromaDB Collection。"""
    collection = Mock()
    collection.count.return_value = count

    if documents is None:
        documents = [
            "论文标题应该准确、简洁，并符合学术论文写作规范。",
            "论文摘要应该概括研究目的、方法和主要结论。",
        ]
    if metadatas is None:
        metadatas = [
            {
                "chunk_id": 1,
                "header_2": "论文标题",
                "header_3": "标题格式",
                "category": "academic",
                "source": "academic.md",
            },
            {
                "chunk_id": 2,
                "header_2": "摘要",
                "header_3": "摘要要求",
                "category": "academic",
                "source": "academic.md",
            },
        ]
    if distances is None:
        distances = [0.123, 0.234]

    collection.query.return_value = {
        "documents": [documents],
        "metadatas": [metadatas],
        "distances": [distances],
    }
    return collection


def _setup_rag_mocks(monkeypatch, collection=None):
    """统一设置 RAG 工具所需的全部 Mock。"""
    monkeypatch.setattr("tools.rag_tool.validate_config", lambda: None)
    monkeypatch.setattr("tools.rag_tool.embed_query", lambda query: [0.1, 0.2, 0.3])
    if collection is not None:
        monkeypatch.setattr("tools.rag_tool.get_chroma_collection", lambda: collection)


# ============================================================================
# 1. Tool 基本属性
# ============================================================================


def test_query_knowledge_base_is_langchain_tool():
    """query_knowledge_base 应由 @tool 装饰，具备 name / description / invoke。"""

    assert hasattr(query_knowledge_base, "invoke")
    assert query_knowledge_base.name == "query_knowledge_base"
    assert query_knowledge_base.description
    assert "知识库" in query_knowledge_base.description
    assert "Top-3" in query_knowledge_base.description


# ============================================================================
# 2. 正常检索
# ============================================================================


def test_query_normal_retrieval(monkeypatch):
    """正常查询返回 Top-K 结果，包含成功标记与检索内容。"""

    collection = _mock_collection(count=5)
    _setup_rag_mocks(monkeypatch, collection)

    result = query_knowledge_base.invoke({"query": "论文标题格式要求是什么？"})

    assert result.startswith("[工具执行成功]")
    assert "共检索到 2 个相关文本块" in result
    assert "论文标题应该准确" in result
    assert "论文摘要应该概括" in result


def test_query_uses_top_k_for_n_results(monkeypatch):
    """collection.query 的 n_results 应使用 TOP_K（受 collection.count 约束）。"""

    collection = _mock_collection(count=10)
    _setup_rag_mocks(monkeypatch, collection)

    query_knowledge_base.invoke({"query": "论文标题格式要求是什么？"})

    kwargs = collection.query.call_args.kwargs
    assert kwargs["n_results"] == TOP_K
    assert TOP_K == 3


# ============================================================================
# 3. 返回结果格式
# ============================================================================


def test_query_result_contains_metadata(monkeypatch):
    """检索结果应包含 Chunk ID / H2 / H3 / 相似度距离。"""

    collection = _mock_collection(count=2)
    _setup_rag_mocks(monkeypatch, collection)

    result = query_knowledge_base.invoke({"query": "论文规范"})

    assert "Chunk ID：1" in result
    assert "H2：论文标题" in result
    assert "H3：标题格式" in result
    assert "相似度距离：0.123" in result
    assert "Chunk ID：2" in result


def test_query_result_contains_original_query(monkeypatch):
    """返回结果应包含用户原始 Query。"""

    collection = _mock_collection(count=2)
    _setup_rag_mocks(monkeypatch, collection)

    query = "论文摘要应该怎么写？"
    result = query_knowledge_base.invoke({"query": query})

    assert f"知识库检索问题：{query}" in result


# ============================================================================
# 4. 边界 / 异常
# ============================================================================


def test_query_empty_collection(monkeypatch):
    """ChromaDB Collection 为空时返回结构化失败信息，不执行 query。"""

    collection = _mock_collection(count=0)
    _setup_rag_mocks(monkeypatch, collection)

    result = query_knowledge_base.invoke({"query": "论文规范"})

    assert result.startswith("[工具执行失败]")
    assert "知识库当前没有任何向量数据" in result
    collection.query.assert_not_called()


def test_query_empty_query(monkeypatch):
    """空 Query 应进入失败处理流程。"""

    _setup_rag_mocks(monkeypatch)

    def mock_embed_query(query):
        raise ValueError("知识库查询问题不能为空。")

    monkeypatch.setattr("tools.rag_tool.embed_query", mock_embed_query)

    result = query_knowledge_base.invoke({"query": ""})

    assert result.startswith("[工具执行失败]")
    assert "知识库查询问题不能为空" in result


def test_query_embedding_error(monkeypatch):
    """Embedding API 出错时返回结构化失败信息。"""

    _setup_rag_mocks(monkeypatch)

    def mock_embed_query(query):
        raise RuntimeError("Embedding API 调用失败")

    monkeypatch.setattr("tools.rag_tool.embed_query", mock_embed_query)

    result = query_knowledge_base.invoke({"query": "论文规范"})

    assert result.startswith("[工具执行失败]")
    assert "Embedding API 调用失败" in result


def test_query_chromadb_error(monkeypatch):
    """ChromaDB 获取 Collection 失败时返回结构化失败信息。"""

    monkeypatch.setattr("tools.rag_tool.validate_config", lambda: None)
    monkeypatch.setattr("tools.rag_tool.embed_query", lambda query: [0.1, 0.2, 0.3])
    monkeypatch.setattr(
        "tools.rag_tool.get_chroma_collection",
        Mock(side_effect=RuntimeError("ChromaDB 连接失败")),
    )

    result = query_knowledge_base.invoke({"query": "论文规范"})

    assert result.startswith("[工具执行失败]")
    assert "ChromaDB 连接失败" in result


def test_query_no_documents(monkeypatch):
    """ChromaDB 返回空 documents 时返回结构化失败信息。"""

    collection = _mock_collection(
        count=5,
        documents=[],
        metadatas=[],
        distances=[],
    )
    _setup_rag_mocks(monkeypatch, collection)

    result = query_knowledge_base.invoke({"query": "完全不存在的问题"})

    assert result.startswith("[工具执行失败]")
    assert "知识库没有找到" in result
