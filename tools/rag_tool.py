"""
OmniPlanner RAG 知识库检索工具。

功能：
    将 ChromaDB 本地向量数据库封装为
    LangChain Agent 可以调用的知识检索 Tool。

特性：
    1. RAG Context Compression 可配置启停
    2. Query Rewrite 可配置启停
    3. 简单短 Query 不额外调用 DeepSeek
"""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
import dashscope
from dotenv import load_dotenv
from langchain_core.tools import tool

from core.token_config import token_optimization_config
from prompts.rag.compression import COMPRESS_RAG_CONTEXT_PROMPT
from prompts.rag.query_rewrite import QUERY_REWRITE_PROMPT
from utils.token_counter import count_tokens

# ============================================================================
# 项目路径
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


# ============================================================================
# 配置
# ============================================================================

EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_db",
)

# ChromaDB Server 模式配置（替代 PersistentClient，避免 Windows 上 HNSW 索引损坏）。
# 通过 `uv run chroma run --path ./chroma_db --port 8001` 启动服务端。
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8001"))

# 必须与 scripts/build_vector_db.py 保持一致。
COLLECTION_NAME = "omniplanner_knowledge_base"

# 先检索 Top-3，再根据 Context Token 数量决定是否压缩。
TOP_K = 3

# Context Compressor 触发阈值。
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "800"))

# Query Rewrite：
# 短 Query 不进行额外 LLM 调用。
# 这个阈值属于稳定的启发式规则，不属于外部服务配置。
SIMPLE_QUERY_MAX_LENGTH = 20


# ============================================================================
# 配置检查
# ============================================================================


def validate_config() -> None:
    """
    检查 RAG 知识库检索所需的环境变量。
    """

    missing = []

    if not EMBEDDING_API_KEY:
        missing.append("EMBEDDING_API_KEY")

    if not EMBEDDING_MODEL:
        missing.append("EMBEDDING_MODEL")

    if missing:
        raise RuntimeError("缺少必要的 RAG 环境变量：" + ", ".join(missing))


# ============================================================================
# ChromaDB
# ============================================================================


def get_chroma_collection():
    """
    初始化并获取 ChromaDB Collection。
    """

    # 使用 ChromaDB Server 模式（HttpClient），而非嵌入式 PersistentClient。
    # Server 模式在 Windows 上的 HNSW 持久化更稳定，避免索引损坏。
    client = chromadb.HttpClient(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "OmniPlanner RAG knowledge base",
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    return collection


# ============================================================================
# Query Rewrite
# ============================================================================


def is_simple_query(query: str) -> bool:
    """
    判断 Query 是否属于简单短查询。

    简单短 Query 不调用 DeepSeek，
    直接进入 Embedding 流程。

    Args:
        query:
            用户知识库查询。

    Returns:
        bool:
            True 表示简单 Query；
            False 表示需要进行 Query Rewrite。
    """

    normalized_query = " ".join(query.split())

    if not normalized_query:
        return True

    # 短查询直接使用原始 Query。
    if len(normalized_query) <= SIMPLE_QUERY_MAX_LENGTH:
        return True

    return False


def rewrite_query(query: str) -> str:
    """
    使用 DeepSeek 对复杂 RAG Query 进行改写。

    Query Rewrite 只负责优化检索表达，
    不负责回答用户问题。

    Args:
        query:
            用户原始知识库查询。

    Returns:
        str:
            改写后的检索 Query。

    Raises:
        RuntimeError:
            DeepSeek 调用失败时抛出。
    """

    from core.llm import get_llm

    llm = get_llm()

    prompt = QUERY_REWRITE_PROMPT.format(query=query)

    try:
        response = llm.invoke(prompt)

        content = getattr(response, "content", None)

        if not content:
            raise RuntimeError("Query Rewrite 未返回有效内容。")

        rewritten_query = str(content).strip()

        if not rewritten_query:
            raise RuntimeError("Query Rewrite 返回内容为空。")

        return rewritten_query

    except Exception as exc:
        raise RuntimeError(
            f"RAG Query Rewrite 调用失败：{type(exc).__name__}: {exc}"
        ) from exc


def prepare_query(query: str) -> tuple[str, bool]:
    """
    根据 Token Optimization 配置决定是否执行 Query Rewrite。

    简单 Query：
        直接使用原 Query，不调用 DeepSeek。

    复杂 Query：
        如果开启 Query Rewrite，则调用 DeepSeek。

    如果 Query Rewrite 关闭：
        始终使用原 Query。

    Args:
        query:
            用户原始知识库查询。

    Returns:
        tuple[str, bool]:
            第一个值为最终用于 Embedding 的 Query；
            第二个值表示是否执行了 Query Rewrite。
    """

    if not token_optimization_config.query_rewrite:
        print("[Query Rewrite] 当前配置关闭，使用原始 Query。")
        return query, False

    if is_simple_query(query):
        print("[Query Rewrite] 检测到简单短 Query，跳过 DeepSeek Rewrite。")
        return query, False

    print("[Query Rewrite] 检测到复杂 Query，调用 DeepSeek 进行改写。")

    try:
        rewritten_query = rewrite_query(query)

        print(f"[Query Rewrite] 原 Query：{query}")
        print(f"[Query Rewrite] 改写 Query：{rewritten_query}")

        return rewritten_query, True

    except Exception as exc:
        # Query Rewrite 本身失败时，
        # 回退到原始 Query，避免优化策略影响基础 RAG。
        print(f"[Query Rewrite] 改写失败，回退原始 Query：{type(exc).__name__}: {exc}")

        return query, False


# ============================================================================
# Query Embedding
# ============================================================================


def embed_query(query: str) -> list[float]:
    """
    使用 Embedding Model 将查询转换为向量。

    Args:
        query:
            用于向量检索的最终 Query。

    Returns:
        Query 对应的 Embedding 向量。
    """

    if not query.strip():
        raise ValueError("知识库查询问题不能为空。")

    response = dashscope.TextEmbedding.call(
        api_key=EMBEDDING_API_KEY,
        model=EMBEDDING_MODEL,
        input=query,
        text_type="query",
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Embedding API 调用失败：{response.code} - {response.message}"
        )

    embeddings = response.output.get("embeddings")

    if not embeddings:
        raise RuntimeError("Embedding API 返回结果中没有 embeddings。")

    return embeddings[0]["embedding"]


# ============================================================================
# Context Compressor
# ============================================================================


def compress_rag_context(text: str) -> str:
    """
    使用 DeepSeek 将 RAG 检索结果压缩为 200 字以内的要点。
    """

    from core.llm import get_llm

    llm = get_llm()

    prompt = COMPRESS_RAG_CONTEXT_PROMPT.format(text=text)

    try:
        response = llm.invoke(prompt)

        content = getattr(response, "content", None)

        if not content:
            raise RuntimeError("DeepSeek 摘要压缩未返回有效内容。")

        return str(content).strip()

    except Exception as exc:
        raise RuntimeError(
            f"RAG Context Compressor 调用失败：{type(exc).__name__}: {exc}"
        ) from exc


# ============================================================================
# RAG Tool
# ============================================================================


@tool
def query_knowledge_base(query: str) -> str:
    """
    从 OmniPlanner 本地知识库中检索与用户问题相关的知识内容。

    知识库可以包含多个不同领域的私有文档，例如公司规章制度、
    报销规范、学术论文写作规范、赛事资料、个人备忘录等。
    当用户需要查询知识库中的具体信息时使用此工具。

    工具会根据 Token Optimization 配置判断是否执行 Query Rewrite，
    然后使用最终 Query 进行向量检索。

    默认检索 Top-3 文本块。
    如果启用 RAG Context Compression 且 Context 超过 Token 阈值，
    则保留 Top-2 并使用 DeepSeek 压缩为 200 字以内的要点。

    Args:
        query:
            用户希望查询的自然语言问题。

    Returns:
        最相关的知识库文本块及其来源元数据。
    """

    try:
        validate_config()

        # ====================================================================
        # Query Rewrite
        # ====================================================================

        search_query, rewritten = prepare_query(query)

        if rewritten:
            print("[RAG] 使用 Rewrite 后的 Query 进行 Embedding。")
        else:
            print("[RAG] 使用原始 Query 进行 Embedding。")

        query_vector = embed_query(search_query)

        collection = get_chroma_collection()

        collection_count = collection.count()

        if collection_count == 0:
            return (
                "[工具执行失败] "
                "知识库当前没有任何向量数据，"
                "请先运行向量数据库构建脚本。"
            )

        # ====================================================================
        # ChromaDB Retrieval
        # ====================================================================

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(TOP_K, collection_count),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = results.get(
            "documents",
            [[]],
        )[0]

        metadatas = results.get(
            "metadatas",
            [[]],
        )[0]

        distances = results.get(
            "distances",
            [[]],
        )[0]

        if not documents:
            return "[工具执行失败] 知识库没有找到与当前问题相关的内容。"

        # ====================================================================
        # 构建 Top-K Context
        # ====================================================================

        retrieved_parts = []

        for index, (
            document,
            metadata,
            distance,
        ) in enumerate(
            zip(
                documents,
                metadatas,
                distances,
            ),
            start=1,
        ):
            retrieved_parts.extend([
                f"===== 检索结果 #{index} =====",
                (f"Chunk ID：{metadata.get('chunk_id', 'unknown')}"),
                (f"H2：{metadata.get('header_2', '无')}"),
                (f"H3：{metadata.get('header_3', '无')}"),
                f"相似度距离：{distance}",
                "",
                document,
                "",
            ])

        retrieved_context = "\n".join(retrieved_parts)

        context_tokens = count_tokens(retrieved_context)

        print(
            f"[Token Monitor] RAG Top-{len(documents)} Context Tokens: {context_tokens}"
        )

        # ====================================================================
        # RAG Context Compression
        # ====================================================================

        compression_enabled = token_optimization_config.rag_context_compression

        if (
            compression_enabled
            and context_tokens > MAX_CONTEXT_TOKENS
            and len(documents) >= 2
        ):
            selected_documents = documents[:2]

            selected_metadatas = metadatas[:2]

            selected_distances = distances[:2]

            selected_parts = []

            for index, (
                document,
                metadata,
                distance,
            ) in enumerate(
                zip(
                    selected_documents,
                    selected_metadatas,
                    selected_distances,
                ),
                start=1,
            ):
                selected_parts.extend([
                    f"===== 检索结果 #{index} =====",
                    (f"Chunk ID：{metadata.get('chunk_id', 'unknown')}"),
                    (f"H2：{metadata.get('header_2', '无')}"),
                    (f"H3：{metadata.get('header_3', '无')}"),
                    f"相似度距离：{distance}",
                    "",
                    document,
                    "",
                ])

            top2_context = "\n".join(selected_parts)

            print(
                f"[Context Compressor] RAG Context 超过 "
                f"{MAX_CONTEXT_TOKENS} Tokens，"
                f"Top-{len(documents)} → Top-2"
            )

            try:
                compressed_context = compress_rag_context(top2_context)

                result_parts = [
                    "[工具执行成功]",
                    f"知识库检索问题：{query}",
                ]

                if rewritten:
                    result_parts.append(f"Query Rewrite：{search_query}")

                result_parts.extend([
                    (f"RAG Context 原始 Token 数：{context_tokens}"),
                    ("已触发 Context Compressor，保留 Top-2 并压缩为 200 字以内要点。"),
                    "",
                    "===== Context Compressor 压缩结果 =====",
                    compressed_context,
                    "",
                ])

            except Exception as exc:
                # Compressor 自身失败时保留 Top-2 原始内容，
                # 防止优化策略影响基础 RAG。
                print(f"[Context Compressor] 摘要压缩失败：{type(exc).__name__}: {exc}")

                result_parts = [
                    "[工具执行成功]",
                    f"知识库检索问题：{query}",
                ]

                if rewritten:
                    result_parts.append(f"Query Rewrite：{search_query}")

                result_parts.extend([
                    (f"RAG Context 原始 Token 数：{context_tokens}"),
                    ("已触发 Context Compressor，保留 Top-2 原始文本。"),
                    "",
                    top2_context,
                ])

        else:
            # =================================================================
            # 未触发 Context Compression
            # =================================================================

            result_parts = [
                "[工具执行成功]",
                f"知识库检索问题：{query}",
            ]

            if rewritten:
                result_parts.append(f"Query Rewrite：{search_query}")

            if not compression_enabled:
                result_parts.append("RAG Context Compression 当前已关闭。")

            result_parts.extend([
                (
                    f"共检索到 {len(documents)} "
                    f"个相关文本块，"
                    f"Context Token 数："
                    f"{context_tokens}。"
                ),
                "",
                retrieved_context,
            ])

        return "\n".join(result_parts)

    except Exception as exc:
        return f"[工具执行失败] 知识库检索异常：{type(exc).__name__}: {exc}"


# ============================================================================
# Local Test
# ============================================================================


def main() -> None:
    """
    RAG Tool 独立测试入口。
    """

    print("=" * 80)
    print("OmniPlanner - RAG Knowledge Base Tool")
    print("=" * 80)

    try:
        validate_config()

        collection = get_chroma_collection()

        print(f"[INFO] ChromaDB Path：{CHROMA_PERSIST_DIRECTORY}")

        print(f"[INFO] Collection：{COLLECTION_NAME}")

        print(f"[INFO] Embedding Model：{EMBEDDING_MODEL}")

        print(f"[INFO] Collection Records：{collection.count()}")

        print(f"[INFO] Retrieval Top-K：{TOP_K}")

        print(f"[INFO] Query Rewrite：{token_optimization_config.query_rewrite}")

        print(
            "[INFO] RAG Context Compression："
            f"{token_optimization_config.rag_context_compression}"
        )

    except Exception as exc:
        print("\n========== 初始化失败 ==========")
        print(f"{type(exc).__name__}: {exc}")
        return

    print("\n请输入知识库查询问题。")
    print("输入 quit / exit 退出。")

    while True:
        query = input("\n[RAG] 请输入问题：").strip()

        if query.lower() in {
            "quit",
            "exit",
        }:
            print("RAG Tool 测试结束。")
            break

        if not query:
            continue

        try:
            result = query_knowledge_base.invoke({
                "query": query,
            })

            print("\n========== 检索结果 ==========")

            print(result)

        except Exception as exc:
            print("\n========== 测试异常 ==========")

            print(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
