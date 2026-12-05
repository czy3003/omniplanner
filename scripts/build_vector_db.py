"""
OmniPlanner - 多文档增量 ChromaDB 向量数据库构建。

数据流：

知识库目录 / 单文件
        ↓
utils.text_splitter
        ↓
Markdown → Documents + Metadata
        ↓
document_id + content_hash
        ↓
判断文档状态
   ┌──────────┬────────────┬────────────┐
   │ NEW      │ UNCHANGED  │ UPDATED    │
   ↓          ↓            ↓
Embedding    SKIP       删除旧 Chunk
   ↓                       ↓
Upsert                  Embedding
                           ↓
                         Upsert
                           ↓
                     ChromaDB

默认知识库目录：

rag_doc/
├── academic/
│   ├── *.md
│   └── scifact/
│       └── *.md（多层嵌套，递归扫描）
├── finance/
│   └── *.md
└── *.md

category 由 utils.text_splitter 以 rag_doc 为锚点推导，
取文件相对 rag_doc 的第一层目录名（支持任意层级嵌套）：
    rag_doc/academic/a.md                 → academic
    rag_doc/academic/scifact/b.md         → academic（不是 scifact）
    rag_doc/finance/c.md                  → finance
    rag_doc/d.md                          → NONE

运行方式：

1. 默认批处理整个 rag_doc：

    uv run python -m scripts.build_vector_db

2. 指定单文件：

    uv run python -m scripts.build_vector_db \
        --mode file \
        --path "rag_doc/academic/test.md"

3. 指定目录批处理：

    uv run python -m scripts.build_vector_db \
        --mode batch \
        --path "rag_doc"

4. 指定 category：

    category 由文件目录自动推导，不需要通过 CLI 指定。

5. 清理 ChromaDB 中已经从知识库目录删除的文档：

    uv run python -m scripts.build_vector_db --cleanup
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

import chromadb
import dashscope
from dotenv import load_dotenv

from utils.text_splitter import (
    DEFAULT_KNOWLEDGE_DIR,
    discover_markdown_files,
    split_markdown_file,
)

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

EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_db",
)

# ChromaDB Server 模式配置（替代 PersistentClient，避免 Windows 上 HNSW 索引损坏）。
# 通过 `uv run chroma run --path ./chroma_db --port 8001` 启动服务端。
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8001"))

COLLECTION_NAME = "omniplanner_knowledge_base"

BATCH_SIZE = 10

# 从 .env 读取切片参数
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))


# ============================================================================
# 配置检查
# ============================================================================


def validate_config() -> None:
    """
    检查 Embedding 与 ChromaDB 所需配置。
    """

    missing = []

    if not EMBEDDING_API_KEY:
        missing.append("EMBEDDING_API_KEY")

    if not EMBEDDING_MODEL:
        missing.append("EMBEDDING_MODEL")

    if missing:
        raise RuntimeError("缺少必要的 Embedding 环境变量：" + ", ".join(missing))

    print("[PASS] Embedding 环境变量检查通过")
    print(f"[INFO] Embedding Model : {EMBEDDING_MODEL}")
    print("[INFO] Embedding Provider: DashScope")
    print(f"[INFO] ChromaDB Path   : {get_chroma_persist_path()}")


# ============================================================================
# ChromaDB
# ============================================================================


def get_chroma_persist_path() -> Path:
    """
    获取 ChromaDB 持久化目录。

    相对路径统一解释为相对于项目根目录。
    """

    persist_directory = Path(CHROMA_PERSIST_DIRECTORY)

    if not persist_directory.is_absolute():
        persist_directory = PROJECT_ROOT / persist_directory

    return persist_directory.resolve()


def create_chroma_collection():
    """
    创建或获取统一的 ChromaDB Collection。

    所有领域文档统一进入：
        omniplanner_knowledge_base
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

    return client, collection


# ============================================================================
# 文件 Hash
# ============================================================================


def calculate_file_hash(file_path: Path) -> str:
    """
    根据 Markdown 文件内容计算 SHA-256。

    content_hash 用于判断：
        同一个 document_id 的文件内容是否发生变化。
    """

    content = file_path.read_bytes()

    return hashlib.sha256(content).hexdigest()


# ============================================================================
# Document ID
# ============================================================================


def get_document_id(documents: list[Any]) -> str:
    """
    从 text_splitter 返回的 Documents 中获取 document_id。

    同一个文件生成的所有 Chunk 应拥有相同 document_id。
    """

    if not documents:
        raise ValueError("Documents 为空，无法获取 document_id。")

    document_id = documents[0].metadata.get("document_id")

    if not document_id:
        raise ValueError("Document 缺少 document_id Metadata。")

    return str(document_id)


# ============================================================================
# Embedding
# ============================================================================


def embed_documents(
    texts: list[str],
) -> list[list[float]]:
    """
    将多个文本块转换为 Embedding 向量。

    使用 DashScope TextEmbedding API。
    """

    if not texts:
        return []

    all_embeddings: list[list[float]] = []

    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(
        0,
        len(texts),
        BATCH_SIZE,
    ):
        batch = texts[i : i + BATCH_SIZE]

        batch_number = (i // BATCH_SIZE) + 1

        print(
            f"[INFO] Embedding batch "
            f"{batch_number}/{total_batches} "
            f"({len(batch)} 个文本块)"
        )

        response = dashscope.TextEmbedding.call(
            api_key=EMBEDDING_API_KEY,
            model=EMBEDDING_MODEL,
            input=batch,
            text_type="document",
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Embedding API 调用失败：{response.code} - {response.message}"
            )

        embeddings = response.output.get("embeddings")

        if not embeddings:
            raise RuntimeError("Embedding API 返回结果中没有 embeddings。")

        batch_embeddings = [item["embedding"] for item in embeddings]

        if len(batch_embeddings) != len(batch):
            raise RuntimeError(
                "Embedding Batch 返回数量异常："
                f"input={len(batch)}, "
                f"embeddings={len(batch_embeddings)}"
            )

        all_embeddings.extend(batch_embeddings)

    return all_embeddings


# ============================================================================
# ChromaDB 文档查询
# ============================================================================


def get_existing_document(
    collection,
    document_id: str,
) -> dict[str, Any]:
    """
    查询 ChromaDB 中指定 document_id 的已有 Chunk。

    Returns:
        {
            "ids": [...],
            "metadatas": [...]
        }
    """

    results = collection.get(
        where={
            "document_id": document_id,
        },
        include=[
            "metadatas",
        ],
    )

    return {
        "ids": results.get("ids", []),
        "metadatas": results.get(
            "metadatas",
            [],
        ),
    }


# ============================================================================
# 文档状态
# ============================================================================


def determine_document_status(
    collection,
    document_id: str,
    content_hash: str,
) -> str:
    """
    判断文档状态。

    Returns:
        NEW
        UNCHANGED
        UPDATED
    """

    existing = get_existing_document(
        collection=collection,
        document_id=document_id,
    )

    ids = existing["ids"]

    if not ids:
        return "NEW"

    metadatas = existing["metadatas"]

    if not metadatas:
        return "UPDATED"

    existing_hash = metadatas[0].get("content_hash")

    if existing_hash == content_hash:
        return "UNCHANGED"

    return "UPDATED"


# ============================================================================
# 删除文档旧 Chunk
# ============================================================================


def delete_document_from_collection(
    collection,
    document_id: str,
) -> int:
    """
    删除 ChromaDB 中属于指定 document_id 的全部 Chunk。

    Returns:
        删除的 Chunk 数量。
    """

    existing = get_existing_document(
        collection=collection,
        document_id=document_id,
    )

    ids = existing["ids"]

    if not ids:
        return 0

    collection.delete(
        ids=ids,
    )

    return len(ids)


# ============================================================================
# ChromaDB Upsert
# ============================================================================


def upsert_documents(
    collection,
    documents,
    vectors: list[list[float]],
    content_hash: str,
) -> int:
    """
    将 Documents + Embeddings 写入 ChromaDB。

    Chunk ID 使用：

        document_id-chunk-{chunk_id}

    保证不同文件之间不会产生 ID 冲突。
    """

    if len(documents) != len(vectors):
        raise ValueError(
            "Documents 与 Embeddings 数量不一致："
            f"documents={len(documents)}, "
            f"vectors={len(vectors)}"
        )

    ids = []

    texts = []

    metadatas = []

    for document in documents:
        metadata = dict(document.metadata)

        document_id = metadata.get("document_id")

        chunk_id = metadata.get("chunk_id")

        if not document_id:
            raise ValueError("Document 缺少 document_id Metadata。")

        if chunk_id is None:
            raise ValueError("Document 缺少 chunk_id Metadata。")

        chunk_db_id = f"{document_id}-chunk-{chunk_id}"

        metadata["content_hash"] = content_hash

        ids.append(chunk_db_id)

        texts.append(document.page_content)

        metadatas.append(metadata)

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
    )

    return len(ids)


# ============================================================================
# 单文件构建
# ============================================================================


def process_single_file(
    collection,
    file_path: Path,
) -> str:
    """
    处理一个 Markdown 文件。

    Returns:
        NEW / UNCHANGED / UPDATED
    """

    file_path = file_path.resolve()

    print("\n" + "-" * 80)
    print(f"File: {file_path.name}")
    print("-" * 80)

    print(f"[INFO] Source Path : {file_path}")

    content_hash = calculate_file_hash(file_path)

    print(f"[INFO] Content Hash: {content_hash[:16]}...")

    # ------------------------------------------------------------------------
    # 先切片获取 document_id。
    #
    # 这里仍然必须调用 text_splitter。
    # 但对于 UNCHANGED 文件，下面会在 Embedding 前直接跳过。
    # ------------------------------------------------------------------------

    documents = split_markdown_file(
        file_path=file_path,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    if not documents:
        raise RuntimeError(f"文件没有生成任何 Chunk：{file_path}")

    document_id = get_document_id(documents)

    category = documents[0].metadata.get(
        "category",
        "NONE",
    )

    print(f"[INFO] Document ID : {document_id}")

    print(f"[INFO] Category    : {category}")

    print(f"[INFO] Chunks      : {len(documents)}")

    status = determine_document_status(
        collection=collection,
        document_id=document_id,
        content_hash=content_hash,
    )

    # ------------------------------------------------------------------------
    # UNCHANGED
    # ------------------------------------------------------------------------

    if status == "UNCHANGED":
        existing = get_existing_document(
            collection=collection,
            document_id=document_id,
        )

        print("[SKIP] 文档内容未变化，跳过向量化。")

        print(f"[INFO] Existing Chunks: {len(existing['ids'])}")

        return "UNCHANGED"

    # ------------------------------------------------------------------------
    # UPDATED
    # ------------------------------------------------------------------------

    if status == "UPDATED":
        print("[UPDATE] 检测到文档内容变化。")

        deleted_count = delete_document_from_collection(
            collection=collection,
            document_id=document_id,
        )

        print(f"[INFO] Deleted old Chunks: {deleted_count}")

    # ------------------------------------------------------------------------
    # NEW / UPDATED → Embedding
    # ------------------------------------------------------------------------

    texts = [document.page_content for document in documents]

    print(f"[INFO] 开始 Embedding：{len(texts)} 个文本块")

    vectors = embed_documents(texts)

    if len(vectors) != len(documents):
        raise RuntimeError("Embedding 数量与 Document 数量不一致。")

    # ------------------------------------------------------------------------
    # Upsert
    # ------------------------------------------------------------------------

    inserted_count = upsert_documents(
        collection=collection,
        documents=documents,
        vectors=vectors,
        content_hash=content_hash,
    )

    if status == "NEW":
        print(f"[PASS] 新文档入库完成：{inserted_count} 个 Chunks")
    else:
        print(f"[PASS] 文档更新完成：{inserted_count} 个 Chunks")

    return status


# ============================================================================
# 文件发现
# ============================================================================


def resolve_source_files(
    mode: str,
    path: str | Path | None,
) -> list[Path]:
    """
    根据 mode/path 获取待处理 Markdown 文件。

    mode=file:
        指定一个 Markdown 文件。

    mode=batch:
        递归扫描指定目录下所有 Markdown 文件。
    """

    if path is None:
        path = DEFAULT_KNOWLEDGE_DIR

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if mode == "file":
        if not path.exists():
            raise FileNotFoundError(f"指定文件不存在：{path}")

        if not path.is_file():
            raise ValueError(f"--mode file 要求 path 是文件：{path}")

        if path.suffix.lower() != ".md":
            raise ValueError(f"只支持 Markdown 文件：{path}")

        return [path]

    if mode == "batch":
        if not path.exists():
            raise FileNotFoundError(f"指定目录不存在：{path}")

        if not path.is_dir():
            raise ValueError(f"--mode batch 要求 path 是目录：{path}")

        return discover_markdown_files(
            path=path,
            recursive=True,
        )

    raise ValueError(f"不支持的 mode：{mode}")


# ============================================================================
# Cleanup
# ============================================================================


def cleanup_orphan_documents(
    collection,
    knowledge_dir: Path,
) -> int:
    """
    删除 ChromaDB 中已经不存在于知识库目录的文档。

    这是显式 cleanup 操作，不在普通构建流程中自动执行。
    """

    knowledge_dir = knowledge_dir.resolve()

    current_files = discover_markdown_files(
        path=knowledge_dir,
        recursive=True,
    )

    current_document_ids = set()

    from utils.text_splitter import generate_document_id

    for file_path in current_files:
        current_document_ids.add(generate_document_id(file_path))

    results = collection.get(
        include=[
            "metadatas",
        ],
    )

    all_metadatas = results.get(
        "metadatas",
        [],
    )

    orphan_document_ids = set()

    for metadata in all_metadatas:
        document_id = metadata.get("document_id")

        if document_id and document_id not in current_document_ids:
            orphan_document_ids.add(str(document_id))

    deleted_chunks = 0

    for document_id in sorted(orphan_document_ids):
        count = delete_document_from_collection(
            collection=collection,
            document_id=document_id,
        )

        deleted_chunks += count

        print(f"[CLEANUP] 删除孤儿文档：{document_id}")

        print(f"[CLEANUP] Deleted Chunks: {count}")

    print(
        f"[INFO] Cleanup 完成："
        f"{len(orphan_document_ids)} 个文档，"
        f"{deleted_chunks} 个 Chunks"
    )

    return deleted_chunks


# ============================================================================
# CLI
# ============================================================================


def parse_args():
    """
    解析命令行参数。
    """

    parser = argparse.ArgumentParser(
        description=("OmniPlanner Incremental ChromaDB Builder")
    )

    parser.add_argument(
        "--mode",
        choices=[
            "file",
            "batch",
        ],
        default="batch",
        help=("处理模式：file=单文件，batch=递归批处理目录。"),
    )

    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help=("文件或目录路径。默认使用 rag_doc。"),
    )

    parser.add_argument(
        "--cleanup",
        action="store_true",
        help=("删除 ChromaDB 中已经不存在于 rag_doc 的孤儿文档。"),
    )

    return parser.parse_args()


# ============================================================================
# Main
# ============================================================================
# 更新和初始化uv run python -m scripts.build_vector_db
# 清除db中的旧数据uv run python -m scripts.build_vector_db --cleanup


def main() -> None:
    """
    主入口。
    """

    args = parse_args()

    print("\n" + "=" * 80)
    print("OmniPlanner - Incremental Vector Database Builder")
    print("=" * 80)

    validate_config()

    _, collection = create_chroma_collection()

    print(f"\n[INFO] Collection : {COLLECTION_NAME}")

    print(f"[INFO] Existing Chunks: {collection.count()}")

    # ------------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------------

    if args.cleanup:
        cleanup_path = Path(args.path) if args.path else DEFAULT_KNOWLEDGE_DIR

        if not cleanup_path.is_absolute():
            cleanup_path = PROJECT_ROOT / cleanup_path

        cleanup_orphan_documents(
            collection=collection,
            knowledge_dir=cleanup_path,
        )

        print("\n" + "=" * 80)
        print("Cleanup 完成")
        print("=" * 80)

        return

    # ------------------------------------------------------------------------
    # 文件发现
    # ------------------------------------------------------------------------

    files = resolve_source_files(
        mode=args.mode,
        path=args.path,
    )

    if not files:
        print("\n[WARN] 没有发现任何 Markdown 文件。")
        return

    print(f"\n[INFO] Found Markdown Files: {len(files)}")

    # ------------------------------------------------------------------------
    # 处理文件
    # ------------------------------------------------------------------------

    new_count = 0
    updated_count = 0
    skipped_count = 0
    failed_count = 0

    for index, file_path in enumerate(
        files,
        start=1,
    ):
        print(f"\n[{index}/{len(files)}] {file_path}")

        try:
            status = process_single_file(
                collection=collection,
                file_path=file_path,
            )

            if status == "NEW":
                new_count += 1

            elif status == "UPDATED":
                updated_count += 1

            elif status == "UNCHANGED":
                skipped_count += 1

        except Exception as exc:
            failed_count += 1

            print(f"[ERROR] 文件处理失败：{file_path}")

            print(f"[ERROR] {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("Build Summary")
    print("=" * 80)

    print(f"Total Files : {len(files)}")

    print(f"New         : {new_count}")

    print(f"Updated     : {updated_count}")

    print(f"Skipped     : {skipped_count}")

    print(f"Failed      : {failed_count}")

    print(f"Collection  : {COLLECTION_NAME}")

    print(f"Total Chunks: {collection.count()}")

    print("=" * 80)

    if failed_count == 0:
        print("Vector Database Build: PASS")
    else:
        print("Vector Database Build: COMPLETED WITH ERRORS")

    print("=" * 80)


if __name__ == "__main__":
    main()
