"""
Markdown 文档文本切片工具。

功能：
1. 按 Markdown H2/H3 标题识别文档层级。
2. 使用 RecursiveCharacterTextSplitter 控制 Chunk 大小。
3. 保留 H2/H3 标题信息作为 Metadata。
4. 支持直接运行当前文件进行本地测试。
5. 可直接被 RAG / ChromaDB 构建流程复用。
6. 一个文件对应一组 Chunk，每个 Chunk 携带 source/category/document_id 等元数据。
7. document_id 必须稳定，供 ChromaDB 判断"这是哪个文档"。
"""

import hashlib
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# 项目根目录：
# utils/text_splitter.py
#      ↓
# omniplanner/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 默认测试文档
DEFAULT_KNOWLEDGE_DIR = PROJECT_ROOT / "rag_doc"
DEFAULT_TEST_FILE = (
    DEFAULT_KNOWLEDGE_DIR
    / "academic"
    / "test-学术论文写作规范与发表指南（完整版 v2.0）.md"
)
# 从 .env 读取切片参数
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))


def generate_document_id(file_path: str | Path) -> str:
    """
    根据文件路径生成稳定的 document_id。

    document_id 负责识别文档身份。
    它不能直接代表"文档内容版本"。
    后面 build_vector_db.py 还需要计算 content_hash，
    负责判断同一个 document_id 下内容有没有发生变化。

    Args:
        file_path: 文件路径。

    Returns:
        str: 16 位十六进制字符串，作为 document_id。
    """

    path = Path(file_path).resolve()
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]


def get_document_category(
    file_path: str | Path,
    root_dir: str | Path | None = None,
) -> str:
    """
    推导文档 category。

    规则：以知识库根目录（rag_doc）为锚点，取文件相对根目录的
    第一层目录名，即"从文件向上找到 rag_doc 的直接子目录"。
    支持任意层级嵌套，例如：

        rag_doc/academic/a.md                 → academic
        rag_doc/finance/b.md                  → finance
        rag_doc/academic/scifact/x.md         → academic（不是 scifact）
        rag_doc/a.md                          → NONE

    Args:
        file_path: Markdown 文件路径。
        root_dir: 知识库根目录。不提供时默认使用 DEFAULT_KNOWLEDGE_DIR；
                  文件不在默认知识库目录下时（如 --mode file 指定外部
                  文件），回退为文件直接父目录名。

    Returns:
        str: category 名称，根目录文件返回 "NONE"。
    """

    file_path = Path(file_path).resolve()

    if root_dir is None:
        default_root = DEFAULT_KNOWLEDGE_DIR.resolve()

        try:
            relative_path = file_path.relative_to(default_root)
        except ValueError:
            # 文件不在默认 rag_doc 下，回退为旧的"直接父目录名"行为。
            parent = file_path.parent

            if parent.name == "rag_doc":
                return "NONE"

            return parent.name
    else:
        root_dir = Path(root_dir).resolve()
        relative_path = file_path.relative_to(root_dir)

    if len(relative_path.parts) == 1:
        return "NONE"

    return relative_path.parts[0]


def generate_chunk_id(
    document_id: str,
    chunk_index: int,
) -> str:
    """
    生成稳定的 Chunk ID。

    Chunk ID 由 document_id 和 chunk_index 组合而成，
    保证不同文档之间的 Chunk ID 不会重复。

    Args:
        document_id: 文档 ID。
        chunk_index: 文档内部第几个 Chunk（从 1 开始）。

    Returns:
        str: 例如 "abc123-chunk-1"。
    """

    return f"{document_id}-chunk-{chunk_index}"


def discover_markdown_files(
    path: str | Path,
    recursive: bool = True,
) -> list[Path]:
    """
    发现 Markdown 文件。

    如果 path 是文件，检查是否为 .md 文件，是则返回 [path]。
    如果 path 是目录，默认递归扫描目录及其子目录下的 *.md 文件。

    知识库目录约定按分类组织子目录（academic/、finance/、hr/...），
    因此批处理默认递归扫描，无需额外参数。

    Args:
        path: 文件或目录路径。
        recursive: 是否递归扫描子目录，默认 True。

    Returns:
        list[Path]: Markdown 文件路径列表。

    Raises:
        FileNotFoundError: 路径不存在。
    """

    target = Path(path)

    if not target.exists():
        raise FileNotFoundError(f"路径不存在：{target}")

    if target.is_file():
        if target.suffix.lower() == ".md":
            return [target]
        return []

    if target.is_dir():
        if recursive:
            return sorted(target.rglob("*.md"))
        return sorted(target.glob("*.md"))

    return []


def split_markdown(
    markdown_text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """
    将 Markdown 文本按照 H2/H3 标题进行结构化切分，
    再进一步按照 Chunk Size 进行递归切分。

    Args:
        markdown_text: Markdown 原始文本。
        chunk_size: 每个文本块的最大字符数。
        chunk_overlap: 相邻文本块之间的重叠字符数。

    Returns:
        list[Document]:
            LangChain Document 列表。
            每个 Document 包含：
            - page_content: 切片后的正文
            - metadata: H2/H3 标题层级信息
    """
    if not markdown_text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能小于 0")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    # 第一步：
    # 按 Markdown 标题结构进行切分。
    #
    # strip_headers=False：
    # 保留 H2/H3 标题文本在 page_content 中。
    # 同时 MarkdownHeaderTextSplitter 仍然会将标题层级
    # 保存到 metadata 中。
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("##", "header_2"),
            ("###", "header_3"),
        ],
        strip_headers=False,
    )

    header_documents = header_splitter.split_text(markdown_text)

    # 第二步：
    # 对按照 H2/H3 得到的 Document 再进行递归字符切分。
    #
    # 这样可以同时满足：
    # - Markdown 层级结构
    # - Chunk Size 控制
    # - Chunk Overlap
    #
    # keep_separator=True：
    # 尽量保留原始 Markdown 分隔符。
    character_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            " ",
            "",
        ],
        keep_separator=True,
    )

    documents = character_splitter.split_documents(header_documents)

    # 为每个 Chunk 增加统一的基础 Metadata，
    # 方便后续 ChromaDB 建库以及调试。
    for index, document in enumerate(documents, start=1):
        document.metadata["chunk_id"] = index
        document.metadata["chunk_size"] = len(document.page_content)

    return documents


def split_markdown_file(
    file_path: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    root_dir: str | Path | None = None,
) -> list[Document]:
    """
    读取 Markdown 文件并完成文本切片。

    在切片完成后，统一添加文档级 Metadata：
    - document_id
    - source
    - category

    Args:
        file_path: Markdown 文件路径。
        chunk_size: 每个文本块的最大字符数。
        chunk_overlap: 相邻文本块之间的重叠字符数。
        root_dir: 知识库根目录。提供时按相对该目录的第一层目录名
                  推导 category；不提供时默认锚定项目 rag_doc 目录
                  （rag_doc 的直接子目录名即为 category，支持多层嵌套）。

    Returns:
        list[Document]: 切分后的 LangChain Document 列表。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 文件内容为空。
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Markdown 文件不存在：{path}")

    if not path.is_file():
        raise ValueError(f"指定路径不是文件：{path}")

    markdown_text = path.read_text(encoding="utf-8")

    if not markdown_text.strip():
        raise ValueError(f"Markdown 文件内容为空：{path}")

    documents = split_markdown(
        markdown_text=markdown_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # 生成文档级 Metadata
    document_id = generate_document_id(path)
    category = get_document_category(
        file_path=path,
        root_dir=root_dir,
    )
    source = path.name

    for document in documents:
        document.metadata["document_id"] = document_id
        document.metadata["source"] = source
        document.metadata["category"] = category

    return documents


def print_documents(documents: list[Document]) -> None:
    """
    将切片结果格式化输出到终端，方便本地验证。
    """

    print("=" * 80)
    print(f"切片完成，共生成 {len(documents)} 个文本块")
    print("=" * 80)

    if not documents:
        print("没有生成任何文本块。")
        return

    chunk_sizes = []

    for document in documents:
        chunk_id = document.metadata.get("chunk_id")
        chunk_size = document.metadata.get("chunk_size")

        header_2 = document.metadata.get("header_2", "无")
        header_3 = document.metadata.get("header_3", "无")

        source = document.metadata.get("source", "无")
        category = document.metadata.get("category", "无")
        document_id = document.metadata.get("document_id", "无")

        chunk_sizes.append(chunk_size)

        print(f"\n{'-' * 80}")
        print(f"Source      : {source}")
        print(f"Category    : {category}")
        print(f"Document ID : {document_id}")
        print(f"Chunk #     : {chunk_id}")
        print(f"Chunk Size  : {chunk_size}")
        print(f"H2 Metadata : {header_2}")
        print(f"H3 Metadata : {header_3}")
        print(f"{'-' * 80}")
        print(document.page_content)

    print(f"\n{'=' * 80}")
    print("统计信息")
    print(f"{'=' * 80}")

    print(f"Chunk 数量 : {len(documents)}")
    print(f"最小长度  : {min(chunk_sizes)}")
    print(f"最大长度  : {max(chunk_sizes)}")
    print(f"平均长度  : {sum(chunk_sizes) / len(chunk_sizes):.2f}")


def validate_documents(
    documents: list[Document],
    chunk_size: int = 500,
    expected_min_size: int = 300,
) -> bool:
    """
    对切片结果进行基础检查。

    注意：
    300-500 字是目标范围。
    Markdown 天然存在短标题、短列表、短章节，因此最后一个 Chunk
    或某些结构性 Chunk 可能小于 300。

    因此这里检查：
    1. 是否成功生成 Chunk。
    2. 是否存在 Metadata。
    3. 最大 Chunk 是否没有超过 chunk_size。
    4. 是否存在 H2/H3 Metadata。
    5. 是否存在 document_id、source、category Metadata。
    """

    if not documents:
        print("\n[FAIL] 没有生成任何文本块。")
        return False

    # 检查最大 Chunk 是否超过设定上限。
    oversized_chunks = [
        document for document in documents if len(document.page_content) > chunk_size
    ]

    if oversized_chunks:
        print(
            f"\n[FAIL] 存在 {len(oversized_chunks)} 个 Chunk 超过 {chunk_size} 字符。"
        )
        return False

    # 检查 Metadata。
    missing_metadata = [
        document for document in documents if "chunk_id" not in document.metadata
    ]

    if missing_metadata:
        print("\n[FAIL] 存在 Chunk 缺少 chunk_id Metadata。")
        return False

    # 检查文档级 Metadata。
    missing_document_metadata = [
        document
        for document in documents
        if (
            "document_id" not in document.metadata
            or "source" not in document.metadata
            or "category" not in document.metadata
        )
    ]

    if missing_document_metadata:
        print("\n[FAIL] 存在 Chunk 缺少 document_id/source/category Metadata。")
        return False

    # 检查是否识别出了 H2/H3。
    header_metadata_count = sum(
        1
        for document in documents
        if (document.metadata.get("header_2") or document.metadata.get("header_3"))
    )

    if header_metadata_count == 0:
        print("\n[FAIL] 没有检测到 H2/H3 Metadata。")
        return False

    # 统计落在目标范围内的 Chunk。
    target_chunks = [
        document
        for document in documents
        if expected_min_size <= len(document.page_content) <= chunk_size
    ]

    print("\n[PASS] 基础切片检查通过。")
    print(f"[INFO] 总 Chunk 数量：{len(documents)}")
    print(
        f"[INFO] {expected_min_size}-{chunk_size} 字符范围内：{len(target_chunks)} 个"
    )
    print(f"[INFO] 包含 H2/H3 Metadata：{header_metadata_count} 个")

    return True


if __name__ == "__main__":
    """
    本地测试入口。

    支持三种模式：
    1. 默认模式：使用 DEFAULT_TEST_FILE。
    2. 单文件模式：--mode file --path <file_path>
    3. 批处理模式：--mode batch --path <dir_path>

    后续将本模块作为 RAG 工具使用时，
    import 本文件不会执行这里的测试代码。
    """

    import argparse

    parser = argparse.ArgumentParser(description="Markdown 文档文本切片工具")

    parser.add_argument(
        "--mode",
        choices=["file", "batch"],
        default=None,
        help="运行模式：file=单文件，batch=批处理目录。默认使用 DEFAULT_TEST_FILE。",
    )

    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="文件或目录路径。",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("OmniPlanner Markdown Text Splitter Test")
    print("=" * 80)

    if args.mode is None:
        # 默认模式：使用 DEFAULT_TEST_FILE
        test_files = [DEFAULT_TEST_FILE]
        print(f"\n默认测试文件：{test_files[0]}")
    elif args.mode == "file":
        if args.path is None:
            print("\n[ERROR] --mode file 需要指定 --path 参数。")
            exit(1)
        test_files = [Path(args.path)]
        print(f"\n单文件模式：{test_files[0]}")
    elif args.mode == "batch":
        if args.path is None:
            print("\n[ERROR] --mode batch 需要指定 --path 参数。")
            exit(1)
        test_files = discover_markdown_files(path=args.path)
        print(f"\n批处理模式：发现 {len(test_files)} 个 Markdown 文件")
        for file_path in test_files:
            print(f"  - {file_path}")
        if not test_files:
            print("\n[ERROR] 批处理未发现任何 Markdown 文件。")
            exit(1)

    all_passed = True

    for test_file in test_files:
        print(f"\n{'#' * 80}")
        print(f"处理文件：{test_file}")
        print(f"{'#' * 80}")

        try:
            documents = split_markdown_file(
                file_path=test_file,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )

            print_documents(documents)

            passed = validate_documents(
                documents=documents,
                chunk_size=CHUNK_SIZE,
                expected_min_size=300,
            )

            if not passed:
                all_passed = False

        except Exception as exc:
            print("\n" + "=" * 80)
            print("Text Splitter 测试结果：ERROR")
            print(f"错误类型：{type(exc).__name__}")
            print(f"错误信息：{exc}")
            print("=" * 80)
            all_passed = False

    print("\n" + "=" * 80)

    if all_passed:
        print("Text Splitter 测试结果：PASS")
        print("可以进入 ChromaDB 向量库任务。")
    else:
        print("Text Splitter 测试结果：FAIL")
        print("需要继续检查 Markdown 结构或 Chunk 参数。")

    print("=" * 80)
