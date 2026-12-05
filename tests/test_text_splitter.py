"""
tests/test_text_splitter.py

Markdown 文档文本切片工具测试。

覆盖：
1. category 自动推导（一级子目录 / 多层嵌套 / 根目录 / 默认锚点）
2. document_id 稳定性与区分度
3. Markdown H2/H3 切片 + Metadata
4. Chunk ID 连续递增 / chunk_size 准确性
5. 文件发现（递归 / 仅 .md）
6. 参数合法性校验
"""

from pathlib import Path

import pytest

from utils.text_splitter import (
    discover_markdown_files,
    generate_document_id,
    get_document_category,
    split_markdown_file,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def knowledge_dir(tmp_path: Path) -> Path:
    """
    创建测试知识库目录：

        rag_doc/
        ├── academic/
        │   ├── academic.md
        │   └── scifact/
        │       └── scifact.md（多层嵌套，category 仍为 academic）
        ├── finance/
        │   └── finance.md
        └── root.md
    """
    academic_dir = tmp_path / "rag_doc" / "academic"
    finance_dir = tmp_path / "rag_doc" / "finance"
    scifact_dir = academic_dir / "scifact"

    academic_dir.mkdir(parents=True)
    finance_dir.mkdir(parents=True)
    scifact_dir.mkdir(parents=True)

    (academic_dir / "academic.md").write_text(
        """# 学术规范

## 论文标题

论文标题需要符合学术写作规范。

### 标题格式

标题需要保持准确、规范。

## 摘要

摘要需要准确概括论文内容。
""",
        encoding="utf-8",
    )

    (scifact_dir / "scifact.md").write_text(
        """# SciFact 文献摘录

## 研究结论

该研究验证了多层嵌套目录下的 category 推导规则。

### 实验设计

嵌套子目录不应该成为独立的 category。
""",
        encoding="utf-8",
    )

    (finance_dir / "finance.md").write_text(
        """# 财务规范

## 差旅报销

员工出差可以按照公司规定申请差旅费用报销。

### 餐补标准

餐补按照公司财务制度执行。
""",
        encoding="utf-8",
    )

    (tmp_path / "rag_doc" / "root.md").write_text(
        """# 根目录文档

## 测试内容

这是直接位于知识库根目录的测试文档。
""",
        encoding="utf-8",
    )

    return tmp_path / "rag_doc"


# ============================================================================
# category
# ============================================================================


@pytest.mark.parametrize(
    "subdir, expected",
    [("academic", "academic"), ("finance", "finance")],
)
def test_get_document_category_from_subdir(knowledge_dir, subdir, expected):
    """子目录下文件的 category 为子目录名。"""
    file_path = knowledge_dir / subdir / f"{subdir}.md"
    assert (
        get_document_category(file_path=file_path, root_dir=knowledge_dir) == expected
    )


def test_get_document_category_root_file(knowledge_dir):
    """直接位于 rag_doc 下的文件 category 为 NONE。"""
    file_path = knowledge_dir / "root.md"
    assert get_document_category(file_path=file_path, root_dir=knowledge_dir) == "NONE"


def test_get_document_category_nested_subdir(knowledge_dir):
    """多层嵌套文件的 category 是 rag_doc 直接子目录名，而非最深层目录名。"""
    file_path = knowledge_dir / "academic" / "scifact" / "scifact.md"
    assert (
        get_document_category(file_path=file_path, root_dir=knowledge_dir) == "academic"
    )


def test_get_document_category_default_anchor(monkeypatch, knowledge_dir):
    """
    不传 root_dir 时（build_vector_db 的生产路径），
    默认以 rag_doc 为锚点推导 category。
    monkeypatch 常量后在临时目录中验证三种层级。
    """
    import utils.text_splitter as text_splitter_module

    monkeypatch.setattr(
        text_splitter_module,
        "DEFAULT_KNOWLEDGE_DIR",
        knowledge_dir,
    )

    # 多层嵌套 → rag_doc 直接子目录
    assert (
        get_document_category(knowledge_dir / "academic" / "scifact" / "scifact.md")
        == "academic"
    )

    # 一级子目录
    assert get_document_category(knowledge_dir / "finance" / "finance.md") == "finance"

    # rag_doc 根目录文件
    assert get_document_category(knowledge_dir / "root.md") == "NONE"


# ============================================================================
# document_id
# ============================================================================


def test_generate_document_id_is_stable(knowledge_dir):
    """同一文件多次生成 document_id 应一致。"""
    file_path = knowledge_dir / "academic" / "academic.md"
    assert generate_document_id(file_path) == generate_document_id(file_path)


def test_generate_document_id_distinguishes_files(knowledge_dir):
    """不同路径的文件即使同名也应生成不同 document_id。"""
    academic = knowledge_dir / "academic" / "academic.md"

    same_name_in_finance = knowledge_dir / "finance" / "academic.md"
    same_name_in_finance.write_text("finance document", encoding="utf-8")

    assert generate_document_id(academic) != generate_document_id(same_name_in_finance)


# ============================================================================
# Markdown split
# ============================================================================


def test_split_markdown_contains_header_metadata(knowledge_dir):
    """Chunk 应保留 H2/H3 Metadata。"""
    file_path = knowledge_dir / "academic" / "academic.md"

    documents = split_markdown_file(
        file_path=file_path,
        chunk_size=100,
        chunk_overlap=20,
        root_dir=knowledge_dir,
    )

    assert documents
    assert any(d.metadata.get("header_2") for d in documents)
    assert any(d.metadata.get("header_3") for d in documents)


def test_split_markdown_contains_required_metadata(knowledge_dir):
    """每个 Chunk 必须包含 source / category / document_id / chunk_id / chunk_size。"""
    file_path = knowledge_dir / "academic" / "academic.md"

    documents = split_markdown_file(
        file_path=file_path,
        chunk_size=100,
        chunk_overlap=20,
        root_dir=knowledge_dir,
    )

    assert documents
    for doc in documents:
        m = doc.metadata
        assert m.get("source")
        assert m.get("category") == "academic"
        assert m.get("document_id")
        assert m.get("chunk_id")
        assert m.get("chunk_size")


def test_chunk_id_is_sequential(knowledge_dir):
    """Chunk ID 应从 1 开始连续递增。"""
    file_path = knowledge_dir / "academic" / "academic.md"

    documents = split_markdown_file(
        file_path=file_path,
        chunk_size=80,
        chunk_overlap=10,
        root_dir=knowledge_dir,
    )

    chunk_ids = [d.metadata["chunk_id"] for d in documents]
    assert chunk_ids == list(range(1, len(documents) + 1))


def test_chunk_size_matches_content_length(knowledge_dir):
    """chunk_size Metadata 应与 page_content 实际字符长度一致。"""
    file_path = knowledge_dir / "academic" / "academic.md"

    documents = split_markdown_file(
        file_path=file_path,
        chunk_size=100,
        chunk_overlap=20,
        root_dir=knowledge_dir,
    )

    for doc in documents:
        assert doc.metadata["chunk_size"] == len(doc.page_content)


# ============================================================================
# File discovery
# ============================================================================


def test_discover_markdown_files_recursive(knowledge_dir):
    """递归扫描应发现 academic/scifact/finance/root 共 4 个 .md 文件。"""
    files = discover_markdown_files(path=knowledge_dir, recursive=True)
    names = {f.name for f in files}

    assert len(files) == 4
    assert {"academic.md", "scifact.md", "finance.md", "root.md"} == names


def test_discover_markdown_files_only_markdown(knowledge_dir):
    """文件发现应只返回 .md 文件，忽略 .txt 等。"""
    (knowledge_dir / "academic" / "test.txt").write_text(
        "this should be ignored",
        encoding="utf-8",
    )

    files = discover_markdown_files(path=knowledge_dir, recursive=True)
    assert all(f.suffix.lower() == ".md" for f in files)


# ============================================================================
# Error handling
# ============================================================================


def test_split_markdown_file_missing_file():
    """文件不存在时应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        split_markdown_file("rag_doc/not-exist.md")


def test_split_markdown_invalid_chunk_size(knowledge_dir):
    """chunk_size <= 0 应抛出 ValueError。"""
    with pytest.raises(ValueError):
        split_markdown_file(
            file_path=knowledge_dir / "academic" / "academic.md",
            chunk_size=0,
            chunk_overlap=0,
        )


def test_split_markdown_invalid_chunk_overlap(knowledge_dir):
    """chunk_overlap >= chunk_size 应抛出 ValueError。"""
    with pytest.raises(ValueError):
        split_markdown_file(
            file_path=knowledge_dir / "academic" / "academic.md",
            chunk_size=50,
            chunk_overlap=50,
        )
