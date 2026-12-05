"""
evaluation/rag/dataset/prepare_scifact.py

将 BEIR/SciFact 数据集准备为 OmniPlanner 可用的 RAG 实验素材。

流程：

    BEIR/SciFact
        ↓
    load_dataset()
        ↓
    ├── corpus  → Markdown → rag_doc/academic/scifact/*.md
    ├── queries → JSON    → evaluation/rag/dataset/dataset.json
    └── qrels   → JSON    → evaluation/rag/dataset/qrels.json

运行方式：

    uv run python -m evaluation.rag.dataset.prepare_scifact --corpus-only

目录约定：

    omniplanner/
    ├── rag_doc/
    │   └── academic/
    │       └── scifact/
    │           ├── scifact_00001.md
    │           └── ...
    └── evaluation/
        └── rag/
            └── dataset/
                ├── dataset.json
                ├── qrels.json
                └── prepare_scifact.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ============================================================================
# 路径配置
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SCIFACT_OUTPUT_DIR = PROJECT_ROOT / "rag_doc" / "academic" / "scifact"

RAG_EVAL_DIR = PROJECT_ROOT / "evaluation" / "rag" / "dataset"

DATASET_JSON_PATH = RAG_EVAL_DIR / "dataset.json"

QRELS_JSON_PATH = RAG_EVAL_DIR / "qrels.json"

# ============================================================================
# 常量
# ============================================================================

DATASET_NAME = "BeIR/scifact"

SOURCE_LABEL = "BEIR-SciFact"


# ============================================================================
# 工具函数
# ============================================================================


def ensure_directories() -> None:
    """
    确保输出目录存在。

    - rag_doc/academic/scifact/  ：不存在则创建
    - evaluation/rag/            ：不存在则创建
    """

    SCIFACT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RAG_EVAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"[INFO] Markdown 输出目录 : {SCIFACT_OUTPUT_DIR}")
    print(f"[INFO] RAG 实验目录     : {RAG_EVAL_DIR}")


def normalize_doc_id(raw_id: Any) -> str:
    """
    将 SciFact 原始 _id 规范化为 5 位数字字符串。

    例如：
        4983    → "04983"
        "123"   → "00123"
        "abc"   → "abc"（保底，不强制数字）
    """

    raw_str = str(raw_id)

    if raw_str.isdigit():
        return raw_str.zfill(5)

    return raw_str


def build_markdown(
    doc_id: str,
    title: str,
    text: str,
) -> str:
    """
    根据 SciFact document 生成 Markdown 内容。

    结构：

        ---
        document_id: scifact_xxxxx
        source: BEIR-SciFact
        ---

        # Title

        Text...
    """

    title = (title or "").strip()
    text = (text or "").strip()

    if not title:
        title = f"SciFact Document {doc_id}"

    front_matter = f"---\ndocument_id: scifact_{doc_id}\nsource: {SOURCE_LABEL}\n---\n"

    body = f"# {title}\n\n{text}\n"

    return front_matter + "\n" + body


# ============================================================================
# Corpus → Markdown
# ============================================================================


def export_corpus_to_markdown() -> int:
    """
    读取 SciFact corpus 并逐条写入 Markdown。

    Returns:
        实际写入的文档数量。
    """

    print("\n" + "=" * 80)
    print("[STEP 1] 加载 SciFact corpus")
    print("=" * 80)

    corpus = load_dataset(
        DATASET_NAME,
        "corpus",
        split="corpus",
    )

    print(f"[INFO] corpus 样本数：{len(corpus)}")

    written = 0

    for record in corpus:
        raw_id = record.get("_id")
        title = record.get("title", "")
        text = record.get("text", "")

        if raw_id is None:
            continue

        doc_id = normalize_doc_id(raw_id)

        markdown_content = build_markdown(
            doc_id=doc_id,
            title=title,
            text=text,
        )

        output_path = SCIFACT_OUTPUT_DIR / f"scifact_{doc_id}.md"

        output_path.write_text(
            markdown_content,
            encoding="utf-8",
        )

        written += 1

    print(f"[PASS] 已写入 Markdown 文档：{written} 个")
    print(f"[INFO] 输出目录：{SCIFACT_OUTPUT_DIR}")

    return written


# ============================================================================
# Queries → dataset.json
# ============================================================================


def export_queries_to_json() -> int:
    """
    读取 SciFact queries 并写入 dataset.json。

    结构：

        {
            "dataset_name": "BEIR/SciFact",
            "source": "BEIR-SciFact",
            "queries": [
                {"_id": "...", "text": "...", "title": "..."},
                ...
            ]
        }
    """

    print("\n" + "=" * 80)
    print("[STEP 2] 加载 SciFact queries")
    print("=" * 80)

    queries = load_dataset(
        DATASET_NAME,
        "queries",
        split="queries",
    )

    print(f"[INFO] queries 样本数：{len(queries)}")

    query_list = []

    for record in queries:
        query_list.append({
            "_id": str(record.get("_id", "")),
            "text": record.get("text", ""),
            "title": record.get("title", ""),
        })

    payload = {
        "dataset_name": DATASET_NAME,
        "source": SOURCE_LABEL,
        "num_queries": len(query_list),
        "queries": query_list,
    }

    DATASET_JSON_PATH.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[PASS] 已写入 queries：{len(query_list)} 条")
    print(f"[INFO] 输出文件：{DATASET_JSON_PATH}")

    return len(query_list)


# ============================================================================
# Qrels → qrels.json
# ============================================================================


def export_qrels_to_json() -> int:
    """
    读取 SciFact qrels 并写入 qrels.json。

    结构：

        {
            "dataset_name": "BEIR/SciFact",
            "source": "BEIR-SciFact",
            "num_qrels": N,
            "qrels": {
                "query_id": {
                    "doc_id": score,
                    ...
                },
                ...
            }
        }
    """

    print("\n" + "=" * 80)
    print("[STEP 3] 加载 SciFact qrels")
    print("=" * 80)

    qrels = load_dataset("BeIR/scifact-qrels", split="test")

    print(f"[INFO] qrels 样本数：{len(qrels)}")

    qrels_map: dict[str, dict[str, int]] = {}

    for record in qrels:
        query_id = str(record.get("query-id", ""))
        doc_id = str(record.get("corpus-id", ""))
        score = int(record.get("score", 0))

        if not query_id or not doc_id:
            continue

        qrels_map.setdefault(query_id, {})[doc_id] = score

    payload = {
        "dataset_name": DATASET_NAME,
        "source": SOURCE_LABEL,
        "num_qrels": len(qrels),
        "qrels": qrels_map,
    }

    QRELS_JSON_PATH.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[PASS] 已写入 qrels：{len(qrels)} 条")
    print(f"[INFO] 输出文件：{QRELS_JSON_PATH}")

    return len(qrels)


# ============================================================================
# Main
# ============================================================================


def main(argv: list[str] | None = None) -> None:
    """
    SciFact 数据准备主入口。
    """

    parser = argparse.ArgumentParser(description="Download and export BEIR SciFact")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Output project root; defaults to this project",
    )
    parser.add_argument(
        "--corpus-only",
        action="store_true",
        help="Download corpus only; preserve reviewed queries and qrels",
    )
    args = parser.parse_args(argv)
    global SCIFACT_OUTPUT_DIR, RAG_EVAL_DIR, DATASET_JSON_PATH, QRELS_JSON_PATH
    output_root = args.output_root.resolve()
    SCIFACT_OUTPUT_DIR = output_root / "rag_doc" / "academic" / "scifact"
    RAG_EVAL_DIR = output_root / "evaluation" / "rag" / "dataset"
    DATASET_JSON_PATH = RAG_EVAL_DIR / "dataset.json"
    QRELS_JSON_PATH = RAG_EVAL_DIR / "qrels.json"

    print("\n" + "=" * 80)
    print("OmniPlanner - SciFact Dataset Preparation")
    print("=" * 80)

    ensure_directories()

    corpus_count = export_corpus_to_markdown()

    query_count = export_queries_to_json() if not args.corpus_only else "preserved"

    qrels_count = export_qrels_to_json() if not args.corpus_only else "preserved"

    print("\n" + "=" * 80)
    print("SciFact Preparation Summary")
    print("=" * 80)
    print(f"Corpus Markdown : {corpus_count}")
    print(f"Queries         : {query_count}")
    print(f"Qrels           : {qrels_count}")
    print(f"Markdown Dir    : {SCIFACT_OUTPUT_DIR}")
    print(f"Dataset JSON    : {DATASET_JSON_PATH}")
    print(f"Qrels JSON      : {QRELS_JSON_PATH}")
    print("=" * 80)
    print("SciFact Preparation: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
