"""Data preparation regression: real export code, fake upstream data, temporary outputs."""

import importlib
import json
import os
from pathlib import Path


def test_demo_runtime_llm_settings_remain_local(monkeypatch):
    import core.llm as llm_module
    import demo_live_api

    seen = []
    monkeypatch.setattr(
        llm_module, "ChatDeepSeek", lambda **kwargs: seen.append(kwargs)
    )
    old = os.getenv("DEEPSEEK_API_KEY")
    demo_live_api._get_llm(
        demo_live_api.LLMConfig(
            api_key="test-only-runtime-key",
            model="demo-model",
            base_url="https://example.com",
        )
    )
    assert seen[0]["api_key"] == "test-only-runtime-key"
    assert seen[0]["model"] == "demo-model"
    assert seen[0]["base_url"] == "https://example.com"
    assert seen[0]["max_retries"] == 2
    assert "extra_body" not in seen[0]
    assert os.getenv("DEEPSEEK_API_KEY") == old


def test_default_llm_preserves_full_settings(monkeypatch):
    import core.llm as llm_module

    seen = []
    monkeypatch.setattr(
        llm_module, "ChatDeepSeek", lambda **kwargs: seen.append(kwargs)
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only-default-key")
    llm_module.get_llm()
    assert seen[0]["max_retries"] == 3
    assert seen[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_scifact_default_paths():
    preparation = importlib.import_module("evaluation.rag.dataset.prepare_scifact")
    root = Path(__file__).resolve().parents[1]
    assert preparation.PROJECT_ROOT == root
    assert preparation.DATASET_JSON_PATH == root / "evaluation/rag/dataset/dataset.json"
    assert preparation.QRELS_JSON_PATH == root / "evaluation/rag/dataset/qrels.json"


def test_scifact_export_can_rebuild_elsewhere_without_overwriting_dataset(
    monkeypatch, tmp_path
):
    preparation = importlib.import_module("evaluation.rag.dataset.prepare_scifact")

    def fake_load_dataset(name, config=None, *, split):
        if config == "corpus":
            return [{"_id": "12345", "title": "Demo paper", "text": "Demo abstract"}]
        raise AssertionError("corpus-only must not download queries or qrels")

    monkeypatch.setattr(preparation, "load_dataset", fake_load_dataset)
    for name in (
        "SCIFACT_OUTPUT_DIR",
        "RAG_EVAL_DIR",
        "DATASET_JSON_PATH",
        "QRELS_JSON_PATH",
    ):
        monkeypatch.setattr(preparation, name, getattr(preparation, name))
    reviewed = tmp_path / "evaluation/rag/dataset/dataset.json"
    reviewed.parent.mkdir(parents=True)
    reviewed.write_text(json.dumps({"reviewed": True}), encoding="utf-8")
    preparation.main(["--output-root", str(tmp_path), "--corpus-only"])
    article = tmp_path / "rag_doc/academic/scifact/scifact_12345.md"
    assert "Demo abstract" in article.read_text(encoding="utf-8")
    assert json.loads(reviewed.read_text(encoding="utf-8")) == {"reviewed": True}
