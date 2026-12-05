"""
pytest 配置文件
配置测试环境的模块搜索路径和共享 fixtures
"""

import os
import sys

import pytest

# 添加项目根目录到 Python 搜索路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


def pytest_configure(config):
    """pytest 初始化配置"""
    print(f"[pytest] 项目根目录已添加到搜索路径: {project_root}")


def pytest_addoption(parser):
    parser.addoption(
        "--run-live-llm", action="store_true", help="Run paid model extraction tests"
    )
    parser.addoption(
        "--run-local-api",
        action="store_true",
        help="Run service tests against local API/Redis (may use paid LLM)",
    )
    parser.addoption(
        "--run-feishu-writes",
        action="store_true",
        help="Run real Feishu authentication, calendar and table writes",
    )


def pytest_collection_modifyitems(config, items):
    """Opt in to external integrations; local Redis rules stay in the default suite."""
    gates = {
        "test_extractor.py": "--run-live-llm",
        "test_api_batch.py": "--run-local-api",
        "test_feishu_client.py": "--run-feishu-writes",
    }
    for item in items:
        option = gates.get(item.path.name)
        if option and not config.getoption(option):
            item.add_marker(
                pytest.mark.skip(reason=f"Explicit opt-in required: {option}")
            )
