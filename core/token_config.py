"""
OmniPlanner Token Optimization 配置。

- 使用 Pydantic 统一管理 Token Optimization 策略开关。
- 配置来源统一为 .env。
- 业务代码通过 token_optimization_config 获取配置。
- Conversation History Compression 当前仅预留配置接口，
  实际 Memory Compressor 待后续实现。
"""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# 加载项目根目录下的 .env
load_dotenv()


class TokenOptimizationConfig(BaseModel):
    """Token Optimization 策略统一配置模型。"""

    rag_context_compression: bool = Field(
        default=False,
        description="是否启用 RAG Context Compression",
    )

    query_rewrite: bool = Field(
        default=False,
        description="是否启用 RAG Query Rewrite",
    )

    tool_response_compression: bool = Field(
        default=False,
        description="是否启用 Tool Response Compression",
    )

    error_message_compression: bool = Field(
        default=False,
        description="是否启用 Error Message Compression",
    )

    conversation_history_compression: bool = Field(
        default=False,
        description="是否启用 Conversation History Compression（待实现）",
    )


def _load_bool_env(name: str, default: bool = False) -> bool:
    """从环境变量读取布尔配置。"""

    value = os.getenv(name)

    if value is None:
        return default

    return value.strip().lower() in {"true", "1", "yes", "on"}


_request_config: ContextVar[TokenOptimizationConfig | None] = ContextVar(
    "token_optimization_request_config",
    default=None,
)


class _ConfigView:
    """保持已有属性读取接口，按请求读取 Pydantic 配置；默认值不被请求改写。"""

    def __init__(self, defaults: TokenOptimizationConfig):
        object.__setattr__(self, "_defaults", defaults)

    def __getattr__(self, name):
        return getattr(_request_config.get() or self._defaults, name)

    def __setattr__(self, name, value):
        # 保留原有默认配置设置/测试 monkeypatch 接口。
        setattr(self._defaults, name, value)

    def __delattr__(self, name):
        # unittest.mock.patch temporarily removes non-local proxy attributes
        # before restoring their defaults. Match the former BaseModel interface.
        delattr(self._defaults, name)


token_optimization_config = _ConfigView(
    TokenOptimizationConfig(
        rag_context_compression=_load_bool_env("TOKEN_RAG_CONTEXT_COMPRESSION"),
        query_rewrite=_load_bool_env("TOKEN_QUERY_REWRITE"),
        tool_response_compression=_load_bool_env("TOKEN_TOOL_RESPONSE_COMPRESSION"),
        error_message_compression=_load_bool_env("TOKEN_ERROR_MESSAGE_COMPRESSION"),
        conversation_history_compression=_load_bool_env(
            "TOKEN_CONVERSATION_HISTORY_COMPRESSION"
        ),
    )
)


@contextmanager
def override_token_config(
    overrides: dict[str, bool],
) -> Generator[None]:
    """
    按请求临时覆盖 Token Optimization 配置。

    用于前端在单次请求中临时启用/关闭某项优化策略，
    不修改 .env，也不持久化到 Redis。

    Args:
        overrides: 字段名 -> 布尔值。仅覆盖存在的字段。

    用法：
        with override_token_config({"query_rewrite": True}):
            run_agent(...)
    """
    values = token_optimization_config.model_dump()
    values.update({
        name: bool(value) for name, value in overrides.items() if name in values
    })
    token = _request_config.set(TokenOptimizationConfig.model_validate(values))
    try:
        yield
    finally:
        _request_config.reset(token)
