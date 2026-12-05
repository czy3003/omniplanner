"""
LLM 统一配置入口。

职责：
1. 创建 LLM 实例
2. 统一管理模型参数
3. 给需要调用 LLM 的文件提供同一个入口

使用 DeepSeek 官方 LangChain 集成，可扩展：
- LangSmith tracing
- 多模型切换
- streaming
"""

import os

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

load_dotenv()


class LLMRuntimeConfig(BaseModel):
    """Per-call settings; credentials never enter global environment variables."""

    model: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    )
    api_key: str | None = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY"), repr=False
    )
    base_url: str | None = Field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL"))
    temperature: float = 0
    max_tokens: int = 8192
    timeout: int = 60
    max_retries: int = 3
    disable_thinking: bool = True


def get_llm(config: LLMRuntimeConfig | None = None):
    """
    获取LLM实例

    返回：
        ChatDeepSeek对象

    使用：
        extractor.py
        agent.py
    """

    effective = config or LLMRuntimeConfig()
    arguments = effective.model_dump(exclude={"disable_thinking"}, exclude_none=True)
    if effective.disable_thinking:
        arguments["extra_body"] = {"thinking": {"type": "disabled"}}
    return ChatDeepSeek(**arguments)
