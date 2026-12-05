"""
OmniPlanner Token Counter。

功能：
    使用 tiktoken 对文本进行本地 Token 数量估算。

说明：
    DeepSeek API 的真实 Token 消耗应优先使用 API response
    返回的 usage 字段进行统计。

    本模块主要用于：
        1. Context Compressor 的本地阈值判断
        2. RAG 文本长度预估
        3. 开发阶段 Token 分析

    当前使用 cl100k_base 作为通用估算编码器。
    它可以对中文、英文及混合文本进行 Token 估算，
    但不应将其视为 DeepSeek API usage 的精确值。
"""

from __future__ import annotations

import tiktoken

# ============================================================================
# Token Encoder
# ============================================================================

# cl100k_base 是目前较通用的 Tokenizer。
# 用于 Context Compressor 的本地估算，
# 不用于替代 DeepSeek API 返回的真实 usage。
_ENCODER = tiktoken.get_encoding("cl100k_base")


# ============================================================================
# Public API
# ============================================================================


def count_tokens(text: str) -> int:
    """
    统计文本的 Token 数量。

    Args:
        text:
            需要统计 Token 的文本。

    Returns:
        int:
            文本对应的 Token 数量。

    Raises:
        TypeError:
            text 不是字符串时抛出。
    """

    if not isinstance(text, str):
        raise TypeError("text 必须是字符串。")

    if not text:
        return 0

    return len(_ENCODER.encode(text))
