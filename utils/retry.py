"""
通用重试工具。

提供：
1. retry_on_rate_limit
   - 检测返回值或异常中的 429 / rate limit
   - 指数退避：1s -> 2s -> 4s
   - 最多重试 3 次

2. retry_on_exception
   - 用于邮件等临时性外部服务异常
   - 指数退避：1s -> 2s -> 4s
   - 最多重试 3 次
"""

from __future__ import annotations

import functools
import os
import re
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from core.token_config import token_optimization_config

P = ParamSpec("P")
R = TypeVar("R")
# 从环境变量读取重试配置          # ← 新增
MAX_RETRY_ATTEMPTS = int(os.getenv("MAX_RETRY_ATTEMPTS", "3"))
RETRY_BACKOFF_FACTOR = float(os.getenv("RETRY_BACKOFF_FACTOR", "1.0"))


def _contains_rate_limit(value: Any) -> bool:
    """
    检测返回值中是否包含 429 或 rate limit。

    支持：
    - str
    - dict / list / tuple / set
    - 其他对象通过 str() 检测
    """

    if isinstance(value, str):
        text = value.lower()
        return "429" in text or "rate limit" in text

    if isinstance(value, dict):
        return any(
            _contains_rate_limit(key) or _contains_rate_limit(item)
            for key, item in value.items()
        )

    if isinstance(value, (list, tuple, set)):
        return any(_contains_rate_limit(item) for item in value)

    return _contains_rate_limit(str(value))


def _compress_error_message(error: str) -> str:
    """
    压缩最终 Tool Error。

    开启 Error Message Compression 后：
    - 保留 HTTP 状态码
    - 保留核心错误信息
    - 删除 URL、请求细节等冗余信息
    - 限制最终错误文本长度

    该函数只负责错误信息压缩，不负责重试。
    """

    if not token_optimization_config.error_message_compression:
        return error

    if not error:
        return "未知错误"

    text = str(error).strip()

    # 提取 HTTP 状态码，例如：
    # 429 Too Many Requests
    # 403 Forbidden
    # 500 Internal Server Error
    status_match = re.search(
        r"\b([1-5]\d{2})\s*([A-Za-z][A-Za-z ]*)?",
        text,
    )

    status_code = None
    status_message = None

    if status_match:
        status_code = status_match.group(1)
        status_message = (
            status_match.group(2).strip() if status_match.group(2) else None
        )

    # 删除 URL，避免把完整请求地址带入 Agent Context
    text = re.sub(
        r"https?://\S+",
        "",
        text,
    )

    # 清理常见的 HTTPX 异常前缀
    text = re.sub(
        r"^(Client error|Server error)\s*[:：]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\s+", " ", text).strip()

    # 如果能够识别 HTTP 状态码，优先保留：
    # HTTP 429 Too Many Requests
    # + 核心错误信息
    if status_code:
        prefix = f"HTTP {status_code}"

        if status_message:
            prefix += f" {status_message}"

        # 去除重复的状态码和状态描述
        text = re.sub(
            rf"\b{re.escape(status_code)}\b",
            "",
            text,
            count=1,
        ).strip()

        text = re.sub(
            re.escape(status_message or ""),
            "",
            text,
            count=1,
        ).strip()

        text = re.sub(r"\s+", " ", text).strip()

        if text:
            compressed = f"{prefix}: {text}"
        else:
            compressed = prefix

    else:
        # 没有 HTTP 状态码时直接保留核心错误文本
        compressed = text

    # 防止极端异常信息过长
    return compressed[:200]


def retry_on_rate_limit(
    max_retries: int = MAX_RETRY_ATTEMPTS,
    base_delay: float = RETRY_BACKOFF_FACTOR,
) -> Callable[[Callable[P, R]], Callable[P, R | dict[str, Any]]]:
    """
    当函数返回值或抛出的异常包含 429 / rate limit 时，
    自动进行指数退避重试。

    重试间隔：
        第1次重试：base_delay
        第2次重试：base_delay * 2
        第3次重试：base_delay * 4

    默认：
        max_retries = 3
        base_delay = 1 秒

    注意：
        max_retries 表示“额外重试次数”，
        因此最多执行 4 次。
    """

    if max_retries < 0:
        raise ValueError("max_retries 必须 >= 0")

    if base_delay < 0:
        raise ValueError("base_delay 必须 >= 0")

    def decorator(func: Callable[P, R]) -> Callable[P, R | dict[str, Any]]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs):
            last_result: R | None = None

            for attempt in range(max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                    last_result = result

                    # 当前调用成功且没有限流信息
                    if not _contains_rate_limit(result):
                        return result

                    # 已经达到最大重试次数
                    if attempt >= max_retries:
                        print(f"[重试] 已达到最大重试次数 {max_retries}，停止重试。")
                        if (
                            token_optimization_config.error_message_compression
                            and isinstance(result, dict)
                            and "error" in result
                        ):
                            result = {
                                **result,
                                "error": _compress_error_message(str(result["error"])),
                            }

                        return result

                    retry_number = attempt + 1
                    delay = base_delay * (2**attempt)

                    print(f"[重试] 第{retry_number}次重试，等待{delay:g}秒...")

                    time.sleep(delay)

                except Exception as exc:
                    error_text = str(exc)

                    # 普通异常不属于限流异常，直接返回错误
                    if not _contains_rate_limit(error_text):
                        return {
                            "success": False,
                            "error": _compress_error_message(error_text),
                        }

                    # 已经达到最大重试次数
                    if attempt >= max_retries:
                        print(f"[重试] 已达到最大重试次数 {max_retries}，停止重试。")
                        return {
                            "success": False,
                            "error": _compress_error_message(error_text),
                        }

                    retry_number = attempt + 1
                    delay = base_delay * (2**attempt)

                    print(f"[重试] 第{retry_number}次重试，等待{delay:g}秒...")

                    time.sleep(delay)

            return last_result

        return wrapper

    return decorator


def retry_on_exception(
    max_retries: int = MAX_RETRY_ATTEMPTS,
    base_delay: float = RETRY_BACKOFF_FACTOR,
) -> Callable[[Callable[P, R]], Callable[P, R | dict[str, Any]]]:
    """
    通用异常重试装饰器。

    用于邮件 SMTP 等外部服务的临时性连接异常。

    默认：
        第1次重试：1秒
        第2次重试：2秒
        第3次重试：4秒

    max_retries 表示额外重试次数，
    因此最多执行 4 次。
    """

    if max_retries < 0:
        raise ValueError("max_retries 必须 >= 0")

    if base_delay < 0:
        raise ValueError("base_delay 必须 >= 0")

    def decorator(func: Callable[P, R]) -> Callable[P, R | dict[str, Any]]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)

                except Exception as exc:
                    if attempt >= max_retries:
                        return {
                            "success": False,
                            "error": _compress_error_message(str(exc)),
                        }

                    retry_number = attempt + 1
                    delay = base_delay * (2**attempt)

                    print(f"[重试] 第{retry_number}次重试，等待{delay:g}秒...")

                    time.sleep(delay)

            return {
                "success": False,
                "error": "未知重试错误",
            }

        return wrapper

    return decorator
