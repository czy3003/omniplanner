"""
OmniPlanner Demo Live API — 独立轻量 Agent 服务（端口 8001）。

设计目标：
- 为 Demo Live 模式提供真实的 LLM 对话、邮件收发、飞书操作能力。
- 不依赖 Redis / ChromaDB / RAG / 完整 StateGraph / Memory Snapshot。
- 每次请求携带运行时凭证；服务端不持久化凭证，不写入全局环境变量。
- 邮件发送保留人工确认（HITL）流程，未确认不产生外部副作用。
- 统一错误诊断机制：每次失败都返回结构化、可执行、脱敏的诊断信息。

启动：
    python demo_live_api.py
默认端口：8001（可通过 DEMO_LIVE_API_PORT 环境变量覆盖）。

安全边界：
- 本服务设计用于本地可信环境。凭证通过 HTTPS/HTTP 请求体传输。
- 不在日志、异常或响应中暴露凭证。
- 请勿将本服务直接暴露到公网而不加身份验证。
"""

from __future__ import annotations

import os
import re
import socket
import sys
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# 确保能导入项目工具模块（tools/ 和 utils/）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.llm import LLMRuntimeConfig, get_llm  # noqa: E402
from tools.email_client import (  # noqa: E402
    IMAP_CONFIG_ROUTER,
    SMTP_CONFIG_ROUTER,
    EmailClientGateway,
)
from tools.feishu_client import FeishuClient  # noqa: E402

# ============================================================
# 配置
# ============================================================

DEMO_LIVE_API_PORT = int(os.getenv("DEMO_LIVE_API_PORT", "8001"))
MAX_AGENT_ITERATIONS = 6

app = FastAPI(title="OmniPlanner Demo Live API", version="1.1.0")

# 内存 HITL 任务存储：服务重启即清空，不持久化。
_hitl_tasks: dict[str, dict[str, Any]] = {}


# ============================================================
# 错误诊断枚举与模型
# ============================================================


class ErrorCategory(str, Enum):
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    AUTHENTICATION_ERROR = "AUTHENTICATION_ERROR"
    PERMISSION_ERROR = "PERMISSION_ERROR"
    EXTERNAL_SERVICE_ERROR = "EXTERNAL_SERVICE_ERROR"
    NETWORK_ERROR = "NETWORK_ERROR"
    LLM_API_ERROR = "LLM_API_ERROR"
    AGENT_PROTOCOL_ERROR = "AGENT_PROTOCOL_ERROR"
    TOOL_EXECUTION_ERROR = "TOOL_EXECUTION_ERROR"
    HITL_ERROR = "HITL_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


class ErrorStage(str, Enum):
    REQUEST_VALIDATION = "request_validation"
    LLM_INIT = "llm_init"
    LLM_REQUEST = "llm_request"
    AGENT_MESSAGE_HISTORY = "agent_message_history"
    TOOL_DISPATCH = "tool_dispatch"
    TOOL_EXECUTION = "tool_execution"
    EMAIL_SMTP_SEND = "email_smtp_send"
    EMAIL_IMAP_READ = "email_imap_read"
    FEISHU_API = "feishu_api"
    HITL_CONFIRMATION = "hitl_confirmation"
    RESPONSE_BUILD = "response_build"
    UNKNOWN = "unknown"


class Responsibility(str, Enum):
    AGENT_INTERNAL = "agent_internal"
    CONFIGURATION = "configuration"
    EXTERNAL_SERVICE = "external_service"
    NETWORK = "network"
    UNKNOWN = "unknown"


class ErrorDiagnosis(BaseModel):
    """统一错误诊断模型。所有字段均经过脱敏，可安全返回前端。"""

    error_code: str
    error_category: ErrorCategory
    error_stage: ErrorStage
    error_message: str
    diagnosis: str
    responsibility: Responsibility
    confidence: str = Field(..., description="high / medium / low")
    suggestions: list[str] = Field(default_factory=list)
    retryable: bool = False
    technical_details: Optional[str] = None


# ============================================================
# Pydantic 请求/响应模型
# ============================================================


class LLMConfig(BaseModel):
    api_key: str = Field(..., description="DeepSeek API Key")
    model: str = Field("deepseek-chat", description="模型名称")
    base_url: str = Field("https://api.deepseek.com", description="API Base URL")


class EmailConfig(BaseModel):
    user: str = Field("", description="邮箱账号")
    password: str = Field("", description="邮箱授权码/密码")
    smtp_host: str = Field("", description="自定义 SMTP 主机")
    smtp_port: int = Field(465, description="SMTP 端口")


class FeishuConfig(BaseModel):
    app_id: str = Field("", description="飞书应用 App ID")
    app_secret: str = Field("", description="飞书应用 App Secret")
    bitable_app_token: str = Field("", description="飞书多维表格 App Token")
    bitable_table_id: str = Field("", description="飞书多维表格 Table ID")
    calendar_id: str = Field("", description="飞书日历 ID")


class LiveConfig(BaseModel):
    llm: LLMConfig
    email: Optional[EmailConfig] = None
    feishu: Optional[FeishuConfig] = None


class AgentRunRequest(BaseModel):
    session_id: str
    instruction: str
    messages: list[dict] = Field(default_factory=list)
    config: LiveConfig


class AgentRunResponse(BaseModel):
    status: str  # COMPLETED / SUSPENDED / FAILED
    output: str
    token_usage: dict
    task_id: Optional[str] = None
    preview: Optional[str] = None
    receiver: Optional[str] = None
    subject: Optional[str] = None
    tool_calls: list[dict] = Field(default_factory=list)
    diagnosis: Optional[ErrorDiagnosis] = None


class EmailConfirmRequest(BaseModel):
    task_id: str
    user_action: str  # approved / rejected
    config: LiveConfig


class EmailConfirmResponse(BaseModel):
    status: str  # COMPLETED / REJECTED / FAILED
    message: str
    diagnosis: Optional[ErrorDiagnosis] = None


# ============================================================
# 工具函数
# ============================================================


def _mask_secret(value: str, keep: int = 4) -> str:
    """脱敏：仅保留前 keep 位，其余用 * 替代。用于日志/诊断。"""
    if not value:
        return ""
    if len(value) <= keep:
        return "*" * len(value)
    return value[:keep] + "*" * (len(value) - keep)


def _sanitize_exception_text(text: str) -> str:
    """对异常文本做通用脱敏：遮盖 API Key、邮箱授权码等。"""
    if not text:
        return ""
    # DeepSeek / OpenAI 风格 key
    text = re.sub(r"(sk-[A-Za-z0-9_-]{6,})", "sk-***", text)
    # Bearer token
    text = re.sub(r"(Bearer\s+)[A-Za-z0-9_\-\.]+", r"\1***", text)
    # 邮箱地址中的密码模式（password=xxx）
    text = re.sub(r"(password[=:]\s*)[^\s,;}]+", r"\1***", text, flags=re.IGNORECASE)
    # 授权码关键词
    text = re.sub(
        r"(auth(?:orization)?_code[=:]\s*)[^\s,;}]+",
        r"\1***",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _detect_email_account(email_user: str) -> str:
    """根据邮箱域名推断服务商（qq/126/163/custom）。"""
    if not email_user or "@" not in email_user:
        return "custom"
    domain = email_user.split("@")[-1].lower()
    if "qq" in domain:
        return "qq"
    if "126" in domain:
        return "126"
    if "163" in domain:
        return "163"
    return "custom"


# ============================================================
# 错误诊断构造器
# ============================================================


def _make_diagnosis(
    *,
    error_code: str,
    category: ErrorCategory,
    stage: ErrorStage,
    error_message: str,
    diagnosis: str,
    responsibility: Responsibility,
    confidence: str,
    suggestions: list[str],
    retryable: bool = False,
    technical_details: Optional[str] = None,
) -> ErrorDiagnosis:
    return ErrorDiagnosis(
        error_code=error_code,
        error_category=category,
        error_stage=stage,
        error_message=error_message,
        diagnosis=diagnosis,
        responsibility=responsibility,
        confidence=confidence,
        suggestions=suggestions,
        retryable=retryable,
        technical_details=technical_details,
    )


def _diagnose_llm_error(exc: Exception) -> ErrorDiagnosis:
    """诊断 LLM 调用错误，区分 API Key、模型、网络、限流等。"""
    raw = _sanitize_exception_text(str(exc))
    exc_type = type(exc).__name__

    # API Key / 认证失败（401）
    if (
        "401" in raw
        or "unauthorized" in raw.lower()
        or "invalid api key" in raw.lower()
    ):
        return _make_diagnosis(
            error_code="LLM_API_KEY_INVALID",
            category=ErrorCategory.LLM_API_ERROR,
            stage=ErrorStage.LLM_REQUEST,
            error_message="LLM 认证失败：API Key 无效或已被拒绝",
            diagnosis=(
                "LLM 服务返回认证失败响应。当前证据支持 API Key 无效、过期或无权限访问该模型。"
            ),
            responsibility=Responsibility.CONFIGURATION,
            confidence="high",
            suggestions=[
                "核对 DEEPSEEK_API_KEY 是否完整、无多余空格",
                "确认该 API Key 未过期且账户未欠费",
                "核对 DEEPSEEK_MODEL 是否为该 Key 支持的模型",
            ],
            retryable=False,
            technical_details=f"{exc_type}: {raw}",
        )

    # 模型不存在 / 不可用
    if "model" in raw.lower() and ("not found" in raw.lower() or "不存在" in raw):
        return _make_diagnosis(
            error_code="LLM_MODEL_UNAVAILABLE",
            category=ErrorCategory.LLM_API_ERROR,
            stage=ErrorStage.LLM_REQUEST,
            error_message="LLM 模型不可用",
            diagnosis="LLM 服务返回模型不存在或不可用，可能是模型名称拼写错误或该模型已下线。",
            responsibility=Responsibility.CONFIGURATION,
            confidence="high",
            suggestions=["核对 DEEPSEEK_MODEL 是否为有效模型名称（如 deepseek-chat）"],
            retryable=False,
            technical_details=f"{exc_type}: {raw}",
        )

    # 限流（429）
    if (
        "429" in raw
        or "rate limit" in raw.lower()
        or "too many requests" in raw.lower()
    ):
        return _make_diagnosis(
            error_code="LLM_RATE_LIMITED",
            category=ErrorCategory.LLM_API_ERROR,
            stage=ErrorStage.LLM_REQUEST,
            error_message="LLM 请求被限流",
            diagnosis="LLM 服务返回 429，表示单位时间内请求过多或并发超限。",
            responsibility=Responsibility.EXTERNAL_SERVICE,
            confidence="medium",
            suggestions=["等待一段时间后重试", "降低请求频率或并发数"],
            retryable=True,
            technical_details=f"{exc_type}: {raw}",
        )

    # 网络相关
    if isinstance(exc, (socket.timeout, TimeoutError, ConnectionError)) or any(
        k in raw.lower()
        for k in (
            "timeout",
            "timed out",
            "connection refused",
            "connection reset",
            "name or service not known",
            "getaddrinfo",
        )
    ):
        return _make_diagnosis(
            error_code="LLM_NETWORK_ERROR",
            category=ErrorCategory.NETWORK_ERROR,
            stage=ErrorStage.LLM_REQUEST,
            error_message="LLM 网络连接失败",
            diagnosis=(
                "LLM 请求在网络层失败。当前证据更支持网络连通性问题或服务暂时不可达，"
                "而非 API Key 错误。"
            ),
            responsibility=Responsibility.NETWORK,
            confidence="medium",
            suggestions=[
                "检查本地网络是否可访问外网",
                "核对 DEEPSEEK_BASE_URL 地址是否正确",
                "稍后重试；若持续失败，检查 DNS 与代理配置",
            ],
            retryable=True,
            technical_details=f"{exc_type}: {raw}",
        )

    # 服务端错误（5xx）
    if re.search(r"\b5\d{2}\b", raw):
        return _make_diagnosis(
            error_code="LLM_SERVER_ERROR",
            category=ErrorCategory.EXTERNAL_SERVICE_ERROR,
            stage=ErrorStage.LLM_REQUEST,
            error_message="LLM 服务端返回错误",
            diagnosis="LLM 服务返回 5xx 错误，属于服务端异常，非本 Agent 或配置问题。",
            responsibility=Responsibility.EXTERNAL_SERVICE,
            confidence="high",
            suggestions=["稍后重试；若持续，查看 LLM 服务商状态页"],
            retryable=True,
            technical_details=f"{exc_type}: {raw}",
        )

    # 未知 LLM 错误
    return _make_diagnosis(
        error_code="LLM_UNKNOWN_ERROR",
        category=ErrorCategory.LLM_API_ERROR,
        stage=ErrorStage.LLM_REQUEST,
        error_message=f"LLM 调用异常：{raw[:200]}",
        diagnosis=(
            "LLM 调用失败，但当前异常信息不足以确定具体根因。可能涉及 API Key、模型、"
            "网络或服务端问题。"
        ),
        responsibility=Responsibility.UNKNOWN,
        confidence="low",
        suggestions=[
            "查看技术详情中的异常信息",
            "核对 API Key、模型与 Base URL 配置",
            "确认网络可访问 LLM 服务",
        ],
        retryable=False,
        technical_details=f"{exc_type}: {raw}",
    )


def _classify_smtp_error_string(err_msg: str) -> str:
    """
    根据 SMTP 错误消息文本分类错误类型。
    由于 retry_on_exception 装饰器会吞掉异常并返回字符串，此处基于文本特征分类。
    """
    msg = (err_msg or "").lower()
    # 535 认证失败
    if "535" in msg or "authentication failed" in msg or "认证失败" in msg:
        return "AUTHENTICATION_ERROR"
    # 连接问题
    if any(
        k in msg
        for k in (
            "connection",
            "timed out",
            "timeout",
            "refused",
            "reset",
            "unreachable",
            "getaddrinfo",
            "name or service",
        )
    ):
        return "NETWORK_ERROR"
    # 收件人被拒
    if "550" in msg or "554" in msg or "recipient" in msg or "relay" in msg:
        return "EXTERNAL_SERVICE_ERROR"
    # 配置相关
    if "不支持" in msg or "unsupported" in msg or "配置" in msg:
        return "CONFIGURATION_ERROR"
    return "UNKNOWN_ERROR"


def _diagnose_smtp_error(
    exc: Exception, stage: ErrorStage = ErrorStage.EMAIL_SMTP_SEND
) -> ErrorDiagnosis:
    """诊断 SMTP 错误，重点识别 535 认证失败。"""
    raw = _sanitize_exception_text(str(exc))
    exc_type = type(exc).__name__
    error_type = _classify_smtp_error_string(raw)

    if error_type == "AUTHENTICATION_ERROR":
        return _make_diagnosis(
            error_code="SMTP_AUTH_FAILED",
            category=ErrorCategory.AUTHENTICATION_ERROR,
            stage=stage,
            error_message="SMTP 认证失败（535）",
            diagnosis=(
                "SMTP 服务器返回 535，明确拒绝了当前认证请求。"
                "当前证据支持邮箱账号或授权码不正确、SMTP 服务未启用、"
                "服务器地址/端口不匹配，或服务商实施了额外认证限制。"
                "尚无法仅凭 535 错误码确定具体根因。"
            ),
            responsibility=Responsibility.CONFIGURATION,
            confidence="medium",
            suggestions=[
                "核对完整邮箱账号（含域名）是否正确",
                "确认使用的是 SMTP 授权码而非邮箱登录密码",
                "在邮箱服务商后台确认 SMTP 服务已开启",
                "核对 SMTP 主机地址与端口（qq: smtp.qq.com:465；163: smtp.163.com:465；126: smtp.126.com:465）",
                "若以上均正确，检查服务商是否对当前连接来源或方式有限制",
            ],
            retryable=False,
            technical_details=f"{exc_type}: {raw}",
        )

    if error_type == "NETWORK_ERROR":
        return _make_diagnosis(
            error_code="SMTP_NETWORK_ERROR",
            category=ErrorCategory.NETWORK_ERROR,
            stage=stage,
            error_message="SMTP 网络连接失败",
            diagnosis="SMTP 连接在网络层失败，可能是主机地址错误、端口不通、网络不可达，或服务器主动断开连接。",
            responsibility=Responsibility.NETWORK,
            confidence="medium",
            suggestions=[
                "核对 SMTP 主机地址与端口",
                "确认本机网络可访问 SMTP 服务器（telnet/openssl 测试）",
                "检查是否被防火墙或代理拦截",
                "若服务器主动断开，可能是服务商限制了连接来源，需检查服务商安全策略",
            ],
            retryable=True,
            technical_details=f"{exc_type}: {raw}",
        )

    if error_type == "EXTERNAL_SERVICE_ERROR":
        return _make_diagnosis(
            error_code="SMTP_RECIPIENT_REJECTED",
            category=ErrorCategory.EXTERNAL_SERVICE_ERROR,
            stage=stage,
            error_message="SMTP 收件人被拒绝",
            diagnosis="SMTP 服务器拒绝了收件人地址，可能是地址无效、被拉黑或触发反垃圾策略。",
            responsibility=Responsibility.EXTERNAL_SERVICE,
            confidence="medium",
            suggestions=[
                "核对收件人邮箱地址格式是否正确",
                "确认该收件人邮箱存在且可接收邮件",
                "如频繁出现，检查发件域名信誉是否被标记",
            ],
            retryable=False,
            technical_details=f"{exc_type}: {raw}",
        )

    # 未知 SMTP 错误
    return _make_diagnosis(
        error_code="SMTP_UNKNOWN_ERROR",
        category=ErrorCategory.EXTERNAL_SERVICE_ERROR,
        stage=stage,
        error_message=f"SMTP 发送失败：{raw[:200]}",
        diagnosis=(
            "SMTP 发送失败，但当前异常信息不足以确定根因。"
            "可能涉及认证、网络、收件人或服务商限制。"
        ),
        responsibility=Responsibility.UNKNOWN,
        confidence="low",
        suggestions=[
            "查看技术详情中的 SMTP 异常信息",
            "核对邮箱账号、授权码、SMTP 主机与端口",
            "确认 SMTP 服务已开启",
        ],
        retryable=False,
        technical_details=f"{exc_type}: {raw}",
    )


def _diagnose_feishu_error(
    exc: Exception, result: Optional[dict] = None
) -> ErrorDiagnosis:
    """诊断飞书 API 错误。优先使用飞书返回的 code/msg，其次使用异常。"""
    raw = _sanitize_exception_text(str(exc))
    exc_type = type(exc).__name__

    # 如果有飞书返回结果，优先解析 code
    code = None
    msg = ""
    if result and isinstance(result, dict):
        code = result.get("code")
        msg = str(result.get("msg", ""))

    # 飞书鉴权失败
    if (
        code in (99991663, 99991664, 99991668)
        or "app ticket" in msg.lower()
        or "tenant_access_token" in raw.lower()
    ):
        return _make_diagnosis(
            error_code="FEISHU_AUTH_FAILED",
            category=ErrorCategory.AUTHENTICATION_ERROR,
            stage=ErrorStage.FEISHU_API,
            error_message="飞书应用鉴权失败",
            diagnosis="飞书 OpenAPI 返回鉴权错误，可能是 App ID 或 App Secret 不正确。",
            responsibility=Responsibility.CONFIGURATION,
            confidence="high",
            suggestions=[
                "核对 FEISHU_APP_ID 与 FEISHU_APP_SECRET 是否正确",
                "确认飞书应用已启用且凭证未重置",
            ],
            retryable=False,
            technical_details=f"code={code}, msg={_sanitize_exception_text(msg)}, {exc_type}: {raw}",
        )

    # 飞书权限不足
    if (
        code == 99991400
        or "forbidden" in msg.lower()
        or "no permission" in msg.lower()
        or "权限" in msg
    ):
        return _make_diagnosis(
            error_code="FEISHU_PERMISSION_DENIED",
            category=ErrorCategory.PERMISSION_ERROR,
            stage=ErrorStage.FEISHU_API,
            error_message="飞书 API 权限不足",
            diagnosis="飞书返回权限不足，应用缺少相应 API 权限或资源访问权限。",
            responsibility=Responsibility.EXTERNAL_SERVICE,
            confidence="high",
            suggestions=[
                "在飞书开放平台为应用开通所需 API 权限（日历/多维表格）",
                "确认应用已发布并被授权访问目标资源",
                "核对 FEISHU_CALENDAR_ID / BITABLE_APP_TOKEN / TABLE_ID 是否属于该应用可访问范围",
            ],
            retryable=False,
            technical_details=f"code={code}, msg={_sanitize_exception_text(msg)}",
        )

    # 网络错误
    if isinstance(exc, (socket.timeout, TimeoutError, ConnectionError)) or any(
        k in raw.lower()
        for k in (
            "timeout",
            "timed out",
            "connection refused",
            "connection reset",
            "getaddrinfo",
        )
    ):
        return _make_diagnosis(
            error_code="FEISHU_NETWORK_ERROR",
            category=ErrorCategory.NETWORK_ERROR,
            stage=ErrorStage.FEISHU_API,
            error_message="飞书 API 网络连接失败",
            diagnosis="飞书 API 请求在网络层失败。",
            responsibility=Responsibility.NETWORK,
            confidence="medium",
            suggestions=["检查网络连通性", "确认可访问 open.feishu.cn"],
            retryable=True,
            technical_details=f"{exc_type}: {raw}",
        )

    # 未知飞书错误
    return _make_diagnosis(
        error_code="FEISHU_UNKNOWN_ERROR",
        category=ErrorCategory.EXTERNAL_SERVICE_ERROR,
        stage=ErrorStage.FEISHU_API,
        error_message=f"飞书 API 调用失败：{msg or raw[:200]}",
        diagnosis=f"飞书 API 返回错误（code={code}），当前证据支持外部服务拒绝请求，具体原因需结合飞书后台进一步确认。",
        responsibility=Responsibility.EXTERNAL_SERVICE,
        confidence="medium",
        suggestions=[
            "查看技术详情中的飞书错误码与消息",
            "对照飞书开放平台错误码文档定位原因",
        ],
        retryable=False,
        technical_details=f"code={code}, msg={_sanitize_exception_text(msg)}",
    )


def _diagnose_protocol_error(detail: str) -> ErrorDiagnosis:
    """诊断 Agent 消息协议错误。"""
    return _make_diagnosis(
        error_code="AGENT_PROTOCOL_VIOLATION",
        category=ErrorCategory.AGENT_PROTOCOL_ERROR,
        stage=ErrorStage.AGENT_MESSAGE_HISTORY,
        error_message="Agent 消息协议错误",
        diagnosis=(
            f"工具结果消息（ToolMessage）与前置工具调用消息（AIMessage.tool_calls）不匹配。"
            f"当前证据支持 Agent 内部消息历史构造或工具调用结果回填顺序存在问题。"
            f"详情：{detail}"
        ),
        responsibility=Responsibility.AGENT_INTERNAL,
        confidence="high",
        suggestions=[
            "检查 AIMessage(tool_calls) 是否先于对应 ToolMessage 写入历史",
            "核对每个 ToolMessage 的 tool_call_id 是否与前置 tool_call 的 id 一致",
        ],
        retryable=False,
    )


def _diagnose_tool_execution_error(tool_name: str, detail: str) -> ErrorDiagnosis:
    """诊断通用工具执行错误。"""
    return _make_diagnosis(
        error_code=f"TOOL_{tool_name.upper()}_EXECUTION_FAILED",
        category=ErrorCategory.TOOL_EXECUTION_ERROR,
        stage=ErrorStage.TOOL_EXECUTION,
        error_message=f"工具 [{tool_name}] 执行失败",
        diagnosis=f"工具 [{tool_name}] 执行过程中发生错误。详情：{detail[:200]}",
        responsibility=Responsibility.AGENT_INTERNAL,
        confidence="medium",
        suggestions=[
            "检查工具参数是否正确",
            "查看技术详情中的异常信息",
        ],
        retryable=False,
        technical_details=detail,
    )


def _diagnose_unknown_error(
    exc: Exception, stage: ErrorStage = ErrorStage.UNKNOWN
) -> ErrorDiagnosis:
    """未知异常的兜底诊断。"""
    raw = _sanitize_exception_text(str(exc))
    return _make_diagnosis(
        error_code="UNKNOWN_INTERNAL_ERROR",
        category=ErrorCategory.UNKNOWN_ERROR,
        stage=stage,
        error_message=f"未分类异常：{raw[:200]}",
        diagnosis="当前异常信息不足以可靠分类，需结合技术详情进一步排查。",
        responsibility=Responsibility.UNKNOWN,
        confidence="low",
        suggestions=["查看技术详情中的异常堆栈", "复现并检查完整日志"],
        retryable=False,
        technical_details=f"{type(exc).__name__}: {raw}",
    )


# ============================================================
# LLM 初始化（运行时凭证，不读环境变量）
# ============================================================


def _get_llm(cfg: LLMConfig):
    """使用请求中携带的凭证创建 LLM 实例，避免全局环境变量串用。"""
    return get_llm(
        LLMRuntimeConfig(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            temperature=0,
            max_tokens=8192,
            timeout=60,
            max_retries=2,
            disable_thinking=False,
        )
    )


def _build_system_prompt() -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    return f"""你是 OmniPlanner 智能助手（Demo Live 模式）。

今天是 {today}。处理日期时请以今天为基准，年份必须与今天一致。

你可以使用以下工具：
- send_email：发送邮件（需要人工确认，调用后会进入待确认状态）
- read_email：读取最新邮件
- create_calendar：创建飞书日历事件
- create_feishu_task：在飞书多维表格中创建任务记录

规则：
1. 根据用户需求选择正确工具，多工具任务按合理顺序执行。
2. 工具执行失败时，向用户说明失败原因，不要假装成功。
3. 如果用户要求发送邮件，必须调用 send_email 工具，由用户确认后才会真正发送。
4. 回答简洁明了，用中文回复。
5. 不要编造工具返回结果；只基于工具实际返回内容回答。
"""


# ============================================================
# 邮件网关（运行时凭证，复用 EmailClientGateway 核心逻辑）
# ============================================================


class RuntimeEmailGateway(EmailClientGateway):
    """
    复用 EmailClientGateway 的 SMTP/IMAP 实现，但凭证来自运行时配置而非环境变量。
    只覆盖凭证读取与 SMTP 路由，其余解析逻辑复用父类。
    """

    def __init__(self, email_cfg: EmailConfig) -> None:
        self.default_account = _detect_email_account(email_cfg.user)
        self._email_cfg = email_cfg

    def _get_account_credentials(self, account: str) -> tuple[str, str]:
        return self._email_cfg.user, self._email_cfg.password

    def _resolve_smtp_info(self, sender_account: str | None) -> dict:
        """解析 SMTP 配置。自定义 SMTP 优先，否则按服务商路由。"""
        if self._email_cfg.smtp_host:
            return {
                "host": self._email_cfg.smtp_host,
                "port": self._email_cfg.smtp_port or 465,
                "use_ssl": True,
            }
        target = (sender_account or self.default_account).lower()
        if target not in SMTP_CONFIG_ROUTER:
            return {}
        return SMTP_CONFIG_ROUTER[target]

    def send_email(
        self,
        receiver: str,
        subject: str,
        content: str,
        sender_account: str | None = None,
        attachment_path: str | None = None,
        is_html: bool = False,
        confirmed: bool = False,
    ) -> dict:
        smtp_info = self._resolve_smtp_info(sender_account)
        if not smtp_info:
            target = (sender_account or self.default_account).lower()
            return {
                "success": False,
                "error": f"不支持的邮件服务商 [{target}]，请在 Live 配置中填写 SMTP HOST / PORT",
                "error_type": "CONFIGURATION_ERROR",
            }

        from_email, auth_password = self._get_account_credentials(self.default_account)

        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText

        msg = MIMEMultipart("mixed")
        msg["From"] = from_email
        msg["To"] = receiver
        msg["Subject"] = subject
        msg.attach(MIMEText(content, "html" if is_html else "plain", "utf-8"))

        if attachment_path:
            try:
                import os as _os
                from email.mime.application import MIMEApplication

                filename = _os.path.basename(attachment_path)
                with open(attachment_path, "rb") as f:
                    attachment_part = MIMEApplication(f.read())
                attachment_part.add_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
                msg.attach(attachment_part)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"附件读取失败: {e}",
                    "error_type": "TOOL_EXECUTION_ERROR",
                }

        try:
            result = self._send_email_smtp(
                smtp_info=smtp_info,
                from_email=from_email,
                auth_password=auth_password,
                receiver=receiver,
                message=msg.as_string(),
            )
        except Exception as e:
            # 兜底：理论上 _send_email_smtp 已被 retry 装饰器捕获，此处防御性处理
            result = {"success": False, "error": str(e)}

        # retry_on_exception 装饰器失败时返回 {"success": False, "error": ...}
        if not result.get("success", True):
            err_msg = result.get("error", "未知 SMTP 错误")
            error_type = _classify_smtp_error_string(err_msg)
            return {
                "success": False,
                "error": err_msg,
                "error_type": error_type,
            }
        return result

    def read_email(
        self,
        target_accounts: list[str] | None = None,
        sender_keyword: str | None = None,
        max_results: int = 3,
    ) -> dict:
        """
        读取邮件。复用父类 IMAP 逻辑，自定义邮箱使用 SMTP HOST 作为 IMAP HOST（简化处理）。
        """
        import imaplib

        if target_accounts is None:
            target_accounts = [self.default_account]

        accounts_to_query = []
        all_parsed_emails = []
        errors = []

        for account in target_accounts:
            account = account.lower()
            if account in IMAP_CONFIG_ROUTER:
                accounts_to_query.append(account)
            elif self._email_cfg.smtp_host:
                accounts_to_query.append(account)
            else:
                errors.append(f"不支持的邮箱服务商 [{account}]，仅支持 qq、126、163")

        for acc in accounts_to_query:
            if acc in IMAP_CONFIG_ROUTER:
                imap_info = IMAP_CONFIG_ROUTER[acc]
            else:
                imap_info = {
                    "host": self._email_cfg.smtp_host,
                    "port": 993,
                    "use_ssl": True,
                }

            user_email, auth_password = self._get_account_credentials(acc)

            mail = None
            try:
                mail = imaplib.IMAP4_SSL(imap_info["host"], imap_info["port"])
                mail.login(user_email, auth_password)

                status, data = mail.select("INBOX")
                if status != "OK":
                    errors.append(f"账户 [{user_email}] 选择 INBOX 失败")
                    continue

                status, data = mail.search(None, "ALL")
                if status != "OK":
                    errors.append(f"账户 [{user_email}] 搜索邮件失败")
                    continue

                mail_ids = data[0].split()
                if not mail_ids:
                    continue

                latest_ids = mail_ids[::-1][: max_results * 3]
                match_count = 0

                for email_id in latest_ids:
                    if match_count >= max_results:
                        break
                    status, msg_data = mail.fetch(email_id, "(RFC822)")
                    if status != "OK":
                        continue
                    import email as _email

                    raw_email = msg_data[0][1]
                    msg = _email.message_from_bytes(raw_email)

                    subject = self._parse_header_field(msg.get("Subject", ""))
                    sender = self._parse_header_field(msg.get("From", ""))
                    body = self._extract_email_body(msg)

                    is_match = True
                    if sender_keyword:
                        if (
                            sender_keyword.lower() not in sender.lower()
                            and sender_keyword.lower() not in subject.lower()
                        ):
                            is_match = False

                    if is_match:
                        all_parsed_emails.append({
                            "account": acc,
                            "mailbox": user_email,
                            "sender": sender,
                            "subject": subject,
                            "body_snippet": body[:200] + "..."
                            if len(body) > 200
                            else body,
                        })
                        match_count += 1

            except imaplib.IMAP4.error as e:
                errors.append(f"账户 [{acc}] IMAP 错误: {e}")
            except Exception as e:
                errors.append(f"账户 [{acc}] 读取失败: {e}")
            finally:
                if mail is not None:
                    try:
                        mail.close()
                    except Exception:
                        pass
                    try:
                        mail.logout()
                    except Exception:
                        pass

        return {
            "success": True,
            "data": all_parsed_emails,
            "message": "邮件读取完成",
            "errors": errors,
        }


# ============================================================
# 飞书客户端（运行时凭证）
# ============================================================


def _get_feishu_client(cfg: FeishuConfig) -> FeishuClient:
    """使用运行时配置创建 FeishuClient，覆盖环境变量读取的属性。"""
    client = FeishuClient()
    client.app_id = cfg.app_id
    client.app_secret = cfg.app_secret
    client.bitable_app_token = cfg.bitable_app_token
    client.table_id = cfg.bitable_table_id
    client.calendar_id = cfg.calendar_id
    client.access_token = None
    return client


# ============================================================
# 工具构建（闭包捕获运行时配置，请求间隔离）
# ============================================================


def build_tools(config: LiveConfig, hitl_result: dict) -> list:
    """
    为单次请求构建工具列表。
    每个工具通过闭包持有当前请求的 config，不存在全局状态串用。
    工具返回结构化 dict（含 success/error/error_type），便于 Agent 循环区分失败类型。
    """

    @tool
    def send_email(receiver: str, subject: str, content: str) -> str:
        """发送邮件给指定收件人。需要人工确认，调用后返回待确认状态。"""
        if not config.email or not config.email.user:
            return "[CONFIGURATION_ERROR] 未配置邮箱凭证，请在 Live Configuration 中填写 EMAIL USERNAME / PASSWORD"
        task_id = f"hitl_{uuid.uuid4().hex[:12]}"
        _hitl_tasks[task_id] = {
            "receiver": receiver,
            "subject": subject,
            "content": content,
            "email_config": config.email.model_dump(),
            "created_at": datetime.now().isoformat(),
        }
        hitl_result["task_id"] = task_id
        hitl_result["receiver"] = receiver
        hitl_result["subject"] = subject
        hitl_result["preview"] = content[:300]
        return f"[SUSPENDED] 邮件发送任务已创建，等待人工确认。task_id={task_id}"

    @tool
    def read_email(
        account: str = "", sender_keyword: str = "", max_results: int = 3
    ) -> str:
        """读取最新邮件。account 支持 qq/126/163，留空使用默认邮箱。可按发件人/主题关键词过滤。"""
        if not config.email or not config.email.user:
            return "[CONFIGURATION_ERROR] 未配置邮箱凭证"
        gateway = RuntimeEmailGateway(config.email)
        account = account.strip().lower()
        if account and account not in {"qq", "126", "163"}:
            return f"[CONFIGURATION_ERROR] 不支持的邮箱账户 [{account}]，仅支持 qq、126、163"
        target = [account] if account else [gateway.default_account]
        result = gateway.read_email(
            target_accounts=target,
            sender_keyword=sender_keyword or None,
            max_results=max_results,
        )
        data = result.get("data", [])
        errors = result.get("errors", [])
        lines = [f"[TOOL_SUCCESS] 共读取 {len(data)} 封邮件"]
        for i, item in enumerate(data, 1):
            lines.append(
                f"\n--- 邮件 {i} ---\n"
                f"发件人: {item.get('sender', '')}\n"
                f"主题: {item.get('subject', '')}\n"
                f"摘要: {item.get('body_snippet', '')}"
            )
        if errors:
            lines.append(f"\n[部分账户读取失败] {'; '.join(errors)}")
        return "\n".join(lines)

    @tool
    def create_calendar(summary: str, start_time: str, end_time: str) -> str:
        """创建飞书日历事件。start_time/end_time 格式：YYYY-MM-DD HH:MM。"""
        if not config.feishu or not config.feishu.app_id:
            return "[CONFIGURATION_ERROR] 未配置飞书凭证"
        if not config.feishu.calendar_id:
            return "[CONFIGURATION_ERROR] 未配置 FEISHU_CALENDAR_ID"
        client = _get_feishu_client(config.feishu)
        try:
            result = client.create_calendar_event(
                summary=summary,
                start_time=start_time,
                end_time=end_time,
            )
        except Exception as e:
            diag = _diagnose_feishu_error(e)
            return f"[FEISHU_{diag.error_category.value}] {diag.error_message}"
        if result.get("success"):
            data = result.get("data", {}) or {}
            event_id = (
                (data.get("data", {}) or {}).get("event_id", "")
                if isinstance(data, dict)
                else ""
            )
            return (
                f"[TOOL_SUCCESS] 飞书日历事件已创建：{summary}\n"
                f"  - 时间：{start_time} ~ {end_time}\n"
                f"  - calendar_id：{config.feishu.calendar_id}\n"
                f"  - event_id：{event_id}"
            )
        # 飞书返回业务错误
        diag = _diagnose_feishu_error(Exception(result.get("error", "")), result)
        return f"[FEISHU_{diag.error_category.value}] {diag.error_message}"

    @tool
    def create_feishu_task(
        title: str, task_type: str = "other", status: str = "待处理"
    ) -> str:
        """在飞书多维表格中创建任务记录。"""
        if not config.feishu or not config.feishu.app_id:
            return "[CONFIGURATION_ERROR] 未配置飞书凭证"
        if not config.feishu.bitable_app_token or not config.feishu.bitable_table_id:
            return "[CONFIGURATION_ERROR] 未配置 FEISHU_BITABLE_APP_TOKEN / TABLE_ID"
        client = _get_feishu_client(config.feishu)
        try:
            result = client.add_task_record(
                task_name=title,
                task_type=task_type,
                tool_name="create_feishu_task",
                status=status,
            )
        except Exception as e:
            diag = _diagnose_feishu_error(e)
            return f"[FEISHU_{diag.error_category.value}] {diag.error_message}"
        if result.get("success"):
            record_id = result.get("data", {}).get("record_id", "")
            return (
                f"[TOOL_SUCCESS] 飞书任务记录已创建\n"
                f"  - 标题：{title}\n"
                f"  - record_id：{record_id}\n"
                f"  - app_token：{config.feishu.bitable_app_token}\n"
                f"  - table_id：{config.feishu.bitable_table_id}"
            )
        diag = _diagnose_feishu_error(Exception(result.get("error", "")), result)
        return f"[FEISHU_{diag.error_category.value}] {diag.error_message}"

    return [send_email, read_email, create_calendar, create_feishu_task]


# ============================================================
# Agent 执行循环（修复消息协议 + 统一诊断）
# ============================================================


def _build_messages(req: AgentRunRequest) -> tuple[list, Optional[ErrorDiagnosis]]:
    """从请求构建消息历史。返回 (messages, diagnosis)，diagnosis 非空表示校验失败。"""
    messages: list = [SystemMessage(content=_build_system_prompt())]
    for idx, m in enumerate(req.messages):
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            tool_calls = m.get("tool_calls")
            if tool_calls:
                messages.append(AIMessage(content=content, tool_calls=tool_calls))
            else:
                messages.append(AIMessage(content=content))
        elif role == "tool":
            tool_call_id = m.get("tool_call_id")
            if not tool_call_id:
                return [], _diagnose_protocol_error(
                    f"历史消息中 ToolMessage 缺少 tool_call_id（index={idx}）"
                )
            messages.append(ToolMessage(content=content, tool_call_id=tool_call_id))
        # 忽略未知 role
    messages.append(HumanMessage(content=req.instruction))
    return messages, None


def run_agent_loop(req: AgentRunRequest) -> AgentRunResponse:
    """
    执行 Agent 循环：LLM 调用 → 工具执行 → 结果回填 → 重复。
    最多 MAX_AGENT_ITERATIONS 轮。send_email 触发 SUSPENDED 时立即返回。

    消息协议修复：
    - 每次 LLM 返回 AIMessage 后，必须先将其（含 tool_calls）追加到 messages，
      再执行工具并追加对应 ToolMessage，确保 ToolMessage 总有前置 tool_calls。
    """
    # 1. 构建消息历史（含协议校验）
    messages, diag = _build_messages(req)
    if diag is not None:
        return AgentRunResponse(
            status="FAILED",
            output=diag.error_message,
            token_usage={"input": 0, "output": 0, "total": 0},
            diagnosis=diag,
        )

    # 2. 初始化 LLM 与工具
    try:
        llm = _get_llm(req.config.llm)
    except Exception as e:
        diag = _diagnose_llm_error(e)
        return AgentRunResponse(
            status="FAILED",
            output=diag.error_message,
            token_usage={"input": 0, "output": 0, "total": 0},
            diagnosis=diag,
        )

    hitl_result: dict = {}
    tools = build_tools(req.config, hitl_result)
    llm_with_tools = llm.bind_tools(tools)

    total_input = 0
    total_output = 0
    tool_calls_log: list[dict] = []

    for _ in range(MAX_AGENT_ITERATIONS):
        # 3. LLM 调用
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as e:
            diag = _diagnose_llm_error(e)
            return AgentRunResponse(
                status="FAILED",
                output=diag.error_message,
                token_usage={
                    "input": total_input,
                    "output": total_output,
                    "total": total_input + total_output,
                },
                tool_calls=tool_calls_log,
                diagnosis=diag,
            )

        usage = getattr(response, "usage_metadata", None) or {}
        total_input += usage.get("input_tokens", 0)
        total_output += usage.get("output_tokens", 0)

        # 无工具调用：直接返回最终结果
        if not response.tool_calls:
            return AgentRunResponse(
                status="COMPLETED",
                output=str(response.content),
                token_usage={
                    "input": total_input,
                    "output": total_output,
                    "total": total_input + total_output,
                },
                tool_calls=tool_calls_log,
            )

        # 4. ★ 关键修复：先将含 tool_calls 的 AIMessage 写入历史，再执行工具
        messages.append(response)

        # 5. 校验 tool_calls 结构
        for tc in response.tool_calls:
            if not tc.get("id") or not tc.get("name"):
                diag = _diagnose_protocol_error(
                    f"LLM 返回的 tool_call 缺少 id 或 name: {tc}"
                )
                return AgentRunResponse(
                    status="FAILED",
                    output=diag.error_message,
                    token_usage={
                        "input": total_input,
                        "output": total_output,
                        "total": total_input + total_output,
                    },
                    tool_calls=tool_calls_log,
                    diagnosis=diag,
                )

        # 6. 执行工具调用（全部执行完毕后再判断是否 SUSPENDED，
        #    避免 send_email 抢先 return 导致同轮其他工具如 create_calendar 被跳过）
        send_email_triggered = False
        for tc in response.tool_calls:
            tool_name = tc.get("name")
            tool_args = tc.get("args", {})

            tool_obj = next((t for t in tools if t.name == tool_name), None)
            if tool_obj is None:
                result_str = f"[TOOL_EXECUTION_ERROR] 未知工具: {tool_name}"
            else:
                try:
                    result_str = str(tool_obj.invoke(tool_args))
                except Exception as e:
                    diag = _diagnose_tool_execution_error(tool_name, str(e))
                    result_str = f"[TOOL_EXECUTION_ERROR] {diag.error_message}"

            # 记录工具调用（含 result），供前端构建下一轮消息历史
            tool_calls_log.append({
                "id": tc["id"],
                "name": tool_name,
                "args": tool_args,
                "result": result_str,
            })

            # 7. 将工具结果作为 ToolMessage 写入历史（tool_call_id 必须匹配）
            messages.append(ToolMessage(content=result_str, tool_call_id=tc["id"]))

            if tool_name == "send_email" and hitl_result.get("task_id"):
                send_email_triggered = True

        # 所有工具执行完毕后，若有 send_email 则返回 SUSPENDED
        if send_email_triggered:
            # 汇总同轮其他工具（非 send_email）的执行结果，
            # 让用户在邮件确认前就能看到日历/任务等是否已创建成功，
            # 避免"日历没创建"的疑惑。
            other_results = [
                tc for tc in tool_calls_log if tc.get("name") != "send_email"
            ]
            summary_parts = []
            for tc in other_results:
                name = tc.get("name", "")
                result = tc.get("result", "")
                # 只取结果的第一行（简短描述），避免太长
                first_line = result.split("\n")[0] if result else ""
                summary_parts.append(f"• {name}：{first_line}")
            other_summary = "\n".join(summary_parts) if summary_parts else ""

            if other_summary:
                suspended_output = (
                    f"以下操作已执行：\n{other_summary}\n\n"
                    f"邮件发送需要人工确认，请在弹出的确认框中操作。"
                )
            else:
                suspended_output = "邮件发送需要人工确认，请在弹出的确认框中操作。"

            return AgentRunResponse(
                status="SUSPENDED",
                output=suspended_output,
                token_usage={
                    "input": total_input,
                    "output": total_output,
                    "total": total_input + total_output,
                },
                task_id=hitl_result["task_id"],
                receiver=hitl_result.get("receiver"),
                subject=hitl_result.get("subject"),
                preview=hitl_result.get("preview"),
                tool_calls=tool_calls_log,
            )

    # 达到最大迭代次数
    return AgentRunResponse(
        status="COMPLETED",
        output="执行达到最大迭代次数，已停止。",
        token_usage={
            "input": total_input,
            "output": total_output,
            "total": total_input + total_output,
        },
        tool_calls=tool_calls_log,
    )


# ============================================================
# API 路由
# ============================================================


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "omniplanner-demo-live",
        "port": DEMO_LIVE_API_PORT,
    }


@app.post("/agent/run", response_model=AgentRunResponse)
def agent_run(req: AgentRunRequest) -> AgentRunResponse:
    # 配置前置校验
    if not req.config.llm.api_key:
        diag = _make_diagnosis(
            error_code="MISSING_LLM_API_KEY",
            category=ErrorCategory.CONFIGURATION_ERROR,
            stage=ErrorStage.REQUEST_VALIDATION,
            error_message="缺少 LLM API Key",
            diagnosis="请求中未提供 DEEPSEEK_API_KEY，无法初始化 LLM。",
            responsibility=Responsibility.CONFIGURATION,
            confidence="high",
            suggestions=["在 Live Configuration 中填写有效的 DEEPSEEK_API_KEY"],
            retryable=False,
        )
        return AgentRunResponse(
            status="FAILED",
            output=diag.error_message,
            token_usage={"input": 0, "output": 0, "total": 0},
            diagnosis=diag,
        )
    if not req.instruction.strip():
        diag = _make_diagnosis(
            error_code="EMPTY_INSTRUCTION",
            category=ErrorCategory.CONFIGURATION_ERROR,
            stage=ErrorStage.REQUEST_VALIDATION,
            error_message="指令不能为空",
            diagnosis="请求的 instruction 字段为空。",
            responsibility=Responsibility.CONFIGURATION,
            confidence="high",
            suggestions=["输入有效的任务指令"],
            retryable=False,
        )
        return AgentRunResponse(
            status="FAILED",
            output=diag.error_message,
            token_usage={"input": 0, "output": 0, "total": 0},
            diagnosis=diag,
        )

    try:
        return run_agent_loop(req)
    except HTTPException:
        raise
    except Exception as e:
        diag = _diagnose_unknown_error(e, ErrorStage.AGENT_MESSAGE_HISTORY)
        return AgentRunResponse(
            status="FAILED",
            output=diag.error_message,
            token_usage={"input": 0, "output": 0, "total": 0},
            diagnosis=diag,
        )


@app.post("/email/send-confirm", response_model=EmailConfirmResponse)
def email_send_confirm(req: EmailConfirmRequest) -> EmailConfirmResponse:
    task = _hitl_tasks.get(req.task_id)
    if not task:
        diag = _make_diagnosis(
            error_code="HITL_TASK_NOT_FOUND",
            category=ErrorCategory.HITL_ERROR,
            stage=ErrorStage.HITL_CONFIRMATION,
            error_message="邮件确认任务不存在或已过期",
            diagnosis="未找到对应的待确认任务。可能是任务已被处理、服务已重启（内存任务清空），或 task_id 错误。",
            responsibility=Responsibility.AGENT_INTERNAL,
            confidence="high",
            suggestions=[
                "重新发起邮件发送任务，获取新的 task_id",
                "确认服务未在期间重启",
            ],
            retryable=False,
        )
        return EmailConfirmResponse(
            status="FAILED", message=diag.error_message, diagnosis=diag
        )

    if req.user_action == "rejected":
        del _hitl_tasks[req.task_id]
        return EmailConfirmResponse(
            status="REJECTED",
            message="邮件发送已被拒绝，未产生任何外部副作用。",
        )

    if req.user_action != "approved":
        diag = _make_diagnosis(
            error_code="HITL_INVALID_ACTION",
            category=ErrorCategory.HITL_ERROR,
            stage=ErrorStage.HITL_CONFIRMATION,
            error_message="无效的确认操作",
            diagnosis=f"user_action 必须是 approved 或 rejected，当前值为 [{req.user_action}]。",
            responsibility=Responsibility.AGENT_INTERNAL,
            confidence="high",
            suggestions=["使用 approved 或 rejected"],
            retryable=False,
        )
        return EmailConfirmResponse(
            status="FAILED", message=diag.error_message, diagnosis=diag
        )

    # approved：真正执行发送
    email_cfg = EmailConfig(**task["email_config"])
    gateway = RuntimeEmailGateway(email_cfg)
    result = gateway.send_email(
        receiver=task["receiver"],
        subject=task["subject"],
        content=task["content"],
        confirmed=True,
    )
    del _hitl_tasks[req.task_id]

    if result.get("success"):
        return EmailConfirmResponse(
            status="COMPLETED", message=result.get("message", "邮件发送成功")
        )

    # 发送失败：根据 error_type 生成诊断
    error_type = result.get("error_type", "UNKNOWN_ERROR")
    error_msg = result.get("error", "邮件发送失败")

    if error_type == "CONFIGURATION_ERROR":
        diag = _make_diagnosis(
            error_code="EMAIL_CONFIGURATION_ERROR",
            category=ErrorCategory.CONFIGURATION_ERROR,
            stage=ErrorStage.EMAIL_SMTP_SEND,
            error_message=error_msg,
            diagnosis="邮箱配置不完整或不支持的服务商，无法执行 SMTP 发送。",
            responsibility=Responsibility.CONFIGURATION,
            confidence="high",
            suggestions=[
                "核对 EMAIL_USER、EMAIL_PASSWORD、SMTP_HOST、SMTP_PORT",
                "确认邮箱服务商在支持列表中（qq/126/163）或填写自定义 SMTP",
            ],
            retryable=False,
            technical_details=_sanitize_exception_text(error_msg),
        )
    else:
        # AUTHENTICATION_ERROR / NETWORK_ERROR / EXTERNAL_SERVICE_ERROR / UNKNOWN_ERROR
        # _diagnose_smtp_error 会基于错误消息文本进一步细分
        diag = _diagnose_smtp_error(Exception(error_msg))

    return EmailConfirmResponse(status="FAILED", message=error_msg, diagnosis=diag)


if __name__ == "__main__":
    import uvicorn

    print(f"[Demo Live API] 启动于 http://127.0.0.1:{DEMO_LIVE_API_PORT}")
    print("[Demo Live API] 不依赖 Redis / ChromaDB / RAG")
    print("[Demo Live API] 凭证通过请求体传递，不持久化")
    print("[Demo Live API] 已启用统一错误诊断机制 v1.1")
    uvicorn.run(app, host="0.0.0.0", port=DEMO_LIVE_API_PORT)
