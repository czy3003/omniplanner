"""
OmniPlanner Demo Frontend — Neo-Brutalist edition

公开展示版 Streamlit 前端。
默认公开展示模式，Sandbox 无需真实后端即可运行，Live 入口仅说明能力。
仅在可信本地环境设置 OMNIPLANNER_DEMO_PUBLIC=false 后启用原 Live。

设计原则：
- 视觉参考 neo-brutalist-style-pack；原 frontend-demo.py 保留不变
- Sandbox 所有模拟行为明确标记 SIMULATED
- Live 模式数据全部来自 Backend，不伪造、不 fallback
- 不展示 Chain-of-Thought
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta
from html import escape

import requests
import streamlit as st

# ============================================================
# 1. Configuration — Retro-Futuristic 调色板（对齐 retro-futuristic.html）
# ============================================================

# The cloud entrypoint forces public mode; only an explicit local false opts out.
PUBLIC_DEMO = bool(globals().get("_PUBLIC_STREAMLIT_ENTRY")) or (
    os.getenv("OMNIPLANNER_DEMO_PUBLIC", "true").strip().lower() != "false"
)
PUBLIC_LIVE_NOTICE = (
    "线上演示暂未部署 Live API，Live 当前不可用。请切回 Sandbox 体验模拟流程；"
    "真实模型、邮箱与飞书能力可克隆项目后在可信本地环境运行。"
)
DEMO_MODE = (
    "sandbox"
    if PUBLIC_DEMO
    else os.getenv("OMNIPLANNER_DEMO_MODE", "sandbox").strip().lower()
)
API_BASE_URL = os.getenv("OMNIPLANNER_API_BASE_URL", "http://127.0.0.1:8000").strip()
REQUEST_TIMEOUT = int(os.getenv("OMNIPLANNER_REQUEST_TIMEOUT", "30"))

# Demo Live 轻量服务（第七轮新增）：独立端口，不依赖 Redis / ChromaDB / RAG
DEMO_LIVE_API_URL = os.getenv(
    "OMNIPLANNER_DEMO_LIVE_API_URL", "http://127.0.0.1:8001"
).strip()

# AGENT ACTIVITY 固定高度（独立参数，便于调整；不影响其他滚动面板的 420px）
AGENT_ACTIVITY_HEIGHT = "720px"

C_DEEP_SPACE = "#fffdf7"
C_COSMIC_PURPLE = "#fffdf7"
C_PANEL = "#ffffff"
C_PANEL_ALT = "#f2f0e8"
C_BORDER = "#000000"
C_BORDER_SOFT = "#b8b3a7"
C_CREAM = "#161616"
C_DIM = "#4e493f"
C_MUTED = "#58534b"
C_CYAN = "#135e55"
C_TEAL = "#135e37"
C_PINK = "#aa0049"
C_CORAL = "#a83a12"
C_GOLD = "#755100"
C_ERROR = "#b42318"
C_WARN = "#805100"
C_INFO = "#075985"

# ── Token Optimization 能力定义（与后端 token_config.py 对齐） ──
TOKEN_OPTIMIZATIONS = [
    {
        "key": "query_rewrite",
        "name": "QUERY REWRITE",
        "desc": "精简复杂检索查询，降低 Embedding 与召回噪声。",
    },
    {
        "key": "rag_context_compression",
        "name": "RAG CONTEXT COMPRESSION",
        "desc": "超阈值时裁剪 Top-K 并摘要压缩召回上下文。",
    },
    {
        "key": "tool_response_compression",
        "name": "TOOL RESPONSE COMPRESSION",
        "desc": "裁剪工具响应的非核心字段，减少 Agent 上下文。",
    },
    {
        "key": "error_message_compression",
        "name": "ERROR MESSAGE COMPRESSION",
        "desc": "仅保留错误码与核心信息，支持 Agent 恢复决策。",
    },
    {
        "key": "conversation_history_compression",
        "name": "CONVERSATION HISTORY COMPRESSION",
        "desc": "与 Memory 关联，管理会话历史进入上下文的策略。",
    },
]

STATUS_COLORS = {
    "ACTIVE": C_CYAN,
    "RETRIEVING": C_INFO,
    "EXECUTING": C_WARN,
    "SUSPENDED": C_GOLD,
    "COMPLETED": C_TEAL,
    "FAILED": C_ERROR,
}


# ============================================================
# 2. API Client (Live) — 严格匹配后端契约
# ============================================================


class ApiError(Exception):
    """结构化 API 错误，携带 endpoint / status_code / body / detail 用于详细展示。"""

    def __init__(
        self,
        message: str,
        *,
        endpoint: str = "",
        status_code: int | None = None,
        body: str = "",
        detail: str = "",
        error_type: str = "API_ERROR",
    ) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.status_code = status_code
        self.body = body
        self.detail = detail
        self.error_type = error_type


def _post(url: str, payload: dict) -> dict:
    if PUBLIC_DEMO:
        raise ApiError(PUBLIC_LIVE_NOTICE, error_type="LIVE_NOT_DEPLOYED")
    try:
        resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
    except requests.ConnectionError as exc:
        raise ApiError(
            "BACKEND OFFLINE — 无法连接后端服务",
            endpoint=url,
            error_type="CONNECTION_ERROR",
            detail=str(exc),
        )
    except requests.Timeout as exc:
        raise ApiError(
            f"REQUEST TIMEOUT — 超过 {REQUEST_TIMEOUT}s 未响应",
            endpoint=url,
            error_type="TIMEOUT",
            detail=str(exc),
        )

    # HTTP 错误
    if resp.status_code >= 400:
        body_text = resp.text[:2000]
        detail_msg = ""
        try:
            data = resp.json()
            if isinstance(data, dict):
                detail_msg = str(data.get("detail") or data.get("message") or data)
        except (json.JSONDecodeError, ValueError):
            pass
        if resp.status_code >= 500:
            raise ApiError(
                f"API ERROR — 服务器错误 ({resp.status_code})",
                endpoint=url,
                status_code=resp.status_code,
                body=body_text,
                detail=detail_msg,
                error_type="HTTP_5XX",
            )
        raise ApiError(
            f"API ERROR — 请求错误 ({resp.status_code})",
            endpoint=url,
            status_code=resp.status_code,
            body=body_text,
            detail=detail_msg,
            error_type="HTTP_4XX",
        )

    try:
        return resp.json()
    except json.JSONDecodeError:
        raise ApiError(
            "API ERROR — 后端返回无效 JSON",
            endpoint=url,
            status_code=resp.status_code,
            body=resp.text[:2000],
            error_type="INVALID_JSON",
        )


def _format_api_error_html(exc: ApiError) -> str:
    """将 ApiError 格式化为带 endpoint / status / detail / body 的可读 HTML。"""
    rows = [
        f'<div style="color:{C_ERROR};font-family:Orbitron,sans-serif;font-size:15px;'
        f'font-weight:700;letter-spacing:1px;margin-bottom:10px;">❌ {exc.args[0]}</div>'
    ]
    if exc.endpoint:
        rows.append(
            f'<div style="margin-bottom:6px;">'
            f'<span style="color:{C_DIM};font-size:12px;font-family:monospace;">ENDPOINT</span><br>'
            f'<span style="color:{C_CREAM};font-size:13px;font-family:monospace;">{exc.endpoint}</span>'
            f"</div>"
        )
    if exc.status_code is not None:
        rows.append(
            f'<div style="margin-bottom:6px;">'
            f'<span style="color:{C_DIM};font-size:12px;font-family:monospace;">HTTP STATUS</span><br>'
            f'<span style="color:{C_WARN};font-size:13px;font-family:monospace;font-weight:600;">{exc.status_code}</span>'
            f"</div>"
        )
    if exc.detail:
        safe_detail = exc.detail.replace("<", "&lt;").replace(">", "&gt;")[:800]
        rows.append(
            f'<div style="margin-bottom:6px;">'
            f'<span style="color:{C_DIM};font-size:12px;font-family:monospace;">DETAIL</span><br>'
            f'<span style="color:{C_CREAM};font-size:13px;font-family:monospace;line-height:1.6;">{safe_detail}</span>'
            f"</div>"
        )
    if exc.body and not exc.detail:
        safe_body = exc.body.replace("<", "&lt;").replace(">", "&gt;")[:800]
        rows.append(
            f'<div style="margin-bottom:6px;">'
            f'<span style="color:{C_DIM};font-size:12px;font-family:monospace;">RESPONSE BODY</span><br>'
            f'<span style="color:{C_CREAM};font-size:12.5px;font-family:monospace;line-height:1.6;'
            f'white-space:pre-wrap;word-break:break-all;">{safe_body}</span>'
            f"</div>"
        )
    return "".join(rows)


# 错误类别 → 展示颜色映射
_DIAG_CATEGORY_COLOR = {
    "CONFIGURATION_ERROR": C_WARN,
    "AUTHENTICATION_ERROR": C_ERROR,
    "PERMISSION_ERROR": C_CORAL,
    "EXTERNAL_SERVICE_ERROR": C_PINK,
    "NETWORK_ERROR": C_INFO,
    "LLM_API_ERROR": C_CYAN,
    "AGENT_PROTOCOL_ERROR": C_ERROR,
    "TOOL_EXECUTION_ERROR": C_CORAL,
    "HITL_ERROR": C_WARN,
    "UNKNOWN_ERROR": C_DIM,
}

_RESPONSIBILITY_LABEL = {
    "agent_internal": "Agent 内部",
    "configuration": "用户配置",
    "external_service": "外部服务",
    "network": "网络",
    "unknown": "尚无法确定",
}

_STAGE_LABEL = {
    "request_validation": "请求校验",
    "llm_init": "LLM 初始化",
    "llm_request": "LLM 请求",
    "agent_message_history": "Agent 消息历史",
    "tool_dispatch": "工具调度",
    "tool_execution": "工具执行",
    "email_smtp_send": "邮件 SMTP 发送",
    "email_imap_read": "邮件 IMAP 读取",
    "feishu_api": "飞书 API",
    "hitl_confirmation": "人工确认",
    "response_build": "响应构造",
    "unknown": "未知阶段",
}


def _format_diagnosis_html(diag: dict) -> str:
    """
    将后端返回的结构化 ErrorDiagnosis 渲染为 Retro-Futuristic 风格的诊断面板 HTML。
    若 diag 为空或格式异常，返回空字符串（由调用方降级到原始错误展示）。
    """
    if not diag or not isinstance(diag, dict):
        return ""

    category = diag.get("error_category", "UNKNOWN_ERROR")
    stage = diag.get("error_stage", "unknown")
    color = _DIAG_CATEGORY_COLOR.get(category, C_DIM)
    resp_label = _RESPONSIBILITY_LABEL.get(
        diag.get("responsibility", "unknown"), diag.get("responsibility", "unknown")
    )
    stage_label = _STAGE_LABEL.get(stage, stage)
    confidence = diag.get("confidence", "low")
    confidence_color = {"high": C_CYAN, "medium": C_WARN, "low": C_DIM}.get(
        confidence, C_DIM
    )
    retryable = diag.get("retryable", False)

    rows = []
    # 标题：错误类别 + 错误信息
    rows.append(
        f'<div style="color:{color};font-family:Orbitron,sans-serif;font-size:15px;'
        f'font-weight:700;letter-spacing:1px;margin-bottom:12px;">'
        f"⚠ ERROR DIAGNOSIS · {category}</div>"
    )
    rows.append(
        f'<div style="color:{C_CREAM};font-size:14px;line-height:1.6;margin-bottom:12px;'
        f'font-family:sans-serif;">{diag.get("error_message", "")}</div>'
    )

    # 元信息标签行：阶段 / 来源 / 可信度 / 可重试
    tags = [
        f'<span style="color:{C_DIM};font-size:11px;font-family:monospace;">阶段</span> '
        f'<span style="color:{C_CREAM};font-size:12px;font-family:monospace;">{stage_label}</span>',
        f'<span style="color:{C_DIM};font-size:11px;font-family:monospace;">来源</span> '
        f'<span style="color:{C_CREAM};font-size:12px;font-family:monospace;">{resp_label}</span>',
        f'<span style="color:{C_DIM};font-size:11px;font-family:monospace;">可信度</span> '
        f'<span style="color:{confidence_color};font-size:12px;font-family:monospace;font-weight:600;">{confidence.upper()}</span>',
    ]
    if retryable:
        tags.append(
            f'<span style="color:{C_DIM};font-size:11px;font-family:monospace;">重试</span> '
            f'<span style="color:{C_CYAN};font-size:12px;font-family:monospace;">可重试</span>'
        )
    else:
        tags.append(
            f'<span style="color:{C_DIM};font-size:11px;font-family:monospace;">重试</span> '
            f'<span style="color:{C_ERROR};font-size:12px;font-family:monospace;">不建议重试</span>'
        )
    rows.append(
        f'<div style="display:flex;flex-wrap:wrap;gap:16px;margin-bottom:14px;'
        f"padding:10px 12px;background:rgba(255,255,255,0.03);border-radius:6px;"
        f'border:1px solid {C_BORDER_SOFT};">{"".join(tags)}</div>'
    )

    # 诊断结论
    diagnosis_text = diag.get("diagnosis", "")
    if diagnosis_text:
        rows.append(
            f'<div style="margin-bottom:12px;">'
            f'<div style="color:{color};font-size:12px;font-family:monospace;'
            f'letter-spacing:1px;margin-bottom:4px;">◆ 诊断结论</div>'
            f'<div style="color:{C_CREAM};font-size:13px;line-height:1.7;'
            f'font-family:sans-serif;">{diagnosis_text}</div>'
            f"</div>"
        )

    # 建议步骤
    suggestions = diag.get("suggestions", []) or []
    if suggestions:
        rows.append(
            f'<div style="margin-bottom:12px;">'
            f'<div style="color:{C_CYAN};font-size:12px;font-family:monospace;'
            f'letter-spacing:1px;margin-bottom:6px;">◆ 建议排查步骤</div>'
            f'<ol style="margin:0;padding-left:20px;color:{C_CREAM};font-size:13px;'
            f'line-height:1.8;font-family:sans-serif;">'
        )
        for s in suggestions:
            rows.append(f"<li>{s}</li>")
        rows.append("</ol></div>")

    # 技术详情（折叠展示，脱敏后）
    tech = diag.get("technical_details")
    if tech:
        safe_tech = tech.replace("<", "&lt;").replace(">", "&gt;")[:600]
        rows.append(
            f'<details style="margin-top:8px;">'
            f'<summary style="color:{C_MUTED};font-size:11px;font-family:monospace;'
            f'cursor:pointer;user-select:none;">技术详情（已脱敏）</summary>'
            f'<pre style="color:{C_DIM};font-size:11px;font-family:monospace;'
            f"white-space:pre-wrap;word-break:break-all;margin-top:6px;"
            f"padding:8px;background:rgba(0,0,0,0.3);border-radius:4px;"
            f'border:1px solid {C_BORDER_SOFT};max-height:200px;overflow:auto;">{safe_tech}</pre>'
            f"</details>"
        )

    return "".join(rows)


def api_run_agent(
    session_id: str, instruction: str, messages: list, config: dict
) -> dict:
    """调用 Demo Live 轻量服务（端口 8001），传递运行时凭证。"""
    payload = {
        "session_id": session_id,
        "instruction": instruction,
        "messages": messages,
        "config": config,
    }
    return _post(f"{DEMO_LIVE_API_URL}/agent/run", payload)


def api_confirm_hitl(task_id: str, user_action: str, config: dict) -> dict:
    """调用 Demo Live 服务确认/拒绝邮件发送。"""
    payload = {
        "task_id": task_id,
        "user_action": user_action,
        "config": config,
    }
    return _post(f"{DEMO_LIVE_API_URL}/email/send-confirm", payload)


def api_health_check() -> bool:
    """检查 Demo Live 轻量服务是否可连接。"""
    if PUBLIC_DEMO:
        return False
    try:
        return requests.get(f"{DEMO_LIVE_API_URL}/health", timeout=5).status_code == 200
    except Exception:
        return False


def _build_live_config_payload() -> dict:
    """
    从 st.session_state.live_config 构建请求体中的 config 字段。
    与 demo_live_api.py 的 LiveConfig 模型对齐。
    缺失字段返回空字符串，由服务端返回明确错误。
    """
    cfg = st.session_state.get("live_config") or {}
    return {
        "llm": {
            "api_key": cfg.get("DEEPSEEK_API_KEY", ""),
            "model": cfg.get("DEEPSEEK_MODEL", "") or "deepseek-chat",
            "base_url": cfg.get("DEEPSEEK_BASE_URL", "") or "https://api.deepseek.com",
        },
        "email": {
            "user": cfg.get("EMAIL_USER", ""),
            "password": cfg.get("EMAIL_PASSWORD", ""),
            "smtp_host": cfg.get("SMTP_HOST", ""),
            "smtp_port": int(cfg.get("SMTP_PORT", "") or 465),
        }
        if cfg.get("EMAIL_USER")
        else None,
        "feishu": {
            "app_id": cfg.get("FEISHU_APP_ID", ""),
            "app_secret": cfg.get("FEISHU_APP_SECRET", ""),
            "bitable_app_token": cfg.get("FEISHU_BITABLE_APP_TOKEN", ""),
            "bitable_table_id": cfg.get("FEISHU_BITABLE_TABLE_ID", ""),
            "calendar_id": cfg.get("FEISHU_CALENDAR_ID", ""),
        }
        if cfg.get("FEISHU_APP_ID")
        else None,
    }


# ============================================================
# 3. Sandbox Adapter — 所有模拟行为明确标记 SIMULATED
# ============================================================


def _sandbox_token_usage() -> dict:
    return {"input": 1_240, "output": 386, "total": 1_626}


def _sandbox_memory_status() -> dict:
    turn_count = max(1, len(st.session_state.messages) // 2)
    return {
        "long_term_memory_enabled": False,
        "current_turns": turn_count,
        "max_session_turns": 100,
        "session_limit_reached": False,
        "memory_snapshot_exists": turn_count >= 2,
    }


def _detect_intents(text: str) -> list[str]:
    """互斥意图识别：Wikipedia/Read Email 独占，其余可组合形成 Multi-task。"""
    intents: list[str] = []
    seen: set[str] = set()

    def add(intent: str) -> None:
        if intent not in seen:
            seen.add(intent)
            intents.append(intent)

    # ── 独占分类：Wikipedia 不触发 RAG ──
    if "wikipedia" in text or "维基" in text:
        return ["wikipedia"]

    # ── 独占分类：Read Email 不触发 Send Email HITL ──
    if any(
        k in text
        for k in ("查看邮件", "读邮件", "查看最近", "读取邮件", "read email", "收件箱")
    ):
        return ["read_email"]

    # ── Send Email ──
    if any(
        k in text
        for k in ("发送邮件", "发邮件", "发个邮件", "send email", "给", "发送")
    ):
        if "邮件" in text or "email" in text or "mail" in text or "@" in text:
            add("send_email")

    # ── RAG（知识库/报销/政策/规范/检索）──
    if any(
        k in text for k in ("报销", "政策", "规范", "知识库", "检索", "rag", "查询报销")
    ):
        add("rag")

    # ── Web Search（联网搜索）──
    if any(
        k in text
        for k in (
            "联网搜索",
            "网上搜索",
            "web search",
            "搜索最近",
            "搜索新闻",
            "搜索.*信息",
        )
    ):
        add("web_search")
    elif "搜索" in text and not any(
        k in text for k in ("报销", "政策", "规范", "知识库")
    ):
        add("web_search")

    # ── Calendar ──
    if any(k in text for k in ("日历", "calendar", "会议", "日程", "创建.*会议")):
        add("calendar")

    # ── Task Log ──
    if any(k in text for k in ("记录", "任务记录", "飞书任务", "bitable")):
        add("task_log")

    return intents


def mock_run_agent(instruction: str) -> dict:
    """Sandbox：互斥意图路由，支持复合任务。Token Opt 开关影响 RAG trace。Integration 使用真实任务日志字段。"""
    text = instruction.lower()
    intents = _detect_intents(text)
    opts = st.session_state.token_opts
    now = datetime.now()
    created_at = now.strftime("%H:%M:%S")
    executed_at = (now + timedelta(seconds=2)).strftime("%H:%M:%S")

    # ── 提取参数 ──
    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", instruction)
    receiver = email_match.group(0) if email_match else "recipient@example.com"

    meeting_time = "15:00–16:00"
    if "下午 3" in instruction or "下午3" in instruction:
        meeting_time = "15:00–16:00"
    elif "上午 10" in instruction or "上午10" in instruction:
        meeting_time = "10:00–11:00"
    elif "下午 2" in instruction or "下午2" in instruction:
        meeting_time = "14:00–15:00"

    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    meeting_date = tomorrow
    if "今天" in instruction:
        meeting_date = datetime.now().strftime("%Y-%m-%d")

    has_send = "send_email" in intents
    has_read = "read_email" in intents
    has_rag = "rag" in intents
    has_calendar = "calendar" in intents
    has_wiki = "wikipedia" in intents
    has_web = "web_search" in intents
    has_task = "task_log" in intents

    # ── 构建 trace ──
    trace = ["REQUEST", "PLANNING"]
    integrations: list[dict] = []

    def _integ(task_name, task_type, tool, status, **extra):
        rec = {
            "任务名称": task_name,
            "任务类型": task_type,
            "调用工具": tool,
            "状态": status,
            "创建时间": created_at,
            "执行时间": executed_at if status != "WAITING APPROVAL" else "—",
        }
        rec.update(extra)
        integrations.append(rec)

    if has_rag:
        if opts.get("query_rewrite", True):
            trace.append("QUERY REWRITE")
        trace.append("RAG RETRIEVAL")
        if opts.get("rag_context_compression", True):
            trace.append("CONTEXT COMPRESSION")
        else:
            trace.append("RAW CONTEXT")
        _integ("知识库检索", "knowledge_search", "query_knowledge_base", "COMPLETED")

    if has_wiki:
        trace.append("WIKIPEDIA LOOKUP")
        _integ("Wikipedia 查询", "wikipedia_lookup", "query_wikipedia", "COMPLETED")

    if has_web:
        trace.append("WEB SEARCH")
        _integ("联网搜索", "web_search", "web_search", "COMPLETED")

    if has_calendar:
        trace.append("CALENDAR")
        _integ(
            "创建日历事件",
            "create_calendar",
            "create_calendar",
            "COMPLETED",
            事件="项目会议",
            日期=meeting_date,
            时间=meeting_time,
        )

    if has_read:
        trace.append("READ EMAIL")
        _integ("读取邮件", "read_email", "read_email", "COMPLETED")

    if has_send:
        trace.append("SEND EMAIL")
        trace.append("HITL CHECK")
        _integ(
            "发送邮件",
            "send_email",
            "send_email",
            "WAITING APPROVAL",
            收件人=receiver,
            主题="OmniPlanner 项目进展",
        )

    if has_task:
        trace.append("TASK LOG")
        tools_used = " + ".join(
            i.get("调用工具", "") for i in integrations if i.get("调用工具")
        )
        _integ(
            "任务执行记录",
            "multi_tool" if len(integrations) > 1 else "task_log",
            "create_feishu_task",
            "COMPLETED",
            调用工具=tools_used or "—",
        )

    if not intents:
        trace.append("RESPONSE")
    elif has_send:
        pass  # 等待 HITL
    else:
        trace.append("RESPONSE")

    # ── 构建输出 ──
    output_parts = []
    if has_rag:
        output_parts.append(
            "📚 **知识库检索结果（模拟）**\n\n"
            "报销政策要点：\n"
            "1. 差旅报销需在出差结束后 7 个工作日内提交\n"
            "2. 住宿标准：一线城市 ≤ 500 元/晚\n"
            "3. 餐饮标准：≤ 100 元/天\n\n"
            "⚠ SANDBOX · SIMULATED"
        )
    if has_wiki:
        output_parts.append(
            "🌐 **Wikipedia 查询（模拟）**\n\n"
            "LangGraph 是 LangChain 团队推出的有状态多角色编排框架，支持循环、分支与人工介入。\n\n"
            "⚠ SANDBOX · SIMULATED"
        )
    if has_web:
        output_parts.append(
            "🔍 **联网搜索结果（模拟）**\n\n"
            "近期 AI Agent 领域动态：多智能体协作框架持续演进，工具调用标准化趋势明显。\n\n"
            "⚠ SANDBOX · SIMULATED"
        )
    if has_calendar:
        output_parts.append(
            f"📅 **日历事件已模拟创建**\n\n"
            f"事件：项目会议\n日期：{meeting_date}\n时间：{meeting_time}\n状态：MOCK CREATED\n\n"
            "⚠ 不会真实写入飞书日历。"
        )
    if has_read:
        output_parts.append(
            "📬 **读取邮件（模拟）**\n\n"
            "From: demo@example.com\n"
            "Subject: 项目进度\n"
            "Date: 2026-10-07\n\n"
            "你好，本周开发进展顺利，核心功能已完成联调。\n\n"
            "⚠ SANDBOX · SIMULATED"
        )
    if has_send:
        output_parts.append(
            f"📧 **邮件发送已挂起**\n\n"
            f"收件人：{receiver}\n"
            "检测到外部写入操作，Agent 已暂停执行，等待人工确认。\n\n"
            "⚠ SANDBOX · SIMULATED — 不会真实发送邮件。"
        )
    if has_task:
        output_parts.append(
            "✅ **任务已记录至飞书多维表格（模拟）**\n\n"
            "任务日志已写入 Mock Bitable。\n\n"
            "⚠ SANDBOX · SIMULATED"
        )
    if not intents:
        output_parts.append(
            "你好！我是 OmniPlanner，一个个人事务自动化 Agent。\n\n"
            "我可以帮你：\n"
            "• 🔍 检索知识库\n"
            "• 📧 发送 / 读取邮件\n"
            "• 📅 创建日历事件\n"
            "• 🌐 联网搜索 / Wikipedia 查询\n"
            "• 📝 记录任务到飞书多维表格\n\n"
            "⚠ 当前为 SANDBOX 演示模式，所有操作为模拟数据。"
        )

    output = "\n\n".join(output_parts)

    # ── opt_data ──
    opt_data = None
    if has_rag:
        opt_data = {}
        if opts.get("query_rewrite", True):
            opt_data["query_rewrite"] = {
                "original": len(instruction),
                "rewritten": max(8, len(instruction) // 2),
            }
        if opts.get("rag_context_compression", True):
            opt_data["rag_context"] = {"retrieved": 3, "compressed": 2}

    # ── 状态 ──
    if has_send:
        status = "SUSPENDED"
        task_id = f"sandbox-hitl-{uuid.uuid4().hex[:8]}"
        preview = "这是一封 Sandbox 模拟邮件，不会产生真实外部副作用。"
        subject = "OmniPlanner 项目进展"
    else:
        status = "COMPLETED"
        task_id = None
        preview = None
        subject = None

    return {
        "status": status,
        "output": output,
        "token_usage": _sandbox_token_usage(),
        "task_id": task_id,
        "preview": preview,
        "memory": _sandbox_memory_status(),
        "receiver": receiver if has_send else None,
        "subject": subject,
        "_sb_trace": trace,
        "_sb_tool": integrations[0]["调用工具"] if integrations else None,
        "_sb_opt_data": opt_data,
        "_sb_integrations": integrations,
    }


def mock_confirm_hitl(task_id: str, user_action: str) -> dict:
    if user_action == "rejected":
        return {
            "status": "REJECTED",
            "task_id": task_id,
            "message": "模拟邮件发送已取消（SIMULATED）",
        }
    return {
        "status": "COMPLETED",
        "task_id": task_id,
        "message": "模拟邮件发送完成（SIMULATED — 无真实外部副作用）",
    }


# ============================================================
# 4. Session State — 含 Session History Mock
# ============================================================


def _new_session_id() -> str:
    return f"OMNI-{uuid.uuid4().hex[:6].upper()}"


def _mock_session_title(trace: list[str]) -> str:
    if "QUERY REWRITE" in trace or "RAG RETRIEVAL" in trace:
        return "知识检索任务"
    if "HITL CHECK" in trace:
        return "邮件发送任务"
    if len(trace) <= 3:
        return "普通对话"
    return "多工具任务"


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = _new_session_id()
    if "mode" not in st.session_state:
        st.session_state.mode = DEMO_MODE
    if "trace" not in st.session_state:
        st.session_state.trace = []
    if "trace_source" not in st.session_state:
        st.session_state.trace_source = None
    if "current_tool" not in st.session_state:
        st.session_state.current_tool = None
    if "hitl_task_id" not in st.session_state:
        st.session_state.hitl_task_id = None
    if "hitl_preview" not in st.session_state:
        st.session_state.hitl_preview = None
    if "hitl_receiver" not in st.session_state:
        st.session_state.hitl_receiver = None
    if "hitl_subject" not in st.session_state:
        st.session_state.hitl_subject = None
    if "token_usage" not in st.session_state:
        st.session_state.token_usage = {"input": 0, "output": 0, "total": 0}
    if "token_source" not in st.session_state:
        st.session_state.token_source = None
    if "memory_status" not in st.session_state:
        st.session_state.memory_status = _sandbox_memory_status()
    if "memory_source" not in st.session_state:
        st.session_state.memory_source = None
    if "backend_online" not in st.session_state:
        st.session_state.backend_online = False
    if "error" not in st.session_state:
        st.session_state.error = None
    # Live 模式统一错误诊断（来自后端 diagnosis 字段，结构化展示）
    if "diagnosis" not in st.session_state:
        st.session_state.diagnosis = None
    # Live 模式完整对话历史（含 tool_calls 与 tool 结果），用于下一轮请求传给后端，
    # 使 Agent 能记住之前的工具调用及结果，避免下一轮否认已执行的操作。
    if "live_conversation" not in st.session_state:
        st.session_state.live_conversation = []
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = "AGENT READY"
    if "opt_data" not in st.session_state:
        st.session_state.opt_data = None
    if "token_opt_on" not in st.session_state:
        st.session_state.token_opt_on = True
    # 五个独立 Token Optimization 开关（仅 Sandbox Mock UI）
    if "token_opts" not in st.session_state:
        st.session_state.token_opts = {o["key"]: True for o in TOKEN_OPTIMIZATIONS}
    # Sandbox Integration Activity（动态生成）
    if "integrations" not in st.session_state:
        st.session_state.integrations = []
    # Chat Input 可填充文本（示例按钮写入此处）
    if "chat_input" not in st.session_state:
        st.session_state.chat_input = ""
    # Live Configuration 保存（仅 session_state，不落盘）
    if "live_config" not in st.session_state:
        st.session_state.live_config = None
    # Session History Mock（仅 Sandbox 使用）
    if "session_history" not in st.session_state:
        st.session_state.session_history = []


def _save_current_session_to_history() -> None:
    """将当前 Session 快照存入历史（Sandbox Mock）。"""
    if st.session_state.mode != "sandbox":
        return
    if not st.session_state.messages:
        return
    sid = st.session_state.session_id
    # 更新或新增
    for s in st.session_state.session_history:
        if s["id"] == sid:
            s["title"] = _mock_session_title(st.session_state.trace)
            s["updated"] = datetime.now().strftime("%H:%M")
            s["preview"] = st.session_state.messages[-1]["content"][:60]
            s["messages"] = list(st.session_state.messages)
            s["trace"] = list(st.session_state.trace)
            s["memory_status"] = dict(st.session_state.memory_status)
            s["token_usage"] = dict(st.session_state.token_usage)
            return
    st.session_state.session_history.append({
        "id": sid,
        "title": _mock_session_title(st.session_state.trace),
        "created": datetime.now().strftime("%H:%M"),
        "updated": datetime.now().strftime("%H:%M"),
        "preview": st.session_state.messages[-1]["content"][:60],
        "messages": list(st.session_state.messages),
        "trace": list(st.session_state.trace),
        "memory_status": dict(st.session_state.memory_status),
        "token_usage": dict(st.session_state.token_usage),
    })


def _reset_runtime_state() -> None:
    st.session_state.messages = []
    st.session_state.trace = []
    st.session_state.trace_source = None
    st.session_state.current_tool = None
    st.session_state.hitl_task_id = None
    st.session_state.hitl_preview = None
    st.session_state.hitl_receiver = None
    st.session_state.hitl_subject = None
    st.session_state.token_usage = {"input": 0, "output": 0, "total": 0}
    st.session_state.token_source = None
    st.session_state.memory_status = _sandbox_memory_status()
    st.session_state.memory_source = None
    st.session_state.error = None
    st.session_state.diagnosis = None
    st.session_state.live_conversation = []
    st.session_state.agent_state = "AGENT READY"
    st.session_state.opt_data = None
    st.session_state.integrations = []
    st.session_state.chat_input = ""


def switch_mode(new_mode: str) -> None:
    if new_mode != st.session_state.mode:
        st.session_state.mode = new_mode
        _reset_runtime_state()
        st.rerun()


def new_session() -> None:
    _save_current_session_to_history()
    st.session_state.session_id = _new_session_id()
    _reset_runtime_state()
    st.rerun()


def switch_to_session(sid: str) -> None:
    """从历史 Session 切换。"""
    for s in st.session_state.session_history:
        if s["id"] == sid:
            _save_current_session_to_history()
            st.session_state.session_id = s["id"]
            st.session_state.messages = list(s["messages"])
            st.session_state.trace = list(s["trace"])
            st.session_state.memory_status = dict(s["memory_status"])
            st.session_state.token_usage = dict(s["token_usage"])
            st.session_state.memory_source = "sandbox"
            st.session_state.token_source = "sandbox"
            st.session_state.trace_source = "sandbox"
            st.session_state.current_tool = (
                "query_knowledge_base" if "RAG RETRIEVAL" in s["trace"] else None
            )
            st.session_state.agent_state = "TASK COMPLETED"
            st.session_state.error = None
            st.session_state.diagnosis = None
            st.session_state.live_conversation = []
            st.session_state.opt_data = None
            st.session_state.hitl_task_id = None
            break
    st.rerun()


def delete_session(sid: str) -> None:
    st.session_state.session_history = [
        s for s in st.session_state.session_history if s["id"] != sid
    ]
    if st.session_state.session_id == sid:
        st.session_state.session_id = _new_session_id()
        _reset_runtime_state()
    st.rerun()


def run_agent_request(instruction: str) -> None:
    add_message("user", instruction)
    st.session_state.error = None
    st.session_state.diagnosis = None
    st.session_state.trace = []
    st.session_state.opt_data = None
    st.session_state.agent_state = "EXECUTING"

    if st.session_state.mode == "live":
        config_payload = _build_live_config_payload()
        # 传递完整对话历史（含 tool_calls 与 tool 结果）给服务端，
        # 使 Agent 记住之前的工具调用及结果，避免下一轮否认已执行的操作。
        # 不含当前指令（服务端会追加 instruction）。
        history = list(st.session_state.live_conversation)
        try:
            result = api_run_agent(
                st.session_state.session_id, instruction, history, config_payload
            )
        except ApiError as exc:
            st.session_state.error = _format_api_error_html(exc)
            st.session_state.agent_state = "FAILED"
            add_message("assistant", f"❌ {exc.args[0]}")
            return
        st.session_state.token_usage = result.get(
            "token_usage", {"input": 0, "output": 0, "total": 0}
        )
        st.session_state.token_source = "live"
        # Demo Live 服务不提供 Memory，如实标记
        st.session_state.memory_status = {
            "long_term_memory_enabled": False,
            "note": "Demo Live 不使用 Redis Memory",
        }
        st.session_state.memory_source = "live"
        st.session_state.trace = [
            ("REQUEST SENT", "指令已发送至 Demo Live 服务"),
            ("AGENT EXECUTION", "LLM 与工具执行完成"),
            ("STATUS RECEIVED", f"状态：{result.get('status', 'UNKNOWN')}"),
            ("RESPONSE RECEIVED", "最终响应已返回"),
        ]
        st.session_state.trace_source = "live"
        st.session_state.current_tool = None
        # 将服务端返回的 tool_calls 转为 Integration Activity 记录（真实数据，非模拟）
        tool_calls = result.get("tool_calls", [])
        st.session_state.integrations = _tool_calls_to_integrations(tool_calls)

        # ★ 将本轮对话追加到 live_conversation，供下一轮请求使用
        # 1) 当前用户指令
        st.session_state.live_conversation.append({
            "role": "user",
            "content": instruction,
        })
        # 2) 助手回复（含 tool_calls，供后端重建消息协议）
        assistant_msg = {"role": "assistant", "content": result.get("output", "")}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": tc.get("id"), "name": tc.get("name"), "args": tc.get("args", {})}
                for tc in tool_calls
            ]
        st.session_state.live_conversation.append(assistant_msg)
        # 3) 每个工具调用对应的 tool 结果消息
        for tc in tool_calls:
            if tc.get("id"):
                st.session_state.live_conversation.append({
                    "role": "tool",
                    "content": tc.get("result", ""),
                    "tool_call_id": tc["id"],
                })
    else:
        time.sleep(0.8)
        result = mock_run_agent(instruction)
        st.session_state.token_usage = result.get("token_usage", _sandbox_token_usage())
        st.session_state.token_source = "sandbox"
        st.session_state.memory_status = result.get("memory", _sandbox_memory_status())
        st.session_state.memory_source = "sandbox"
        st.session_state.trace = result.get("_sb_trace", [])
        st.session_state.trace_source = "sandbox"
        st.session_state.current_tool = result.get("_sb_tool")
        st.session_state.opt_data = result.get("_sb_opt_data")
        st.session_state.integrations = result.get("_sb_integrations", [])

    status = result.get("status", "COMPLETED")
    if status == "SUSPENDED":
        st.session_state.hitl_task_id = result.get("task_id")
        st.session_state.hitl_preview = result.get("preview")
        st.session_state.hitl_receiver = result.get("receiver")
        st.session_state.hitl_subject = result.get("subject")
        st.session_state.agent_state = "HITL APPROVAL REQUIRED"
        add_message("assistant", result.get("output", ""))
    elif status == "SESSION_LIMIT_REACHED":
        st.session_state.agent_state = "SESSION LIMIT REACHED"
        add_message(
            "assistant",
            result.get("output", "当前 Session 已达到对话上限，请新建 Session。"),
        )
    elif status == "FAILED":
        # Live 模式：优先展示后端结构化诊断；无诊断则降级到原始错误信息
        st.session_state.agent_state = "FAILED"
        diag = result.get("diagnosis")
        if diag:
            st.session_state.diagnosis = diag
            st.session_state.error = _format_diagnosis_html(diag)
            add_message(
                "assistant",
                f"❌ {diag.get('error_message', result.get('output', '任务执行失败'))}",
            )
        else:
            # 旧版后端无 diagnosis 字段：优雅降级
            st.session_state.diagnosis = None
            output = result.get("output", "任务执行失败")
            st.session_state.error = (
                f'<div style="color:{C_ERROR};font-family:Orbitron,sans-serif;font-size:15px;'
                f'font-weight:700;letter-spacing:1px;margin-bottom:10px;">❌ TASK FAILED</div>'
                f'<div style="color:{C_CREAM};font-size:13px;line-height:1.6;">{output}</div>'
                f'<div style="color:{C_MUTED};font-size:11px;margin-top:8px;font-family:monospace;">'
                f"诊断信息不可用（后端未返回 diagnosis 字段）</div>"
            )
            add_message("assistant", f"❌ {output}")
    else:
        st.session_state.hitl_task_id = None
        st.session_state.agent_state = "TASK COMPLETED"
        add_message("assistant", result.get("output", ""))


def _tool_calls_to_integrations(tool_calls: list[dict]) -> list[dict]:
    """将 Demo Live 服务返回的 tool_calls 转为 Integration Activity 卡片数据（真实执行记录）。"""
    records = []
    now = datetime.now().strftime("%H:%M:%S")
    type_map = {
        "send_email": "send_email",
        "read_email": "read_email",
        "create_calendar": "create_calendar",
        "create_feishu_task": "task_log",
    }
    tool_name_map = {
        "send_email": "发送邮件",
        "read_email": "读取邮件",
        "create_calendar": "创建飞书日历",
        "create_feishu_task": "创建飞书任务记录",
    }
    for tc in tool_calls:
        name = tc.get("name", "unknown")
        args = tc.get("args", {})
        itype = type_map.get(name, "other")
        rec = {
            "任务名称": tool_name_map.get(name, name),
            "任务类型": itype,
            "调用工具": name,
            "状态": "WAITING APPROVAL" if name == "send_email" else "COMPLETED",
            "创建时间": now,
            "执行时间": now if name != "send_email" else "—",
        }
        # 附加关键字段
        if name == "send_email":
            rec["收件人"] = args.get("receiver", "")
            rec["主题"] = args.get("subject", "")
        elif name == "create_calendar":
            rec["事件"] = args.get("summary", "")
            rec["日期"] = f"{args.get('start_time', '')} ~ {args.get('end_time', '')}"
        elif name == "create_feishu_task":
            rec["任务标题"] = args.get("title", "")
        elif name == "read_email":
            rec["账户"] = args.get("account", "默认")
        records.append(rec)
    return records


def confirm_hitl(user_action: str) -> None:
    task_id = st.session_state.hitl_task_id
    if not task_id:
        return
    st.session_state.diagnosis = None
    if st.session_state.mode == "live":
        try:
            config_payload = _build_live_config_payload()
            result = api_confirm_hitl(task_id, user_action, config_payload)
        except ApiError as exc:
            st.session_state.error = _format_api_error_html(exc)
            st.session_state.agent_state = "FAILED"
            add_message("assistant", f"❌ HITL 确认失败：{exc.args[0]}")
            return
    else:
        time.sleep(0.5)
        result = mock_confirm_hitl(task_id, user_action)
    status = result.get("status", "FAILED")
    message = result.get("message", "")
    # 收集同轮其他工具（非 send_email）的执行结果，用于合并展示
    other_tool_lines = []
    for rec in st.session_state.integrations:
        if rec.get("任务类型") != "send_email" and rec.get("状态") == "COMPLETED":
            tool_label = rec.get("任务名称", rec.get("任务类型", ""))
            # 根据工具类型提取关键信息
            if rec.get("调用工具") == "create_calendar":
                detail = f"{rec.get('事件', '')}（{rec.get('日期', '')}）"
            elif rec.get("调用工具") == "create_feishu_task":
                detail = rec.get("任务标题", "")
            elif rec.get("调用工具") == "read_email":
                detail = f"账户：{rec.get('账户', '默认')}"
            else:
                detail = ""
            other_tool_lines.append(
                f"✅ {tool_label}：{detail}" if detail else f"✅ {tool_label}"
            )

    if status == "COMPLETED":
        combined = f"✅ {message}"
        if other_tool_lines:
            combined += "\n\n" + "\n".join(other_tool_lines)
        add_message("assistant", combined)
    elif status == "REJECTED":
        combined = f"🚫 {message}"
        if other_tool_lines:
            combined += "\n\n" + "\n".join(other_tool_lines)
        add_message("assistant", combined)
    else:
        # FAILED：优先展示诊断
        diag = result.get("diagnosis")
        if diag:
            st.session_state.diagnosis = diag
            st.session_state.error = _format_diagnosis_html(diag)
            add_message("assistant", f"❌ {diag.get('error_message', message)}")
        else:
            add_message("assistant", f"❌ {message}")

    # ★ 更新 live_conversation 中 send_email 的工具结果，
    #   使下一轮 Agent 能知道邮件确认的真实结果（成功/拒绝/失败），
    #   而不是仍看到 "[SUSPENDED]" 然后否认已发送。
    if st.session_state.mode == "live":
        outcome_map = {
            "COMPLETED": f"[HITL_CONFIRMED] 邮件已确认并发送成功：{message}",
            "REJECTED": f"[HITL_REJECTED] 邮件发送被用户拒绝，未产生外部副作用：{message}",
            "FAILED": f"[HITL_FAILED] 邮件确认后发送失败：{message}",
        }
        new_content = outcome_map.get(status, f"[HITL_UNKNOWN] {message}")
        # 找到最后一条内容为 "[SUSPENDED]" 的 tool 消息并更新
        for msg in reversed(st.session_state.live_conversation):
            if msg.get("role") == "tool" and "[SUSPENDED]" in str(
                msg.get("content", "")
            ):
                msg["content"] = new_content
                break

    # 同步更新 Integration Activity 中 send_email 记录的状态
    for rec in st.session_state.integrations:
        if (
            rec.get("任务类型") == "send_email"
            and rec.get("状态") == "WAITING APPROVAL"
        ):
            rec["状态"] = "COMPLETED" if status == "COMPLETED" else "REJECTED"
            if rec.get("执行时间") in (None, "—"):
                rec["执行时间"] = datetime.now().strftime("%H:%M:%S")
            break
    st.session_state.hitl_task_id = None
    st.session_state.hitl_preview = None
    st.session_state.hitl_receiver = None
    st.session_state.hitl_subject = None
    st.session_state.agent_state = "TASK COMPLETED" if status != "FAILED" else "FAILED"


def add_message(role: str, content: str) -> None:
    st.session_state.messages.append({"role": role, "content": content})


# Preserved interaction controls, with presentation-only style adaptation.


def render_live_warning_and_config() -> None:
    """Live 模式：安全警告 + 凭证配置（LLM/Email/Feishu）。Redis/Chroma 不配置。"""
    if st.session_state.mode != "live":
        return
    if PUBLIC_DEMO:
        st.info(PUBLIC_LIVE_NOTICE)
        st.caption("公开演示不收集 API Key、邮箱授权码或飞书凭证。")
        return

    # 安全警告
    st.markdown(
        f"""
        <div style="background:{C_PANEL};
        border:2px solid {C_WARN};border-radius:0;padding:16px;margin-bottom:16px;
        ">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                <span style="font-size:18px;">⚠</span>
                <span style="font-family:var(--neo-body);font-size:15px;font-weight:700;
                color:{C_WARN};letter-spacing:2px;">LIVE MODE · LIMITED REAL INTEGRATION TEST</span>
            </div>
            <div style="color:{C_CREAM};font-size:13px;line-height:1.7;font-family:'Exo 2',sans-serif;">
                Live 模式允许输入 API Key、邮箱凭证和飞书凭证。仅应在可信环境中使用真实凭证，
                不要向陌生网站提交生产环境 API Key、密码或其他敏感信息。
                完整功能建议克隆项目并在本地配置运行。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(_section_title("LIVE CONFIGURATION"), unsafe_allow_html=True)
    st.markdown(
        f"<div style=\"color:{C_DIM};font-size:13.5px;line-height:1.7;margin-bottom:14px;font-family:'Exo 2',sans-serif;\">"
        f"填写运行时凭证并保存至当前会话。每次发送指令时，凭证会随请求传递至 "
        f'<code style="color:{C_CYAN};background:{C_PANEL};padding:1px 4px;border-radius:0;">Demo Live 服务</code> '
        f"（端口 8001），用于初始化 LLM / 邮箱 / 飞书客户端。"
        f'<br>凭证<b style="color:{C_CREAM};">不会</b>写入磁盘、<code style="color:{C_CYAN};background:{C_PANEL};padding:1px 4px;border-radius:0;">.env</code> 或服务端全局变量；'
        f"服务重启后内存中的待确认任务会清空。"
        f'<br><b style="color:{C_WARN};">安全提示</b>：本服务仅用于本地可信环境，请勿暴露到公网。</div>',
        unsafe_allow_html=True,
    )

    with st.expander("⚙ 展开 Live 凭证配置（LLM / Email / Feishu）", expanded=False):
        # LLM
        st.markdown(
            f'<div style="font-family:var(--neo-body);font-size:12px;letter-spacing:2px;'
            f'color:{C_CYAN};margin-bottom:8px;">◆ LLM / DEEPSEEK</div>',
            unsafe_allow_html=True,
        )
        st.text_input(
            "DEEPSEEK_API_KEY",
            type="password",
            placeholder="sk-...（随请求传递至 Demo Live 服务，不落盘）",
            key="live_deepseek_key",
            label_visibility="collapsed",
        )
        st.text_input(
            "DEEPSEEK_MODEL", placeholder="deepseek-chat", key="live_deepseek_model"
        )
        st.text_input(
            "DEEPSEEK_BASE_URL",
            placeholder="https://api.deepseek.com",
            key="live_deepseek_url",
        )

        # Email
        st.markdown(
            f'<div style="font-family:var(--neo-body);font-size:12px;letter-spacing:2px;'
            f'color:{C_PINK};margin:14px 0 8px;">◆ EMAIL</div>',
            unsafe_allow_html=True,
        )
        st.text_input(
            "EMAIL USERNAME", placeholder="you@example.com", key="live_email_user"
        )
        st.text_input(
            "EMAIL PASSWORD",
            type="password",
            placeholder="••••••••",
            key="live_email_pass",
        )
        st.text_input("SMTP HOST", placeholder="smtp.example.com", key="live_smtp_host")
        st.text_input("SMTP PORT", placeholder="465", key="live_smtp_port")

        # Feishu
        st.markdown(
            f'<div style="font-family:var(--neo-body);font-size:12px;letter-spacing:2px;'
            f'color:{C_TEAL};margin:14px 0 8px;">◆ FEISHU</div>',
            unsafe_allow_html=True,
        )
        st.text_input("FEISHU_APP_ID", placeholder="cli_...", key="live_feishu_appid")
        st.text_input(
            "FEISHU_APP_SECRET",
            type="password",
            placeholder="••••••••",
            key="live_feishu_secret",
        )
        st.text_input(
            "FEISHU_BITABLE_APP_TOKEN",
            placeholder="bascn...",
            key="live_feishu_bitable_token",
        )
        st.text_input(
            "FEISHU_BITABLE_TABLE_ID", placeholder="tbl...", key="live_feishu_table_id"
        )
        st.text_input(
            "FEISHU_CALENDAR_ID", placeholder="primary", key="live_feishu_calendar_id"
        )

        # Memory & RAG — 不可用
        col_mem, col_rag = st.columns(2)
        with col_mem:
            st.markdown(
                f'<div class="neo-card" style="margin-top:14px;border-color:{C_MUTED}40;text-align:center;">'
                f'<div style="font-family:var(--neo-body);font-size:12px;letter-spacing:2px;color:{C_MUTED};">MEMORY</div>'
                f'<div style="color:{C_DIM};font-size:12px;margin-top:6px;font-family:monospace;">UNAVAILABLE IN ONLINE DEMO</div>'
                f'<div style="color:{C_MUTED};font-size:11px;margin-top:4px;font-family:sans-serif;">Redis 未配置</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_rag:
            st.markdown(
                f'<div class="neo-card" style="margin-top:14px;border-color:{C_MUTED}40;text-align:center;">'
                f'<div style="font-family:var(--neo-body);font-size:12px;letter-spacing:2px;color:{C_MUTED};">RAG</div>'
                f'<div style="color:{C_DIM};font-size:12px;margin-top:6px;font-family:monospace;">NOT AVAILABLE IN ONLINE DEMO</div>'
                f'<div style="color:{C_MUTED};font-size:11px;margin-top:4px;font-family:sans-serif;">向量数据库与 Embedding 未配置</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        # SAVE CONFIG — 仅保存到 session_state，不写入磁盘 / .env / 服务端
        col_save, col_note = st.columns([1, 3])
        with col_save:
            if st.button(
                "💾 SAVE CONFIG",
                key="save_live_config",
                width="stretch",
                type="primary",
            ):
                st.session_state.live_config = {
                    "DEEPSEEK_API_KEY": st.session_state.get("live_deepseek_key", ""),
                    "DEEPSEEK_MODEL": st.session_state.get("live_deepseek_model", ""),
                    "DEEPSEEK_BASE_URL": st.session_state.get("live_deepseek_url", ""),
                    "EMAIL_USER": st.session_state.get("live_email_user", ""),
                    "EMAIL_PASSWORD": st.session_state.get("live_email_pass", ""),
                    "SMTP_HOST": st.session_state.get("live_smtp_host", ""),
                    "SMTP_PORT": st.session_state.get("live_smtp_port", ""),
                    "FEISHU_APP_ID": st.session_state.get("live_feishu_appid", ""),
                    "FEISHU_APP_SECRET": st.session_state.get("live_feishu_secret", ""),
                    "FEISHU_BITABLE_APP_TOKEN": st.session_state.get(
                        "live_feishu_bitable_token", ""
                    ),
                    "FEISHU_BITABLE_TABLE_ID": st.session_state.get(
                        "live_feishu_table_id", ""
                    ),
                    "FEISHU_CALENDAR_ID": st.session_state.get(
                        "live_feishu_calendar_id", ""
                    ),
                    "_saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
        with col_note:
            cfg = st.session_state.get("live_config")
            if cfg:
                saved = cfg.get("_saved_at", "")
                # 构建已配置字段摘要（隐藏敏感信息）
                secret_fields = {
                    "DEEPSEEK_API_KEY",
                    "EMAIL_PASSWORD",
                    "FEISHU_APP_SECRET",
                }
                summary_rows = []
                for k, v in cfg.items():
                    if k == "_saved_at" or not v:
                        continue
                    if k in secret_fields:
                        summary_rows.append(
                            f'<span style="color:{C_CYAN};">{k}</span>: '
                            f'<span style="color:{C_TEAL};">••••••••</span>'
                        )
                    else:
                        safe_v = str(v).replace("<", "&lt;")[:60]
                        summary_rows.append(
                            f'<span style="color:{C_CYAN};">{k}</span>: '
                            f'<span style="color:{C_CREAM};">{safe_v}</span>'
                        )
                summary_html = (
                    "<br>".join(summary_rows)
                    if summary_rows
                    else f'<span style="color:{C_MUTED};">（所有字段为空）</span>'
                )
                st.markdown(
                    f'<div class="neo-card" style="padding:12px;border-color:{C_TEAL}50;">'
                    f'<div style="color:{C_TEAL};font-size:13px;font-family:monospace;margin-bottom:6px;">'
                    f"✓ CONFIG SAVED · {saved}</div>"
                    f'<div style="font-size:12.5px;font-family:monospace;line-height:1.8;">{summary_html}</div>'
                    f'<div style="color:{C_TEAL};font-size:11.5px;margin-top:8px;line-height:1.5;font-family:sans-serif;">'
                    f"✓ 已保存至当前会话，发送指令时将随请求传递至 Demo Live 服务（端口 8001）。"
                    f"凭证不落盘。</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def render_integration_activity() -> None:
    """Integration Activity：展示本次任务触发的外部系统操作记录。"""
    st.markdown(_section_title("操作记录"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "展示本次任务触发的外部系统操作记录，如知识库检索、邮件发送、日历创建、任务记录等。"
        ),
        unsafe_allow_html=True,
    )

    is_live = st.session_state.mode == "live"
    integrations = st.session_state.integrations

    if not integrations:
        hint = (
            "输入指令后，此处将展示真实工具调用记录。"
            if is_live
            else "输入指令后，此处将展示模拟的外部系统操作。"
        )
        st.markdown(
            f'<div style="color:{C_MUTED};font-size:14px;font-family:sans-serif;'
            f'padding:20px 0;text-align:center;line-height:1.7;">— AWAITING EXECUTION —<br>'
            f'<span style="font-size:13px;">{hint}</span></div>',
            unsafe_allow_html=True,
        )
        return

    # 任务类型颜色映射
    type_colors = {
        "knowledge_search": C_CYAN,
        "create_calendar": C_CORAL,
        "send_email": C_WARN,
        "read_email": C_INFO,
        "wikipedia_lookup": C_INFO,
        "web_search": C_INFO,
        "task_log": C_TEAL,
        "multi_tool": C_TEAL,
    }
    status_colors = {
        "COMPLETED": C_TEAL,
        "WAITING APPROVAL": C_GOLD,
        "REJECTED": C_CORAL,
        "FAILED": C_ERROR,
    }

    for integ in integrations:
        itype = integ.get("任务类型", "unknown")
        color = type_colors.get(itype, C_DIM)
        name = integ.get("任务名称", "")
        tool = integ.get("调用工具", "")
        status = integ.get("状态", "")
        status_color = status_colors.get(status, C_DIM)
        created = integ.get("创建时间", "—")
        executed = integ.get("执行时间", "—")

        # 额外字段行（非标准字段）
        field_rows = ""
        for k, v in integ.items():
            if k in (
                "任务名称",
                "任务类型",
                "调用工具",
                "状态",
                "创建时间",
                "执行时间",
            ):
                continue
            field_rows += (
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:4px 0;border-bottom:1px solid {C_BORDER_SOFT};">'
                f'<span style="color:{C_DIM};font-size:12.5px;font-family:monospace;">{k}</span>'
                f'<span style="color:{C_CREAM};font-size:12.5px;font-family:monospace;">{v}</span></div>'
            )

        st.markdown(
            f'<div class="neo-card" style="margin-bottom:10px;border-color:{color}40;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
            f'<span style="font-family:var(--neo-body);font-size:14px;font-weight:600;'
            f'letter-spacing:1px;color:{color};">{name}</span>'
            f"{_badge(status, status_color)}</div>"
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px 16px;margin-bottom:10px;">'
            f'<div style="color:{C_DIM};font-size:12px;font-family:monospace;">任务类型</div>'
            f'<div style="color:{C_CREAM};font-size:12px;font-family:monospace;">{itype}</div>'
            f'<div style="color:{C_DIM};font-size:12px;font-family:monospace;">调用工具</div>'
            f'<div style="color:{C_CREAM};font-size:12px;font-family:monospace;">{tool}</div>'
            f'<div style="color:{C_DIM};font-size:12px;font-family:monospace;">创建时间</div>'
            f'<div style="color:{C_CREAM};font-size:12px;font-family:monospace;">{created}</div>'
            f'<div style="color:{C_DIM};font-size:12px;font-family:monospace;">执行时间</div>'
            f'<div style="color:{C_CREAM};font-size:12px;font-family:monospace;">{executed}</div>'
            f"</div>"
            f"{field_rows}"
            f'<div style="color:{C_MUTED};font-size:11.5px;margin-top:10px;font-family:sans-serif;">'
            f"{('LIVE · REAL — 真实外部操作' if is_live else 'SANDBOX · SIMULATED — 不会产生真实外部副作用')}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # 语义说明
    has_task_log = any(
        i.get("任务类型") in ("task_log", "multi_tool") for i in integrations
    )
    has_calendar = any(i.get("任务类型") == "create_calendar" for i in integrations)
    if has_task_log or has_calendar:
        notes = []
        if has_task_log:
            notes.append(
                "📝 真实环境中，系统会在配置好的飞书多维表格中生成任务记录，每个任务对应一条记录；当前卡片仅用于展示记录内容。"
            )
        if has_calendar:
            notes.append(
                "📅 真实环境中，系统会自动创建对应日程并将其加入配置好的飞书日历；当前卡片仅用于展示操作结果。"
            )
        st.markdown(
            f'<div style="color:{C_DIM};font-size:12.5px;line-height:1.7;margin-top:6px;'
            f"padding:10px 12px;background:{C_PANEL_ALT};border-radius:0;"
            f'border:2px solid {C_BORDER};">' + "<br>".join(notes) + "</div>",
            unsafe_allow_html=True,
        )


def render_session_archive() -> None:
    """Session Archive / History（仅 Sandbox Mock）。"""
    st.markdown(_section_title("会话历史"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "查看并切换历史 Session 记录（Sandbox 为本地模拟，Live 需后端 session history API）。"
        ),
        unsafe_allow_html=True,
    )

    if st.session_state.mode != "sandbox":
        st.markdown(
            f'<div class="neo-card" style="text-align:center;padding:20px;">'
            f'<div style="color:{C_DIM};font-family:sans-serif;font-size:13px;">'
            f"Demo Live 服务不提供 Session History（无 Redis 持久化）。<br>"
            f"当前页面会话消息仅保存在浏览器端，不展示虚假的持久化历史。</div></div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div style="color:{C_DIM};font-size:11px;margin-bottom:12px;font-family:sans-serif;'
        f'padding:8px 12px;background:{C_GOLD}11;border:1px solid {C_GOLD}33;border-radius:0;">'
        f"SANDBOX · SIMULATED — Memory / Session History is simulated locally. "
        f"This demo does not connect to Redis, so these records are not real persistent history.</div>",
        unsafe_allow_html=True,
    )

    history = st.session_state.session_history
    if not history:
        st.markdown(
            f'<div style="color:{C_MUTED};font-size:13px;font-family:sans-serif;'
            f'padding:16px 0;text-align:center;">No archived sessions yet. '
            f"Create a new session to see history here.</div>",
            unsafe_allow_html=True,
        )
        return

    for s in history:
        is_current = s["id"] == st.session_state.session_id
        border = C_CYAN if is_current else C_BORDER
        glow = "" if is_current else ""
        st.markdown(
            f'<div class="neo-card" style="border-color:{border};{glow}margin-bottom:8px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;">'
            f"<div>"
            f'<div style="font-family:var(--neo-body);font-size:13px;color:{C_CYAN if is_current else C_CREAM};'
            f'font-weight:600;">{s["title"]}</div>'
            f'<div style="font-family:monospace;font-size:11px;color:{C_DIM};margin-top:2px;">{s["id"]}</div>'
            f'<div style="color:{C_MUTED};font-size:11px;margin-top:4px;font-family:sans-serif;">{s["preview"]}...</div>'
            f"</div>"
            f'<div style="text-align:right;">'
            f'<div style="color:{C_DIM};font-size:10px;font-family:monospace;">{s["updated"]}</div>'
            f"</div></div></div>",
            unsafe_allow_html=True,
        )
        col_open, col_del = st.columns([3, 1])
        with col_open:
            if st.button(
                "↪ Open", key=f"open_{s['id']}", width="stretch", disabled=is_current
            ):
                switch_to_session(s["id"])
        with col_del:
            if st.button("✕", key=f"del_{s['id']}", width="stretch"):
                delete_session(s["id"])


@st.dialog("邮件发送确认", width="large")
def hitl_dialog() -> None:
    """HITL 模态确认框（Streamlit 原生 dialog）。"""
    is_sandbox = st.session_state.mode == "sandbox"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;flex-wrap:wrap;">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{C_GOLD};'
        f'"></span>'
        f"{_badge('ACTION · SEND EMAIL', C_GOLD)}"
        f"{_badge('SANDBOX · SIMULATED' if is_sandbox else 'LIVE', C_MUTED)}"
        f"</div>",
        unsafe_allow_html=True,
    )
    if st.session_state.hitl_receiver:
        st.markdown(
            f'<div style="color:{C_DIM};font-size:10px;letter-spacing:1px;font-family:monospace;margin-bottom:2px;">RECIPIENT</div>'
            f'<div style="color:{C_CREAM};font-size:14px;font-family:monospace;margin-bottom:10px;">{st.session_state.hitl_receiver}</div>',
            unsafe_allow_html=True,
        )
    if st.session_state.hitl_subject:
        st.markdown(
            f'<div style="color:{C_DIM};font-size:10px;letter-spacing:1px;font-family:monospace;margin-bottom:2px;">SUBJECT</div>'
            f'<div style="color:{C_CREAM};font-size:14px;font-family:monospace;margin-bottom:10px;">{st.session_state.hitl_subject}</div>',
            unsafe_allow_html=True,
        )
    if st.session_state.hitl_preview:
        st.markdown(
            f'<div style="color:{C_DIM};font-size:10px;letter-spacing:1px;font-family:monospace;margin-bottom:2px;">PREVIEW</div>'
            f'<div style="color:{C_CREAM};font-size:13px;font-family:sans-serif;padding:10px;'
            f'background:{C_PANEL_ALT};border-radius:0;margin-bottom:14px;">{st.session_state.hitl_preview}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div style="color:{C_WARN};font-size:13px;margin-bottom:16px;font-family:sans-serif;">'
        f"{('Sandbox 模拟操作：确认后仅更新演示结果，不会真实发送邮件。' if is_sandbox else '此操作将真实发送邮件。请核对收件人、主题与正文后确认。')}</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✓ APPROVE", width="stretch", type="primary", key="hitl_approve"):
            confirm_hitl("approved")
            st.rerun()
    with col2:
        if st.button("✗ REJECT", width="stretch", key="hitl_reject"):
            confirm_hitl("rejected")
            st.rerun()


# Presentation layer for the independent Neo-Brutalist Demo entry point.

NEO_CSS = """
<style>
:root {
    --neo-ink: #161616;
    --neo-paper: #fffdf7;
    --neo-pink: #ff006e;
    --neo-lime: #ccff00;
    --neo-line: #000000;
    --neo-body: 'Source Sans 3', 'Source Sans Pro', 'Microsoft YaHei', sans-serif;
    --neo-mono: 'JetBrains Mono', Consolas, 'Microsoft YaHei', monospace;
}
.stApp { background: var(--neo-paper); color: var(--neo-ink); }
.stApp, .stMarkdown, input, textarea { font-family: var(--neo-body); }
header[data-testid="stHeader"] { display:none; }
[data-testid="stMain"] .block-container {
    max-width: 1600px; padding: 2.1rem 2.2rem 3rem;
}
.stApp p, .stApp li { line-height: 1.65; }
.stApp h1, .stApp h2, .stApp h3 { color: var(--neo-ink); }
.stApp [style*="Orbitron"] { font-family: var(--neo-body) !important; text-shadow: none !important; }
.stApp [style*="Exo 2"] { font-family: var(--neo-body) !important; }
.neo-brand { display:flex; align-items:center; gap:14px; }
.neo-mark {
    display:grid; place-items:center; width:48px; height:48px; flex-shrink:0;
    background:var(--neo-lime); border:3px solid #000;
    box-shadow:4px 4px 0 #000; font-size:27px; font-weight:900;
}
.neo-brand h1 { margin:0; padding:0; font-size:clamp(25px, 2.8vw, 39px);
    font-weight:900; letter-spacing:-.035em; line-height:1.05; }
.neo-brand p { margin:5px 0 0; font-size:12px; color:#4e493f; }
.neo-session { text-align:right; font:12px var(--neo-mono); padding-top:4px; }
.neo-session strong { display:block; margin-top:4px; font-size:14px; }
.st-key-neo_header { padding-bottom:16px; border-bottom:3px solid #000; margin-bottom:16px; }
.neo-intro {
    display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap;
    gap:12px; margin:0 0 18px; padding:12px 16px;
    background:var(--neo-lime); border:2px solid #000;
}
.neo-intro p { margin:0; font-size:14px; max-width:85ch; }
.neo-intro strong { color:#000; }
.neo-intro-tag { font:700 11px var(--neo-mono); white-space:nowrap; }
.stApp h2.neo-section-title { font-size:17px !important; font-weight:900; letter-spacing:-.015em;
    margin:0 0 6px !important; padding:0; line-height:1.35; }
.stApp p.neo-section-desc { color:#4e493f; font-size:12px !important; line-height:1.6; margin:0 0 14px; }
.neo-badge { display:inline-block; color:#161616; background:#f0eee7;
    border:1.5px solid #000; padding:3px 7px; font:700 10px var(--neo-mono);
    letter-spacing:.02em; line-height:1.45; overflow-wrap:anywhere; }
.neo-badge[data-tone="active"] { background:var(--neo-lime); }
.neo-badge[data-tone="warning"] { background:#ffedb4; }
.neo-badge[data-tone="error"] { background:#ffdbe6; }
.neo-badge[data-tone="info"] { background:#d6f7ff; }
.neo-card { background:#fff; border:2px solid #000 !important;
    border-radius:0 !important; padding:14px; box-shadow:3px 3px 0 #000;
    overflow-wrap:anywhere; }
.st-key-neo_command_panel, .st-key-neo_inspector { min-width:0; }
.st-key-neo_command_panel { padding:18px 16px; background:#f2f0e8; border:2px solid #000; }
.st-key-neo_inspector { padding-left:8px; }
.st-key-neo_chat_panel { border:3px solid #000; background:#fff; box-shadow:7px 7px 0 #000; }
.st-key-neo_chat_heading { padding:17px 20px 8px; border-bottom:2px solid #000; background:#fff; }
.st-key-neo_chat_heading h2.neo-section-title { font-size:23px !important; }
.st-key-agent_activity_scroll {
    height:clamp(230px, calc(100dvh - 450px), 452px);
    max-height:452px; overflow-y:auto; overflow-x:hidden;
    padding:16px 20px; box-sizing:border-box; overscroll-behavior:contain;
}
.neo-empty { min-height:clamp(190px, calc(100dvh - 490px), 360px); display:flex; flex-direction:column; justify-content:center;
    align-items:flex-start; padding:12px 10px; }
.neo-empty h2 { font-size:clamp(28px,3vw,44px); font-weight:900;
    line-height:1.2; letter-spacing:-.03em; margin:18px 0 12px; padding:0; }
.neo-empty p { max-width:42ch; color:#4e493f; font-size:14px; margin:0; }
.neo-empty .neo-arrow { font:900 38px var(--neo-mono); line-height:1; }
.stChatMessage { background:#f6f5ef; border:1.5px solid #000; border-radius:0;
    padding:14px; margin-bottom:14px; overflow-wrap:anywhere; }
.stChatMessage:has([data-testid="stChatMessageAvatarUser"]) { background:#f1ffc4; }
.stChatMessage p, .stChatMessage li { font-size:15px; color:#161616; }
[data-testid="stChatMessageAvatarUser"] { background:#ccff00; color:#000; border-radius:0; }
[data-testid="stChatMessageAvatarAssistant"] { background:#ff006e; color:#000; border-radius:0; }
.st-key-chat_input_fixed { position:static; padding:14px 18px; border-top:2px solid #000; background:#fffdf7; }
.st-key-chat_input_fixed [data-testid="stHorizontalBlock"] { align-items:stretch; }
.st-key-chat_input_fixed [data-testid="stTextArea"] textarea { min-height:74px; font-size:15px; }
.st-key-chat_input_fixed [data-testid="stButton"] button { min-height:74px; background:var(--neo-pink); color:#000; }
.st-key-chat_input_fixed [data-testid="stColumn"] { min-width:0; }
.neo-input-note { color:#4e493f; font:10px var(--neo-mono); margin:6px 0 0; }
.stButton > button, .stDownloadButton > button {
    border:2px solid #000 !important; border-radius:0 !important;
    background:#fff; color:#161616; font-family:var(--neo-body); font-weight:700;
    box-shadow:3px 3px 0 #000; min-height:38px; padding:7px 12px;
    transition:transform 120ms ease-out, box-shadow 120ms ease-out;
    white-space:normal;
}
.stButton > button p { font-weight:700; font-size:13px; line-height:1.3; }
.stButton > button:hover:not(:disabled) { background:#ccff00; color:#000;
    box-shadow:5px 5px 0 #000; transform:translate(-1px,-1px); }
.stButton > button:active:not(:disabled) { transform:translate(3px,3px); box-shadow:none; }
.stButton > button:disabled { color:#625e55; background:#e8e5dd; box-shadow:none; }
.stButton > button:focus-visible, input:focus-visible, textarea:focus-visible,
[role="radio"]:focus-visible, summary:focus-visible { outline:3px solid #ff006e !important; outline-offset:4px; }
.st-key-send_btn button, .st-key-save_live_config button, .st-key-hitl_approve button {
    background:#ff006e !important; color:#000 !important;
}
.st-key-send_btn button:hover, .st-key-hitl_approve button:hover { background:#ccff00 !important; }
.st-key-new_session_btn button { background:#161616; color:#fff; }
.st-key-neo_command_panel .stButton { margin-bottom:3px; }
.st-key-neo_command_panel .stButton button { text-align:left; justify-content:flex-start; }
.stApp p.neo-command-caption { color:#4e493f; font-size:11px !important; line-height:1.55; margin:3px 0 13px; }
.st-key-neo_command_panel [data-testid="stVerticalBlock"] { gap:0; }
.neo-command-group { margin:14px 0 10px; border-top:2px solid #000; padding-top:12px;
    font:700 10px var(--neo-mono); letter-spacing:.04em; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
    color:#161616 !important; -webkit-text-fill-color:#161616 !important;
    background:#fff !important; caret-color:#161616; border-radius:0 !important;
    font-family:var(--neo-body);
}
[data-testid="stTextInput"] > div, [data-testid="stTextArea"] > div {
    border:2px solid #000 !important; border-radius:0 !important; background:#fff !important;
}
input::placeholder, textarea::placeholder { color:#625c52 !important; -webkit-text-fill-color:#625c52 !important; opacity:1; }
[data-testid="stWidgetLabel"] p { color:#161616; font-weight:600; }
.stRadio label p { font:700 12px var(--neo-mono); }
.stRadio [role="radiogroup"] { gap:16px; }
.neo-stat-list { border-top:2px solid #000; margin:12px 0 8px; }
.neo-stat-row { display:flex; align-items:baseline; justify-content:space-between;
    padding:7px 0; border-bottom:1px solid #b8b3a7; font-size:12px; gap:8px; }
.neo-stat-row strong { font:700 13px var(--neo-mono); }
.neo-stat-row:last-child { border-bottom:2px solid #000; font-weight:700; }
.neo-memory-note { font-size:11px; line-height:1.55; color:#4e493f; padding:8px 0; }
.neo-state { display:flex; align-items:center; gap:9px; font:700 10px var(--neo-mono); padding:8px 0; }
.neo-state-dot { width:8px; height:8px; background:#ccff00; border:1px solid #000; }
.neo-opt-name { font-weight:700; font-size:12px; line-height:1.4; }
.neo-opt-desc { color:#4e493f; font-size:11px; line-height:1.5; margin-bottom:8px; }
.st-key-neo_token_panel { margin-top:18px; border-top:3px solid #000; padding-top:16px; }
.st-key-neo_token_panel [data-testid="stToggle"] { margin:0; }
.st-key-neo_token_panel [data-testid="stWidgetLabel"] p { font-size:12px; }
[data-testid="stExpander"] { border:2px solid #000 !important; border-radius:0; background:#fff; }
[data-testid="stExpander"] summary { min-height:44px; color:#161616; }
[data-testid="stExpander"] summary p { font-weight:700; }
.st-key-neo_evidence { margin-top:30px; padding-top:22px; border-top:3px solid #000; }
.st-key-neo_flow, .st-key-neo_integrations { min-height:150px; }
.neo-flow { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
.neo-flow-node { padding:8px 10px; border:1.5px solid #000; background:#efede6;
    color:#514c43; font:700 10px var(--neo-mono); }
.neo-flow-node.active { background:#ccff00; color:#000; box-shadow:2px 2px 0 #000; }
.neo-flow-arrow { font:700 16px var(--neo-mono); color:#514c43; }
.neo-flow-note { font-size:11px; line-height:1.6; margin-top:12px; color:#4e493f; }
.neo-footer { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
    border-top:2px solid #000; padding-top:16px; margin-top:24px;
    font:10px var(--neo-mono); color:#4e493f; }
[data-testid="stDialog"] > div:has(> [role="dialog"]) {
    border-radius:0 !important; overflow:visible !important; box-shadow:none !important;
}
[data-testid="stDialog"] [role="dialog"] { border:3px solid #000 !important;
    border-radius:0 !important; background:#fffdf7 !important;
    color:#161616; box-shadow:9px 9px 0 #000 !important; }
[data-testid="stDialog"] h2 { font-weight:900; color:#161616; }
[data-testid="stDialog"] [style*="Orbitron"] { font-family:var(--neo-body) !important; }
[data-testid="stDialog"] button { border-radius:0 !important; }
.stApp ::selection, [role="dialog"] ::selection { background:#ccff00; color:#000; }
.stApp * { scrollbar-width:thin; scrollbar-color:#161616 #f0eee7; }
.stApp ::-webkit-scrollbar { width:8px; height:8px; }
.stApp ::-webkit-scrollbar-track { background:#f0eee7; }
.stApp ::-webkit-scrollbar-thumb { background:#161616; border:2px solid #f0eee7; }
.stApp code, .stApp pre { font-family:var(--neo-mono); overflow-wrap:anywhere; }
.stApp a { color:#a90048; text-underline-offset:3px; }
@media(min-width:1100px) {
    .st-key-neo_workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] { gap:24px; }
}
@media(max-width:1099px) and (min-width:641px) {
    .st-key-neo_workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
    .st-key-neo_workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) { flex:1 1 25%; }
    .st-key-neo_workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) { flex:1 1 65%; }
    .st-key-neo_workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) { flex:1 1 100%; }
}
@media(max-width:640px) {
    [data-testid="stMain"] .block-container { padding:1.2rem 1rem 2rem; }
    .neo-brand h1 { font-size:27px; }
    .neo-mark { width:39px; height:39px; font-size:23px; }
    .neo-session { text-align:left; }
    .st-key-neo_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:10px; }
    .st-key-neo_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width:0; }
    .st-key-neo_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) { flex:1 1 100%; width:100%; }
    .st-key-neo_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2),
    .st-key-neo_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) { flex:1 1 45%; width:45%; }
    .st-key-neo_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) { flex:1 1 100%; width:100%; }
    .neo-intro { padding:11px; margin-bottom:10px; }
    .neo-intro p { font-size:12px; }
    .st-key-neo_workspace > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) { order:-1; }
    .st-key-agent_activity_scroll { height:300px; max-height:300px; padding:12px; }
    .neo-empty { min-height:250px; padding:8px; }
    .neo-empty h2 { font-size:33px; }
    .st-key-neo_chat_panel { box-shadow:4px 4px 0 #000; }
    .st-key-neo_chat_heading { padding:13px 14px 5px; }
    .st-key-chat_input_fixed { padding:12px; }
    .st-key-chat_input_fixed [data-testid="stHorizontalBlock"] { flex-direction:row !important; flex-wrap:nowrap !important; gap:8px; }
    .st-key-chat_input_fixed [data-testid="stColumn"]:first-child { flex:1 1 70% !important; width:70% !important; min-width:0 !important; }
    .st-key-chat_input_fixed [data-testid="stColumn"]:last-child { flex:0 0 76px !important; width:76px !important; min-width:76px !important; }
    .st-key-neo_inspector { padding-left:0; }
    .st-key-neo_command_panel { margin-top:12px; }
    .neo-card { box-shadow:2px 2px 0 #000; }
    [data-testid="stDialog"] [role="dialog"] { max-width:calc(100vw - 24px); box-shadow:4px 4px 0 #000 !important; }
}
@media(prefers-reduced-motion:reduce) {
    .stButton > button { transition:none; }
}
</style>
"""


def _badge(label: str, color: str) -> str:
    tone = "neutral"
    if color in (C_TEAL, C_CYAN):
        tone = "active"
    elif color in (C_GOLD, C_WARN):
        tone = "warning"
    elif color in (C_ERROR, C_CORAL, C_PINK):
        tone = "error"
    elif color == C_INFO:
        tone = "info"
    return f'<span class="neo-badge" data-tone="{tone}">{escape(label)}</span>'


def _section_title(text: str) -> str:
    return f'<h2 class="neo-section-title">{escape(text)}</h2>'


def _section_desc(text: str) -> str:
    return f'<p class="neo-section-desc">{escape(text)}</p>'


def render_header() -> None:
    with st.container(key="neo_header"):
        brand, mode_col, session_col, new_col = st.columns(
            [3.8, 1.7, 1.5, 1.5], vertical_alignment="center"
        )
        with brand:
            st.markdown(
                '<div class="neo-brand"><div class="neo-mark" aria-hidden="true">O.</div>'
                "<div><h1>OmniPlanner</h1><p>多源日程 · 知识 · 任务自动化</p></div></div>",
                unsafe_allow_html=True,
            )
        with mode_col:
            mode = st.radio(
                "MODE",
                options=["sandbox", "live"],
                index=0 if st.session_state.mode == "sandbox" else 1,
                key="mode_selector",
                label_visibility="collapsed",
                horizontal=True,
            )
            if mode != st.session_state.mode:
                switch_mode(mode)
        with session_col:
            st.markdown(
                f'<div class="neo-session">CURRENT SESSION<strong>{escape(st.session_state.session_id)}</strong></div>',
                unsafe_allow_html=True,
            )
        with new_col:
            if st.button("新建会话", key="new_session_btn", width="stretch"):
                new_session()


def render_sandbox_intro() -> None:
    if st.session_state.mode != "sandbox":
        return
    st.markdown(
        '<div class="neo-intro"><p><strong>先试一条指令。</strong> '
        "体验知识检索、邮件、日历与多步任务。当前不连接真实服务，所有执行结果均为模拟。</p>"
        '<span class="neo-intro-tag">SANDBOX · SIMULATED</span></div>',
        unsafe_allow_html=True,
    )


def render_try_commands() -> None:
    if st.session_state.mode != "sandbox":
        return
    st.markdown(_section_title("试试这些指令"), unsafe_allow_html=True)
    st.markdown(
        _section_desc("选一个示例填入输入框，再点击发送。"), unsafe_allow_html=True
    )
    commands = [
        ("知识库检索", "查询报销规范，并总结核心要求", ":material/search:"),
        ("发送邮件", "给 example@123.com 发送项目报告", ":material/send:"),
        ("读取邮件", "查看最近的邮件", ":material/inbox:"),
        (
            "创建日历",
            "创建一个明天下午 3 点的项目会议，持续 1 小时",
            ":material/calendar_today:",
        ),
        ("联网搜索", "搜索最近关于 AI Agent 的相关信息并总结", ":material/language:"),
        ("Wikipedia", "查询 Wikipedia 中关于 LangGraph 的介绍", ":material/menu_book:"),
        (
            "检索 → 邮件 → 记录",
            "查询报销规范，总结核心要求后发送给 example@123.com，并记录本次任务",
            ":material/account_tree:",
        ),
        (
            "日历 → 邮件",
            "创建明天下午3点的项目会议，并发送邮件通知 example@123.com",
            ":material/account_tree:",
        ),
        (
            "搜索 → 飞书记录",
            "搜索 AI Agent 最新信息并记录到飞书任务",
            ":material/account_tree:",
        ),
    ]
    for i, (label, cmd, icon) in enumerate(commands):
        if i == 6:
            st.markdown(
                '<div class="neo-command-group">MULTI-STEP / 组合任务</div>',
                unsafe_allow_html=True,
            )
        if st.button(label, key=f"try_{i}", width="stretch", icon=icon):
            st.session_state.chat_input = cmd
        if i in (0, 3, 6):
            st.markdown(
                f'<p class="neo-command-caption">{escape(cmd)}</p>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<p class="neo-command-caption" style="margin-top:16px">示例仅填充，不会自动执行。<br>Sandbox 不产生真实外部操作。</p>',
        unsafe_allow_html=True,
    )


def render_agent_state() -> None:
    state = st.session_state.agent_state
    color_map = {
        "AGENT READY": C_DIM,
        "EXECUTING": C_WARN,
        "HITL APPROVAL REQUIRED": C_GOLD,
        "TASK COMPLETED": C_TEAL,
        "FAILED": C_ERROR,
        "SESSION LIMIT REACHED": C_CORAL,
    }
    st.markdown(
        f'<div class="neo-state"><span class="neo-state-dot" style="background:{color_map.get(state, C_DIM)}"></span>'
        f"{escape(state)}</div>",
        unsafe_allow_html=True,
    )


def render_chat() -> None:
    with st.container(key="neo_chat_heading"):
        st.markdown(_section_title("让想法，变成行动。"), unsafe_allow_html=True)
        st.markdown(
            _section_desc("Agent Activity / 对话与任务结果"), unsafe_allow_html=True
        )
        render_agent_state()
    with st.container(key="agent_activity_scroll"):
        if not st.session_state.messages:
            st.markdown(
                '<div class="neo-empty"><span class="neo-arrow" aria-hidden="true">↗</span>'
                "<h2>一个指令，<br>串起你的工作。</h2>"
                "<p>查一份规范，安排一场会议，再把要点发出去。"
                "从左侧选一个示例，或直接输入你的任务。</p></div>",
                unsafe_allow_html=True,
            )
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        if st.session_state.error:
            st.markdown(
                f'<div class="neo-card">{st.session_state.error}</div>',
                unsafe_allow_html=True,
            )


def render_system_status() -> None:
    st.markdown(_section_title("运行状态"), unsafe_allow_html=True)
    if st.session_state.mode == "live" and PUBLIC_DEMO:
        label, color = "LIVE · NOT DEPLOYED", C_WARN
    elif st.session_state.mode == "live":
        online = api_health_check()
        st.session_state.backend_online = online
        label = "LIVE · SERVICE ONLINE" if online else "LIVE · SERVICE OFFLINE"
        color = C_TEAL if online else C_ERROR
    else:
        label, color = "SANDBOX · SIMULATED", C_GOLD
    st.markdown(_badge(label, color), unsafe_allow_html=True)
    tok = st.session_state.token_usage or {}
    source = st.session_state.token_source
    source_label = (
        "SIMULATED" if source == "sandbox" else ("LIVE" if source == "live" else "—")
    )
    st.markdown(
        '<div class="neo-stat-list">'
        f'<div class="neo-stat-row"><span>Input tokens</span><strong>{tok.get("input", 0):,}</strong></div>'
        f'<div class="neo-stat-row"><span>Output tokens</span><strong>{tok.get("output", 0):,}</strong></div>'
        f'<div class="neo-stat-row"><span>Total · {source_label}</span><strong>{tok.get("total", 0):,}</strong></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    mem = st.session_state.memory_status or {}
    if st.session_state.mode == "live":
        note = "Memory / RAG 不可用：Demo Live 不连接 Redis 或向量库。"
    else:
        snap = "ACTIVE" if mem.get("memory_snapshot_exists") else "INACTIVE"
        lt = "ON" if mem.get("long_term_memory_enabled") else "OFF"
        note = (
            f"Memory · SIMULATED · {mem.get('current_turns', 0)}/{mem.get('max_session_turns', '—')} turns"
            f"<br>Snapshot {snap} / Long-term {lt}"
        )
    st.markdown(f'<div class="neo-memory-note">{note}</div>', unsafe_allow_html=True)
    tool = st.session_state.current_tool
    st.markdown(
        _badge(tool.upper() if tool else "NO TOOL", C_WARN if tool else C_MUTED),
        unsafe_allow_html=True,
    )


def render_token_optimization() -> None:
    st.markdown(_section_title("Token 策略"), unsafe_allow_html=True)
    opts = st.session_state.token_opts
    is_sandbox = st.session_state.mode == "sandbox"
    if is_sandbox:
        st.markdown(
            _section_desc("五项独立开关，仅控制本地模拟，不修改后端。"),
            unsafe_allow_html=True,
        )
        on_col, off_col = st.columns(2)
        with on_col:
            if st.button("全部开启", key="opt_all_on", width="stretch"):
                for key in opts:
                    opts[key] = True
                    st.session_state[f"opt_{key}"] = True
                st.rerun()
        with off_col:
            if st.button("全部关闭", key="opt_all_off", width="stretch"):
                for key in opts:
                    opts[key] = False
                    st.session_state[f"opt_{key}"] = False
                st.rerun()
        st.caption(f"{sum(1 for value in opts.values() if value)}/5 ON · SIMULATED")
        for opt in TOKEN_OPTIMIZATIONS:
            key = opt["key"]
            val = st.toggle(opt["name"], value=opts[key], key=f"opt_{key}")
            if val != opts[key]:
                opts[key] = val
            st.markdown(
                f'<div class="neo-opt-desc">{escape(opt["desc"])}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            _section_desc(
                "LIVE · 能力预览，线上暂未部署。"
                if PUBLIC_DEMO
                else "LIVE · 仅展示能力，配置由 Backend token_config.py 决定。"
            ),
            unsafe_allow_html=True,
        )
        for opt in TOKEN_OPTIMIZATIONS:
            st.markdown(
                f'<div class="neo-opt-name">{escape(opt["name"])}</div>'
                f'<div class="neo-opt-desc">{escape(opt["desc"])}</div>',
                unsafe_allow_html=True,
            )
    if (
        is_sandbox
        and st.session_state.trace_source == "sandbox"
        and st.session_state.opt_data
    ):
        data = st.session_state.opt_data
        with st.expander("查看模拟优化路径", expanded=False):
            qr = data.get("query_rewrite")
            if qr:
                st.caption(f"QUERY REWRITE: {qr['original']} → {qr['rewritten']} chars")
            rc = data.get("rag_context")
            if rc:
                st.caption(
                    f"RAG CONTEXT: {rc['retrieved']} → {rc['compressed']} chunks"
                )
            st.caption("SIMULATED ESTIMATE · 数字仅用于演示，非真实 benchmark。")


def render_control_flow() -> None:
    st.markdown(_section_title("执行路径"), unsafe_allow_html=True)
    trace = st.session_state.trace
    if not trace:
        st.markdown(
            _section_desc("尚未执行任务。发送指令后，在这里查看路径。"),
            unsafe_allow_html=True,
        )
        return
    is_live = st.session_state.trace_source == "live"
    st.markdown(
        _badge(
            "LIVE · BACKEND" if is_live else "SANDBOX · SIMULATED",
            C_TEAL if is_live else C_GOLD,
        ),
        unsafe_allow_html=True,
    )
    if is_live:
        steps = trace if isinstance(trace[0], tuple) else [(t, "") for t in trace]
        labels = [(name, True) for name, _ in steps]
    else:
        nodes = [
            ("REQUEST", "USER REQUEST"),
            ("PLANNING", "AGENT PLANNING"),
            ("QUERY REWRITE", "QUERY REWRITE"),
            ("RAG RETRIEVAL", "RAG RETRIEVAL"),
            ("RAW CONTEXT", "RAW CONTEXT"),
            ("CONTEXT COMPRESSION", "CONTEXT COMPRESSION"),
            ("WIKIPEDIA LOOKUP", "WIKIPEDIA LOOKUP"),
            ("WEB SEARCH", "WEB SEARCH"),
            ("CALENDAR", "CALENDAR"),
            ("SEND EMAIL", "SEND EMAIL"),
            ("TASK LOG", "TASK LOG"),
            ("HITL CHECK", "HITL CHECK"),
            ("RESPONSE", "FINAL RESPONSE"),
        ]
        labels = [(label, key in set(trace)) for key, label in nodes]
    parts = []
    for index, (label, active) in enumerate(labels):
        if index:
            parts.append('<span class="neo-flow-arrow" aria-hidden="true">→</span>')
        parts.append(
            f'<span class="neo-flow-node{" active" if active else ""}">{escape(label)}</span>'
        )
    st.markdown(
        '<div class="neo-flow">' + "".join(parts) + "</div>", unsafe_allow_html=True
    )
    note = (
        "Live 仅显示后端响应提供的粗粒度生命周期，不代表实时节点追踪。"
        if is_live
        else "高亮步骤来自本地模拟流程。"
    )
    st.markdown(f'<p class="neo-flow-note">{note}</p>', unsafe_allow_html=True)


def render_hitl_panel() -> None:
    """若存在待审批任务，则弹出 HITL 模态框。"""
    if st.session_state.hitl_task_id:
        hitl_dialog()


def main() -> None:
    st.set_page_config(
        page_title="OmniPlanner · Neo Demo", page_icon=":material/bolt:", layout="wide"
    )
    st.markdown(NEO_CSS, unsafe_allow_html=True)
    init_state()
    if PUBLIC_DEMO:
        # Never retain credentials from an earlier local-mode session.
        for key in list(st.session_state):
            if key.startswith("live_"):
                del st.session_state[key]
        st.session_state.live_config = None
    render_header()
    live_unavailable = PUBLIC_DEMO and st.session_state.mode == "live"
    if PUBLIC_DEMO:
        st.caption("公开在线演示 · Sandbox 可交互体验，Live 暂未部署。")
    render_sandbox_intro()
    render_live_warning_and_config()

    with st.container(key="neo_workspace"):
        commands, chat, inspector = st.columns([1.05, 2.8, 1.15], gap="large")
        # Render examples first: their existing callbacks set chat_input.
        with commands:
            with st.container(key="neo_command_panel"):
                if st.session_state.mode == "sandbox":
                    render_try_commands()
                else:
                    st.markdown(
                        _section_title("Live 能力预览" if PUBLIC_DEMO else "真实集成"),
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        _section_desc(
                            "本页面不连接真实服务，请切回 Sandbox 开始体验。"
                            if PUBLIC_DEMO
                            else (
                                "使用上方配置连接模型、邮箱与飞书。"
                                "请在可信环境中使用真实凭证。"
                            )
                        ),
                        unsafe_allow_html=True,
                    )
                    st.markdown("**LLM 对话**\n\n邮件收发\n\n飞书日历\n\n多维表格任务")
                    st.caption("RAG、Redis Memory 与持久化历史在 Demo Live 中不可用。")
        with chat:
            with st.container(key="neo_chat_panel"):
                render_chat()
                input_slot = st.container(key="chat_input_fixed")
        with inspector:
            with st.container(key="neo_inspector"):
                render_system_status()
                with st.container(key="neo_token_panel"):
                    render_token_optimization()

    with st.container(key="neo_evidence"):
        flow, integrations = st.columns([1, 1], gap="large")
        with flow:
            with st.container(key="neo_flow"):
                render_control_flow()
        with integrations:
            with st.container(key="neo_integrations", height=440, border=False):
                render_integration_activity()
    with st.expander("Session Archive / 会话历史", expanded=False):
        render_session_archive()
    if not live_unavailable:
        render_hitl_panel()
    # Keep the input visually beside the chat, but instantiate it last, as in
    # the original Demo. Session actions may reset chat_input while rendering.
    with input_slot:
        input_col, send_col = st.columns([5, 1], gap="small")
        with input_col:
            st.text_area(
                "指令输入",
                key="chat_input",
                height=74,
                label_visibility="collapsed",
                placeholder="输入任务，或从示例开始…",
                disabled=live_unavailable,
            )
        with send_col:
            st.button(
                "发送",
                key="send_btn",
                type="primary",
                width="stretch",
                on_click=_send_chat_message,
                disabled=live_unavailable,
            )
        st.markdown(
            '<p class="neo-input-note">SEND TO AGENT / 邮件发送前需要人工确认</p>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="neo-footer"><span>OMNIPLANNER / NEO DEMO</span>'
        "<span>Sandbox 为模拟 · 完整功能请本地运行 Full 版本</span></div>",
        unsafe_allow_html=True,
    )


def _send_chat_message() -> None:
    """SEND 按钮回调：在 widget 实例化前读取并清空输入，避免 WidgetAlreadyInstantiatedError。"""
    val = st.session_state.get("chat_input", "").strip()
    if val:
        run_agent_request(val)
        st.session_state.chat_input = ""


if __name__ == "__main__":
    main()
