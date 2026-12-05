"""
OmniPlanner Demo Frontend — Retro-Futuristic Agent Operations Console

公开展示版 Streamlit 前端。
默认 Sandbox 模式，无需真实后端即可运行。
设置 OMNIPLANNER_DEMO_MODE=live 后可连接真实 FastAPI 后端。

设计原则：
- 视觉参考 retro-futuristic.html（Starfield / Neon / CRT / Orbitron）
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

import requests
import streamlit as st

# ============================================================
# 1. Configuration — Retro-Futuristic 调色板（对齐 retro-futuristic.html）
# ============================================================

DEMO_MODE = os.getenv("OMNIPLANNER_DEMO_MODE", "sandbox").strip().lower()
API_BASE_URL = os.getenv("OMNIPLANNER_API_BASE_URL", "http://127.0.0.1:8000").strip()
REQUEST_TIMEOUT = int(os.getenv("OMNIPLANNER_REQUEST_TIMEOUT", "30"))

# Demo Live 轻量服务（第七轮新增）：独立端口，不依赖 Redis / ChromaDB / RAG
DEMO_LIVE_API_URL = os.getenv(
    "OMNIPLANNER_DEMO_LIVE_API_URL", "http://127.0.0.1:8001"
).strip()

# AGENT ACTIVITY 固定高度（独立参数，便于调整；不影响其他滚动面板的 420px）
AGENT_ACTIVITY_HEIGHT = "720px"

C_DEEP_SPACE = "#0d0d1a"
C_COSMIC_PURPLE = "#1a1a2e"
C_PANEL = "#16162e"
C_PANEL_ALT = "#1e1e3a"
C_BORDER = "rgba(0,245,212,0.25)"
C_BORDER_SOFT = "rgba(255,255,255,0.08)"
C_CREAM = "#f5f0e6"
C_DIM = "#9a9ac0"
C_MUTED = "#6a6a90"
C_CYAN = "#00f5d4"
C_TEAL = "#00b4a6"
C_PINK = "#ff6b9d"
C_CORAL = "#ff7f6e"
C_GOLD = "#ffd700"
C_ERROR = "#ff4c6e"
C_WARN = "#ffb347"
C_INFO = "#5ec8ff"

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


# ============================================================
# 5. UI Components — Retro-Futuristic
# ============================================================


def _badge(label: str, color: str) -> str:
    return (
        f'<span style="color:{color};border:1px solid {color}66;'
        f"padding:3px 10px;font-size:11px;font-family:monospace;"
        f'letter-spacing:0.5px;border-radius:20px;background:{color}11;">{label}</span>'
    )


def _section_title(text: str) -> str:
    """Section 标题：Orbitron + ◆ 装饰（对齐 retro-futuristic.html）。"""
    return (
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">'
        f'<span style="color:{C_CORAL};font-size:16px;text-shadow:0 0 8px {C_CORAL}80;">◆</span>'
        f'<span style="font-family:Orbitron,sans-serif;font-size:17px;font-weight:700;'
        f'letter-spacing:3px;color:{C_CREAM};">{text}</span>'
        f'<span style="color:{C_CORAL};font-size:16px;text-shadow:0 0 8px {C_CORAL}80;">◆</span>'
        f"</div>"
    )


def _section_desc(text: str) -> str:
    """Section 简短说明：面向首次使用 Demo 的用户，解释该区域展示什么。"""
    return (
        f'<div style="color:{C_DIM};font-size:13.5px;line-height:1.6;'
        f"margin-bottom:14px;font-family:'Exo 2',sans-serif;\">{text}</div>"
    )


def render_header() -> None:
    """Header：渐变标题 + glow-pulse + 模式切换 + Session。"""
    st.markdown(
        f"""
        <div style="text-align:center;margin-bottom:8px;">
            <div style="font-family:Orbitron,sans-serif;font-size:clamp(28px,5vw,42px);
            font-weight:900;letter-spacing:0.25em;
            background:linear-gradient(135deg,{C_CYAN} 0%,{C_CREAM} 50%,{C_PINK} 100%);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            background-clip:text;animation:glow-pulse 4s ease-in-out infinite;">OMNIPLANNER</div>
            <div style="font-family:Orbitron,sans-serif;font-size:11px;letter-spacing:0.5em;
            color:{C_TEAL};margin-top:4px;text-shadow:0 0 10px {C_CYAN}80;">
            AUTONOMOUS AGENT OPERATIONS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_mode, col_status, col_session = st.columns([2, 2, 2])

    with col_mode:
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

    with col_status:
        if st.session_state.mode == "live":
            online = api_health_check()
            st.session_state.backend_online = online
            lbl = "LIVE · SERVICE ONLINE" if online else "LIVE · SERVICE OFFLINE"
            col = C_TEAL if online else C_ERROR
        else:
            lbl = "SANDBOX · SIMULATED"
            col = C_GOLD
        st.markdown(
            f'<div style="padding-top:6px;">{_badge(lbl, col)}</div>',
            unsafe_allow_html=True,
        )

    with col_session:
        sid = st.session_state.session_id
        st.markdown(
            f'<div style="text-align:right;">'
            f'<div style="color:{C_DIM};font-size:10px;letter-spacing:1px;font-family:monospace;">SESSION</div>'
            f'<div style="color:{C_CREAM};font-size:14px;font-family:monospace;font-weight:600;'
            f'text-shadow:0 0 8px {C_CYAN}40;">{sid}</div></div>',
            unsafe_allow_html=True,
        )

    if st.button("✦ NEW SESSION", key="new_session_btn", use_container_width=True):
        new_session()

    st.markdown(
        f'<div style="height:2px;background:linear-gradient(90deg,transparent,{C_CYAN},transparent);'
        f'margin:14px 0;box-shadow:0 0 10px {C_CYAN}60;"></div>',
        unsafe_allow_html=True,
    )


def render_live_warning_and_config() -> None:
    """Live 模式：安全警告 + 凭证配置（LLM/Email/Feishu）。Redis/Chroma 不配置。"""
    if st.session_state.mode != "live":
        return

    # 安全警告
    st.markdown(
        f"""
        <div style="background:linear-gradient(145deg,{C_PANEL},#1a1a08);
        border:2px solid {C_WARN};border-radius:14px;padding:16px;margin-bottom:16px;
        box-shadow:0 0 20px {C_WARN}20;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                <span style="font-size:18px;">⚠</span>
                <span style="font-family:Orbitron,sans-serif;font-size:15px;font-weight:700;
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
        f'<code style="color:{C_CYAN};background:{C_PANEL};padding:1px 4px;border-radius:3px;">Demo Live 服务</code> '
        f"（端口 8001），用于初始化 LLM / 邮箱 / 飞书客户端。"
        f'<br>凭证<b style="color:{C_CREAM};">不会</b>写入磁盘、<code style="color:{C_CYAN};background:{C_PANEL};padding:1px 4px;border-radius:3px;">.env</code> 或服务端全局变量；'
        f"服务重启后内存中的待确认任务会清空。"
        f'<br><b style="color:{C_WARN};">安全提示</b>：本服务仅用于本地可信环境，请勿暴露到公网。</div>',
        unsafe_allow_html=True,
    )

    with st.expander("⚙ 展开 Live 凭证配置（LLM / Email / Feishu）", expanded=False):
        # LLM
        st.markdown(
            f'<div style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;'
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
            f'<div style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;'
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
            f'<div style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;'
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
                f'<div class="rf-card" style="margin-top:14px;border-color:{C_MUTED}40;text-align:center;">'
                f'<div style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;color:{C_MUTED};">MEMORY</div>'
                f'<div style="color:{C_DIM};font-size:12px;margin-top:6px;font-family:monospace;">UNAVAILABLE IN ONLINE DEMO</div>'
                f'<div style="color:{C_MUTED};font-size:11px;margin-top:4px;font-family:sans-serif;">Redis 未配置</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_rag:
            st.markdown(
                f'<div class="rf-card" style="margin-top:14px;border-color:{C_MUTED}40;text-align:center;">'
                f'<div style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;color:{C_MUTED};">RAG</div>'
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
                use_container_width=True,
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
                    f'<div class="rf-card" style="padding:12px;border-color:{C_TEAL}50;">'
                    f'<div style="color:{C_TEAL};font-size:13px;font-family:monospace;margin-bottom:6px;">'
                    f"✓ CONFIG SAVED · {saved}</div>"
                    f'<div style="font-size:12.5px;font-family:monospace;line-height:1.8;">{summary_html}</div>'
                    f'<div style="color:{C_TEAL};font-size:11.5px;margin-top:8px;line-height:1.5;font-family:sans-serif;">'
                    f"✓ 已保存至当前会话，发送指令时将随请求传递至 Demo Live 服务（端口 8001）。"
                    f"凭证不落盘。</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def render_sandbox_intro() -> None:
    """Sandbox 说明卡片（仅 Sandbox）。"""
    if st.session_state.mode != "sandbox":
        return

    # 说明卡片
    st.markdown(
        f"""
        <div class="rf-card" style="border-color:{C_GOLD}40;margin-bottom:14px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                {_badge("SANDBOX · SIMULATED", C_GOLD)}
            </div>
            <div style="color:{C_CREAM};font-size:15px;line-height:1.8;font-family:'Exo 2',sans-serif;">
                OmniPlanner 是一个基于 LangChain、LangGraph 与飞书生态的个人 AI Agent，能够理解自然语言任务并执行
                <span style="color:{C_CYAN};">知识检索</span>、
                <span style="color:{C_PINK};">邮件</span>、
                <span style="color:{C_CORAL};">日历</span>、
                <span style="color:{C_TEAL};">任务记录</span>及
                <span style="color:{C_INFO};">第三方信息查询</span>。
            </div>
            <div style="color:{C_DIM};font-size:14px;line-height:1.7;margin-top:10px;font-family:'Exo 2',sans-serif;">
                Sandbox 是公开演示模式。这里不连接真实 LLM、Redis、ChromaDB、邮箱或飞书服务，
                所有执行结果均为模拟数据。完整功能请克隆项目并配置后端服务。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_try_commands() -> None:
    """TRY THESE COMMANDS — 按钮只填充输入框，不自动执行。"""
    if st.session_state.mode != "sandbox":
        return

    st.markdown(_section_title("TRY THESE COMMANDS"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "选择一个示例快速填充任务指令，查看 OmniPlanner 如何处理不同类型的任务。点击后需手动按 SEND 执行。"
        ),
        unsafe_allow_html=True,
    )
    commands = [
        ("🔍 RAG", "查询报销规范，并总结核心要求"),
        ("📤 SEND EMAIL", "给 example@123.com 发送项目报告"),
        ("📥 READ EMAIL", "查看最近的邮件"),
        ("📅 CALENDAR", "创建一个明天下午 3 点的项目会议，持续 1 小时"),
        ("🌐 WEB SEARCH", "搜索最近关于 AI Agent 的相关信息并总结"),
        ("📚 WIKIPEDIA", "查询 Wikipedia 中关于 LangGraph 的介绍"),
        (
            "🔀 MULTI-TASK ①",
            "查询报销规范，总结核心要求后发送给 example@123.com，并记录本次任务",
        ),
        (
            "🔀 MULTI-TASK ②",
            "创建明天下午3点的项目会议，并发送邮件通知 example@123.com",
        ),
        ("🔀 MULTI-TASK ③", "搜索 AI Agent 最新信息并记录到飞书任务"),
    ]
    for i, (label, cmd) in enumerate(commands):
        col_btn, col_text = st.columns([1, 4])
        with col_btn:
            if st.button(label, key=f"try_{i}", use_container_width=True):
                st.session_state.chat_input = cmd
        with col_text:
            st.markdown(
                f'<div style="color:{C_CREAM};font-size:14px;font-family:monospace;'
                f'font-weight:700;padding:10px 0 0 6px;line-height:1.6;">'
                f"{cmd}</div>",
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div style="color:{C_MUTED};font-size:11px;margin-top:8px;font-family:sans-serif;">'
        f"点击任一示例仅填充输入框，需点击下方 SEND 按钮执行。</div>",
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
    color = color_map.get(state, C_DIM)
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{color};'
        f'box-shadow:0 0 12px {color};animation:pulse 2s ease-in-out infinite;"></span>'
        f'<span style="color:{color};font-size:14px;font-weight:600;'
        f'letter-spacing:1px;font-family:Orbitron,sans-serif;">{state}</span></div>',
        unsafe_allow_html=True,
    )


def render_chat() -> None:
    st.markdown(_section_title("AGENT ACTIVITY"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "展示你与 Agent 的完整对话记录。长对话可在本区域内上下滚动查看，不会撑高页面。"
        ),
        unsafe_allow_html=True,
    )

    # 使用真实 Streamlit container 包裹消息组件，确保固定高度与内部滚动作用于实际 DOM。
    with st.container(key="agent_activity_scroll"):
        if not st.session_state.messages:
            st.markdown(
                f'<div style="color:{C_MUTED};font-size:16px;font-family:Exo+2,sans-serif;'
                f"padding:40px 0;text-align:center;border:1px dashed {C_BORDER};"
                f'border-radius:12px;background:{C_PANEL}40;">'
                f'<span style="color:{C_CYAN};font-size:28px;">◇</span><br>'
                f"AGENT READY — 输入指令开始对话</div>",
                unsafe_allow_html=True,
            )
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    if st.session_state.error:
        st.markdown(
            f'<div class="rf-card" style="border-color:{C_ERROR}66;margin-top:10px;">'
            f"{st.session_state.error}</div>",
            unsafe_allow_html=True,
        )


def _flow_node(name: str, active: bool, color: str = C_CYAN) -> str:
    """流程图节点。"""
    if active:
        return (
            f'<div style="display:inline-block;padding:8px 18px;border-radius:20px;'
            f"border:2px solid {color};background:{color}18;"
            f"color:{color};font-family:Orbitron,sans-serif;font-size:12px;"
            f"font-weight:600;letter-spacing:1px;box-shadow:0 0 16px {color}50;"
            f'text-align:center;min-width:120px;">{name}</div>'
        )
    return (
        f'<div style="display:inline-block;padding:8px 18px;border-radius:20px;'
        f"border:1px solid {C_BORDER_SOFT};background:{C_PANEL}60;"
        f"color:{C_MUTED};font-family:Orbitron,sans-serif;font-size:12px;"
        f'letter-spacing:1px;text-align:center;min-width:120px;">{name}</div>'
    )


def _flow_arrow(color: str = C_DIM) -> str:
    return f'<div style="color:{color};font-size:18px;text-align:center;line-height:1;">↓</div>'


def render_control_flow() -> None:
    """Agent Control Flow — 真正的流程图，动态高亮当前路径。"""
    st.markdown(_section_title("AGENT CONTROL FLOW"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "可视化 Agent 从接收指令到返回结果的执行路径，高亮当前已执行的步骤。"
        ),
        unsafe_allow_html=True,
    )

    trace = st.session_state.trace
    is_live = st.session_state.trace_source == "live"

    if not trace:
        st.markdown(
            f'<div style="color:{C_MUTED};font-size:13px;font-family:monospace;'
            f'padding:20px 0;text-align:center;">— AWAITING EXECUTION —</div>',
            unsafe_allow_html=True,
        )
        return

    # 来源标记
    src_badge = (
        _badge("LIVE · BACKEND", C_TEAL)
        if is_live
        else _badge("SANDBOX · SIMULATED", C_GOLD)
    )
    st.markdown(
        f'<div style="margin-bottom:14px;">{src_badge}</div>', unsafe_allow_html=True
    )

    if is_live:
        # Live：粗粒度生命周期流程图
        steps = trace if isinstance(trace[0], tuple) else [(t, "") for t in trace]
        html = '<div style="display:flex;flex-direction:column;align-items:center;gap:4px;">'
        for i, (step, desc) in enumerate(steps):
            html += _flow_node(step, True, C_TEAL)
            if i < len(steps) - 1:
                html += _flow_arrow(C_TEAL)
        html += "</div>"
        st.markdown(
            f'<div style="color:{C_DIM};font-size:11px;margin-top:10px;text-align:center;'
            f'font-family:sans-serif;">LIVE · Execution detail limited by current Backend response.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Sandbox：根据 trace 动态高亮当前路径
        active_steps = set(trace)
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
        color_map = {
            "REQUEST": C_CYAN,
            "PLANNING": C_INFO,
            "QUERY REWRITE": C_PINK,
            "RAG RETRIEVAL": C_CYAN,
            "RAW CONTEXT": C_MUTED,
            "CONTEXT COMPRESSION": C_TEAL,
            "WIKIPEDIA LOOKUP": C_INFO,
            "WEB SEARCH": C_INFO,
            "CALENDAR": C_CORAL,
            "SEND EMAIL": C_WARN,
            "TASK LOG": C_TEAL,
            "HITL CHECK": C_GOLD,
            "RESPONSE": C_CYAN,
        }
        html = '<div style="display:flex;flex-direction:column;align-items:center;gap:4px;">'
        for key, label in nodes:
            active = key in active_steps
            html += _flow_node(label, active, color_map.get(key, C_CYAN))
            if key != "RESPONSE":
                # 只在 active 节点间显示箭头
                html += _flow_arrow(color_map.get(key, C_CYAN) if active else C_MUTED)
        html += "</div>"

    st.markdown(html, unsafe_allow_html=True)


def render_system_status() -> None:
    """System Status：Memory / Token（Retro-Futuristic 卡片）。"""
    st.markdown(_section_title("SYSTEM STATUS"), unsafe_allow_html=True)
    st.markdown(
        _section_desc("实时展示当前 Session 的 Memory 状态与 Token 消耗数据。"),
        unsafe_allow_html=True,
    )

    mem = st.session_state.memory_status or {}
    tok = st.session_state.token_usage or {}
    mem_src = st.session_state.memory_source
    tok_src = st.session_state.token_source

    # Memory Card
    mem_lbl = (
        "SANDBOX" if mem_src == "sandbox" else ("LIVE" if mem_src == "live" else "—")
    )
    mem_col = C_GOLD if mem_src == "sandbox" else C_TEAL
    turns = mem.get("current_turns", 0)
    max_turns = mem.get("max_session_turns", "—")
    snap = "ACTIVE" if mem.get("memory_snapshot_exists") else "INACTIVE"
    lt = "ON" if mem.get("long_term_memory_enabled") else "OFF"

    col_mem, col_tok = st.columns(2, gap="small")
    with col_mem:
        st.markdown(
            f"""
            <div class="rf-card" style="height:100%;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:6px;">
                    <span style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;color:{C_CYAN};">MEMORY</span>
                    {_badge(mem_lbl, mem_col)}
                </div>
                <div style="font-family:Orbitron,sans-serif;font-size:22px;font-weight:900;color:{C_PINK};
                text-shadow:0 0 16px {C_PINK}60;">{turns:02d}<span style="font-size:13px;color:{C_DIM};">/{max_turns}</span></div>
                <div style="color:{C_DIM};font-size:11px;letter-spacing:1px;margin-bottom:8px;">TURNS</div>
                <div style="display:flex;gap:6px;flex-wrap:wrap;">
                    {_badge(f"SNAP {snap}", C_CYAN if snap == "ACTIVE" else C_MUTED)}
                    {_badge(f"LONG-TERM {lt}", C_CYAN if lt == "ON" else C_MUTED)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Token Card
    tok_lbl = (
        "SANDBOX" if tok_src == "sandbox" else ("LIVE" if tok_src == "live" else "—")
    )
    tok_col = C_GOLD if tok_src == "sandbox" else C_TEAL
    with col_tok:
        st.markdown(
            f"""
            <div class="rf-card" style="height:100%;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:6px;">
                    <span style="font-family:Orbitron,sans-serif;font-size:12px;letter-spacing:2px;color:{C_CYAN};">TOKEN USAGE</span>
                    {_badge(tok_lbl, tok_col)}
                </div>
                <div style="font-family:monospace;font-size:13px;color:{C_CREAM};margin-bottom:2px;">
                INPUT &nbsp;&nbsp;{tok.get("input", 0):>6,}</div>
                <div style="font-family:monospace;font-size:13px;color:{C_CREAM};margin-bottom:2px;">
                OUTPUT &nbsp;{tok.get("output", 0):>6,}</div>
                <div style="font-family:Orbitron,sans-serif;font-size:18px;font-weight:900;color:{C_CYAN};
                text-shadow:0 0 12px {C_CYAN}60;">TOTAL &nbsp;{tok.get("total", 0):>6,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # RAG / Tool
    rag_active = st.session_state.current_tool == "query_knowledge_base"
    tool = st.session_state.current_tool
    st.markdown(
        f'<div style="display:flex;gap:8px;margin-top:12px;">'
        f"{_badge('RAG ACTIVE' if rag_active else 'RAG IDLE', C_CYAN if rag_active else C_MUTED)}"
        f"{_badge(tool.upper() if tool else 'NO TOOL', C_WARN if tool else C_MUTED)}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_token_optimization() -> None:
    """Token Optimization：五个独立 Mock Switch + Master Switch（仅 Sandbox）。"""
    st.markdown(_section_title("TOKEN OPTIMIZATION"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "展示五项 Token 优化能力。Sandbox 可模拟开关效果；Live 仅展示后端能力，不可交互。"
        ),
        unsafe_allow_html=True,
    )

    is_sandbox = st.session_state.mode == "sandbox"
    opts = st.session_state.token_opts

    if is_sandbox:
        # Master Switch：ALL ON / ALL OFF
        col_all_on, col_all_off, col_status = st.columns([1, 1, 2])
        with col_all_on:
            if st.button("✦ ALL ON", key="opt_all_on", use_container_width=True):
                for k in opts:
                    opts[k] = True
                    st.session_state[f"opt_{k}"] = True
                st.rerun()
        with col_all_off:
            if st.button("✕ ALL OFF", key="opt_all_off", use_container_width=True):
                for k in opts:
                    opts[k] = False
                    st.session_state[f"opt_{k}"] = False
                st.rerun()
        with col_status:
            on_count = sum(1 for v in opts.values() if v)
            all_on = on_count == len(opts)
            all_off = on_count == 0
            if all_on:
                ms_lbl, ms_col = "ALL OPTIMIZATIONS · ON", C_CYAN
            elif all_off:
                ms_lbl, ms_col = "ALL OPTIMIZATIONS · OFF", C_MUTED
            else:
                ms_lbl, ms_col = "MIXED CONFIGURATION", C_GOLD
            st.markdown(
                f'<div style="padding-top:4px;">'
                f'<div style="font-family:Orbitron,sans-serif;font-size:13px;font-weight:700;'
                f'color:{ms_col};letter-spacing:1.5px;">{ms_lbl}</div>'
                f'<div style="font-family:monospace;font-size:12px;color:{C_DIM};margin-top:2px;">'
                f"{on_count}/{len(opts)} ON</div></div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div style="color:{C_DIM};font-size:12px;margin:8px 0 14px;font-family:sans-serif;">'
            f"SANDBOX · SIMULATED — 这些开关仅控制本地模拟流程，不修改后端 token_config.py。</div>",
            unsafe_allow_html=True,
        )

        # 五个独立开关
        for opt in TOKEN_OPTIMIZATIONS:
            key = opt["key"]
            col_tg, col_info = st.columns([1, 5])
            with col_tg:
                val = st.toggle(
                    opt["name"],
                    value=opts[key],
                    key=f"opt_{key}",
                    label_visibility="collapsed",
                )
                if val != opts[key]:
                    opts[key] = val
            with col_info:
                on = opts[key]
                name_col = C_CYAN if on else C_CREAM
                badge = _badge("ON", C_CYAN) if on else _badge("OFF", C_MUTED)
                st.markdown(
                    f"<div>"
                    f'<div style="display:flex;align-items:center;gap:8px;">'
                    f'<span style="font-family:Orbitron,sans-serif;font-size:13px;font-weight:600;'
                    f'letter-spacing:1px;color:{name_col};">{opt["name"]}</span>{badge}</div>'
                    f'<div style="color:{C_DIM};font-size:12px;margin-top:4px;font-family:sans-serif;line-height:1.6;">{opt["desc"]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        # Live：仅展示能力，不可交互
        st.markdown(
            f'<div style="color:{C_DIM};font-size:12px;margin-bottom:14px;font-family:sans-serif;">'
            f"LIVE · Token Optimization 由 Backend token_config.py 决定，此处仅展示系统能力。</div>",
            unsafe_allow_html=True,
        )
        for opt in TOKEN_OPTIMIZATIONS:
            st.markdown(
                f'<div class="rf-card" style="margin-bottom:8px;">'
                f'<div style="font-family:Orbitron,sans-serif;font-size:13px;font-weight:600;'
                f'letter-spacing:1px;color:{C_CYAN};">{opt["name"]}</div>'
                f'<div style="color:{C_DIM};font-size:12px;margin-top:4px;font-family:sans-serif;line-height:1.6;">{opt["desc"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # Sandbox 模拟执行路径
    if (
        is_sandbox
        and st.session_state.trace_source == "sandbox"
        and st.session_state.opt_data
    ):
        opt_data = st.session_state.opt_data
        st.markdown(
            f'<div class="rf-card" style="margin-top:12px;border-color:{C_GOLD}66;">'
            f'<div style="font-family:Orbitron,sans-serif;font-size:11px;letter-spacing:2px;'
            f'color:{C_GOLD};margin-bottom:10px;">SANDBOX · SIMULATED OPTIMIZATION FLOW</div>',
            unsafe_allow_html=True,
        )
        qr = opt_data.get("query_rewrite")
        if qr:
            st.markdown(
                f'<div style="font-family:monospace;font-size:12px;color:{C_CREAM};line-height:1.8;">'
                f"QUERY REWRITE<br>"
                f"&nbsp;&nbsp;ORIGINAL: {qr['original']} chars → REWRITTEN: {qr['rewritten']} chars"
                f"</div>",
                unsafe_allow_html=True,
            )
        rc = opt_data.get("rag_context")
        if rc:
            st.markdown(
                f'<div style="font-family:monospace;font-size:12px;color:{C_CREAM};line-height:1.8;margin-top:6px;">'
                f"RAG CONTEXT COMPRESSION<br>"
                f"&nbsp;&nbsp;RETRIEVED: {rc['retrieved']} chunks → COMPRESSED: {rc['compressed']} chunks"
                f"</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div style="color:{C_DIM};font-size:11px;margin-top:10px;font-family:sans-serif;">'
            f"SIMULATED ESTIMATE — 数字仅用于演示，非真实 benchmark。</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_integration_activity() -> None:
    """Integration Activity：展示本次任务触发的外部系统操作记录。"""
    st.markdown(_section_title("INTEGRATION ACTIVITY"), unsafe_allow_html=True)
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
            f'<div class="rf-card" style="margin-bottom:10px;border-color:{color}40;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
            f'<span style="font-family:Orbitron,sans-serif;font-size:14px;font-weight:600;'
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
            f"padding:10px 12px;background:{C_PANEL_ALT};border-radius:8px;"
            f'border-left:3px solid {C_TEAL};">' + "<br>".join(notes) + "</div>",
            unsafe_allow_html=True,
        )


def render_session_archive() -> None:
    """Session Archive / History（仅 Sandbox Mock）。"""
    st.markdown(_section_title("SESSION ARCHIVE"), unsafe_allow_html=True)
    st.markdown(
        _section_desc(
            "查看并切换历史 Session 记录（Sandbox 为本地模拟，Live 需后端 session history API）。"
        ),
        unsafe_allow_html=True,
    )

    if st.session_state.mode != "sandbox":
        st.markdown(
            f'<div class="rf-card" style="text-align:center;padding:20px;">'
            f'<div style="color:{C_DIM};font-family:sans-serif;font-size:13px;">'
            f"Demo Live 服务不提供 Session History（无 Redis 持久化）。<br>"
            f"当前页面会话消息仅保存在浏览器端，不展示虚假的持久化历史。</div></div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div style="color:{C_DIM};font-size:11px;margin-bottom:12px;font-family:sans-serif;'
        f'padding:8px 12px;background:{C_GOLD}11;border:1px solid {C_GOLD}33;border-radius:8px;">'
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
        glow = f"box-shadow:0 0 10px {C_CYAN}30;" if is_current else ""
        st.markdown(
            f'<div class="rf-card" style="border-color:{border};{glow}margin-bottom:8px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;">'
            f"<div>"
            f'<div style="font-family:Orbitron,sans-serif;font-size:13px;color:{C_CYAN if is_current else C_CREAM};'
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
                "↪ Open",
                key=f"open_{s['id']}",
                use_container_width=True,
                disabled=is_current,
            ):
                switch_to_session(s["id"])
        with col_del:
            if st.button("✕", key=f"del_{s['id']}", use_container_width=True):
                delete_session(s["id"])


@st.dialog("⚡ HUMAN APPROVAL REQUIRED", width="large")
def hitl_dialog() -> None:
    """HITL 模态确认框（Streamlit 原生 dialog）。"""
    is_sandbox = st.session_state.mode == "sandbox"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;flex-wrap:wrap;">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{C_GOLD};'
        f'box-shadow:0 0 14px {C_GOLD};animation:pulse 1.5s ease-in-out infinite;"></span>'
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
            f'background:{C_PANEL_ALT};border-radius:8px;margin-bottom:14px;">{st.session_state.hitl_preview}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div style="color:{C_WARN};font-size:13px;margin-bottom:16px;font-family:sans-serif;">'
        f"⚠ 此操作将产生外部副作用（发送邮件）。请确认是否允许 Agent 执行。</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "✓ APPROVE", use_container_width=True, type="primary", key="hitl_approve"
        ):
            confirm_hitl("approved")
            st.rerun()
    with col2:
        if st.button("✗ REJECT", use_container_width=True, key="hitl_reject"):
            confirm_hitl("rejected")
            st.rerun()


def render_hitl_panel() -> None:
    """若存在待审批任务，则弹出 HITL 模态框。"""
    if st.session_state.hitl_task_id:
        hitl_dialog()


# ============================================================
# 6. Main — Retro-Futuristic 全局样式
# ============================================================


def main() -> None:
    st.set_page_config(
        page_title="OmniPlanner — Agent Operations Console",
        page_icon="🛰",
        layout="wide",
    )

    # 全局样式：迁移 retro-futuristic.html 视觉语言
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600&display=swap');

        /* Starfield + CRT atmosphere */
        .stApp {{
            background-color: {C_DEEP_SPACE};
            background-image:
                radial-gradient(ellipse at 15% 10%, {C_CYAN}0c 0%, transparent 45%),
                radial-gradient(ellipse at 85% 90%, {C_PINK}0a 0%, transparent 45%),
                radial-gradient(ellipse at 50% 50%, {C_COSMIC_PURPLE} 0%, {C_DEEP_SPACE} 100%);
        }}
        /* Starfield layer (injected as real div) */
        .rf-starfield {{
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            pointer-events: none;
            z-index: 0;
            background-image:
                radial-gradient(1px 1px at 20px 30px, {C_CREAM}40, transparent),
                radial-gradient(1px 1px at 60px 70px, {C_CREAM}30, transparent),
                radial-gradient(1.5px 1.5px at 120px 40px, {C_CYAN}50, transparent),
                radial-gradient(1px 1px at 180px 90px, {C_CREAM}30, transparent),
                radial-gradient(1px 1px at 240px 20px, {C_PINK}40, transparent),
                radial-gradient(1.5px 1.5px at 300px 110px, {C_CREAM}40, transparent),
                radial-gradient(1px 1px at 360px 60px, {C_CYAN}30, transparent),
                radial-gradient(1px 1px at 420px 100px, {C_PINK}30, transparent),
                radial-gradient(1.5px 1.5px at 480px 50px, {C_CREAM}50, transparent);
            background-size: 520px 160px;
            animation: twinkle 4s ease-in-out infinite;
        }}
        /* Scanlines layer */
        .rf-scanlines {{
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            pointer-events: none;
            z-index: 1;
            background: repeating-linear-gradient(
                0deg, transparent, transparent 2px, rgba(0,0,0,0.05) 2px, rgba(0,0,0,0.05) 4px
            );
        }}
        /* CRT vignette */
        .rf-crt {{
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            pointer-events: none;
            z-index: 2;
            background: radial-gradient(ellipse at center, transparent 0%, rgba(0,0,0,0.25) 100%);
        }}
        .block-container {{
            position: relative;
            z-index: 3;
        }}

        @keyframes twinkle {{
            0%, 100% {{ opacity: 0.6; }}
            50% {{ opacity: 1; }}
        }}
        @keyframes glow-pulse {{
            0%, 100% {{ filter: drop-shadow(0 0 16px {C_CYAN}40); }}
            50% {{ filter: drop-shadow(0 0 28px {C_PINK}50); }}
        }}
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.5; }}
        }}

        /* Typography — 第六轮：整体放大，提高可读性 */
        .stApp, .stMarkdown {{ font-family: 'Exo 2', sans-serif; font-size: 16px; }}
        h1, h2, h3 {{ font-family: 'Orbitron', sans-serif !important; }}
        .stMarkdown p {{ line-height: 1.75; }}

        /* 固定高度滚动面板（Agent Activity / Control Flow / Integration Activity） */
        .rf-scroll-panel {{
            height: 420px;
            overflow-y: auto;
            padding-right: 6px;
        }}
        .rf-scroll-panel::-webkit-scrollbar {{ width: 6px; }}
        .rf-scroll-panel::-webkit-scrollbar-track {{ background: {C_PANEL}; border-radius: 3px; }}
        .rf-scroll-panel::-webkit-scrollbar-thumb {{ background: {C_CYAN}50; border-radius: 3px; }}
        .rf-scroll-panel::-webkit-scrollbar-thumb:hover {{ background: {C_CYAN}80; }}

        /* Streamlit Dialog — 深色 Retro-Futuristic 背景 */
        [data-testid="stDialog"] section[role="dialog"] {{
            background: linear-gradient(145deg, {C_DEEP_SPACE} 0%, {C_PANEL} 100%) !important;
            border: 2px solid {C_GOLD}66 !important;
            box-shadow: 0 0 40px {C_GOLD}30, 0 0 80px {C_DEEP_SPACE}80 !important;
            color: {C_CREAM} !important;
        }}
        [data-testid="stDialog"] section[role="dialog"] h2,
        [data-testid="stDialog"] section[role="dialog"] h2 * {{
            color: {C_CREAM} !important;
        }}
        [data-testid="stDialog"] section[role="dialog"] p,
        [data-testid="stDialog"] section[role="dialog"] div,
        [data-testid="stDialog"] section[role="dialog"] span {{
            color: {C_CREAM} !important;
        }}
        [data-testid="stDialog"] section[role="dialog"] button[kind="primary"] {{
            background: {C_TEAL}22 !important;
            border-color: {C_TEAL} !important;
            color: {C_TEAL} !important;
        }}
        [data-testid="stDialog"] section[role="dialog"] button {{
            color: {C_CREAM} !important;
        }}

        /* Retro-Futuristic Card */
        .rf-card {{
            background: linear-gradient(145deg, {C_PANEL} 0%, {C_PANEL_ALT} 100%);
            border: 1px solid {C_BORDER};
            border-radius: 14px;
            padding: 16px;
            transition: all 0.3s ease;
        }}

        /* Buttons — pill shape */
        .stButton > button {{
            font-family: 'Orbitron', sans-serif;
            font-weight: 600;
            letter-spacing: 1.5px;
            border: 2px solid {C_CYAN}66;
            background: transparent;
            color: {C_CYAN};
            border-radius: 30px;
            transition: all 0.3s ease;
            padding: 6px 16px;
        }}
        .stButton > button:hover {{
            border-color: {C_CYAN};
            background: {C_CYAN}15;
            box-shadow: 0 0 20px {C_CYAN}40, inset 0 0 12px {C_CYAN}15;
            color: {C_CREAM};
        }}
        .stButton > button:disabled {{
            opacity: 0.35;
        }}

        /* Chat messages */
        .stChatMessage {{
            background: linear-gradient(145deg, {C_PANEL} 0%, {C_PANEL_ALT} 100%) !important;
            border: 1px solid {C_BORDER};
            border-radius: 14px;
        }}
        .stChatMessage [data-testid="stChatMessageAvatarUser"] {{
            background: {C_CYAN} !important;
        }}
        .stChatMessage [data-testid="stChatMessageAvatarAssistant"] {{
            background: {C_PINK} !important;
        }}
        .stChatMessage p, .stChatMessage li {{
            font-size: 16px !important;
            line-height: 1.8;
            color: {C_CREAM} !important;
        }}

        /* Toggle */
        .stToggle > label {{ display: none; }}

    /* Sandbox 顶部三块：左右整体高度统一，保持现有霓虹面板风格 */
    .st-key-sandbox_try_panel,
    .st-key-sandbox_right_panel {{
        min-height: 740px;
        box-sizing: border-box;
    }}
    .st-key-sandbox_try_panel {{
        padding: 2px 4px 12px 0;
    }}
    .st-key-sandbox_right_panel {{
        padding: 2px 0 12px 4px;
    }}

    /* AGENT ACTIVITY：固定高度，消息在面板内部滚动。
       高度由 AGENT_ACTIVITY_HEIGHT 独立控制（默认 720px），
       不影响 Control Flow / Integration Activity 的 420px。
       margin-bottom:0 消除与下方 Control Flow 之间的多余空白。 */
    .st-key-agent_activity_scroll {{
        height: {AGENT_ACTIVITY_HEIGHT} !important;
        max-height: {AGENT_ACTIVITY_HEIGHT} !important;
        flex: none !important;
        overflow-y: auto;
        overflow-x: hidden;
        padding: 10px 8px 10px 2px;
        margin-bottom: 0 !important;
        box-sizing: border-box;
        border: 1px solid {C_BORDER};
        border-radius: 14px;
        background: linear-gradient(145deg, {C_PANEL}70, {C_PANEL_ALT}50);
        box-shadow: inset 0 0 18px rgba(0,0,0,0.18);
    }}
    /* 消除容器内最后一条消息的底部外边距，避免内部空白累积 */
    .st-key-agent_activity_scroll .stChatMessage:last-child {{
        margin-bottom: 0 !important;
    }}
    .st-key-agent_activity_scroll::-webkit-scrollbar {{ width: 6px; }}
    .st-key-agent_activity_scroll::-webkit-scrollbar-track {{ background: {C_PANEL}; border-radius: 3px; }}
    .st-key-agent_activity_scroll::-webkit-scrollbar-thumb {{ background: {C_CYAN}50; border-radius: 3px; }}
    .st-key-agent_activity_scroll::-webkit-scrollbar-thumb:hover {{ background: {C_CYAN}80; }}

    /* Chat Input — 固定在页面底部，不随页面滚动 */
    .st-key-chat_input_fixed {{
        position: fixed;
        bottom: 16px;
        left: 3rem;
        right: 3rem;
        z-index: 1000;
        padding: 10px 14px;
        background: {C_DEEP_SPACE};
        border: 1px solid {C_CYAN}55;
        border-radius: 14px;
        box-shadow: 0 0 20px {C_CYAN}20;
    }}
    [data-testid="stMain"] .block-container {{
        padding-bottom: 130px;
    }}
    [data-testid="stTextArea"] {{
        background: linear-gradient(145deg, {C_PANEL}cc, {C_PANEL_ALT}cc) !important;
        border: 1px solid {C_CYAN}40;
        border-radius: 14px;
        padding: 4px;
        box-shadow: 0 0 16px {C_CYAN}15, inset 0 0 12px rgba(0,0,0,0.3);
    }}
    .st-key-chat_input_fixed [data-testid="stButton"] {{
        height: 100%;
        display: flex;
        align-items: stretch;
    }}
    .st-key-chat_input_fixed [data-testid="stTextArea"] textarea {{
        height: 68px !important;
        min-height: 68px !important;
    }}
    .st-key-chat_input_fixed [data-testid="stButton"] > button {{
        height: 68px !important;
        min-height: 68px !important;
        align-self: stretch;
        margin-top: 0;
    }}
    [data-testid="stTextArea"] textarea {{
        font-family: 'Exo 2', sans-serif;
        font-size: 16px;
        color: #1A1A1A !important;
        -webkit-text-fill-color: #1A1A1A !important;
        background: #F5F0E6 !important;
        caret-color: #1A1A1A !important;
        border-radius: 8px;
    }}

    [data-testid="stTextArea"] textarea::placeholder {{
        color: #666666 !important;
        -webkit-text-fill-color: #666666 !important;
        opacity: 1;
    }}
        [data-testid="stTextArea"] textarea:focus {{
            border-color: {C_CYAN} !important;
            box-shadow: 0 0 14px {C_CYAN}40;
        }}

        /* Column spacing */
        [data-testid="stColumn"] > div {{ padding: 0 8px; }}

        /* Radio — 隐藏 "MODE" 标签 */
        .stRadio > label {{ display: none; }}

        /* 模式选择器（LIVE / SANDBOX）选项文字强制白色，选中与未选中均清晰可读 */
        .st-key-mode_selector .stRadio label,
        .st-key-mode_selector .stRadio label p,
        .st-key-mode_selector .stRadio label span,
        .st-key-mode_selector .stRadio [data-testid="stWidgetLabel"] {{
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }}
        /* 选中态的圆点保持霓虹色，文字仍为白色 */
        .st-key-mode_selector .stRadio [role="radio"][aria-checked="true"] {{
            color: #ffffff !important;
        }}

    /* Expander 标题：固定合理的行高，避免标题文字与图标挤压重叠 */
    [data-testid="stExpander"] summary {{
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
        min-height: 48px !important;
        padding: 12px 16px !important;
        box-sizing: border-box !important;
        line-height: 1.6 !important;
        white-space: normal !important;
        overflow: visible !important;
        position: relative !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }}

    /* 标题内的文字元素 */
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary div {{
        line-height: 1.6 !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-family: 'Orbitron', sans-serif !important;
        font-size: 14px !important;
    }}

    /* 鼠标悬停时只改变颜色，不改变布局 */
    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:hover p,
    [data-testid="stExpander"] summary:hover span,
    [data-testid="stExpander"] summary:hover div {{
        color: #00f5d4 !important;
        -webkit-text-fill-color: #00f5d4 !important;
    }}
    
        /* Live configuration labels, including DEEPSEEK_MODEL / DEEPSEEK_BASE_URL */
        .stTextInput label,
        .stTextInput label p,
        .stTextInput label span {{
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 注入 Retro-Futuristic 氛围层（星空 / 扫描线 / CRT 暗角）
    st.markdown(
        '<div class="rf-starfield"></div><div class="rf-scanlines"></div><div class="rf-crt"></div>',
        unsafe_allow_html=True,
    )

    init_state()

    render_header()
    render_live_warning_and_config()
    render_sandbox_intro()

    # ── Sandbox：TRY THESE COMMANDS（左） + TOKEN OPTIMIZATION / SYSTEM STATUS（右，堆叠）──
    if st.session_state.mode == "sandbox":
        col_try, col_right = st.columns([1, 1], gap="large")
        with col_try:
            with st.container(key="sandbox_try_panel"):
                render_try_commands()
        with col_right:
            with st.container(key="sandbox_right_panel"):
                render_token_optimization()
                render_system_status()

    render_agent_state()
    render_chat()  # AGENT ACTIVITY — 固定高度 + 内部滚动

    # ── AGENT CONTROL FLOW + INTEGRATION ACTIVITY：同高固定 + 各自内部滚动 ──
    col_flow, col_integ = st.columns([1, 1])
    with col_flow:
        st.markdown('<div class="rf-scroll-panel">', unsafe_allow_html=True)
        render_control_flow()
        st.markdown("</div>", unsafe_allow_html=True)
    with col_integ:
        st.markdown('<div class="rf-scroll-panel">', unsafe_allow_html=True)
        render_integration_activity()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Live：SYSTEM STATUS + TOKEN OPTIMIZATION（Sandbox 已在上方展示）──
    if st.session_state.mode == "live":
        col_status, col_token = st.columns([1, 1])
        with col_status:
            render_system_status()
        with col_token:
            render_token_optimization()

    render_session_archive()
    render_hitl_panel()

    # ── Chat Input：固定在页面底部，保留原有输入与发送逻辑 ──
    with st.container(key="chat_input_fixed"):
        st.markdown(
            f'<div style="height:2px;background:linear-gradient(90deg,transparent,{C_CYAN},transparent);'
            f'margin:0 0 10px;box-shadow:0 0 10px {C_CYAN}40;"></div>',
            unsafe_allow_html=True,
        )

        col_in, col_btn = st.columns([6, 1])

        with col_in:
            st.text_area(
                "指令输入",
                key="chat_input",
                height=60,
                label_visibility="collapsed",
                placeholder="输入指令（如：帮我查报销政策 / 发送邮件 / 创建明天会议）...",
            )

        with col_btn:
            st.button(
                "▶ SEND",
                key="send_btn",
                type="primary",
                use_container_width=True,
                on_click=_send_chat_message,
            )


def _send_chat_message() -> None:
    """SEND 按钮回调：在 widget 实例化前读取并清空输入，避免 WidgetAlreadyInstantiatedError。"""
    val = st.session_state.get("chat_input", "").strip()
    if val:
        run_agent_request(val)
        st.session_state.chat_input = ""


if __name__ == "__main__":
    main()
