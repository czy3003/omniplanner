"""
OmniPlanner Full Frontend — 完整本地功能版前端（第二版）。

直接连接项目完整 FastAPI 后端（main.py），复用真实 Agent、Redis Memory、
HITL、RAG、飞书、邮箱、第三方查询与 Token Optimization 能力。

启动命令：uv run streamlit run .\\frontend-full.py
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

# ============================================================
# 0. 环境与配置
# ============================================================

load_dotenv()

API_BASE_URL = os.getenv("OMNIPLANNER_API_BASE_URL", "http://localhost:8000").rstrip(
    "/"
)
REQUEST_TIMEOUT = 120

MODEL_NAME = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# Token Optimization 五项策略的字段名（与后端 TokenOptimizationConfig 一致）
TOKEN_SWITCH_KEYS = {
    "Query Rewrite": "query_rewrite",
    "RAG Context Compression": "rag_context_compression",
    "Tool Response Compression": "tool_response_compression",
    "Error Message Compression": "error_message_compression",
    "Conversation History Compression": "conversation_history_compression",
}

ENV_TOKEN_MAP = {
    "query_rewrite": "TOKEN_QUERY_REWRITE",
    "rag_context_compression": "TOKEN_RAG_CONTEXT_COMPRESSION",
    "tool_response_compression": "TOKEN_TOOL_RESPONSE_COMPRESSION",
    "error_message_compression": "TOKEN_ERROR_MESSAGE_COMPRESSION",
    "conversation_history_compression": "TOKEN_CONVERSATION_HISTORY_COMPRESSION",
}


def _env_bool(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"true", "1", "yes", "on"}


def _default_token_switches() -> dict[str, bool]:
    """从 .env 读取默认配置，初始化前端开关。"""
    return {key: _env_bool(ENV_TOKEN_MAP[key]) for key in TOKEN_SWITCH_KEYS.values()}


# ============================================================
# 1. 设计 Token — Retro-Futuristic 配色
# ============================================================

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

STATUS_COLOR = {
    "COMPLETED": C_CYAN,
    "SUSPENDED": C_GOLD,
    "SESSION_LIMIT_REACHED": C_WARN,
    "FAILED": C_ERROR,
    "REJECTED": C_PINK,
}

# 自建工具 vs 第三方工具（来源：core/tools.py TOOLS 注册表）
SELF_BUILT_TOOLS = [
    ("create_feishu_task", "创建飞书任务"),
    ("create_calendar", "创建飞书日历"),
    ("send_email", "发送邮件（HITL）"),
    ("read_email", "读取邮件"),
    ("query_knowledge_base", "RAG 知识库检索"),
]
THIRD_PARTY_TOOLS = [
    ("search_wikipedia", "维基百科检索"),
    ("search_web", "DuckDuckGo 互联网搜索"),
]

# Agent Control Flow 静态架构节点定义
# 仅作为架构背景展示，执行状态由后端 task_results 真实驱动
FLOW_NODES = [
    {"id": "user_request", "label": "User Request", "color": C_CYAN},
    {"id": "extractor", "label": "Extractor / Task Routing", "color": C_PINK},
    {"id": "agent", "label": "Agent", "color": C_CYAN},
    {"id": "tools", "label": "Tool Execution", "color": C_GOLD},
    {"id": "hitl", "label": "HITL Confirm", "color": C_GOLD},
    {"id": "final", "label": "Final Response", "color": C_TEAL},
]


# ============================================================
# 2. API Client — 统一封装
# ============================================================


class ApiError(Exception):
    def __init__(
        self, message: str, status_code: int | None = None, detail: Any = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


def _request(method: str, path: str, json: dict | None = None) -> Any:
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(method, url, json=json, timeout=REQUEST_TIMEOUT)
    except requests.exceptions.Timeout as exc:
        raise ApiError(
            f"请求超时（{REQUEST_TIMEOUT}s），请检查后端是否响应。", detail=str(exc)
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ApiError(
            f"无法连接后端 {API_BASE_URL}，请确认 FastAPI 服务已启动。", detail=str(exc)
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ApiError(f"网络请求失败：{exc}", detail=str(exc)) from exc

    if resp.status_code >= 500:
        raise ApiError(
            f"后端服务异常（HTTP {resp.status_code}）。",
            status_code=resp.status_code,
            detail=resp.text,
        )
    if resp.status_code == 404:
        raise ApiError(
            f"接口不存在（HTTP 404）：{path}", status_code=404, detail=resp.text
        )
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ApiError(
            f"请求失败（HTTP {resp.status_code}）：{detail}",
            status_code=resp.status_code,
            detail=detail,
        )

    try:
        return resp.json()
    except ValueError as exc:
        raise ApiError("后端返回非 JSON 响应。", detail=resp.text) from exc


def api_health() -> dict:
    return _request("GET", "/")


def api_agent_run(
    session_id: str, instruction: str, token_config: dict[str, bool] | None = None
) -> dict:
    payload: dict[str, Any] = {"session_id": session_id, "instruction": instruction}
    if token_config:
        payload["token_config"] = token_config
    return _request("POST", "/api/v1/agent/run", json=payload)


def api_confirm_hitl(task_id: str, user_action: str) -> dict:
    return _request(
        "POST",
        "/api/v1/agent/confirm",
        json={"task_id": task_id, "user_action": user_action},
    )


def api_migrate_memory(source_session_id: str, target_session_id: str) -> dict:
    return _request(
        "POST",
        "/api/v1/session/migrate",
        json={
            "source_session_id": source_session_id,
            "target_session_id": target_session_id,
        },
    )


def api_list_sessions() -> dict:
    return _request("GET", "/api/v1/sessions")


def api_get_session_messages(session_id: str) -> dict:
    return _request("GET", f"/api/v1/sessions/{session_id}/messages")


# ============================================================
# 3. 状态管理
# ============================================================


def _new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:12]}"


def init_state() -> None:
    defaults = {
        "session_id": _new_session_id(),
        "messages": [],
        "agent_state": "IDLE",
        "hitl_task_id": None,
        "hitl_preview": None,
        "hitl_receiver": None,
        "hitl_subject": None,
        "hitl_sender_email": None,
        "hitl_submitting": False,
        "memory_status": None,
        "token_usage": None,  # None 表示暂无统计，不显示 0
        "error": None,
        "backend_connected": None,
        "last_status": None,
        "token_switches": _default_token_switches(),
        "task_results": [],  # 最近一次请求的工具执行轨迹
        "history_sessions": [],  # 历史会话列表
        "flow_executed": set(),  # 本次执行的节点 ID 集合
        "pending_request": None,  # 已提交但尚未发送后端的请求（两阶段发送）
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_session() -> None:
    """新建 Session：生成新 ID，清理当前会话临时状态。"""
    st.session_state.session_id = _new_session_id()
    st.session_state.messages = []
    st.session_state.agent_state = "IDLE"
    st.session_state.hitl_task_id = None
    st.session_state.hitl_preview = None
    st.session_state.hitl_receiver = None
    st.session_state.hitl_subject = None
    st.session_state.hitl_sender_email = None
    st.session_state.hitl_submitting = False
    st.session_state.memory_status = None
    st.session_state.token_usage = None
    st.session_state.error = None
    st.session_state.last_status = None
    st.session_state.task_results = []
    st.session_state.flow_executed = set()
    st.session_state.pending_request = None


def switch_to_session(session_id: str) -> None:
    """切换到历史 Session：加载其消息历史，清空 HITL 状态。"""
    st.session_state.session_id = session_id
    st.session_state.agent_state = "IDLE"
    st.session_state.hitl_task_id = None
    st.session_state.hitl_preview = None
    st.session_state.hitl_receiver = None
    st.session_state.hitl_subject = None
    st.session_state.hitl_sender_email = None
    st.session_state.hitl_submitting = False
    st.session_state.token_usage = None
    st.session_state.error = None
    st.session_state.last_status = None
    st.session_state.task_results = []
    st.session_state.flow_executed = set()
    st.session_state.pending_request = None
    # 消息历史由调用方加载并设置到 st.session_state.messages


# ============================================================
# 4. 样式注入
# ============================================================


def inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600&display=swap');

        /* 修复 Streamlit 顶部白色条带遮挡标题。
           注意：不再使用 height:0，否则会连同左上角的
           Sidebar 折叠 / 展开按钮一起被隐藏。 */
        header[data-testid="stHeader"] {{
            background-color: transparent !important;
            backdrop-filter: none !important;
            border-bottom: none !important;
            box-shadow: none !important;
        }}
        /* 确保 Sidebar 展开 / 折叠按钮始终可见且可点击。
           Streamlit 1.65 的展开按钮为 stExpandSidebarButton。
           注意：不要隐藏 stToolbar，展开按钮可能位于其内部。 */
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"] {{
            visibility: visible !important;
            opacity: 1 !important;
            z-index: 1000001 !important;
        }}
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"] {{
            background: {C_PANEL} !important;
            border: 1px solid {C_BORDER} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stSidebarCollapsedControl"] svg,
        [data-testid="stExpandSidebarButton"] svg,
        [data-testid="stSidebarCollapseButton"] svg {{
            fill: {C_CYAN} !important;
            color: {C_CYAN} !important;
        }}

        .stApp {{
            background-color: {C_DEEP_SPACE};
            background-image:
                radial-gradient(ellipse at 15% 10%, {C_CYAN}0c 0%, transparent 45%),
                radial-gradient(ellipse at 85% 90%, {C_PINK}0a 0%, transparent 45%),
                radial-gradient(ellipse at 50% 50%, {C_COSMIC_PURPLE} 0%, {C_DEEP_SPACE} 100%);
        }}
        .rf-starfield {{
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none; z-index: 0;
            background-image:
                radial-gradient(1px 1px at 20px 30px, {C_CREAM}40, transparent),
                radial-gradient(1.5px 1.5px at 120px 40px, {C_CYAN}50, transparent),
                radial-gradient(1px 1px at 240px 20px, {C_PINK}40, transparent),
                radial-gradient(1.5px 1.5px at 300px 110px, {C_CREAM}40, transparent);
            background-size: 520px 160px;
            animation: twinkle 4s ease-in-out infinite;
        }}
        .rf-scanlines {{
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none; z-index: 1;
            background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.05) 2px, rgba(0,0,0,0.05) 4px);
        }}
        .rf-crt {{
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none; z-index: 2;
            background: radial-gradient(ellipse at center, transparent 0%, rgba(0,0,0,0.25) 100%);
        }}
        .block-container {{ position: relative; z-index: 3; padding-top: 2.6rem; padding-bottom: 1.2rem; }}
        section[data-testid="stSidebar"] {{
            background-color: {C_PANEL};
            border-right: 1px solid {C_BORDER};
        }}

        @keyframes twinkle {{ 0%,100% {{opacity:0.6;}} 50% {{opacity:1;}} }}
        @keyframes glow-pulse {{ 0%,100% {{filter:drop-shadow(0 0 16px {C_CYAN}40);}} 50% {{filter:drop-shadow(0 0 28px {C_PINK}50);}} }}
        @keyframes pulse {{ 0%,100% {{opacity:1;}} 50% {{opacity:0.5;}} }}
        @keyframes node-active {{ 0%,100% {{box-shadow:0 0 8px {C_CYAN}66;}} 50% {{box-shadow:0 0 20px {C_CYAN}aa;}} }}

        .stApp, .stMarkdown {{ font-family: 'Exo 2', sans-serif; font-size: 15px; color: {C_CREAM}; }}
        h1, h2, h3 {{ font-family: 'Orbitron', sans-serif !important; }}
        .stMarkdown p {{ line-height: 1.7; }}

        /* 聊天消息（使用 Streamlit 原生 chat_message，
           可正确渲染 Markdown / 代码块，并自动换行） */
        [data-testid="stChatMessage"] {{
            background: {C_PANEL} !important;
            border: 1px solid {C_BORDER_SOFT} !important;
            border-radius: 12px !important;
            padding: 10px 14px !important;
            margin: 6px 0 !important;
            color: {C_CREAM} !important;
        }}
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
            background: linear-gradient(135deg, {C_CYAN}18, {C_PINK}12) !important;
            border-color: {C_BORDER} !important;
        }}
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{
            border-color: {C_PINK}44 !important;
        }}
        /* 长代码块 / 长文本内部滚动，不撑破布局 */
        [data-testid="stChatMessage"] pre {{
            overflow-x: auto;
            max-width: 100%;
        }}
        [data-testid="stChatMessage"] code {{
            white-space: pre-wrap;
            word-break: break-word;
        }}
        [data-testid="stChatMessage"] p {{
            word-break: break-word;
        }}

        /* 等待指示（仅表示请求处理中，不伪造 Agent 思考内容） */
        .agent-waiting {{
            display: flex;
            align-items: center;
            gap: 10px;
            background: {C_PANEL};
            border: 1px solid {C_BORDER};
            border-radius: 12px;
            padding: 12px 16px;
            margin: 6px 0;
            color: {C_CYAN};
            font-family: 'Orbitron', sans-serif;
            font-size: 12px;
            letter-spacing: 0.08em;
        }}
        .agent-waiting .dot {{
            width: 9px; height: 9px; border-radius: 50%;
            background: {C_CYAN};
            animation: wait-bounce 1.2s infinite ease-in-out;
        }}
        .agent-waiting .dot:nth-child(2) {{ animation-delay: 0.15s; }}
        .agent-waiting .dot:nth-child(3) {{ animation-delay: 0.3s; }}
        @keyframes wait-bounce {{
            0%, 80%, 100% {{ transform: translateY(0); opacity: 0.5; }}
            40% {{ transform: translateY(-5px); opacity: 1; }}
        }}

        /* 状态徽章 */
        .badge {{
            display: inline-block;
            padding: 3px 12px;
            font-size: 11px;
            font-family: 'Orbitron', sans-serif;
            letter-spacing: 0.1em;
            border-radius: 20px;
            border: 1px solid;
        }}

        /* HITL 确认区 */
        .hitl-panel {{
            background: linear-gradient(135deg, {C_GOLD}15, {C_CORAL}10);
            border: 2px solid {C_GOLD};
            border-radius: 14px;
            padding: 18px;
            margin: 12px 0;
            box-shadow: 0 0 24px {C_GOLD}22;
        }}

        /* 通用面板 */
        .rf-panel {{
            background: {C_PANEL};
            border: 1px solid {C_BORDER_SOFT};
            border-radius: 10px;
            padding: 14px;
            margin: 8px 0;
        }}

        /* 错误提示 */
        .rf-error {{
            background: {C_ERROR}15;
            border: 1px solid {C_ERROR};
            border-radius: 10px;
            padding: 12px 16px;
            color: {C_ERROR};
        }}

        /* 输入框与按钮增强 */
        .stTextInput input, .stTextArea textarea {{
            background: {C_PANEL_ALT} !important;
            color: {C_CREAM} !important;
            border: 1px solid {C_BORDER} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: #ffffff !important;
        }}
        .stButton > button {{
            font-family: 'Orbitron', sans-serif;
            letter-spacing: 0.08em;
            background: {C_PANEL_ALT};
            color: {C_CREAM};
            border: 1px solid {C_BORDER};
            border-radius: 8px;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover {{
            border-color: {C_CYAN};
            color: {C_CYAN};
            box-shadow: 0 0 14px {C_CYAN}33;
        }}

        /* 顶部状态栏 */
        .rf-statusbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            background: {C_PANEL};
            border: 1px solid {C_BORDER_SOFT};
            border-radius: 12px;
            padding: 10px 16px;
            margin-bottom: 12px;
        }}
        .rf-statusbar .rf-title {{
            font-family: 'Orbitron', sans-serif;
            font-size: 18px;
            letter-spacing: 0.12em;
            background: linear-gradient(135deg, {C_CYAN}, {C_CREAM}, {C_PINK});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .streamlit-expanderHeader {{
            font-family: 'Orbitron', sans-serif;
            font-size: 13px;
            letter-spacing: 0.08em;
        }}

        /* 固定高度、内部滚动的聊天容器。
           使用 st.container(key="chat_scroll")，
           Streamlit 会为其生成 .st-key-chat_scroll 类。
           页面整体高度不再随消息增长而增长。 */
        .st-key-chat_scroll {{
            height: clamp(360px, 56vh, 720px);
            overflow-y: auto;
            overflow-x: hidden;
            padding: 4px 8px 4px 2px;
            scroll-behavior: smooth;
            flex: none !important;
            border: 1px solid {C_BORDER_SOFT};
            border-radius: 14px;
            background: {C_COSMIC_PURPLE};
        }}

        /* Agent Control Flow 节点 */
        .flow-node {{
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 10px 16px;
            border-radius: 10px;
            font-family: 'Orbitron', sans-serif;
            font-size: 12px;
            letter-spacing: 0.06em;
            text-align: center;
            border: 1px solid {C_BORDER_SOFT};
            background: {C_PANEL_ALT};
            color: {C_MUTED};
            opacity: 0.5;
            transition: all 0.3s ease;
            min-height: 44px;
        }}
        .flow-node.executed {{
            opacity: 1;
            border-width: 2px;
            animation: node-active 2s ease-in-out infinite;
        }}
        .flow-node.hitl-pending {{
            border-color: {C_GOLD} !important;
            background: {C_GOLD}18 !important;
            color: {C_GOLD} !important;
        }}
        .flow-node.failed {{
            border-color: {C_ERROR} !important;
            background: {C_ERROR}18 !important;
            color: {C_ERROR} !important;
        }}
        .flow-arrow {{
            text-align: center;
            color: {C_MUTED};
            font-size: 18px;
            margin: 2px 0;
        }}

        /* 工具列表卡片 */
        .tool-card {{
            background: {C_PANEL_ALT};
            border: 1px solid {C_BORDER_SOFT};
            border-radius: 8px;
            padding: 8px 12px;
            margin: 4px 0;
            font-size: 13px;
        }}

        /* 滚动条 */
        ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
        ::-webkit-scrollbar-track {{ background: {C_DEEP_SPACE}; }}
        ::-webkit-scrollbar-thumb {{ background: {C_BORDER}; border-radius: 4px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: {C_CYAN}66; }}
        </style>

        <div class="rf-starfield"></div>
        <div class="rf-scanlines"></div>
        <div class="rf-crt"></div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 5. UI 辅助组件
# ============================================================


def badge(text: str, color: str) -> str:
    return f'<span class="badge" style="color:{color};border-color:{color}66;background:{color}11;">{text}</span>'


def render_chat() -> None:
    """渲染聊天记录。

    使用 Streamlit 原生 chat_message：
    - 可正确渲染 Markdown 与代码块，并自动换行；
    - 用户消息与 Agent 消息处于同一滚动区域。
    """
    for msg in st.session_state.messages:
        role = msg.get("role", "assistant")
        content = str(msg.get("content", ""))
        elapsed = msg.get("elapsed")

        if role not in ("user", "assistant"):
            role = "assistant"

        with st.chat_message(role):
            st.markdown(content if content else "（空消息）")
            if role == "assistant" and isinstance(elapsed, (int, float)):
                st.caption(f"⏱ 本轮耗时 {elapsed:.2f}s")


def render_waiting_indicator() -> None:
    """Agent 处理请求期间的等待指示。

    只表示请求正在处理中，不展示任何虚构的思考内容、
    工具调用过程或执行进度。
    """
    st.markdown(
        '<div class="agent-waiting">'
        '<span class="dot"></span><span class="dot"></span><span class="dot"></span>'
        "AGENT 正在处理请求…</div>",
        unsafe_allow_html=True,
    )


def inject_chat_autoscroll() -> None:
    """将聊天滚动容器滚动到最新消息。

    仅在容器当前位于顶部或接近底部时自动滚动；
    用户主动向上浏览历史消息时不强制拉回底部。
    """
    components.html(
        """
        <script>
        (function () {
            const doc = window.parent.document;
            function scrollChat() {
                const el = doc.querySelector('.st-key-chat_scroll');
                if (!el) { return false; }
                const nearBottom =
                    (el.scrollHeight - el.scrollTop - el.clientHeight) < 90;
                if (el.scrollTop === 0 || nearBottom) {
                    el.scrollTop = el.scrollHeight;
                }
                return true;
            }
            let tries = 0;
            function attempt() {
                tries += 1;
                if (!scrollChat() && tries < 20) {
                    window.setTimeout(attempt, 80);
                }
            }
            window.setTimeout(attempt, 60);
        })();
        </script>
        """,
        height=0,
    )


def render_hitl_panel() -> None:
    """渲染 HITL 确认区域。仅当存在待确认任务时显示。"""
    if not st.session_state.hitl_task_id:
        return

    st.markdown('<div class="hitl-panel">', unsafe_allow_html=True)
    st.markdown(
        f"### {badge('HITL 待确认', C_GOLD)} 邮件发送需要人工确认",
        unsafe_allow_html=True,
    )

    if st.session_state.hitl_sender_email:
        st.markdown(f"**发件邮箱：** {st.session_state.hitl_sender_email}")
    if st.session_state.hitl_receiver:
        st.markdown(f"**收件人：** {st.session_state.hitl_receiver}")
    if st.session_state.hitl_subject:
        st.markdown(f"**主题：** {st.session_state.hitl_subject}")
    if st.session_state.hitl_preview:
        with st.expander("邮件正文预览", expanded=False):
            st.markdown(st.session_state.hitl_preview)
    st.markdown(f"**任务 ID：** `{st.session_state.hitl_task_id}`")

    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "✅ 确认发送",
            type="primary",
            use_container_width=True,
            key="hitl_approve",
            disabled=st.session_state.hitl_submitting,
        ):
            _do_confirm("approved")
    with col2:
        if st.button(
            "🚫 拒绝发送",
            use_container_width=True,
            key="hitl_reject",
            disabled=st.session_state.hitl_submitting,
        ):
            _do_confirm("rejected")

    st.markdown("</div>", unsafe_allow_html=True)


def _render_flow_node(node: dict, executed: bool, extra_class: str = "") -> None:
    cls = "flow-node"
    if executed:
        cls += " executed"
    if extra_class:
        cls += f" {extra_class}"
    st.markdown(
        f'<div class="{cls}" style="border-color:{node["color"]}66;">{node["label"]}</div>',
        unsafe_allow_html=True,
    )


def render_control_flow() -> None:
    """渲染 Agent Control Flow 流程图。

    静态架构始终展示；仅本次请求真实执行的节点高亮。
    工具节点根据后端 task_results 动态展示。
    """
    executed = st.session_state.flow_executed
    task_results = st.session_state.task_results

    st.markdown("#### Agent Control Flow")
    st.caption("静态架构为背景，高亮节点为本次请求真实执行轨迹")

    col = st.columns(1)[0]

    with col:
        _render_flow_node(FLOW_NODES[0], "user_request" in executed)
        st.markdown('<div class="flow-arrow">▼</div>', unsafe_allow_html=True)
        _render_flow_node(FLOW_NODES[1], "extractor" in executed)
        st.markdown('<div class="flow-arrow">▼</div>', unsafe_allow_html=True)
        _render_flow_node(FLOW_NODES[2], "agent" in executed)

        # 工具执行节点：根据 task_results 动态生成
        if task_results:
            st.markdown('<div class="flow-arrow">▼</div>', unsafe_allow_html=True)
            for tr in task_results:
                tool_name = tr.get("tool_name", "unknown")
                success = tr.get("success", False)
                extra = "failed" if not success else ""
                _render_flow_node(
                    {
                        "id": tool_name,
                        "label": f"🔧 {tool_name}",
                        "color": C_ERROR if not success else C_GOLD,
                    },
                    True,
                    extra,
                )

        # HITL 节点
        if "hitl" in executed:
            st.markdown('<div class="flow-arrow">▼</div>', unsafe_allow_html=True)
            _render_flow_node(FLOW_NODES[4], True, "hitl-pending")

        # Final Response
        if "final" in executed:
            st.markdown('<div class="flow-arrow">▼</div>', unsafe_allow_html=True)
            _render_flow_node(FLOW_NODES[5], True)

    if not executed:
        st.caption("发送指令后将显示本次执行轨迹。")


def render_sidebar() -> None:
    """侧边栏：Session 管理、历史会话、Memory、Token 开关、工具列表。"""
    with st.sidebar:
        st.markdown(
            f'<h1 style="font-family:Orbitron;font-size:22px;letter-spacing:0.15em;'
            f"background:linear-gradient(135deg,{C_CYAN},{C_CREAM},{C_PINK});"
            f"-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
            f'animation:glow-pulse 3s ease-in-out infinite;">OMNIPLANNER</h1>',
            unsafe_allow_html=True,
        )
        st.caption("Full Frontend · 本地完整版")

        st.markdown("---")

        # ---- Session 管理 ----
        st.markdown("#### Session")
        st.code(st.session_state.session_id, language="text")

        col_new, col_refresh = st.columns(2)
        with col_new:
            if st.button("🆕 新建 Session", use_container_width=True):
                reset_session()
                st.rerun()
        with col_refresh:
            if st.button("🔄 刷新列表", use_container_width=True):
                _refresh_history_sessions()
                st.rerun()

        # ---- 历史会话 ----
        with st.expander("📜 历史会话", expanded=False):
            _render_history_sessions()

        st.markdown("---")

        # ---- 服务连接状态 ----
        st.markdown("#### 服务状态")
        conn = st.session_state.backend_connected
        if conn is True:
            st.markdown(badge("● 后端已连接", C_CYAN), unsafe_allow_html=True)
        elif conn is False:
            st.markdown(badge("● 后端未连接", C_ERROR), unsafe_allow_html=True)
        else:
            st.markdown(badge("● 检测中…", C_MUTED), unsafe_allow_html=True)
        st.caption(f"API: {API_BASE_URL}")
        st.caption(f"模型: {MODEL_NAME}")

        # ---- Memory 状态 ----
        mem = st.session_state.memory_status
        st.markdown("#### Memory 状态")
        if mem:
            st.markdown(
                f"- 长期记忆：{'启用' if mem.get('long_term_memory_enabled') else '关闭'}"
            )
            st.markdown(
                f"- 当前轮数：{mem.get('current_turns', 0)} / {mem.get('max_session_turns', '?')}"
            )
            st.markdown(
                f"- 达到上限：{'是' if mem.get('session_limit_reached') else '否'}"
            )
            st.markdown(
                f"- Snapshot：{'存在' if mem.get('memory_snapshot_exists') else '不存在'}"
            )
        else:
            st.caption("暂无数据（发送消息后更新）")

        # ---- Memory Migration ----
        st.markdown("---")
        st.markdown("#### Session Memory 迁移")
        st.caption("将旧 Session 的记忆迁移到当前 Session")
        source_sid = st.text_input(
            "源 Session ID", key="migrate_source", placeholder="sess_xxxxxxxxxxxx"
        )
        if st.button(
            "迁移到当前 Session",
            use_container_width=True,
            disabled=not source_sid.strip(),
        ):
            _do_migrate(source_sid.strip())

        # ---- Token Optimization 开关 ----
        st.markdown("---")
        st.markdown("#### Token Optimization")
        st.markdown(
            "> **注意：** 出于配置安全考虑，页面中的开关仅临时影响后续请求，"
            "不会修改或写入后端 `.env` 文件。页面重新启动后，系统将重新读取 `.env` 中的默认配置。"
            "如需长期启用或关闭某项策略，请直接修改 `.env` 文件。"
        )
        for display_name, field_name in TOKEN_SWITCH_KEYS.items():
            enabled = st.session_state.token_switches.get(field_name, False)
            new_val = st.toggle(
                display_name,
                value=enabled,
                key=f"toggle_{field_name}",
            )
            st.session_state.token_switches[field_name] = new_val

        st.markdown("---")
        st.caption("OmniPlanner Full Frontend · 连接完整后端")


def _render_history_sessions() -> None:
    """渲染历史会话列表。"""
    sessions = st.session_state.history_sessions

    if not sessions:
        st.caption("暂无历史会话。点击「刷新列表」从后端加载。")
        return

    current_sid = st.session_state.session_id
    for sess in sessions:
        sid = sess.get("session_id", "")
        turns = sess.get("turn_count", 0)
        is_current = sid == current_sid
        label = f"{sid[:16]}…" if len(sid) > 16 else sid
        tag = "（当前）" if is_current else ""
        if st.button(
            f"{label} · {turns}轮 {tag}",
            key=f"hist_{sid}",
            use_container_width=True,
            disabled=is_current,
        ):
            _load_session(sid)
            st.rerun()


# ============================================================
# 6. 业务操作
# ============================================================


def check_backend() -> None:
    try:
        api_health()
        st.session_state.backend_connected = True
    except ApiError:
        st.session_state.backend_connected = False


def _refresh_history_sessions() -> None:
    """从后端加载历史会话列表。"""
    try:
        result = api_list_sessions()
        st.session_state.history_sessions = result.get("sessions", [])
    except ApiError:
        st.session_state.history_sessions = []


def _load_session(session_id: str) -> None:
    """加载指定 Session 的消息历史并切换。"""
    try:
        result = api_get_session_messages(session_id)
        messages = []
        for msg in result.get("messages", []):
            messages.append({
                "role": msg.get("role", "assistant"),
                "content": msg.get("content", ""),
            })
        switch_to_session(session_id)
        st.session_state.messages = messages
        # 刷新 Memory 状态
        st.session_state.memory_status = None
    except ApiError as exc:
        st.session_state.error = f"加载 Session 失败：{exc}"


def _enqueue_instruction(instruction: str) -> None:
    """第一步：立即登记用户消息并创建本轮请求状态（不立即请求后端）。

    这样在页面重渲染时，用户消息与等待指示会先显示出来，
    随后才在页面底部发起阻塞式后端请求，
    用户不会在等待期间看到空白页面。
    """
    if not instruction.strip():
        return

    st.session_state.error = None
    st.session_state.agent_state = "EXECUTING"
    st.session_state.last_status = None
    st.session_state.messages.append({"role": "user", "content": instruction})
    st.session_state.pending_request = {
        "instruction": instruction,
        "started_at": time.perf_counter(),
        "token_config": dict(st.session_state.token_switches),
    }


def _process_pending_request() -> None:
    """第二步：真正向后端发起请求。

    请求开始前先清除 pending 标记，
    防止 Streamlit 重运行时重复提交同一条消息。

    请求期间使用 spinner 展示等待状态；结束后写入
    真实耗时、真实状态与真实执行轨迹。
    """
    pending = st.session_state.pending_request

    if not pending:
        return

    # 先清除，保证同一条消息只会提交一次
    st.session_state.pending_request = None

    instruction = pending.get("instruction", "")
    started_at = pending.get("started_at", time.perf_counter())
    token_config = pending.get("token_config")

    with st.spinner("Agent 正在处理请求…"):
        try:
            result = api_agent_run(
                st.session_state.session_id,
                instruction,
                token_config=token_config,
            )
        except ApiError as exc:
            elapsed = time.perf_counter() - started_at
            st.session_state.error = str(exc)
            st.session_state.agent_state = "FAILED"
            st.session_state.last_status = "FAILED"
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ {exc}",
                "elapsed": elapsed,
                "state": "failed",
            })
            return

    elapsed = time.perf_counter() - started_at
    _apply_run_result(result, elapsed)


def _apply_run_result(result: dict, elapsed: float) -> None:
    """根据后端真实响应更新页面状态（不自行推断成功）。"""
    status = result.get("status", "COMPLETED")
    output = result.get("output", "")
    st.session_state.last_status = status

    # Memory 状态与 Token Usage（无数据时不伪装为 0）
    st.session_state.memory_status = result.get("memory")
    tu = result.get("token_usage")
    if tu and tu.get("total", 0) > 0:
        st.session_state.token_usage = tu
    else:
        st.session_state.token_usage = None

    # 执行轨迹
    task_results = result.get("task_results", [])
    st.session_state.task_results = task_results
    st.session_state.flow_executed = _compute_executed_nodes(status, task_results)

    if status == "SUSPENDED":
        st.session_state.agent_state = "HITL"
        st.session_state.hitl_task_id = result.get("task_id")
        st.session_state.hitl_preview = result.get("preview")
        st.session_state.hitl_receiver = result.get("receiver")
        st.session_state.hitl_subject = result.get("subject")
        st.session_state.hitl_sender_email = result.get("sender_email")
        st.session_state.messages.append({
            "role": "assistant",
            "content": output,
            "elapsed": elapsed,
            "state": "suspended",
        })
    elif status == "SESSION_LIMIT_REACHED":
        st.session_state.agent_state = "COMPLETED"
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"⚠️ {output}",
            "elapsed": elapsed,
            "state": "limit",
        })
    else:  # COMPLETED / 其他终态
        st.session_state.agent_state = "COMPLETED"
        st.session_state.messages.append({
            "role": "assistant",
            "content": output,
            "elapsed": elapsed,
            "state": status.lower(),
        })


def _compute_executed_nodes(status: str, task_results: list[dict]) -> set[str]:
    """根据后端返回的状态和 task_results，计算本次真实执行的节点集合。"""
    executed = {"user_request", "extractor", "agent"}
    if task_results:
        executed.add("tools")
    if status == "SUSPENDED":
        executed.add("hitl")
    if status in ("COMPLETED", "SESSION_LIMIT_REACHED"):
        executed.add("final")
    if status == "FAILED":
        executed.add("final")
    return executed


def _do_confirm(user_action: str) -> None:
    """执行 HITL 确认/拒绝，防止重复提交。"""
    task_id = st.session_state.hitl_task_id
    if not task_id or st.session_state.hitl_submitting:
        return

    st.session_state.hitl_submitting = True

    try:
        result = api_confirm_hitl(task_id, user_action)
    except ApiError as exc:
        st.session_state.error = str(exc)
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"❌ HITL 操作失败：{exc}",
        })
        st.session_state.hitl_submitting = False
        return

    status = result.get("status", "FAILED")
    message = result.get("message", "")

    # 展示后端真实返回的后续任务执行结果
    returned_results = result.get("task_results", [])
    if returned_results:
        st.session_state.task_results = returned_results

    if returned_results or status in ("COMPLETED", "PARTIAL"):
        executed = {"user_request", "extractor", "agent", "hitl", "final"}
        if returned_results:
            executed.add("tools")
        st.session_state.flow_executed = executed

    prefix = {
        "COMPLETED": "✅",
        "REJECTED": "🚫",
        "PARTIAL": "⚠️",
    }.get(status, "❌")

    st.session_state.messages.append({
        "role": "assistant",
        "content": f"{prefix} {message}",
        "state": status.lower(),
    })

    st.session_state.hitl_task_id = None
    st.session_state.hitl_preview = None
    st.session_state.hitl_receiver = None
    st.session_state.hitl_subject = None
    st.session_state.hitl_sender_email = None
    st.session_state.hitl_submitting = False
    st.session_state.agent_state = (
        "COMPLETED" if status in ("COMPLETED", "REJECTED", "PARTIAL") else "FAILED"
    )
    st.rerun()


def _do_migrate(source_session_id: str) -> None:
    target = st.session_state.session_id
    try:
        result = api_migrate_memory(source_session_id, target)
    except ApiError as exc:
        st.session_state.error = f"迁移失败：{exc}"
        st.rerun()
        return

    status = result.get("status")
    msg = result.get("message", "")
    if status == "COMPLETED":
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                f"🔄 Memory 迁移完成：{msg}\n"
                f"源 Session 轮数：{result.get('source_current_turns')}\n"
                f"目标 Session 轮数：{result.get('target_current_turns')}\n"
                f"目标 Snapshot 存在：{result.get('target_memory_snapshot_exists')}"
            ),
        })
    else:
        st.session_state.error = f"迁移未成功：{msg}"
    st.rerun()


# ============================================================
# 7. 主页面
# ============================================================


def main() -> None:
    st.set_page_config(page_title="OmniPlanner Full", page_icon="🛰", layout="wide")
    init_state()
    inject_styles()

    if st.session_state.backend_connected is None:
        check_backend()

    render_sidebar()

    # ---- 顶部状态栏 ----
    st.markdown(
        '<div class="rf-statusbar">'
        '<span class="rf-title">OMNIPLANNER · FULL</span>'
        f"<span>{badge(st.session_state.agent_state, STATUS_COLOR.get(st.session_state.agent_state, C_DIM))}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ---- 错误提示 ----
    if st.session_state.error:
        st.markdown(
            f'<div class="rf-error">{st.session_state.error}</div>',
            unsafe_allow_html=True,
        )

    # ---- HITL 确认区 ----
    render_hitl_panel()

    # ---- 主聊天区（固定高度，内部滚动） ----
    with st.container(key="chat_scroll"):
        if not st.session_state.messages:
            st.info(
                "👋 欢迎使用 OmniPlanner。输入指令开始，例如：\n\n"
                "- 帮我定明天下午3点的会并发邮件提醒\n"
                "- 帮我查询知识库中关于 RAG 的内容\n"
                "- 读取最新邮件"
            )
        else:
            render_chat()

        # Agent 处理请求期间的等待指示（仅表示处理中，不伪造内容）
        if st.session_state.agent_state == "EXECUTING":
            render_waiting_indicator()

    # 自动滚动到最新消息（用户向上浏览历史时保持位置）
    inject_chat_autoscroll()

    # ---- 用户输入区 ----
    is_executing = st.session_state.agent_state == "EXECUTING"
    with st.form("chat_input", clear_on_submit=True):
        instruction = st.text_area(
            "输入指令",
            key="instruction_input",
            height=80,
            placeholder="输入你的指令，按 Ctrl+Enter 或点击发送…",
            label_visibility="collapsed",
            disabled=is_executing,
        )
        submitted = st.form_submit_button(
            "发送 🚀",
            use_container_width=True,
            type="primary",
            disabled=is_executing,
        )

    if submitted and instruction.strip():
        _enqueue_instruction(instruction.strip())
        st.rerun()

    # ---- 处理待发送请求（在用户消息与等待指示渲染之后执行） ----
    if st.session_state.pending_request:
        _process_pending_request()
        st.rerun()

    # ---- 底部：执行详情 Tabs ----
    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Token Usage",
        "🔀 Agent Control Flow",
        "🧠 Memory 状态",
        "⚙️ 系统诊断",
    ])

    with tab1:
        tu = st.session_state.token_usage
        if tu:
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Input Tokens", tu.get("input", 0))
            col_b.metric("Output Tokens", tu.get("output", 0))
            col_c.metric("Total Tokens", tu.get("total", 0))
            st.caption("Token 数据来源于后端 `/api/v1/agent/run` 响应，非前端估算。")
        else:
            st.info(
                "当前请求无 Token 统计数据（不可用）。发送消息后将显示后端真实返回的统计。"
            )

    with tab2:
        render_control_flow()

    with tab3:
        mem = st.session_state.memory_status
        if mem:
            st.json(mem)
        else:
            st.caption("发送消息后显示后端返回的 Memory 状态。")

    with tab4:
        st.markdown(f"**后端地址：** {API_BASE_URL}")
        st.markdown(f"**模型：** {MODEL_NAME}")
        conn = st.session_state.backend_connected
        if conn:
            st.success("后端连接正常")
        elif conn is False:
            st.error(
                "后端未连接，请确认 FastAPI 服务已启动（默认 http://localhost:8000）"
            )
        if st.session_state.last_status:
            st.markdown(f"**上次执行状态：** {st.session_state.last_status}")

        st.markdown("---")
        st.markdown("#### 工具列表")
        col_self, col_third = st.columns(2)
        with col_self:
            st.markdown("**自建工具**")
            for name, desc in SELF_BUILT_TOOLS:
                st.markdown(
                    f'<div class="tool-card">🔧 <code>{name}</code><br><small>{desc}</small></div>',
                    unsafe_allow_html=True,
                )
        with col_third:
            st.markdown("**第三方工具**")
            for name, desc in THIRD_PARTY_TOOLS:
                st.markdown(
                    f'<div class="tool-card">🌐 <code>{name}</code><br><small>{desc}</small></div>',
                    unsafe_allow_html=True,
                )

        st.caption("诊断信息基于真实后端响应，不包含敏感凭证。")


if __name__ == "__main__":
    main()
