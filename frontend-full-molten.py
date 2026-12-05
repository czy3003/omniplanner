"""OmniPlanner Full · Molten Ink. uv run streamlit run frontend-full-molten.py"""

from __future__ import annotations

import base64
import os
import time
from html import escape
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

import requests
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError


class TokenOptions(BaseModel):
    query_rewrite: bool = False
    rag_context_compression: bool = False
    tool_response_compression: bool = False
    error_message_compression: bool = False
    conversation_history_compression: bool = False


class Usage(BaseModel):
    input: int
    output: int
    total: int

    def plus(self, other: Usage | None) -> Usage:
        if other is None:
            return self
        return Usage(
            input=self.input + other.input,
            output=self.output + other.output,
            total=self.total + other.total,
        )


class MemoryStatus(BaseModel):
    long_term_memory_enabled: bool = False
    current_turns: int = 0
    max_session_turns: int = 100
    session_limit_reached: bool = False
    memory_snapshot_exists: bool = False


class TaskResult(BaseModel):
    task_index: int
    task_type: str
    tool_name: str
    success: bool
    result: str


class Approval(BaseModel):
    task_id: str
    sender_email: str | None = None
    receiver: str | None = None
    subject: str | None = None
    preview: str | None = None
    content: str | None = None
    expires_in: int | None = None


class Reply(BaseModel):
    status: str
    output: str = ""
    message: str = ""
    token_usage: Usage | None = None
    task_results: list[TaskResult] = Field(default_factory=list)
    memory: MemoryStatus | None = None
    task_id: str | None = None
    sender_email: str | None = None
    receiver: str | None = None
    subject: str | None = None
    preview: str | None = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    elapsed: float | None = None
    status: str | None = None
    usage: Usage | None = None


class History(BaseModel):
    session_id: str
    messages: list[Message]


class SessionInfo(BaseModel):
    session_id: str
    message_count: int
    turn_count: int


class Sessions(BaseModel):
    sessions: list[SessionInfo] = Field(default_factory=list)


class PendingApprovals(BaseModel):
    session_id: str
    tasks: list[Approval] = Field(default_factory=list)
    memory: MemoryStatus | None = None


class Capabilities(BaseModel):
    tools: list[str] = Field(default_factory=list)
    token_defaults: TokenOptions = Field(default_factory=TokenOptions)
    model_name: str | None = None


class RunRequest(BaseModel):
    session_id: str
    instruction: str
    token_config: TokenOptions


class ConfirmRequest(BaseModel):
    task_id: str
    session_id: str
    user_action: Literal["approved", "rejected"]


class MigrationRequest(BaseModel):
    source_session_id: str
    target_session_id: str


class MigrationReply(BaseModel):
    status: str
    message: str
    target_memory_snapshot_exists: bool = False


class QueuedRequest(BaseModel):
    request: RunRequest
    started_at: float = Field(default_factory=time.perf_counter)


def new_session_id() -> str:
    return f"full_{uuid4().hex}"


class Workspace(BaseModel):
    session_id: str = Field(default_factory=new_session_id)
    messages: list[Message] = Field(default_factory=list)
    status: str = "IDLE"
    usage: Usage | None = None
    tasks: list[TaskResult] = Field(default_factory=list)
    approvals: list[Approval] = Field(default_factory=list)
    memory: MemoryStatus | None = None
    options: TokenOptions = Field(default_factory=TokenOptions)
    queued: QueuedRequest | None = None
    error: str | None = None
    notice: str | None = None
    submitting: bool = False
    history_length: int = 0
    uncertain_history_length: int = 0

    @property
    def busy(self) -> bool:
        return self.queued is not None or self.submitting

    def enqueue(self, instruction: str) -> None:
        if self.busy or not instruction.strip():
            return
        self.error = None
        self.notice = None
        self.tasks = []
        self.usage = None
        self.status = "EXECUTING"
        self.uncertain_history_length = self.history_length
        self.messages.append(Message(role="user", content=instruction.strip()))
        self.queued = QueuedRequest(
            request=RunRequest(
                session_id=self.session_id,
                instruction=instruction.strip(),
                token_config=self.options.model_copy(deep=True),
            )
        )

    def apply(
        self, reply: Reply, elapsed: float, *, confirmation: bool = False
    ) -> None:
        self.status = reply.status
        self.error = None
        self.tasks = reply.task_results
        if confirmation and self.usage is not None:
            self.usage = self.usage.plus(reply.token_usage)
        else:
            self.usage = reply.token_usage
        if reply.memory is not None:
            self.memory = reply.memory
        if reply.status == "SUSPENDED" and reply.task_id:
            self.approvals = [Approval.model_validate(reply.model_dump())]
        elif reply.status in {
            "COMPLETED",
            "REJECTED",
            "PARTIAL",
            "SESSION_LIMIT_REACHED",
        }:
            self.approvals = []
        self.messages.append(
            Message(
                role="assistant",
                content=reply.output or reply.message or "后端没有返回回复正文。",
                elapsed=elapsed,
                status=reply.status,
                usage=reply.token_usage,
            )
        )
        self.history_length += 1 if confirmation else 2


class ApiError(Exception):
    def __init__(
        self, message: str, *, uncertain: bool = False, status_code: int | None = None
    ):
        super().__init__(message)
        self.uncertain = uncertain
        self.status_code = status_code


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 180):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def call(self, method: str, path: str, model, payload: BaseModel | None = None):
        try:
            response = requests.request(
                method,
                self.base_url + path,
                json=payload.model_dump(mode="json") if payload else None,
                timeout=(4, self.timeout if method == "POST" else 8),
            )
        except requests.exceptions.Timeout as exc:
            raise ApiError(
                "等待响应超时；执行结果尚未确认。请刷新会话核对，不要重复提交。",
                uncertain=method == "POST",
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise ApiError(
                "无法连接完整后端，请检查服务与地址。若请求已发出，请先核对实际结果。",
                uncertain=method == "POST",
            ) from exc
        if not response.ok:
            try:
                detail = response.json().get("detail", "请求未成功")
            except ValueError:
                detail = "后端返回了非 JSON 错误响应"
            raise ApiError(
                f"HTTP {response.status_code} · {str(detail)[:600]}",
                uncertain=method == "POST" and response.status_code >= 500,
                status_code=response.status_code,
            )
        try:
            return model.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise ApiError(
                "后端响应格式无法识别，请检查前后端版本。", uncertain=method == "POST"
            ) from exc

    def run(self, request: RunRequest) -> Reply:
        return self.call("POST", "/api/v1/agent/run", Reply, request)

    def confirm(self, request: ConfirmRequest) -> Reply:
        return self.call("POST", "/api/v1/agent/confirm", Reply, request)

    def sessions(self) -> Sessions:
        return self.call("GET", "/api/v1/sessions", Sessions)

    def history(self, sid: str) -> History:
        return self.call(
            "GET", f"/api/v1/sessions/{quote(sid, safe='')}/messages", History
        )

    def pending(self, sid: str) -> PendingApprovals:
        return self.call(
            "GET", f"/api/v1/sessions/{quote(sid, safe='')}/pending", PendingApprovals
        )

    def capabilities(self) -> Capabilities:
        return self.call("GET", "/api/v1/capabilities", Capabilities)

    def migrate(self, request: MigrationRequest) -> MigrationReply:
        return self.call("POST", "/api/v1/session/migrate", MigrationReply, request)


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets" / "molten"
load_dotenv(ROOT / ".env")
API_URL = os.getenv("OMNIPLANNER_API_BASE_URL", "http://127.0.0.1:8000")
CLIENT = ApiClient(
    API_URL, timeout=float(os.getenv("OMNIPLANNER_REQUEST_TIMEOUT", "180"))
)

STATUS_LABELS = {
    "IDLE": "准备就绪",
    "EXECUTING": "正在处理",
    "COMPLETED": "本轮处理结束",
    "SUSPENDED": "等待确认",
    "PARTIAL": "部分完成 / 待补充",
    "FAILED": "执行失败",
    "UNKNOWN": "结果待核对",
    "REJECTED": "已拒绝",
    "SESSION_LIMIT_REACHED": "会话已达上限",
}
OPTION_LABELS = {
    "query_rewrite": (
        "查询改写",
        "复杂检索问题精简后再做 Embedding；短问题不额外改写。",
    ),
    "rag_context_compression": ("检索上下文压缩", "按阈值裁剪并压缩召回片段。"),
    "tool_response_compression": ("工具响应压缩", "保留工具返回中后续推理需要的内容。"),
    "error_message_compression": ("错误信息压缩", "精简工具最终失败的错误信息。"),
    "conversation_history_compression": (
        "对话历史压缩",
        "使用长期记忆摘要和最近对话组装上下文。",
    ),
}
TOOL_LABELS = {
    "query_knowledge_base": "私有知识库",
    "create_calendar": "飞书日历",
    "create_feishu_task": "飞书任务",
    "send_email": "发送邮件 · 需审批",
    "read_email": "读取邮件",
    "search_web": "互联网搜索",
    "search_wikipedia": "Wikipedia",
}


def asset_text(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


@st.cache_data
def font_css() -> str:
    encoded = base64.b64encode(
        (ASSETS / "BarlowCondensed-Bold.ttf").read_bytes()
    ).decode()
    return (
        "@font-face{font-family:MoltenDisplay;src:url(data:font/ttf;base64,"
        + encoded
        + ") format('truetype');font-display:swap}"
    )


HEADER_HTML = asset_text("header.html")
HEADER_CSS = asset_text("header.css")

# Native avatar fallback. The existing v2 motion controller paints the live
# MorphOrb amoeba over this image using one shared WebGL context for all avatars.
AGENT_AVATAR_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
<title>OmniPlanner Morph Orb</title>
<path fill="#d2af00" stroke="#635400" stroke-width=".7"
d="M16 3C20 1 23 6 25 9C30 12 30 17 26 20C25 26 20 30 16 27
C11 30 7 26 7 22C1 20 2 14 5 11C5 6 11 2 16 3Z"/>
<path fill="#f6d400" d="M16 6C22 4 26 12 25 17C23 24 15 27 10 22
C5 17 9 8 16 6Z"/></svg>"""
AGENT_AVATAR_URI = (
    "data:image/svg+xml;base64," + base64.b64encode(AGENT_AVATAR_SVG.encode()).decode()
)


def badge(status: str) -> None:
    st.markdown(
        f'<span class="mi-status" data-state="{escape(status)}">'
        f"{escape(STATUS_LABELS.get(status, status))}</span>",
        unsafe_allow_html=True,
    )


def restore_session(sid: str) -> None:
    old = st.session_state.workspace
    try:
        history = CLIENT.history(sid)
        pending = CLIENT.pending(sid)
    except ApiError as exc:
        old.error = f"会话恢复未完成：{exc}"
        return
    state = Workspace(
        session_id=sid,
        messages=history.messages,
        options=old.options.model_copy(deep=True),
        approvals=pending.tasks,
        memory=pending.memory,
        history_length=len(history.messages),
        status="SUSPENDED" if pending.tasks else "IDLE",
    )
    if (
        sid == old.session_id
        and old.status == "UNKNOWN"
        and len(history.messages) <= old.uncertain_history_length
    ):
        state.status = "UNKNOWN"
        state.uncertain_history_length = old.uncertain_history_length
    if history.messages:
        state.notice = "已恢复历史会话；历史轮次的耗时、Token 与工具轨迹未保存。"
    st.session_state.workspace = state
    st.query_params["session"] = sid


def start_new_session() -> None:
    options = st.session_state.workspace.options.model_copy(deep=True)
    st.session_state.workspace = Workspace(options=options)
    st.query_params["session"] = st.session_state.workspace.session_id


def refresh_connection() -> None:
    try:
        caps = CLIENT.capabilities()
        st.session_state.capabilities = caps
        st.session_state.connected = True
        st.session_state.connection_error = None
        if not st.session_state.options_initialized:
            st.session_state.workspace.options = caps.token_defaults.model_copy(
                deep=True
            )
            st.session_state.options_initialized = True
        st.session_state.sessions = CLIENT.sessions().sessions
    except ApiError as exc:
        st.session_state.connected = False
        st.session_state.connection_error = str(exc)


def initialise() -> None:
    if "workspace" not in st.session_state:
        st.session_state.workspace = Workspace()
        st.session_state.capabilities = Capabilities()
        st.session_state.sessions = []
        st.session_state.connected = False
        st.session_state.connection_error = None
        st.session_state.options_initialized = False
        st.session_state.motion_enabled = True
        st.session_state.draft = ""
        st.session_state.booted = False
    else:
        # A single-file Streamlit app redefines its Pydantic classes on rerun.
        # Rehydrate through wire data instead of mixing prior-run class identities.
        st.session_state.workspace = Workspace.model_validate(
            st.session_state.workspace.model_dump()
        )


def set_draft(text: str) -> None:
    st.session_state.draft = text


def render_sidebar(state: Workspace) -> None:
    with st.sidebar:
        st.markdown("## 你的工作空间")
        st.caption("完整本地版 · 真实后端")
        st.button(
            "新建会话",
            icon=":material/add:",
            width="stretch",
            on_click=start_new_session,
            disabled=state.busy,
        )
        st.caption("当前 Session")
        st.code(state.session_id, language=None, wrap_lines=True)
        if st.button(
            "刷新会话与审批",
            icon=":material/refresh:",
            width="stretch",
            disabled=state.busy,
        ):
            restore_session(state.session_id)
            st.rerun()
        with st.expander("历史会话", icon=":material/history:"):
            if st.button("更新列表", disabled=state.busy):
                refresh_connection()
            sessions = st.session_state.sessions
            if not sessions:
                st.caption("尚无可读取的历史会话。")
            for item in sessions:
                label = item.session_id
                if len(label) > 29:
                    label = label[:12] + "…" + label[-9:]
                if st.button(
                    label,
                    key=f"session_{item.session_id}",
                    width="stretch",
                    help=f"{item.session_id} · {item.message_count} 条消息",
                    disabled=state.busy,
                ):
                    restore_session(item.session_id)
                    st.rerun()
        with st.expander("记忆与迁移", icon=":material/cognition:"):
            if state.memory:
                st.caption(
                    f"对话轮数 {state.memory.current_turns} / "
                    f"{state.memory.max_session_turns}"
                )
                st.caption(
                    "长期摘要："
                    + ("已建立" if state.memory.memory_snapshot_exists else "尚未建立")
                )
            else:
                st.caption("发送请求或刷新会话后显示后端状态。")
            source = st.text_input("源 Session ID", key="migration_source")
            st.caption("将源会话的记忆摘要复制到当前会话；新会话不会自动继承旧记忆。")
            if st.button(
                "迁移到当前会话",
                disabled=state.busy or bool(state.approvals) or not source.strip(),
            ):
                try:
                    result = CLIENT.migrate(
                        MigrationRequest(
                            source_session_id=source.strip(),
                            target_session_id=state.session_id,
                        )
                    )
                    state.notice = result.message
                    if result.status == "COMPLETED":
                        state.memory = CLIENT.pending(state.session_id).memory
                    else:
                        state.error = result.message
                except ApiError as exc:
                    state.error = str(exc)
        st.markdown("---")
        st.markdown("### Token 优化")
        st.caption("按需启用，作用于后续请求")
        for name, (label, help_text) in OPTION_LABELS.items():
            value = st.toggle(
                label,
                value=getattr(state.options, name),
                key=f"option_{name}",
                help=help_text,
                disabled=state.busy,
            )
            setattr(state.options, name, value)
        st.caption(
            "开关仅临时影响后续请求，不写入 .env；"
            "页面重新启动时读取后端默认配置。选中不代表本轮一定触发优化。"
        )
        st.markdown("---")
        st.toggle(
            "流墨动效",
            key="motion_enabled",
            help="鼠标墨迹与状态球；减少动态效果设置会自动生效。",
        )
        st.caption("API 可连接" if st.session_state.connected else "API 未连接")
        if st.button("检查连接", icon=":material/lan:", disabled=state.busy):
            refresh_connection()
            st.rerun()
        st.caption("本地可信单用户环境。Session ID 用于数据分区，不代表身份认证。")


def render_messages(state: Workspace) -> None:
    with st.container(key="molten_messages", border=False):
        if not state.messages:
            st.markdown(
                '<div class="mi-empty"><h2>从一个想法，<br>到一件完成的事。</h2>'
                "<p>检索你的私有知识，安排日程，连接邮箱与飞书。<br>"
                "复合任务由 Agent 编排，邮件发送由你确认。</p></div>",
                unsafe_allow_html=True,
            )
            for key, label, text in [
                ("rag", "查询报销规范", "帮我查询知识库中的报销规范，总结餐补标准。"),
                ("calendar", "安排一场会议", "帮我创建明天下午3点的项目讨论日程。"),
                ("mail", "读取126邮箱", "读取我的126邮箱最新3封邮件。"),
            ]:
                with st.container(key=f"example_{key}"):
                    st.button(
                        label,
                        icon=":material/north_east:",
                        on_click=set_draft,
                        args=(text,),
                        disabled=state.busy,
                    )
        for msg in state.messages:
            with st.chat_message(
                msg.role,
                avatar=":material/person:" if msg.role == "user" else AGENT_AVATAR_URI,
            ):
                st.markdown(msg.content)
                metadata = []
                if msg.elapsed is not None:
                    metadata.append(f"{msg.elapsed:.2f}s")
                if msg.status:
                    metadata.append(STATUS_LABELS.get(msg.status, msg.status))
                if msg.usage:
                    metadata.append(f"{msg.usage.total:,} tokens")
                if metadata:
                    st.caption(" · ".join(metadata))
        if state.busy:
            with st.chat_message("assistant", avatar=AGENT_AVATAR_URI):
                st.markdown(
                    '<div class="mi-wait"><i></i><i></i><i></i>'
                    "<span>Agent 正在处理请求…</span></div>",
                    unsafe_allow_html=True,
                )


def confirm_approval(task_id: str, action: str) -> None:
    state = st.session_state.workspace
    if state.busy:
        return
    state.submitting = True
    state.uncertain_history_length = state.history_length
    began = time.perf_counter()
    try:
        reply = CLIENT.confirm(
            ConfirmRequest(
                task_id=task_id, session_id=state.session_id, user_action=action
            )
        )
        state.apply(reply, time.perf_counter() - began, confirmation=True)
        pending = CLIENT.pending(state.session_id)
        state.approvals = pending.tasks
        state.memory = pending.memory
    except ApiError as exc:
        state.error = str(exc)
        if exc.uncertain or exc.status_code == 409:
            state.status = "UNKNOWN"
        if exc.status_code == 404:
            state.approvals = [a for a in state.approvals if a.task_id != task_id]
            state.status = "UNKNOWN"
            state.notice = "该审批已过期或已处理。请刷新会话核对结果；不会自动重发。"
    finally:
        state.submitting = False


def render_approval(state: Workspace) -> None:
    for approval in state.approvals:
        with st.container(key=f"approval_panel_{approval.task_id}"):
            st.markdown("### 发送前，请你确认")
            st.caption("批准后将真实发送邮件；拒绝会结束本次挂起流程。")
            st.markdown(f"**发件人**　{approval.sender_email or '未返回'}")
            st.markdown(f"**收件人**　{approval.receiver or '未返回'}")
            st.markdown(f"**主题**　{approval.subject or '未返回'}")
            with st.expander("查看邮件正文", expanded=True):
                st.text(approval.content or approval.preview or "后端未提供正文预览。")
            st.caption(f"任务 {approval.task_id}")
            if approval.expires_in is not None:
                st.caption(
                    f"上次查询时剩余有效期约 {max(0, approval.expires_in // 60)} 分钟"
                )
            blocked = state.busy or state.status == "UNKNOWN"
            a, b = st.columns(2)
            a.button(
                "批准发送",
                type="primary",
                width="stretch",
                key=f"approve_{approval.task_id}",
                on_click=confirm_approval,
                args=(approval.task_id, "approved"),
                disabled=blocked,
            )
            b.button(
                "拒绝",
                width="stretch",
                key=f"reject_{approval.task_id}",
                on_click=confirm_approval,
                args=(approval.task_id, "rejected"),
                disabled=blocked,
            )


def render_results(state: Workspace) -> None:
    with st.container(key="results_panel"):
        st.markdown("## 本轮执行")
        badge(state.status)
        if state.approvals:
            render_approval(state)
        if not state.tasks:
            st.caption("工具执行结果将在后端返回后显示。")
        for task in state.tasks:
            title = TOOL_LABELS.get(task.tool_name, task.tool_name)
            st.markdown(
                f'<div class="mi-task"><strong>{escape(title)}</strong>'
                f"<code>{escape(task.tool_name)}</code></div>",
                unsafe_allow_html=True,
            )
            st.caption("执行成功" if task.success else "执行失败")
            with st.expander("查看返回内容", key=f"task_result_{task.task_index}"):
                st.text(task.result)
        st.markdown("---")
        st.markdown("### Token 用量")
        if state.usage:
            cols = st.columns(3)
            for column, label, value in zip(
                cols,
                ["输入", "输出", "总计"],
                [state.usage.input, state.usage.output, state.usage.total],
                strict=True,
            ):
                column.metric(label, f"{value:,}")
            st.caption("来自后端真实 usage；审批恢复的调用用量累加到本轮。")
        else:
            st.caption("尚无本轮可用统计。")
        st.markdown(
            '<p class="mi-footnote">执行记录以工具返回为准。'
            "界面不展示模型内部思维链，也不模拟实时节点进度。</p>",
            unsafe_allow_html=True,
        )


def process_queued() -> None:
    state = st.session_state.workspace
    queued = state.queued
    if not queued:
        return
    state.queued = None
    state.submitting = True
    try:
        with st.spinner("等待完整后端响应…"):
            reply = CLIENT.run(queued.request)
        state.apply(reply, time.perf_counter() - queued.started_at)
        if state.approvals:
            pending = CLIENT.pending(state.session_id)
            state.approvals = pending.tasks
    except ApiError as exc:
        state.status = "UNKNOWN" if exc.uncertain else "FAILED"
        state.error = str(exc)
        state.messages.append(
            Message(
                role="assistant",
                content=str(exc),
                status=state.status,
                elapsed=time.perf_counter() - queued.started_at,
            )
        )
    finally:
        state.submitting = False


def render_details(state: Workspace) -> None:
    with st.container(key="detail_area"):
        execution, memory, diagnostics = st.tabs([
            "执行与架构",
            "Memory 状态",
            "工具与诊断",
        ])
        with execution:
            st.caption("本次执行记录")
            if state.tasks:
                for task in state.tasks:
                    st.markdown(
                        f"{task.task_index + 1}. `{task.tool_name}` · "
                        f"{'成功' if task.success else '失败'}"
                    )
            else:
                st.caption("本轮没有可显示的工具执行记录。")
            with st.expander("系统架构 · 静态说明"):
                st.markdown(
                    "用户请求 → Planner → Agent → 工具 → 结果检查 / Recovery → 回复\n\n"
                    "邮件工具在执行前进入 HITL；确认后从保存的任务索引继续。\n\n"
                    "这是架构说明，不代表本轮已经经过所有节点。"
                )
        with memory:
            if state.memory:
                st.json(state.memory.model_dump())
            else:
                st.caption("当前尚无后端 Memory 状态。")
        with diagnostics:
            st.caption(f"完整 API：{API_URL}")
            if st.session_state.connection_error:
                st.warning(st.session_state.connection_error)
            st.caption("连接状态仅表示 API 可访问；不代表所有外部服务已通过验收。")
            caps = st.session_state.capabilities
            st.caption(f"后端配置模型：{caps.model_name or '未返回'}")
            if caps.tools:
                for name in caps.tools:
                    category = (
                        "第三方"
                        if name in {"search_web", "search_wikipedia"}
                        else "自建"
                    )
                    st.markdown(f"`{name}`　{TOOL_LABELS.get(name, name)} · {category}")
            else:
                st.caption("工具注册表尚未从后端获取。")
            st.caption("配置默认值来源：完整后端 capabilities。凭证不在页面展示。")


if __name__ == "__main__":
    st.set_page_config(
        page_title="OmniPlanner · Full Molten",
        page_icon=":material/asterisk:",
        layout="wide",
    )
    initialise()
    st.html(
        "<style>"
        + font_css()
        + asset_text("style.css")
        + (
            ".mi-wait i{animation:none!important}"
            if not st.session_state.motion_enabled
            else ""
        )
        + "</style>"
    )

    if not st.session_state.booted:
        st.session_state.booted = True
        refresh_connection()
        requested_sid = st.query_params.get("session")
        if requested_sid:
            restore_session(requested_sid)
        else:
            st.query_params["session"] = st.session_state.workspace.session_id

    state = st.session_state.workspace
    render_sidebar(state)
    state = st.session_state.workspace

    if "molten_header_component" not in st.session_state:
        st.session_state.molten_header_component = st.components.v2.component(
            "omniplanner_molten_header",
            html=HEADER_HTML,
            css=font_css() + HEADER_CSS,
            js=asset_text("motion.js"),
        )
    # Mount last below, after the message container exists, for the scroll observer.
    header_slot = st.container()
    if state.error:
        st.error(state.error)
    if state.notice:
        st.caption(state.notice)

    with st.container(key="workspace_main"):
        conversation, results = st.columns([2.7, 1], gap="large")
        with conversation:
            st.markdown("## 对话与行动")
            render_messages(state)
            with (
                st.container(key="composer"),
                st.form("molten_compose", clear_on_submit=True),
            ):
                text_col, send_col = st.columns([8, 1], vertical_alignment="bottom")
                blocked = (
                    state.busy
                    or bool(state.approvals)
                    or state.status in {"UNKNOWN", "SESSION_LIMIT_REACHED"}
                )
                with text_col:
                    instruction = st.text_area(
                        "输入指令",
                        key="draft",
                        height=80,
                        label_visibility="collapsed",
                        placeholder="查规范、安排会议，或把要点发到邮箱…",
                        disabled=blocked,
                    )
                with send_col:
                    submitted = st.form_submit_button(
                        "发送", type="primary", disabled=blocked
                    )
                if submitted and instruction.strip():
                    state.enqueue(instruction)
                    st.rerun()
            st.caption(
                "Ctrl + Enter 发送 · 邮件需人工批准"
                if not blocked
                else "请先处理审批、刷新核对状态，或新建会话。"
            )
        with results:
            render_results(state)

    with header_slot:
        st.session_state.molten_header_component(
            key="molten_header",
            data={
                "status": state.status,
                "motion": st.session_state.motion_enabled,
                "avatar_uri": AGENT_AVATAR_URI,
                "avatar_revision": f"{state.session_id}:{len(state.messages)}",
            },
            height=156,
            width="stretch",
        )
    render_details(state)
    if state.queued:
        process_queued()
        st.rerun()
