"""
core/tools.py

OmniPlanner Tool Layer

职责：
1. 管理底层 Tool Client 实例
2. 定义 LangChain @tool
3. 统一处理 Tool Response Compression
4. 维护统一 Tool Registry（TOOLS）

设计原则：
- Tool 实现与 Agent 编排解耦
- Agent / Graph 不再自行维护 Tool 列表
- 所有 Tool 统一从本模块暴露
- 后续新增 Tool 时，主要修改本模块
"""

from __future__ import annotations

import os
from typing import Any  # 确保 Optional 在列表中

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from core.token_config import token_optimization_config
from prompts.tools.response_compression import COMPRESS_TOOL_LONG_TEXT_PROMPT
from tools.email_client import EmailClientGateway
from tools.feishu_client import FeishuClient
from tools.rag_tool import query_knowledge_base
from tools.third_party_tools import get_third_party_tools
from utils.token_counter import count_tokens

# 长文本工具返回触发压缩的 Token 阈值
MAX_TOOL_RESPONSE_TOKENS = int(os.getenv("MAX_TOOL_RESPONSE_TOKENS", "500"))

# ============================================================
# 1. 底层客户端单例
# ============================================================

# 不要在每个 Tool 内部重复创建 Client。
# Feishu / Email Client 可能涉及认证、配置检查等初始化操作。
_feishu_client = FeishuClient()
_email_gateway = EmailClientGateway()


# ============================================================
# 2. Tool Response Compression
# ============================================================


def _compress_long_text(text: str) -> str:
    """
    使用 DeepSeek 将长文本工具返回压缩为 200 字以内的要点。

    复用 core.llm.get_llm() 统一 LLM 入口。
    失败时抛出异常，由调用方决定是否回退到原始文本。
    """

    from core.llm import get_llm

    llm = get_llm()

    prompt = COMPRESS_TOOL_LONG_TEXT_PROMPT.format(text=text)

    response = llm.invoke(prompt)

    content = getattr(response, "content", None)

    if not content:
        raise RuntimeError("DeepSeek 摘要压缩未返回有效内容。")

    return str(content).strip()


def _compress_tool_response(result: Any) -> str:
    """
    统一压缩 Tool 返回结果。

    目标：
    只保留 Agent 后续推理真正需要的信息，
    避免完整 API Response 进入上下文。

    统一失败格式：
        [工具执行失败] 原因：xxx

    对常规结构化 Tool：
        保留 success / message / record_id / event_id

    对邮件读取：
        保留 data 中的邮件内容，
        因为这些内容本身就是 Agent 后续回答用户问题所必需的信息。
    """

    if not isinstance(result, dict):
        return str(result)

    success = result.get("success", False)

    # --------------------------------------------------------
    # Tool 失败
    # --------------------------------------------------------

    if not success:
        return f"[工具执行失败] {result.get('error', '未知错误')}"

    # --------------------------------------------------------
    # 基础成功结果
    # --------------------------------------------------------

    compressed: dict[str, Any] = {
        "success": True,
    }

    if result.get("message"):
        compressed["message"] = result["message"]

    # --------------------------------------------------------
    # Tool Data
    # --------------------------------------------------------

    data = result.get("data")

    # --------------------------------------------------------
    # 常规结构化 Tool
    # --------------------------------------------------------

    if isinstance(data, dict):
        if data.get("record_id"):
            compressed["record_id"] = data["record_id"]

        if data.get("event_id"):
            compressed["event_id"] = data["event_id"]

        record = data.get("record")

        if isinstance(record, dict):
            if record.get("record_id"):
                compressed["record_id"] = record["record_id"]

        event = data.get("event")

        if isinstance(event, dict):
            if event.get("event_id"):
                compressed["event_id"] = event["event_id"]

    # --------------------------------------------------------
    # Email read Tool
    #
    # read_email() 的 data 是 list[dict]。
    # 邮件正文是 Agent 回答用户问题所必须的信息，
    # 因此不能像普通 API data 一样直接丢弃。
    # --------------------------------------------------------

    elif isinstance(data, list):
        compressed_data = []
        for item in data:
            if not isinstance(item, dict):
                compressed_data.append(item)
                continue
            content = item.get("content", "")
            if (
                isinstance(content, str)
                and count_tokens(content) > MAX_TOOL_RESPONSE_TOKENS
            ):
                try:
                    compressed_content = _compress_long_text(content)
                    new_item = {
                        **item,
                        "content": compressed_content,
                        "compressed": True,
                    }
                    compressed_data.append(new_item)
                except Exception:
                    compressed_data.append(item)
            else:
                compressed_data.append(item)
        compressed["data"] = compressed_data

    # --------------------------------------------------------
    # 邮件读取过程中可能存在部分账户失败。
    #
    # 例如：
    # QQ 成功，126 认证失败。
    #
    # 此时整个 Tool 可能仍然 success=True，
    # 但 errors 对 Agent 仍然有价值。
    # --------------------------------------------------------

    errors = result.get("errors")

    if errors:
        compressed["errors"] = errors

    return str(compressed)


def _format_tool_result(result: Any) -> str:
    """
    根据 Token Optimization 配置统一格式化 Tool 返回结果。

    tool_response_compression=False：
        尽量保留原始业务结果。

    tool_response_compression=True：
        使用 Compressor。
    """

    if not token_optimization_config.tool_response_compression:
        if not isinstance(result, dict):
            return str(result)

        if result.get("success"):
            return (
                f"[工具执行成功] "
                f"{result.get('message', '')}\n"
                f"数据：{result.get('data', '')}"
            )

        return f"[工具执行失败] 原因：{result.get('error', '未知错误')}"

    return _compress_tool_response(result)


# ============================================================
# 3. Feishu Tool
# ============================================================


@tool
def create_feishu_task(
    title: str,
    task_type: str = "other",
    status: str = "待处理",
) -> str:
    """
    创建飞书任务。

    使用场景：
    当用户希望创建任务、添加任务或记录提醒时调用。

    Args:
        title:
            任务名称。

        task_type:
            任务类型。

        status:
            初始任务状态。

    Returns:
        飞书任务业务执行结果。
    """

    # 保留当前项目原有行为。
    # 当前 create_feishu_task 本身只是生成任务准备信息，
    # 实际任务生命周期由 TaskManager / Graph 负责。
    return (
        f"[工具执行成功] 已准备创建任务：{title}\n任务类型：{task_type}\n状态：{status}"
    )


@tool
def create_calendar(
    summary: str,
    start_time: str,
    end_time: str,
) -> str:
    """
    创建飞书日历事件。

    使用场景：
    当用户希望创建日历事件、安排会议或创建提醒时调用。

    Args:
        summary:
            日程标题。

        start_time:
            开始时间，格式 YYYY-MM-DD HH:MM。

        end_time:
            结束时间，格式 YYYY-MM-DD HH:MM。

    Returns:
        飞书日历创建结果。
    """

    result = _feishu_client.create_calendar_event(
        summary=summary,
        start_time=start_time,
        end_time=end_time,
    )

    return _format_tool_result(result)


# ============================================================
# 4. Email Tools
# ============================================================


class SendEmailToolArgs(BaseModel):
    """Only draft data is model-controlled; approval is server-owned."""

    model_config = ConfigDict(extra="forbid")
    receiver: str = Field(description="收件邮箱或默认邮箱别名")
    subject: str = Field(description="邮件主题")
    content: str = Field(description="邮件完整正文")
    sender_account: str | None = None
    attachment_path: str | None = None
    is_html: bool = False


@tool(args_schema=SendEmailToolArgs)
def send_email(
    receiver: str,
    subject: str,
    content: str,
    sender_account: str | None = None,
    attachment_path: str | None = None,
    is_html: bool = False,
) -> dict:
    """
    通过邮件网关发送通知邮件。

    涉及外部邮件发送时，必须经过 HITL 人工确认。

    收件人可以使用：
    - 具体邮箱地址，例如 xxx@example.com
    - “默认邮箱”或“我的默认邮箱”，表示使用系统配置的默认邮箱地址。

    Args:
        receiver:
            收件人邮箱地址。
            如果用户说“默认邮箱”或“我的默认邮箱”，
            使用系统 DEFAULT_EMAIL_ACCOUNT 对应的实际邮箱地址。

        subject:
            邮件主题。

        content:
            邮件正文。

        sender_account:
            可选发送账户。
            留空时使用系统默认邮箱账户。

    """
    # ========================================================
    # 默认邮箱解析
    #
    # 统一由 EmailClientGateway.resolve_receiver() 负责，
    # 不再在本模块重复维护 default_email_aliases。
    # ========================================================
    receiver = _email_gateway.resolve_receiver(receiver)

    # This Tool only drafts. Only the trusted confirmation endpoint may send.
    from core.hitl_manager import hitl_manager

    task = hitl_manager.create_email_task(
        receiver=receiver,
        subject=subject,
        content=content,
        sender_account=sender_account,
    )

    return {
        "success": False,
        "status": "SUSPENDED",
        "task_id": task.task_id,
        "sender_email": task.sender_email,
        "receiver": task.receiver,
        "subject": task.subject,
        "preview": task.preview,
        "message": "邮件发送需要人工确认",
    }


@tool
def read_email(
    account: str = "",
    sender_keyword: str = "",
    max_results: int = 3,
) -> str:
    """
    读取指定邮箱或默认邮箱中的最新邮件。

    使用场景：
    当用户要求查看、读取、查询、检查或搜索自己的邮件时调用。

    邮箱账户支持：
    - qq
    - 126
    - 163
    - 留空：使用系统默认邮箱

    可以根据发件人或邮件主题关键词过滤邮件。

    Args:
        account:
            可选邮箱服务商。
            支持 qq、126、163。
            留空表示使用 DEFAULT_EMAIL_ACCOUNT 配置的默认邮箱。

        sender_keyword:
            可选关键词。
            会匹配发件人和邮件主题。
            留空表示读取最新邮件。

        max_results:
            最多返回的邮件数量，默认 3 封。

    Returns:
        邮件读取结果，包括邮箱、发件人、主题和正文摘要。
    """

    account = account.strip().lower()

    if account:
        if account not in {"qq", "126", "163"}:
            return _format_tool_result({
                "success": False,
                "error": (f"不支持的邮箱账户 [{account}]，仅支持 qq、126、163"),
            })

        target_accounts = [account]
    else:
        target_accounts = [_email_gateway.default_account]

    result = _email_gateway.read_email(
        target_accounts=target_accounts,
        sender_keyword=sender_keyword or None,
        max_results=max_results,
    )

    return _format_tool_result(result)


# ============================================================
# 5. RAG Tool
# ============================================================

# query_knowledge_base 已经在 tools/rag_tool.py 中使用 @tool 定义，
# 因此这里直接导入，不重复定义。
#
# 这样 RAG 的具体实现仍然由 tools/rag_tool.py 负责，
# core/tools.py 只负责将它纳入统一 Tool Registry。


# ============================================================
# 6. Tool Registry
# ============================================================

TOOLS: list[BaseTool] = [
    create_feishu_task,
    create_calendar,
    send_email,
    read_email,
    query_knowledge_base,
    *get_third_party_tools(),
]
