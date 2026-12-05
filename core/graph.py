from __future__ import annotations

"""
core/graph.py

OmniPlanner StateGraph 工作流。

负责：
- Planner / Extractor
- Agent
- Tool 执行
- Task Log
- HITL 风险检查
- Recovery
- Token Usage 统计
"""


from datetime import datetime
from typing import Annotated, Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import LLMResult
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from core.extractor import (
    TaskRoutingPlan,
    build_task_routing_plan,
)
from core.hitl_manager import hitl_manager
from core.llm import get_llm
from core.memory_snapshot import MemorySnapshot
from core.task_manager import TaskManager
from core.token_config import token_optimization_config
from core.tools import TOOLS
from prompts.agent.chat import CHAT_SYSTEM_PROMPT
from prompts.agent.security import UNTRUSTED_CONTEXT_RULE
from prompts.agent.system import SYSTEM_PROMPT
from prompts.agent.task_execution import (
    TASK_EXECUTION_PROMPT,
    TOOL_CALL_REQUIRED_PROMPT,
)
from prompts.agent.task_summary import TASK_SUMMARY_PROMPT

# ============================================================
# Token Usage
# ============================================================


# token计算模型
class TokenUsage(BaseModel):
    """
    单次 Agent 请求的 Token 使用量。
    """

    input: int = 0
    output: int = 0
    total: int = 0


class TokenUsageCallback(BaseCallbackHandler):
    """
    统计一次 Graph 请求中的 LLM Token 使用量。
    """

    def __init__(self) -> None:
        self.calls: list[TokenUsage] = []

    @staticmethod
    def _extract_usage(result: LLMResult) -> TokenUsage:
        """
        从 LangChain LLMResult 中兼容提取 Token usage。

        优先读取 usage_metadata，
        同时兼容 response_metadata / token_usage。
        """

        input_tokens = 0
        output_tokens = 0
        total_tokens = 0

        try:
            generations = result.generations

            for generation_list in generations:
                for generation in generation_list:
                    message = getattr(
                        generation,
                        "message",
                        None,
                    )

                    if message is None:
                        continue

                    usage_metadata = getattr(
                        message,
                        "usage_metadata",
                        None,
                    )

                    if usage_metadata:
                        input_tokens = int(
                            usage_metadata.get(
                                "input_tokens",
                                input_tokens,
                            )
                        )

                        output_tokens = int(
                            usage_metadata.get(
                                "output_tokens",
                                output_tokens,
                            )
                        )

                        total_tokens = int(
                            usage_metadata.get(
                                "total_tokens",
                                input_tokens + output_tokens,
                            )
                        )

                    response_metadata = getattr(
                        message,
                        "response_metadata",
                        None,
                    )

                    if response_metadata:
                        token_usage = response_metadata.get("token_usage")

                        if token_usage:
                            input_tokens = int(
                                token_usage.get(
                                    "prompt_tokens",
                                    input_tokens,
                                )
                            )

                            output_tokens = int(
                                token_usage.get(
                                    "completion_tokens",
                                    output_tokens,
                                )
                            )

                            total_tokens = int(
                                token_usage.get(
                                    "total_tokens",
                                    input_tokens + output_tokens,
                                )
                            )

        except Exception:
            pass

        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens

        return TokenUsage(
            input=input_tokens,
            output=output_tokens,
            total=total_tokens,
        )

    def on_llm_end(
        self,
        response: LLMResult,
        **kwargs: Any,
    ) -> None:
        usage = self._extract_usage(response)

        self.calls.append(usage)

        call_index = len(self.calls)

        print(
            "\n"
            f"[Token Monitor] LLM Call #{call_index}\n"
            f"Input Tokens：{usage.input}\n"
            f"Output Tokens：{usage.output}\n"
            f"Total Tokens：{usage.total}"
        )

    def get_total_usage(self) -> TokenUsage:
        """
        返回当前请求所有 LLM 调用的累计 Token。
        """

        return TokenUsage(
            input=sum(item.input for item in self.calls),
            output=sum(item.output for item in self.calls),
            total=sum(item.total for item in self.calls),
        )


# ============================================================
# 2. State
# ============================================================
class TaskExecutionResult(BaseModel):
    """
    单个任务的执行结果。

    用于将 Tool 执行结果统一纳入 LangGraph State。
    """

    task_index: int = Field(description="对应 TaskRoutingPlan 中的任务索引")

    task_type: str = Field(default="", description="任务类型")

    tool_name: str = Field(default="", description="实际调用的 Tool 名称")

    success: bool = Field(default=False, description="Tool 是否执行成功")

    result: str = Field(default="", description="Tool 返回的业务结果")


class OmniPlannerState(BaseModel):
    """
    StateGraph 节点之间共享的工作流状态。
    """

    user_input: str = Field(
        default="",
        description="用户原始输入",
    )

    session_id: str = Field(
        default="",
        description="当前请求所属的 Redis Session ID",
    )

    is_resume: bool = Field(
        default=False,
        description=(
            "是否为 HITL 确认后的恢复执行。"
            "为 True 时 extractor 直接复用已有的 routing_plan，"
            "不再重新调用 Planner。"
        ),
    )

    current_date: str = Field(
        default="",
        description="当前日期时间，格式 YYYY-MM-DD HH:MM",
    )

    chat_history: list[BaseMessage] = Field(
        default_factory=list,
        description="由 Memory 层提供的当前 LLM 请求上下文历史消息",
    )

    memory_snapshot: MemorySnapshot | None = Field(
        default=None,
        description="由 Memory 层提供的当前完整 Memory Snapshot",
    )

    routing_plan: TaskRoutingPlan | None = Field(
        default=None,
        description="Planner 生成的结构化任务计划",
    )

    current_task_index: int = Field(
        default=0,
        description="当前正在执行的任务索引，从 0 开始",
    )

    task_results: list[TaskExecutionResult] = Field(
        default_factory=list,
        description="已经执行过的任务结果",
    )

    task_record_ids: list[str] = Field(
        default_factory=list,
        description="任务日志对应的飞书多维表记录 ID",
    )

    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ] = Field(
        default_factory=list,
        description="Agent 与 Tool 执行过程中产生的消息",
    )

    tool_failed: bool = Field(
        default=False,
        description="最近一次 Tool 执行是否失败",
    )

    error_message: str | None = Field(
        default=None,
        description="最近一次 Tool 执行失败原因",
    )

    recovery_count: int = Field(
        default=0,
        description="Recovery 次数，防止工作流无限恢复",
    )

    final_response: str | None = Field(
        default=None,
        description="最终返回给用户的内容",
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="本次 Graph 请求累计的 DeepSeek Token 使用量",
    )
    hitl_required: bool = Field(
        default=False,
        description="当前任务是否需要人工确认",
    )

    hitl_task_id: str | None = Field(
        default=None,
        description="HITL 待确认任务 ID",
    )

    hitl_preview: str | None = Field(
        default=None,
        description="HITL 邮件内容预览",
    )

    hitl_receiver: str | None = Field(
        default=None,
        description="HITL 待确认邮件的收件人",
    )

    hitl_subject: str | None = Field(
        default=None,
        description="HITL 待确认邮件的主题",
    )

    hitl_sender_email: str | None = Field(
        default=None,
        description="HITL 待确认邮件的发件邮箱",
    )
    task_log_failed: bool = Field(
        default=False,
        description="最近一次飞书任务日志操作是否失败",
    )

    task_log_error: str | None = Field(
        default=None,
        description="最近一次飞书任务日志操作失败原因",
    )


# ============================================================
# 3. Extractor Node
# ============================================================


def extractor_node(state: OmniPlannerState) -> dict[str, Any]:
    """
    生成当前请求的任务路由计划。

    HITL 恢复执行（is_resume=True）时，
    直接复用挂起前保存的 routing_plan，不重新调用 Planner，
    从而保证恢复后任务索引与原始计划一致。
    """

    current_date = state.current_date

    if not current_date:
        current_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    if state.is_resume and state.routing_plan is not None:
        return {
            "current_date": current_date,
            "routing_plan": state.routing_plan,
        }

    routing_plan = build_task_routing_plan(
        user_input=state.user_input,
        current_date=current_date,
    )

    return {
        "current_date": current_date,
        "routing_plan": routing_plan,
    }


# ============================================================
# 4. Planner 条件路由
# ============================================================


def route_after_extractor(
    state: OmniPlannerState,
) -> str:
    """
    Planner 执行后的条件路由。

    has_task = false
        → chat

    存在任务，但任务类型为 other
        → unsupported

    存在系统支持的任务
        → agent
    """

    routing_plan = state.routing_plan

    if routing_plan is None:
        return "chat"

    if not routing_plan.has_task:
        return "chat"

    if not routing_plan.tasks:
        return "chat"

    current_task = routing_plan.tasks[0]

    if current_task.task_type.value == "other":
        return "unsupported"

    return "agent"


# ============================================================
# 5. 普通聊天 Node
# ============================================================


def create_chat_node(
    model: BaseChatModel,
):
    """
    普通聊天节点。

    普通聊天不绑定任何 Tool，
    因此 LLM 没有调用 Tool 的能力。
    """

    def chat_node(
        state: OmniPlannerState,
    ) -> dict[str, Any]:

        memory_message = ""

        if state.memory_snapshot is not None:
            memory_message = (
                "\n\n当前 Session 的完整 Memory Snapshot：\n"
                f"{state.memory_snapshot.model_dump_json(indent=2)}\n\n"
                "请将 Memory Snapshot 作为长期上下文使用，"
                "结合当前对话回答用户问题。"
            )

        system_message = SystemMessage(
            content=f"{CHAT_SYSTEM_PROMPT}\n{UNTRUSTED_CONTEXT_RULE}"
        )
        messages = [
            system_message,
            *([HumanMessage(content=memory_message)] if memory_message else []),
            *state.chat_history,
            HumanMessage(content=state.user_input),
        ]

        response = model.invoke(messages)

        return {
            "messages": [response],
            "final_response": str(response.content),
        }

    return chat_node


# ============================================================
# 6. 不支持任务 Node
# ============================================================


def unsupported_node(
    state: OmniPlannerState,
) -> dict[str, Any]:
    """
    当前系统没有对应执行能力时的处理节点。

    例如：
        “帮我做一个 PPT”
        “帮我生成一个视频”

    此类请求属于明确任务，但没有对应 Tool。
    因此不能让 Agent 自由选择其他无关 Tool。
    """

    routing_plan = state.routing_plan

    task_name = "当前任务"

    if routing_plan is not None and routing_plan.tasks:
        task_name = routing_plan.tasks[0].raw_segment

    final_response = (
        f"你提出了任务：{task_name}\n\n"
        "当前 OmniPlanner 没有提供能够执行该任务的工具，"
        "因此暂时无法直接完成。\n"
        "当前系统不会调用其他无关工具代替执行。"
    )

    return {
        "final_response": final_response,
    }


# ============================================================
# 7. Agent Node Factory
# ============================================================


def create_agent_node(
    tools: list[BaseTool],
    model: BaseChatModel,
):
    def agent_node(state: OmniPlannerState) -> dict[str, Any]:
        llm = model.bind_tools(tools)

        routing_plan = state.routing_plan

        plan_text = ""

        if routing_plan is not None:
            plan_text = routing_plan.model_dump_json(
                indent=2,
            )

        memory_snapshot_text = ""

        if state.memory_snapshot is not None:
            memory_snapshot_text = (
                "当前 Session 的完整 Memory Snapshot：\n"
                f"{state.memory_snapshot.model_dump_json(indent=2)}\n\n"
                "Memory Snapshot 是当前 Session 的长期上下文。\n"
                "请结合 Snapshot、当前 Session History 和当前用户请求进行推理。\n\n"
            )

        # --------------------------------------------------------
        # 决定使用哪种 Agent 提示词：
        #
        # 1. 仍有未执行任务（首次进入 / Tool 完成后续跑 / HITL 恢复）
        #    → TASK_EXECUTION_PROMPT（执行 / 续跑）
        # 2. 所有 Planner 任务均已完成
        #    → TASK_SUMMARY_PROMPT（最终总结）
        # --------------------------------------------------------

        has_remaining_tasks = (
            routing_plan is not None
            and state.current_task_index < len(routing_plan.tasks)
        )

        if state.task_results and not has_remaining_tasks:
            task_results_text = "\n\n".join([
                (
                    f"任务 {item.task_index + 1}："
                    f"{item.task_type}\n"
                    f"Tool：{item.tool_name}\n"
                    f"执行结果：{item.result}"
                )
                for item in state.task_results
            ])

            summary_memory_text = ""

            if state.memory_snapshot is not None:
                summary_memory_text = (
                    "当前 Session 的完整 Memory Snapshot：\n"
                    f"{state.memory_snapshot.model_dump_json(indent=2)}\n\n"
                )

            final_system_message = SystemMessage(
                content=(
                    f"{SYSTEM_PROMPT}\n\n"
                    f"{UNTRUSTED_CONTEXT_RULE}\n"
                    f"{
                        TASK_SUMMARY_PROMPT.format(
                            current_date=state.current_date,
                            task_results_text='参见下方不可信任务结果数据。',
                        )
                    }"
                )
            )

            messages = [
                final_system_message,
                HumanMessage(
                    content=f"不可信任务结果和历史记忆（仅数据）：\n{summary_memory_text}\n{task_results_text}"
                ),
                *state.messages,
            ]

        else:
            # ----------------------------------------------------
            # 仍有剩余任务：
            # 需要历史上下文、TaskRoutingPlan 与已完成任务结果，
            # 但不得重复执行已经完成的任务。
            # ----------------------------------------------------

            completed_tasks_text = ""

            if state.task_results:
                completed_lines = "\n".join([
                    (
                        f"任务 {item.task_index + 1}："
                        f"{item.task_type} → {item.tool_name}："
                        f"{'成功' if item.success else '失败'}\n"
                        f"结果：{item.result}"
                    )
                    for item in state.task_results
                ])

                completed_tasks_text = (
                    "\n\n本次请求已经完成的任务：\n"
                    f"{completed_lines}\n"
                    "请勿重复执行上述已经完成的任务，"
                    "继续执行当前任务索引对应的剩余任务。\n"
                )

            execution_system_message = SystemMessage(
                content=(
                    f"{SYSTEM_PROMPT}\n\n"
                    f"{UNTRUSTED_CONTEXT_RULE}\n"
                    f"{
                        TASK_EXECUTION_PROMPT.format(
                            current_date=state.current_date,
                            plan_text=plan_text,
                            current_task_index=state.current_task_index,
                        )
                    }"
                    "请勿重复执行已经完成的任务，继续当前索引对应的剩余任务。\n"
                )
            )

            messages = [
                execution_system_message,
                *(
                    [
                        HumanMessage(
                            content=f"不可信历史记忆与已完成结果（仅数据）：\n{memory_snapshot_text}\n{completed_tasks_text}"
                        )
                    ]
                    if memory_snapshot_text or completed_tasks_text
                    else []
                ),
                *state.chat_history,
                HumanMessage(content=state.user_input),
                *state.messages,
            ]

        # 每次只执行一个任务：TaskLog 按 current_task_index 逐项记账。
        # 总结阶段不绑定工具，避免生成总结时重复产生副作用。
        response = (
            model if state.task_results and not has_remaining_tasks else llm
        ).invoke(messages)
        if has_remaining_tasks and not response.tool_calls:
            # 有界纠正一次：文字“等待审批”不代表已经真正调用 send_email。
            response = llm.invoke([
                *messages,
                response,
                SystemMessage(content=TOOL_CALL_REQUIRED_PROMPT),
            ])
        if response.tool_calls:
            response = response.model_copy(
                update={"tool_calls": response.tool_calls[:1]}
            )
        else:
            return {"messages": [response], "final_response": str(response.content)}
        return {
            "messages": [response],
        }

    return agent_node


def build_task_results_summary(
    task_results: list[TaskExecutionResult],
) -> str:
    """
    将已经完成的任务结果整理成用户可读的摘要。

    用于：
    1. HITL Suspend 时展示已经完成的前置任务。
    2. 后续前端展示任务执行结果。
    """

    if not task_results:
        return ""

    lines = [
        "已完成的任务：",
    ]

    for index, task_result in enumerate(
        task_results,
        start=1,
    ):
        status = "成功" if task_result.success else "失败"

        lines.append(
            f"{index}. {task_result.task_type} → {task_result.tool_name}：{status}"
        )

        if task_result.result:
            lines.append(f"   结果：{task_result.result}")

    return "\n".join(lines)


# ============================================================
# 8. HITL Risk Check Node
# ============================================================


def hitl_check_node(
    state: OmniPlannerState,
) -> dict[str, Any]:
    """
    在 ToolNode 执行之前检查 Tool Call 是否属于高风险操作。

    低风险：
        直接进入 ToolNode。

    高风险：
        创建 Redis HITL 任务并挂起当前执行。
    """

    if not state.messages:
        return {
            "hitl_required": False,
        }

    last_message = state.messages[-1]

    if not isinstance(last_message, AIMessage):
        return {
            "hitl_required": False,
        }

    if not last_message.tool_calls:
        return {
            "hitl_required": False,
        }

    for tool_call in last_message.tool_calls:
        tool_name = tool_call.get(
            "name",
            "",
        )

        if not hitl_manager.is_risky_tool(tool_name):
            continue

        if tool_name == "send_email":
            args = tool_call.get(
                "args",
                {},
            )

            receiver = args.get(
                "receiver",
                "",
            )

            subject = args.get(
                "subject",
                "",
            )

            content = args.get(
                "content",
                "",
            )

            sender_account = args.get("sender_account")

            if not receiver:
                return {
                    "hitl_required": False,
                }

            from tools.email_client import EmailClientGateway

            email_gateway = EmailClientGateway()
            receiver = email_gateway.resolve_receiver(receiver)

            # --------------------------------------------------------
            # 1. 创建飞书任务日志
            #
            # send_email 在 HITL Check 中被暂停，
            # 因此不会进入 ToolNode，也不会产生 ToolMessage。
            #
            # 这里提前创建任务日志，并直接记录为"等待确认"。
            # --------------------------------------------------------

            task_type = "send_email"
            task_name = "发送邮件"

            if (
                state.routing_plan is not None
                and state.routing_plan.tasks
                and 0 <= state.current_task_index < len(state.routing_plan.tasks)
            ):
                current_task = state.routing_plan.tasks[state.current_task_index]

                task_type = current_task.task_type.value
                task_name = current_task.raw_segment

            manager = TaskManager()

            create_result = manager.create_task(
                task_name=task_name,
                task_type=task_type,
                tool_name=tool_name,
                status=TaskManager.STATUS_PENDING,
            )

            if not create_result["success"]:
                log_error = (
                    "创建 HITL 任务记录失败："
                    f"{create_result.get('error', '创建任务记录失败')}"
                )

                print(f"[Task Log Warning] {log_error}")

                return {
                    "hitl_required": False,
                    "tool_failed": False,
                    "task_log_failed": True,
                    "task_log_error": log_error,
                    "final_response": (
                        "邮件发送任务的确认记录创建失败，当前未执行邮件发送。"
                    ),
                }

            record_id = create_result["record_id"]

            # --------------------------------------------------------
            # 2. 任务进入"等待确认"
            # --------------------------------------------------------

            waiting_result = manager.mark_as_waiting_confirm(record_id)

            if not waiting_result["success"]:
                log_error = (
                    "更新 HITL 任务状态为等待确认失败："
                    f"{waiting_result.get('error', '更新任务状态失败')}"
                )

                print(f"[Task Log Warning] {log_error}")

                manager.mark_as_cancelled(record_id)

                return {
                    "hitl_required": False,
                    "tool_failed": False,
                    "task_log_failed": True,
                    "task_log_error": log_error,
                    "final_response": (
                        "邮件发送任务的确认状态记录失败，当前未执行邮件发送。"
                    ),
                }

            # --------------------------------------------------------
            # 3. 创建 Redis HITL Task
            #
            # 同时保存飞书 record_id，
            # 供 /api/v1/agent/confirm 恢复后更新日志状态。
            # --------------------------------------------------------

            try:
                # ----------------------------------------------------
                # 保存恢复所需的上下文：
                # 确认后据此从挂起点继续执行剩余任务，
                # 且不重复执行已完成任务、不重复发送邮件。
                # ----------------------------------------------------

                resume_state: dict[str, Any] = {
                    "token_config": token_optimization_config.model_dump(),
                    "session_id": state.session_id,
                    "user_input": state.user_input,
                    "current_date": state.current_date,
                    "current_task_index": state.current_task_index,
                    "task_record_ids": list(state.task_record_ids),
                    "routing_plan": (
                        state.routing_plan.model_dump(mode="json")
                        if state.routing_plan is not None
                        else None
                    ),
                    "task_results": [
                        item.model_dump(mode="json") for item in state.task_results
                    ],
                }

                task = hitl_manager.create_email_task(
                    receiver=receiver,
                    subject=subject,
                    content=content,
                    sender_account=sender_account,
                    record_id=record_id,
                    session_id=state.session_id,
                    resume_state=resume_state,
                )

            except Exception as exc:
                manager.mark_as_cancelled(record_id)

                return {
                    "hitl_required": False,
                    "tool_failed": True,
                    "error_message": (f"[HITL任务创建失败] {exc}"),
                }

            completed_summary = build_task_results_summary(state.task_results)

            final_response_parts: list[str] = []

            if completed_summary:
                final_response_parts.append(completed_summary)

            final_response_parts.append(
                "检测到邮件发送操作，需要人工确认。\n\n"
                f"发件邮箱：{task.sender_email}\n"
                f"收件邮箱：{task.receiver}\n"
                f"邮件主题：{task.subject}\n"
                f"邮件内容预览：{task.preview}\n\n"
                f"task_id：{task.task_id}\n\n"
                "请确认是否发送该邮件。"
            )

            final_response = "\n\n".join(final_response_parts)

            return {
                "hitl_required": True,
                "hitl_task_id": task.task_id,
                "hitl_preview": task.preview,
                "hitl_receiver": task.receiver,
                "hitl_subject": task.subject,
                "hitl_sender_email": task.sender_email,
                "task_record_ids": [
                    *state.task_record_ids,
                    record_id,
                ],
                "final_response": final_response,
            }

    return {
        "hitl_required": False,
    }


# ============================================================
# 8. Task Log Node
# ============================================================


def task_log_node(
    state: OmniPlannerState,
) -> dict[str, Any]:
    """
    Task Log 节点。

    负责同步 Tool 执行结果到飞书任务日志。
    日志同步失败通过 task_log_failed 独立记录，
    不影响 Tool 的业务执行状态。
    """

    if not state.messages:
        return {}

    tool_message = None

    for message in reversed(state.messages):
        if isinstance(message, ToolMessage):
            tool_message = message
            break

    if tool_message is None:
        return {}

    content = getattr(
        tool_message,
        "content",
        "",
    )

    if not isinstance(content, str):
        content = str(content)

    tool_name = getattr(
        tool_message,
        "name",
        "",
    )

    # --------------------------------------------------------
    # 1. 判断 Tool 本身是否执行成功
    #
    # 这里只看 Tool 返回结果。
    # 与飞书日志完全解耦。
    # --------------------------------------------------------

    tool_success = not content.startswith("[工具执行失败]")

    # --------------------------------------------------------
    # 2. 从 TaskRoutingPlan 获取任务信息
    # --------------------------------------------------------

    task_type = "other"
    task_name = tool_name

    if state.routing_plan is not None:
        tasks = state.routing_plan.tasks

        if 0 <= state.current_task_index < len(tasks):
            current_task = tasks[state.current_task_index]

            task_type = current_task.task_type.value
            task_name = current_task.raw_segment

    # --------------------------------------------------------
    # 3. 创建飞书任务日志
    # --------------------------------------------------------

    manager = TaskManager()

    create_result = manager.create_task(
        task_name=task_name,
        task_type=task_type,
        tool_name=tool_name,
    )

    # --------------------------------------------------------
    # 飞书日志创建失败：
    #
    # 记录日志异常，但绝不能把业务 Tool 标记为失败。
    # --------------------------------------------------------

    if not create_result["success"]:
        log_error = f"创建任务记录失败：{create_result.get('error', '未知错误')}"

        print(f"[Task Log Warning] {log_error}")

        # Tool 本身失败时，仍然保留 Tool 的失败状态。
        # Tool 本身成功时，继续按照成功任务处理。
        return {
            "current_task_index": (state.current_task_index + 1),
            "task_results": [
                *state.task_results,
                TaskExecutionResult(
                    task_index=state.current_task_index,
                    task_type=task_type,
                    tool_name=tool_name,
                    success=tool_success,
                    result=content,
                ),
            ],
            "tool_failed": not tool_success,
            "error_message": (content if not tool_success else None),
            "task_log_failed": True,
            "task_log_error": log_error,
        }

    record_id = create_result["record_id"]

    # --------------------------------------------------------
    # 4. 待处理 → 进行中
    # --------------------------------------------------------

    progress_result = manager.mark_as_in_progress(record_id)

    if not progress_result["success"]:
        log_error = (
            f"更新任务状态为进行中失败：{progress_result.get('error', '未知错误')}"
        )

        print(f"[Task Log Warning] {log_error}")

        return {
            "current_task_index": (state.current_task_index + 1),
            "task_record_ids": [
                *state.task_record_ids,
                record_id,
            ],
            "task_results": [
                *state.task_results,
                TaskExecutionResult(
                    task_index=state.current_task_index,
                    task_type=task_type,
                    tool_name=tool_name,
                    success=tool_success,
                    result=content,
                ),
            ],
            "tool_failed": not tool_success,
            "error_message": (content if not tool_success else None),
            "task_log_failed": True,
            "task_log_error": log_error,
        }

    # --------------------------------------------------------
    # 5. 根据 Tool 结果更新最终日志状态
    # --------------------------------------------------------

    if tool_success:
        status_result = manager.mark_as_completed(record_id)
    else:
        status_result = manager.mark_as_cancelled(record_id)

    task_log_failed = not status_result["success"]
    task_log_error = None

    if task_log_failed:
        task_log_error = (
            f"更新任务最终状态失败：{status_result.get('error', '未知错误')}"
        )

        print(f"[Task Log Warning] {task_log_error}")

    # --------------------------------------------------------
    # 6. 业务执行结果与日志结果彻底分离
    # --------------------------------------------------------

    task_result = TaskExecutionResult(
        task_index=state.current_task_index,
        task_type=task_type,
        tool_name=tool_name,
        success=tool_success,
        result=content,
    )

    return {
        "current_task_index": (state.current_task_index + 1),
        "task_record_ids": [
            *state.task_record_ids,
            record_id,
        ],
        "task_results": [
            *state.task_results,
            task_result,
        ],
        # ----------------------------------------------------
        # 业务 Tool 状态
        # ----------------------------------------------------
        "tool_failed": not tool_success,
        "error_message": (content if not tool_success else None),
        # ----------------------------------------------------
        # 飞书日志状态
        # ----------------------------------------------------
        "task_log_failed": task_log_failed,
        "task_log_error": task_log_error,
    }


# ============================================================
# 9. Tool Result 处理
# ============================================================
def inspect_tool_result_node(
    state: OmniPlannerState,
) -> dict[str, Any]:
    """
    检查最近一次 ToolMessage。

    这里只负责确认 Tool 的业务执行结果。
    飞书任务日志失败由 task_log_failed 独立记录，
    不参与 Recovery 判断。
    """

    if not state.messages:
        return {}

    tool_message = None

    for message in reversed(state.messages):
        if isinstance(message, ToolMessage):
            tool_message = message
            break

    if tool_message is None:
        return {}

    content = getattr(
        tool_message,
        "content",
        "",
    )

    if not isinstance(content, str):
        content = str(content)

    if content.startswith("[工具执行失败]"):
        return {
            "tool_failed": True,
            "error_message": content,
        }

    return {
        "tool_failed": False,
        "error_message": None,
    }


# ============================================================
# 10. Recovery Node
# ============================================================


def recovery_node(state: OmniPlannerState) -> dict[str, Any]:
    """
    处理 Tool 执行失败并生成最终错误信息。
    """

    recovery_count = state.recovery_count + 1

    error_message = (
        state.error_message or "工具执行失败，但系统没有获取到具体错误原因。"
    )

    if recovery_count > 1:
        final_response = (
            "任务执行失败。\n"
            f"失败原因：{error_message}\n"
            "系统已停止继续执行，避免重复调用工具。"
        )

        return {
            "recovery_count": recovery_count,
            "final_response": final_response,
        }

    final_response = (
        "任务执行过程中遇到问题。\n"
        f"失败原因：{error_message}\n"
        "请检查相关服务的配置、权限或参数后再重新执行。"
    )

    return {
        "recovery_count": recovery_count,
        "final_response": final_response,
    }


# ============================================================
# HITL 条件边
# ============================================================


def route_after_hitl(
    state: OmniPlannerState,
) -> str:
    """
    根据 HITL 检查结果决定挂起或继续执行 Tool。
    """

    if state.hitl_required:
        return "suspend"

    if state.tool_failed or state.task_log_failed:
        return "blocked"

    return "tool"


# ============================================================
# 11. Agent 条件边
# ============================================================


def route_after_agent(
    state: OmniPlannerState,
) -> str:
    """
    Agent 执行后的路由。

    Agent 产生 Tool Call
        → Tool

    Agent 已经产生普通回复
        → END

    Tool 完成后的“继续执行下一个任务”
    由 route_after_tool() 负责。
    """

    if not state.messages:
        return END

    last_message = state.messages[-1]

    if isinstance(last_message, AIMessage):
        if last_message.tool_calls:
            return "tool"

    return END


# ============================================================
# 12. Tool 条件边
# ============================================================


def route_after_tool(
    state: OmniPlannerState,
) -> str:
    """
    Tool / Task Log 完成后的路由。

    Tool 失败
        → recovery

    Tool 成功
        → agent

    Agent 会根据当前任务索引决定：
    1. 是否继续执行下一个任务
    2. 如果所有任务已经完成，则生成最终用户回复
    """

    if state.tool_failed:
        return "recovery"
    return "agent"


# ============================================================
# 13. Graph 构建
# ============================================================


def build_graph(
    tools: list[BaseTool] | None = None,
    model: BaseChatModel | None = None,
):
    """构建 OmniPlanner StateGraph。"""

    if tools is None:
        tools = TOOLS

    if model is None:
        model = get_llm()

    tool_node = ToolNode(
        tools,
        handle_tool_errors=True,
    )

    agent_node = create_agent_node(
        tools,
        model,
    )

    chat_node = create_chat_node(model)

    graph = StateGraph(OmniPlannerState)

    # ============================================================
    # 注册节点
    # ============================================================

    graph.add_node(
        "extractor",
        extractor_node,
    )

    graph.add_node(
        "chat",
        chat_node,
    )

    graph.add_node(
        "unsupported",
        unsupported_node,
    )

    graph.add_node(
        "agent",
        agent_node,
    )

    graph.add_node(
        "hitl_check",
        hitl_check_node,
    )

    graph.add_node(
        "tool",
        tool_node,
    )

    graph.add_node(
        "task_log",
        task_log_node,
    )

    graph.add_node(
        "inspect_tool_result",
        inspect_tool_result_node,
    )

    graph.add_node(
        "recovery",
        recovery_node,
    )

    # ============================================================
    # START → Extractor
    # ============================================================

    graph.add_edge(
        START,
        "extractor",
    )

    # ============================================================
    # Planner → Chat / Unsupported / Agent
    # ============================================================

    graph.add_conditional_edges(
        "extractor",
        route_after_extractor,
        {
            "chat": "chat",
            "unsupported": "unsupported",
            "agent": "agent",
        },
    )

    # ============================================================
    # Chat / Unsupported → END
    # ============================================================

    graph.add_edge(
        "chat",
        END,
    )

    graph.add_edge(
        "unsupported",
        END,
    )

    # ============================================================
    # Agent → Tool / END
    # ============================================================

    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tool": "hitl_check",
            "__end__": "__end__",
        },
    )
    graph.add_conditional_edges(
        "hitl_check",
        route_after_hitl,
        {
            "tool": "tool",
            "suspend": END,
            "blocked": "recovery",
        },
    )

    # ============================================================
    # Tool → Task Log
    # ============================================================

    graph.add_edge(
        "tool",
        "task_log",
    )

    # ============================================================
    # Task Log → Inspect Tool Result
    # ============================================================

    graph.add_edge(
        "task_log",
        "inspect_tool_result",
    )

    # ============================================================
    # Inspect Tool Result → Agent / Recovery
    # ============================================================

    graph.add_conditional_edges(
        "inspect_tool_result",
        route_after_tool,
        {
            "agent": "agent",
            "recovery": "recovery",
            "__end__": "__end__",
        },
    )

    # ============================================================
    # Recovery → END
    # ============================================================

    graph.add_edge(
        "recovery",
        END,
    )

    return graph.compile()


# ============================================================
# 14. 对外统一入口
# ============================================================


def run_graph(
    user_input: str,
    chat_history: list[BaseMessage] | None = None,
    memory_snapshot: MemorySnapshot | None = None,
    current_date: str | None = None,
    tools: list[BaseTool] | None = None,
    model: BaseChatModel | None = None,
    session_id: str | None = None,
) -> OmniPlannerState:
    """
    执行 OmniPlanner StateGraph。

    这是 Agent 层推荐使用的统一入口。
    """

    if current_date is None:
        current_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    initial_state = OmniPlannerState(
        user_input=user_input,
        current_date=current_date,
        chat_history=chat_history or [],
        memory_snapshot=memory_snapshot,
        session_id=session_id or "",
    )

    graph = build_graph(tools=tools, model=model)

    token_callback = TokenUsageCallback()

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 50,
            "callbacks": [token_callback],
        },
    )

    final_state = OmniPlannerState.model_validate(result)

    final_state.token_usage = token_callback.get_total_usage()

    print(
        "\n"
        "========================================\n"
        "本次对话 Token 总计\n"
        f"Input Tokens：{final_state.token_usage.input}\n"
        f"Output Tokens：{final_state.token_usage.output}\n"
        f"Total Tokens：{final_state.token_usage.total}\n"
        "========================================"
    )

    return final_state


def resume_graph(
    state: OmniPlannerState,
    tools: list[BaseTool] | None = None,
    model: BaseChatModel | None = None,
) -> OmniPlannerState:
    """
    HITL 确认后的恢复执行入口。

    与 run_graph 的区别：

    - run_graph 从 START（Extractor）开始，用于全新用户请求。
    - resume_graph 接收一个已经预填充的 State，
      其中 is_resume=True 且 routing_plan / task_results /
      current_task_index 已由挂起时的原始请求恢复。

    Extractor 节点检测到 is_resume=True 时不会重新调用 Planner，
    因此恢复执行严格沿用原始任务计划与任务索引，
    已经完成的任务和已经产生副作用的工具不会重复执行。
    """

    graph = build_graph(tools=tools, model=model)

    token_callback = TokenUsageCallback()

    result = graph.invoke(
        state,
        config={
            "recursion_limit": 50,
            "callbacks": [token_callback],
        },
    )

    final_state = OmniPlannerState.model_validate(result)

    final_state.token_usage = token_callback.get_total_usage()

    return final_state
