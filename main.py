import logging
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from core.agent import run_agent
from core.extractor import TaskRoutingPlan
from core.graph import (
    OmniPlannerState,
    TaskExecutionResult,
    TokenUsage,
    TokenUsageCallback,
    resume_graph,
)
from core.hitl_manager import HITLTask, hitl_manager
from core.memory import (
    get_chat_history,
    get_chat_history_for_llm,
    get_memory_snapshot,
    get_redis_url,
    get_session_memory_status,
    is_session_limit_reached,
    migrate_memory,
    update_memory_snapshot,
)
from core.task_manager import TaskManager
from core.token_config import TokenOptimizationConfig, override_token_config
from tools.email_client import EmailClientGateway

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("omniplanner")


app = FastAPI(
    title="OmniPlanner Backend",
    description="个人多源日程、知识库与任务流自动化 Agent",
    version="0.1.0-day17.6",
)


# ============================================================
# Request Models
# ============================================================


class AgentRunRequest(BaseModel):
    """
    Agent 请求模型。
    """

    session_id: str = Field(
        ...,
        min_length=1,
        description="Redis 会话 ID",
    )

    instruction: str = Field(
        ...,
        min_length=1,
        description="用户的自然语言指令",
    )

    token_config: dict[str, bool] | None = Field(
        default=None,
        description=(
            "按请求临时覆盖的 Token Optimization 配置。"
            "键为字段名（query_rewrite / rag_context_compression / "
            "tool_response_compression / error_message_compression / "
            "conversation_history_compression），值为布尔值。"
            "不修改 .env，仅在本次请求中生效。"
        ),
    )


class HITLConfirmRequest(BaseModel):
    """
    HITL 用户确认请求。
    """

    task_id: str = Field(
        ...,
        min_length=1,
        description="HITL 任务 ID",
    )

    user_action: Literal[
        "approved",
        "rejected",
    ] = Field(
        ...,
        description="用户确认动作",
    )
    session_id: str | None = None


class SessionMigrationRequest(BaseModel):
    """
    Session Memory Migration 请求。
    """

    source_session_id: str = Field(
        ...,
        min_length=1,
        description="源 Session ID",
    )

    target_session_id: str = Field(
        ...,
        min_length=1,
        description="目标 Session ID",
    )


# ============================================================
# Response Models
# ============================================================


class TokenUsageResponse(BaseModel):
    """
    Token Usage 响应模型。
    """

    input: int
    output: int
    total: int


class SessionMemoryStatusResponse(BaseModel):
    """
    当前 Session Memory 状态。

    供前端判断当前会话状态。
    """

    long_term_memory_enabled: bool = Field(
        description="是否启用 Session Full History Memory",
    )

    current_turns: int = Field(
        description="当前 Session 已完成的对话轮数",
    )

    max_session_turns: int = Field(
        description="当前 Session 最大允许对话轮数",
    )

    session_limit_reached: bool = Field(
        description="Session 是否已经达到最大对话轮数",
    )

    memory_snapshot_exists: bool = Field(
        description="当前 Session 是否存在 Memory Snapshot",
    )


class TaskResultResponse(BaseModel):
    """
    单个任务的执行结果，用于前端 Agent Control Flow 展示。
    """

    task_index: int
    task_type: str
    tool_name: str
    success: bool
    result: str


class AgentRunResponse(BaseModel):
    """
    Agent / Session API 响应模型。
    """

    status: str = "COMPLETED"

    output: str

    token_usage: TokenUsageResponse

    task_id: str | None = None

    preview: str | None = None

    receiver: str | None = Field(
        default=None,
        description="HITL 待确认邮件的收件人（仅 SUSPENDED 状态有值）",
    )

    subject: str | None = Field(
        default=None,
        description="HITL 待确认邮件的主题（仅 SUSPENDED 状态有值）",
    )

    sender_email: str | None = Field(
        default=None,
        description="HITL 待确认邮件的发件邮箱（仅 SUSPENDED 状态有值）",
    )

    task_results: list[TaskResultResponse] = Field(
        default_factory=list,
        description="本次请求的工具执行轨迹，用于 Agent Control Flow 展示",
    )

    memory: SessionMemoryStatusResponse


class SessionMigrationResponse(BaseModel):
    """
    Session Memory Migration 响应。
    """

    status: str

    source_session_id: str

    target_session_id: str

    source_current_turns: int

    target_current_turns: int

    target_memory_snapshot_exists: bool

    message: str


# ============================================================
# HITL 恢复辅助函数
# ============================================================


def _merge_token_usage(
    result,
    callback: TokenUsageCallback,
) -> None:
    """
    将独立回调统计到的 Token 并入 result.token_usage。

    仅在实际发生 LLM 调用（callback.calls 非空）时累加，
    避免把“未统计到”伪装成真实消耗，
    也避免与 Graph 回调重复统计同一笔调用。
    """

    if not callback.calls:
        return

    extra = callback.get_total_usage()

    result.token_usage = TokenUsage(
        input=result.token_usage.input + extra.input,
        output=result.token_usage.output + extra.output,
        total=result.token_usage.total + extra.total,
    )


def _build_hitl_resume_state(
    task: HITLTask,
) -> OmniPlannerState | None:
    """
    根据挂起时保存的 resume_state 重建恢复执行所需的 Graph State。

    返回 None 表示该 HITL 任务没有可恢复的上下文
    （例如旧版本创建的任务），
    此时确认后只完成邮件发送，不进行恢复执行。

    关键点：

    - routing_plan / current_task_index 原样恢复，
      保证任务索引与原始计划一致。
    - 已完成任务与已经确认的邮件任务被补入 task_results，
      保证不会重复执行已完成任务、不会重复发送邮件。
    """

    resume = task.resume_state

    if not resume:
        return None

    routing_plan = None

    raw_plan = resume.get("routing_plan")

    if raw_plan:
        routing_plan = TaskRoutingPlan.model_validate(raw_plan)

    task_results = [
        TaskExecutionResult.model_validate(item)
        for item in resume.get("task_results", [])
    ]

    current_task_index = int(resume.get("current_task_index", len(task_results)))

    email_task_type = ""

    if routing_plan is not None and 0 <= current_task_index < len(routing_plan.tasks):
        email_task_type = routing_plan.tasks[current_task_index].task_type.value

    task_results.append(
        TaskExecutionResult(
            task_index=current_task_index,
            task_type=email_task_type,
            tool_name="send_email",
            success=True,
            result="邮件发送成功",
        )
    )

    return OmniPlannerState(
        user_input=resume.get("user_input", ""),
        current_date=resume.get("current_date", ""),
        session_id=task.session_id or resume.get("session_id", ""),
        routing_plan=routing_plan,
        current_task_index=current_task_index + 1,
        task_results=task_results,
        task_record_ids=list(resume.get("task_record_ids", [])),
        is_resume=True,
    )


def _persist_hitl_turn(
    task: HITLTask,
    final_text: str,
    *,
    update_snapshot: bool = True,
) -> TokenUsage:
    """
    将 HITL 确认 / 拒绝轮次的最终结果追加到 Redis 历史，
    并更新该轮对应的 Memory Snapshot。

    - 用户原始输入与挂起提示已在挂起时写入历史，
      此处只追加最终 AI 回复，避免重复写入用户消息。
    - Snapshot 使用 Human(原始输入) + AI(最终结果) 增量更新。
    - 任一步失败只记录日志，不影响已成功完成的邮件发送结果。
    """

    resume = task.resume_state or {}

    session_id = task.session_id or resume.get("session_id")

    callback = TokenUsageCallback()
    if not session_id:
        return callback.get_total_usage()

    try:
        history = get_chat_history(session_id)

        history.add_ai_message(final_text)

    except Exception:
        logger.warning(
            "HITL 结果写入 Redis 历史失败: session_id=%s",
            session_id,
            exc_info=True,
        )

    user_input = resume.get("user_input", "")

    if not user_input or not update_snapshot:
        return callback.get_total_usage()

    try:
        update_memory_snapshot(
            session_id=session_id,
            new_messages=[
                HumanMessage(content=user_input),
                AIMessage(content=final_text),
            ],
            usage_callback=callback,
        )

    except Exception:
        logger.warning(
            "HITL 结果更新 Memory Snapshot 失败: session_id=%s",
            session_id,
            exc_info=True,
        )
    return callback.get_total_usage()


# ============================================================
# Health Check
# ============================================================


@app.get("/")
def health_check():
    """
    服务健康检查。
    """

    return {
        "status": "ok",
        "service": "OmniPlanner",
    }


# ============================================================
# Agent API
# ============================================================


@app.post(
    "/api/v1/agent/run",
    response_model=AgentRunResponse,
)
def run_agent_endpoint(
    request: AgentRunRequest,
):
    """
    执行 Agent 请求。

    流程：
    1. 获取 Redis Session 完整历史
    2. 获取当前 Session Memory Snapshot
    3. 检查 Session 是否达到最大对话轮数
    4. Memory 层根据配置提供当前 LLM 所需历史
    5. 执行 Agent
    6. 正常完成后保存本轮对话并增量更新 Snapshot
    7. 返回执行结果、Token Usage 和 Session Memory 状态

    Redis 始终保留完整 Session History。
    历史截取策略由 Memory 层统一负责。
    """

    logger.info(
        "收到 Agent 请求: session_id=%s, instruction=%s",
        request.session_id,
        request.instruction,
    )

    try:
        # -------------------------------------------------
        # Step 1：获取 Redis Session
        # -------------------------------------------------

        chat_history = get_chat_history(request.session_id)

        memory_snapshot = get_memory_snapshot(request.session_id)

        memory_snapshot_exists = memory_snapshot is not None

        history_before = len(chat_history.messages)

        # -------------------------------------------------
        # Step 2：检查 Session 对话轮数上限
        # -------------------------------------------------

        if is_session_limit_reached(chat_history):
            memory_status = get_session_memory_status(chat_history)

            logger.warning(
                "Session %s 已达到最大对话轮数: %d/%d",
                request.session_id,
                memory_status["current_turns"],
                memory_status["max_session_turns"],
            )

            return AgentRunResponse(
                status="SESSION_LIMIT_REACHED",
                output=("当前对话已达到上限，请新建一个对话。"),
                token_usage=TokenUsageResponse(
                    input=0,
                    output=0,
                    total=0,
                ),
                task_id=None,
                preview=None,
                memory=SessionMemoryStatusResponse(
                    **memory_status,
                    memory_snapshot_exists=memory_snapshot_exists,
                ),
            )

        # -------------------------------------------------
        # Step 3-4：由 Memory 层提供 LLM Context 并执行 Agent
        #
        # 如请求携带 token_config，则临时覆盖全局配置，
        # 仅在本次请求内生效，不修改 .env。
        # get_chat_history_for_llm 使用 conversation_history_compression，
        # run_agent 内的工具/RAG/重试均使用 token 配置，
        # 因此两者均需置于覆盖上下文中。
        # -------------------------------------------------

        if request.token_config:
            with override_token_config(request.token_config):
                chat_history_for_llm = get_chat_history_for_llm(
                    chat_history,
                    memory_snapshot=memory_snapshot,
                )

                logger.info(
                    "Session %s: Redis history=%d messages, LLM context=%d messages",
                    request.session_id,
                    history_before,
                    len(chat_history_for_llm),
                )

                result = run_agent(
                    user_input=request.instruction,
                    chat_history=chat_history_for_llm,
                    memory_snapshot=memory_snapshot,
                    session_id=request.session_id,
                )
        else:
            chat_history_for_llm = get_chat_history_for_llm(
                chat_history,
                memory_snapshot=memory_snapshot,
            )

            logger.info(
                "Session %s: Redis history=%d messages, LLM context=%d messages",
                request.session_id,
                history_before,
                len(chat_history_for_llm),
            )

            result = run_agent(
                user_input=request.instruction,
                chat_history=chat_history_for_llm,
                memory_snapshot=memory_snapshot,
                session_id=request.session_id,
            )

        # -------------------------------------------------
        # Step 5：保存 Redis Memory
        # -------------------------------------------------

        if not result.hitl_required:
            chat_history.add_user_message(request.instruction)

            chat_history.add_ai_message(result.final_response)

            logger.info(
                "Session %s: history %d -> %d messages",
                request.session_id,
                history_before,
                len(chat_history.messages),
            )

            # -------------------------------------------------
            # 增量更新 Memory Snapshot
            #
            # 只使用本轮新增 Human + AI，
            # 不重新压缩完整 Raw History。
            #
            # 该 LLM 调用发生在 Graph 回调作用域之外，
            # 因此用独立回调统计其 Token，
            # 再并入本次请求的 Token Usage，
            # 避免遗漏（问题三）与重复统计。
            # -------------------------------------------------

            snapshot_callback = TokenUsageCallback()

            update_memory_snapshot(
                session_id=request.session_id,
                new_messages=[
                    HumanMessage(content=request.instruction),
                    AIMessage(content=result.final_response),
                ],
                usage_callback=snapshot_callback,
            )

            _merge_token_usage(result, snapshot_callback)

            memory_snapshot_exists = True

        else:
            # -------------------------------------------------
            # HITL 挂起：挂起轮次同样写入 Redis 历史，
            # 保证刷新页面后仍能看到原始请求与挂起提示。
            #
            # 挂起并不代表任务已经完成，
            # 因此此处不更新 Memory Snapshot；
            # Snapshot 在用户确认后统一更新。
            # -------------------------------------------------

            chat_history.add_user_message(request.instruction)

            chat_history.add_ai_message(result.final_response)

            logger.info(
                "Session %s: HITL suspended, task_id=%s, history %d -> %d messages",
                request.session_id,
                result.hitl_task_id,
                history_before,
                len(chat_history.messages),
            )

        # -------------------------------------------------
        # Step 6：获取最新 Session Memory 状态
        # -------------------------------------------------

        memory_status = get_session_memory_status(chat_history)

        # -------------------------------------------------
        # Step 7：Token Usage
        # -------------------------------------------------

        usage = result.token_usage

        logger.info(
            "Session %s Token Usage: input=%d, output=%d, total=%d",
            request.session_id,
            usage.input,
            usage.output,
            usage.total,
        )

        # -------------------------------------------------
        # Step 8：返回 API Response
        # -------------------------------------------------

        task_results = [
            TaskResultResponse(
                task_index=tr.task_index,
                task_type=tr.task_type,
                tool_name=tr.tool_name,
                success=tr.success,
                result=tr.result,
            )
            for tr in result.task_results
        ]

        incomplete = (
            (
                result.routing_plan is not None
                and isinstance(result.current_task_index, int)
                and result.current_task_index < len(result.routing_plan.tasks)
            )
            if isinstance(result, OmniPlannerState)
            else False
        )
        return AgentRunResponse(
            status=(
                "SUSPENDED"
                if result.hitl_required
                else "PARTIAL"
                if incomplete or any(not tr.success for tr in result.task_results)
                else "COMPLETED"
            ),
            output=result.final_response,
            token_usage=TokenUsageResponse(
                input=usage.input,
                output=usage.output,
                total=usage.total,
            ),
            task_id=result.hitl_task_id,
            preview=result.hitl_preview,
            receiver=result.hitl_receiver,
            subject=result.hitl_subject,
            sender_email=result.hitl_sender_email,
            task_results=task_results,
            memory=SessionMemoryStatusResponse(
                **memory_status,
                memory_snapshot_exists=memory_snapshot_exists,
            ),
        )

    except Exception as exc:
        logger.exception(
            "Agent 执行异常: session_id=%s",
            request.session_id,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Agent执行失败: {exc}",
        ) from exc


# ============================================================
# Session Memory Migration API
# ============================================================


@app.post(
    "/api/v1/session/migrate",
    response_model=SessionMigrationResponse,
)
def migrate_session_memory(
    request: SessionMigrationRequest,
):
    """
    将 source Session 的完整 Raw History
    压缩为 Migration Snapshot，并保存到 target Session。

    Source Session：
        Raw History 不修改
        原 Snapshot 不修改

    Target Session：
        获得独立 Memory Snapshot
        后续继续保存自己的 Raw History
    """

    logger.info(
        "收到 Session Memory Migration 请求: source=%s, target=%s",
        request.source_session_id,
        request.target_session_id,
    )

    if request.source_session_id == request.target_session_id:
        raise HTTPException(
            status_code=400,
            detail=("source_session_id 与 target_session_id 不能相同"),
        )

    try:
        # -------------------------------------------------
        # Step 1：读取 Source 完整 Raw History
        # -------------------------------------------------

        source_history = get_chat_history(request.source_session_id)

        source_turns = len(source_history.messages) // 2

        # -------------------------------------------------
        # Step 2：执行 Migration
        #
        # Memory 层根据 Source 完整 Raw History
        # 重新生成 Migration Snapshot。
        # -------------------------------------------------

        migrate_memory(
            source_session_id=request.source_session_id,
            target_session_id=request.target_session_id,
        )

        # -------------------------------------------------
        # Step 3：读取 Target 当前状态
        # -------------------------------------------------

        target_history = get_chat_history(request.target_session_id)

        target_turns = len(target_history.messages) // 2

        target_snapshot = get_memory_snapshot(request.target_session_id)

        return SessionMigrationResponse(
            status="COMPLETED",
            source_session_id=request.source_session_id,
            target_session_id=request.target_session_id,
            source_current_turns=source_turns,
            target_current_turns=target_turns,
            target_memory_snapshot_exists=(target_snapshot is not None),
            message=("Session Memory Migration 完成，目标 Session 可以继续对话。"),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Session Memory Migration 失败: source=%s, target=%s",
            request.source_session_id,
            request.target_session_id,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Session Memory Migration 失败: {exc}",
        ) from exc


# ============================================================
# HITL Confirm API
# ============================================================


def confirm_hitl_task(
    request: HITLConfirmRequest,
):
    """
    HITL 状态唤醒接口。

    approved：
        从 Redis 获取待发送邮件，
        使用 confirmed=True 真正发送。

    rejected：
        删除待确认任务，不发送邮件。
    """

    logger.info(
        "收到 HITL 确认请求: task_id=%s, action=%s",
        request.task_id,
        request.user_action,
    )

    try:
        # -------------------------------------------------
        # Step 1：获取待确认任务
        # -------------------------------------------------

        task = hitl_manager.get_task(request.task_id)

        if task is None:
            raise HTTPException(
                status_code=404,
                detail=(f"HITL任务不存在或已经过期：{request.task_id}"),
            )
        if request.session_id is not None and task.session_id != request.session_id:
            raise HTTPException(status_code=404, detail="当前 Session 没有该待审批任务")

        # -------------------------------------------------
        # Step 2：用户拒绝
        # -------------------------------------------------

        if request.user_action == "rejected":
            manager = TaskManager()

            if task.record_id:
                manager.mark_as_cancelled(task.record_id)

            hitl_manager.delete_task(request.task_id)

            reject_text = "邮件发送已取消。"

            # 拒绝同样属于一轮已完成的对话，
            # 追加最终结果到历史并更新 Snapshot。
            reject_usage = _persist_hitl_turn(task, reject_text)

            return {
                "status": "REJECTED",
                "task_id": request.task_id,
                "message": reject_text,
                "token_usage": reject_usage.model_dump(),
            }

        # -------------------------------------------------
        # Step 3：用户批准
        # -------------------------------------------------

        email_gateway = EmailClientGateway()

        result = email_gateway.send_email(
            receiver=task.receiver,
            subject=task.subject,
            content=task.content,
            sender_account=task.sender_account,
            confirmed=True,
        )

        # -------------------------------------------------
        # Step 4：发送失败
        # -------------------------------------------------

        if not result.get("success"):
            if result.get("delivery_unknown"):
                return {
                    "status": "FAILED",
                    "task_id": request.task_id,
                    "delivery_unknown": True,
                    "message": "邮件投递结果不确定，已阻止重复发送；请核对收件箱后处理。",
                }
            manager = TaskManager()

            if task.record_id:
                update_result = manager.mark_as_cancelled(task.record_id)

                if not update_result["success"]:
                    logger.warning(
                        "HITL 邮件发送失败，但飞书任务日志更新失败: "
                        "record_id=%s, error=%s",
                        task.record_id,
                        update_result.get("error"),
                    )

            return {
                "status": "FAILED",
                "task_id": request.task_id,
                "message": result.get(
                    "error",
                    "邮件发送失败",
                ),
            }

        # -------------------------------------------------
        # Step 5：发送成功后清理 Redis
        # -------------------------------------------------

        manager = TaskManager()

        if task.record_id:
            update_result = manager.mark_as_completed(task.record_id)

            if not update_result["success"]:
                logger.error(
                    "HITL 邮件已发送，但飞书任务日志更新失败: record_id=%s, error=%s",
                    task.record_id,
                    update_result.get("error"),
                )

        # 先删除待确认任务，
        # 保证重复点击确认不会再次触发邮件发送。
        hitl_manager.delete_task(request.task_id)

        # -------------------------------------------------
        # Step 6：恢复原有 Graph 工作流，继续执行剩余任务
        #
        # 使用挂起时保存的 resume_state 重建 State：
        # routing_plan / current_task_index 原样恢复，
        # 已完成任务与已确认的邮件任务补入 task_results，
        # 因此不会重复执行已完成任务、不会重复发送邮件。
        # -------------------------------------------------

        final_text = "邮件发送成功"

        resumed_task_results = []

        resumed_usage = None
        next_pending = None

        resume_failed = False

        resumed_state = _build_hitl_resume_state(task)

        if resumed_state is not None:
            try:
                with override_token_config(
                    (task.resume_state or {}).get("token_config", {})
                ):
                    resumed = resume_graph(resumed_state)

                resumed_task_results = resumed.task_results

                resumed_usage = resumed.token_usage

                if resumed.final_response:
                    final_text = resumed.final_response
                if resumed.hitl_required is True:
                    next_pending = resumed

            except Exception:
                resume_failed = True

                logger.exception(
                    "HITL 确认后恢复执行剩余任务失败: task_id=%s",
                    request.task_id,
                )

                final_text = (
                    "邮件已发送成功，但后续剩余任务恢复执行失败，"
                    "请前往相关系统确认实际状态。"
                )

        # -------------------------------------------------
        # Step 7：追加确认结果到 Redis 历史 / 更新 Snapshot
        # -------------------------------------------------

        snapshot_usage = _persist_hitl_turn(
            task, final_text, update_snapshot=next_pending is None
        )

        # -------------------------------------------------
        # Step 8：返回与实际执行一致的结果
        #
        # 只有全部任务真正成功时才返回 COMPLETED；
        # 有任务失败或恢复失败时返回 PARTIAL，
        # 不得错误地宣称全部完成。
        # -------------------------------------------------

        all_success = all(tr.success for tr in resumed_task_results)

        status = (
            "SUSPENDED"
            if next_pending is not None
            else "COMPLETED"
            if (not resume_failed and all_success)
            else "PARTIAL"
        )

        response = {
            "status": status,
            "task_id": request.task_id,
            "message": final_text,
            "receiver": task.receiver,
            "subject": task.subject,
            "sender_email": task.sender_email,
            "task_results": [
                {
                    "task_index": tr.task_index,
                    "task_type": tr.task_type,
                    "tool_name": tr.tool_name,
                    "success": tr.success,
                    "result": tr.result,
                }
                for tr in resumed_task_results
            ],
        }

        if next_pending is not None:
            response.update(
                task_id=next_pending.hitl_task_id,
                preview=next_pending.hitl_preview,
                receiver=next_pending.hitl_receiver,
                subject=next_pending.hitl_subject,
                sender_email=next_pending.hitl_sender_email,
            )

        if resumed_usage is not None or isinstance(snapshot_usage, TokenUsage):
            usage = resumed_usage or TokenUsage()
            extra = (
                snapshot_usage
                if isinstance(snapshot_usage, TokenUsage)
                else TokenUsage()
            )
            response["token_usage"] = {
                "input": usage.input + extra.input,
                "output": usage.output + extra.output,
                "total": usage.total + extra.total,
            }

        return response

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "HITL 确认执行异常: task_id=%s",
            request.task_id,
        )

        raise HTTPException(
            status_code=500,
            detail=f"HITL确认执行失败: {exc}",
        ) from exc


# ============================================================
# Session List & History API
# ============================================================


@app.post("/api/v1/agent/confirm")
def confirm_hitl_endpoint(request: HITLConfirmRequest):
    """串行领取审批；同一任务的并发 HTTP 请求不能同时发送。"""
    lock = hitl_manager.redis_client.lock(
        f"omniplanner:confirm-lock:{request.task_id}",
        timeout=600,
        blocking_timeout=0,
    )
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该审批正在处理，请查询会话状态")
    try:
        execution_key = f"omniplanner:hitl-execution:{request.task_id}"
        if request.user_action == "approved":
            task = hitl_manager.get_task(request.task_id)
            if task is None:
                raise HTTPException(status_code=404, detail="审批不存在或已经过期")
            if request.session_id is not None and request.session_id != task.session_id:
                raise HTTPException(
                    status_code=404, detail="当前 Session 没有该待审批任务"
                )
            # Persistent attempt receipt outlives the lock and the pending task TTL.
            # If a process dies after DATA, a retry cannot blindly send again.
            if not hitl_manager.redis_client.set(
                execution_key,
                "started",
                nx=True,
                ex=max(86400, hitl_manager.expire_seconds + 600),
            ):
                raise HTTPException(
                    status_code=409,
                    detail="该审批已执行或结果不确定，请核对实际投递状态",
                )
        result = confirm_hitl_task(request)
        if (
            request.user_action == "approved"
            and result.get("status") == "FAILED"
            and not result.get("delivery_unknown")
        ):
            hitl_manager.redis_client.delete(execution_key)
        return result
    finally:
        try:
            lock.release()
        except Exception:
            logger.warning("审批锁释放失败，等待自动过期: task_id=%s", request.task_id)


class PendingEmailResponse(BaseModel):
    task_id: str
    sender_email: str
    receiver: str
    subject: str
    preview: str
    content: str
    created_at: str
    expires_in: int | None = None


class PendingTasksResponse(BaseModel):
    session_id: str
    tasks: list[PendingEmailResponse] = Field(default_factory=list)
    memory: SessionMemoryStatusResponse | None = None


@app.get("/api/v1/sessions/{session_id}/pending", response_model=PendingTasksResponse)
def get_pending_tasks(session_id: str):
    """本地可信单用户环境：恢复当前会话未过期的结构化审批，不从文本猜测。"""
    client = hitl_manager.redis_client
    tasks = []
    for key in client.scan_iter(match=f"{hitl_manager.REDIS_KEY_PREFIX}*"):
        raw = client.get(key)
        if not raw:
            continue
        task = HITLTask.model_validate_json(raw)
        if task.session_id == session_id:
            ttl = client.ttl(key)
            tasks.append(
                PendingEmailResponse(
                    **task.model_dump(
                        include={
                            "task_id",
                            "sender_email",
                            "receiver",
                            "subject",
                            "preview",
                            "content",
                            "created_at",
                        }
                    ),
                    expires_in=ttl if ttl >= 0 else None,
                )
            )
    history = get_chat_history(session_id)
    memory = SessionMemoryStatusResponse(
        **get_session_memory_status(history),
        memory_snapshot_exists=get_memory_snapshot(session_id) is not None,
    )
    return PendingTasksResponse(session_id=session_id, tasks=tasks, memory=memory)


class CapabilitiesResponse(BaseModel):
    tools: list[str]
    token_defaults: TokenOptimizationConfig
    model_name: str


@app.get("/api/v1/capabilities", response_model=CapabilitiesResponse)
def get_capabilities():
    from core.token_config import token_optimization_config
    from core.tools import TOOLS

    return CapabilitiesResponse(
        tools=[tool.name for tool in TOOLS],
        token_defaults=token_optimization_config.model_dump(),
        model_name=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    )


class SessionInfoResponse(BaseModel):
    """单个 Session 的摘要信息。"""

    session_id: str
    message_count: int
    turn_count: int


class SessionListResponse(BaseModel):
    """Session 列表响应。"""

    sessions: list[SessionInfoResponse]


class SessionMessageResponse(BaseModel):
    """单条消息。"""

    role: str
    content: str


class SessionMessagesResponse(BaseModel):
    """Session 完整消息列表响应。"""

    session_id: str
    messages: list[SessionMessageResponse]


def _list_session_ids() -> list[str]:
    """
    扫描 Redis 中所有 message_store:* 键，提取 Session ID 列表。

    RedisChatMessageHistory 默认键前缀为 message_store:。
    """
    import redis

    client = redis.Redis.from_url(get_redis_url())

    try:
        keys = client.keys("message_store:*")
    finally:
        client.close()

    session_ids: list[str] = []

    for key in keys:
        key_str = key.decode("utf-8") if isinstance(key, bytes) else str(key)
        if key_str.startswith("message_store:"):
            session_id = key_str[len("message_store:") :]
            if session_id:
                session_ids.append(session_id)

    return session_ids


@app.get(
    "/api/v1/sessions",
    response_model=SessionListResponse,
)
def list_sessions():
    """
    列出 Redis 中所有存在历史记录的 Session。

    仅返回 Session ID 和消息数量，不返回消息内容。
    历史会话摘要由后端不提供，前端不得伪造。
    """
    session_ids = _list_session_ids()

    sessions: list[SessionInfoResponse] = []

    for sid in session_ids:
        try:
            history = get_chat_history(sid)
            msg_count = len(history.messages)
            sessions.append(
                SessionInfoResponse(
                    session_id=sid,
                    message_count=msg_count,
                    turn_count=msg_count // 2,
                )
            )
        except Exception:
            # 跳过无法读取的 Session
            continue

    # 按消息数量倒序排列（活跃的在前）
    sessions.sort(key=lambda s: s.message_count, reverse=True)

    return SessionListResponse(sessions=sessions)


@app.get(
    "/api/v1/sessions/{session_id}/messages",
    response_model=SessionMessagesResponse,
)
def get_session_messages(session_id: str):
    """
    获取指定 Session 的完整消息历史。

    前端切换历史 Session 时调用，用于恢复聊天记录。
    """
    try:
        history = get_chat_history(session_id)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"读取 Session 历史失败: {exc}",
        ) from exc

    messages: list[SessionMessageResponse] = []

    for msg in history.messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        content = getattr(msg, "content", "")

        if isinstance(content, list):
            content = str(content)

        messages.append(SessionMessageResponse(role=role, content=str(content)))

    return SessionMessagesResponse(
        session_id=session_id,
        messages=messages,
    )


# ============================================================
# Local Server
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
