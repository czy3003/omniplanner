"""
工业级多意图结构化提取器（多邮箱与高容错 RAG 版）。

设计思想：解耦。第一步拆解任务类型，第二步针对复杂的多服务商邮箱及容错知识检索进行强类型提取。
"""

from datetime import datetime
from enum import Enum
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from core.llm import get_llm
from prompts.agent.planning import PLANNING_PROMPT
from prompts.extractor.calendar_parser import CALENDAR_PROMPT
from prompts.extractor.email_parser import EMAIL_PROMPT, READ_EMAIL_PROMPT
from prompts.extractor.rag_parser import RAG_PARSE_PROMPT

# 加载环境变量
load_dotenv()


# ==========================================
# 1. 第一阶段：意图拆解模型 (Intent Router)
# ==========================================


class IntentEnum(str, Enum):
    """定义 Planner 输出的标准任务类型。"""

    RAG_SEARCH = "knowledge_search"
    CREATE_CALENDAR = "create_calendar"
    SEND_EMAIL = "send_email"
    READ_EMAIL = "read_email"
    OTHER = "other"


class TaskItem(BaseModel):
    """任务规划中的一个原子任务"""

    task_type: IntentEnum = Field(
        description=(
            "标准化任务类型。"
            "支持 knowledge_search、create_calendar、send_email、read_email、other。"
            "其中 other 表示用户明确提出了任务，但当前系统没有对应的标准任务类型或执行能力。"
        )
    )
    order: int = Field(description="任务执行顺序，从1开始递增")
    raw_segment: str = Field(description="用户输入中对应这个子任务的原始文本片段")
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="该任务经过参数解析后的结构化参数"
    )


class TaskRoutingPlan(BaseModel):
    """用户输入对应的结构化任务执行计划。"""

    has_task: bool = Field(description="用户输入中是否存在需要系统执行的任务")
    tasks: list[TaskItem] = Field(
        default_factory=list, description="需要执行的任务列表，按照order升序排列"
    )


# ==========================================
# 2. 第二阶段：各工具独立的参数提取模型 (Tool Parsers)
# ==========================================


class RAGSearchArgs(BaseModel):
    """知识库检索工具专属的参数提取器"""

    file_keyword_hint: str | None = Field(
        default=None,
        description="用户提及的文件或文档的名称关键词线索（如用户说'查询一下论文写作规范'，提取'论文写作规范'）。用于后端做模糊匹配。没有则为 null",
    )
    search_query: str = Field(
        description="具体需要查找、对比或提问的核心内容关键词（如'标题字体 字号'、'餐补标准'）"
    )


class CalendarArgs(BaseModel):
    """日历工具专属的参数提取器"""

    title: str = Field(description="日程标题")
    start_time: str = Field(
        description="任务开始时间，单次任务必须严格遵循 'YYYY-MM-DD HH:MM' 格式。如果是周期性任务，填写该循环首次执行的时间。"
    )
    is_recurring: bool = Field(
        default=False, description="是否为周期性/重复性日程（如每天、每周五、每晚）"
    )
    recurrence_rule: str | None = Field(
        default=None,
        description="重复频率描述。可选项包括: 'daily'(每天), 'weekly'(每周), 'monthly'(每月)。若非周期性日程则为 null",
    )


class EmailSendArgs(BaseModel):
    """发邮件工具专属的参数提取器"""

    receiver: str = Field(description="收件人邮箱地址")
    subject: str = Field(description="邮件主题")
    content_hint: str | None = Field(
        default=None,
        description="用户提到的邮件核心内容线索。如果邮件内容需要结合RAG检索结果，此处简要说明意图即可",
    )
    send_time: str = Field(
        default="immediate",
        description="发送时间。立即发送填写 'immediate'；若用户指定了未来某个时间或延迟发送，请转换为标准格式 'YYYY-MM-DD HH:MM'",
    )
    attachment_name: str | None = Field(
        default=None,
        description="用户提到的需要发送的附件/文件名（如'lunwen.docx'），若没有提到附件则为 null",
    )
    sender_account: str | None = Field(
        default=None,
        description="指定发送此邮件的邮箱账户或服务商名称（如 '163', '126', 'qq'）。若用户没有明确指定使用哪个邮箱发送，则返回 null",
    )


class EmailReadArgs(BaseModel):
    """读邮件工具专属的参数提取器"""

    sender_keyword: str | None = Field(
        default=None, description="发件人关键词，如'导师'、'张总'、'朋友'"
    )
    target_accounts: list[str] = Field(
        default=["all"],
        description="需要检查的邮箱账户或服务商列表（如 ['163', '126']）。请将用户口语化的‘我的126和163邮箱’转换为标准的供应商标志列表；若未特意指定，默认返回 ['all']",
    )


# ==========================================
# 3. 核心路由与解析逻辑
# ==========================================


def build_task_routing_plan(
    user_input: str,
    current_date: str,
    model=None,
) -> TaskRoutingPlan:
    """
    Planner：
    User Input -> TaskRoutingPlan

    第一阶段：
    使用 Planner Prompt 判断用户输入是否包含任务，
    并拆解出标准化、有顺序的原子任务。

    第二阶段：
    针对每个原子任务调用对应参数解析器，
    将结构化参数写入 TaskItem.parameters。
    """

    if model is None:
        model = get_llm()

    planning_prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNING_PROMPT),
        ("user", "当前日期时间：{current_date}\n\n用户输入：{input}"),
    ])

    planner_chain = planning_prompt | model.with_structured_output(TaskRoutingPlan)

    routing_plan = planner_chain.invoke({
        "input": user_input,
        "current_date": current_date,
    })

    # 普通聊天：强制保持空任务列表
    if not routing_plan.has_task:
        routing_plan.tasks = []
        return routing_plan

    # 按 order 排序，确保 Agent 接收到稳定的执行顺序
    routing_plan.tasks.sort(key=lambda task: task.order)

    # 防止模型生成重复或异常 order
    for index, task in enumerate(routing_plan.tasks, start=1):
        task.order = index

    # -------------------------------------------------
    # 第二阶段：复用现有的参数解析器
    # -------------------------------------------------
    for task in routing_plan.tasks:
        if task.task_type == IntentEnum.RAG_SEARCH:
            rag_prompt = ChatPromptTemplate.from_messages([
                ("system", RAG_PARSE_PROMPT),
                ("user", "用户文本：{segment}"),
            ])

            rag_chain = rag_prompt | model.with_structured_output(RAGSearchArgs)

            rag_args = rag_chain.invoke({"segment": task.raw_segment})

            task.parameters = rag_args.model_dump()

        elif task.task_type == IntentEnum.CREATE_CALENDAR:
            calendar_prompt = ChatPromptTemplate.from_messages([
                ("system", CALENDAR_PROMPT),
                ("user", "用户文本：{segment}"),
            ])

            calendar_chain = calendar_prompt | model.with_structured_output(
                CalendarArgs
            )

            calendar_args = calendar_chain.invoke({
                "segment": task.raw_segment,
                "current_date": current_date,
            })

            task.parameters = calendar_args.model_dump()

        elif task.task_type == IntentEnum.SEND_EMAIL:
            email_prompt = ChatPromptTemplate.from_messages([
                ("system", EMAIL_PROMPT),
                ("user", "用户文本：{segment}"),
            ])

            email_chain = email_prompt | model.with_structured_output(EmailSendArgs)

            email_args = email_chain.invoke({
                "segment": task.raw_segment,
                "current_date": current_date,
            })

            task.parameters = email_args.model_dump()

        elif task.task_type == IntentEnum.READ_EMAIL:
            read_email_prompt = ChatPromptTemplate.from_messages([
                ("system", READ_EMAIL_PROMPT),
                ("user", "用户文本：{segment}"),
            ])

            read_email_chain = read_email_prompt | model.with_structured_output(
                EmailReadArgs
            )

            read_email_args = read_email_chain.invoke({"segment": task.raw_segment})

            task.parameters = read_email_args.model_dump()

    return routing_plan


def route_and_parse(user_input: str, current_date: str) -> dict:
    """
    保留原有的兼容入口。
    实际规划逻辑统一由 build_task_routing_plan 完成。
    """

    routing_plan = build_task_routing_plan(
        user_input=user_input,
        current_date=current_date,
    )

    return {
        "user_input": user_input,
        "current_date": current_date,
        "task_plan": routing_plan.model_dump(),
        "pipeline": [
            {
                "task_type": task.task_type.value,
                "order": task.order,
                "raw_segment": task.raw_segment,
                "parsed_args": task.parameters,
            }
            for task in routing_plan.tasks
        ],
    }


# ==========================================
# 4. 纯净流式交互入口
# ==========================================

if __name__ == "__main__":
    import json

    print("=" * 80)
    print("OmniPlanner - 工业级多意图结构化提取器已启动")
    print("支持多账户邮箱网关路由与高容错RAG模糊提取")
    print("输入 'quit' 或 'exit' 即可正常退出程序")
    print("=" * 80)

    while True:
        user_input = input("\n[OmniPlanner] 请输入您的日常任务指令: ").strip()

        if user_input.lower() in ["quit", "exit"]:
            print("系统关闭，再见！")
            break

        if not user_input:
            continue

        try:
            current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M")

            print("\n正在通过 DeepSeek 进行任务规划...")
            result = route_and_parse(user_input, current_time_str)

            print("\n[解析成功] 后端 Pipeline 任务编排规划如下：")
            print(json.dumps(result, indent=2, ensure_ascii=False))
            print("-" * 80)

        except Exception as e:
            print(f"\n[解析异常] 提取失败。原因: {e}")
