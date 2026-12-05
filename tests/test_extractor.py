"""
tests/test_extractor.py

Day2/Day7.5 验收测试：验证自然语言输入能被 route_and_parse 解析为结构化的
TaskRoutingPlan（pipeline 中每个元素包含 task_type / order / raw_segment / parsed_args）。

当前 pipeline 元素契约（见 core/extractor.py 的 route_and_parse）：
    {
        "task_type": str,      # IntentEnum 的字符串值，如 "create_calendar"
        "order": int,
        "raw_segment": str,
        "parsed_args": dict,   # 对应各工具 Args 模型
    }

说明：
- 这里没有对 DeepSeek API 做 mock，而是进行真实的端到端调用。原因：
  extractor.py 的核心价值就是"大模型能否稳定输出合法的结构化数据"，
  mock 掉大模型等于没测到最关键的东西。
- 运行前请确保 .env 中已配置好 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL。
- 由于大模型输出存在一定随机性，断言尽量只锁定"结构是否正确"和
  "关键字段是否命中"，避免对措辞做过强的相等断言。
"""

from datetime import datetime

from core.extractor import (
    IntentEnum,
    route_and_parse,
)

CURRENT_DATE = datetime.now().strftime("%Y-%m-%d %H:%M")


def test_single_calendar_intent():
    """单一意图：仅创建日程，验证时间格式与标题字段完整"""
    user_input = "下周一早上9点提醒我和导师开会"

    result = route_and_parse(user_input, CURRENT_DATE)
    pipeline = result["pipeline"]

    assert len(pipeline) >= 1
    calendar_tasks = [
        t for t in pipeline if t["task_type"] == IntentEnum.CREATE_CALENDAR.value
    ]
    assert len(calendar_tasks) == 1

    args = calendar_tasks[0]["parsed_args"]
    assert args.get("title")
    # 严格校验 'YYYY-MM-DD HH:MM' 格式，格式不对这里会直接抛异常
    datetime.strptime(args["start_time"], "%Y-%m-%d %H:%M")
    assert args["is_recurring"] is False


def test_compound_intent_calendar_and_email():
    """复合意图：日程 + 邮件两个原子任务被同时拆出"""
    user_input = "下周一早上9点提醒我和导师开会，顺便发邮件给 teacher@school.edu.cn"

    result = route_and_parse(user_input, CURRENT_DATE)
    pipeline = result["pipeline"]

    task_types = {t["task_type"] for t in pipeline}
    assert IntentEnum.CREATE_CALENDAR.value in task_types
    assert IntentEnum.SEND_EMAIL.value in task_types

    email_task = next(
        t for t in pipeline if t["task_type"] == IntentEnum.SEND_EMAIL.value
    )
    assert email_task["parsed_args"]["receiver"] == "teacher@school.edu.cn"


def test_rag_search_intent():
    """知识库检索意图：验证 file_keyword_hint 与 search_query 被正确拆分"""
    user_input = "帮我查一下《2026年出差财务报销规范》里餐补标准是多少"

    result = route_and_parse(user_input, CURRENT_DATE)
    pipeline = result["pipeline"]

    rag_tasks = [t for t in pipeline if t["task_type"] == IntentEnum.RAG_SEARCH.value]
    assert len(rag_tasks) == 1

    args = rag_tasks[0]["parsed_args"]
    assert args.get("search_query")
    hint = args.get("file_keyword_hint") or ""
    assert "报销" in hint or "餐补" in args["search_query"]


def test_recurring_calendar_intent():
    """周期性日程：验证 is_recurring / recurrence_rule 被正确识别"""
    user_input = "每天晚上10点提醒我写日报"

    result = route_and_parse(user_input, CURRENT_DATE)
    pipeline = result["pipeline"]

    calendar_task = next(
        t for t in pipeline if t["task_type"] == IntentEnum.CREATE_CALENDAR.value
    )
    args = calendar_task["parsed_args"]

    assert args["is_recurring"] is True
    assert args["recurrence_rule"] in ("daily", "每天")


def test_read_email_intent_with_multiple_accounts():
    """读邮件意图：验证多账户列表被正确归一化为供应商标志列表"""
    user_input = "帮我查看一下我的126和163邮箱，看看有没有导师发来的邮件"

    result = route_and_parse(user_input, CURRENT_DATE)
    pipeline = result["pipeline"]

    read_task = next(
        t for t in pipeline if t["task_type"] == IntentEnum.READ_EMAIL.value
    )
    args = read_task["parsed_args"]

    accounts = [a.lower() for a in args["target_accounts"]]
    assert "126" in accounts
    assert "163" in accounts
