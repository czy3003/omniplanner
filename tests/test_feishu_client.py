# tests/test_feishu_client.py
"""
FeishuClient 真实接口冒烟测试（集成测试，非 mock）。

注意：
- 运行会真实请求飞书开放平台，并在多维表格/日历中产生真实记录，
  执行前请确认 .env 中飞书应用凭证、多维表格、日历 ID 均已配置。
- 三个用例分别覆盖鉴权、多维表格写入、日历写入三个独立端点。
"""

from tools.feishu_client import FeishuClient


def test_get_token():
    """tenant_access_token 鉴权链路可用（无副作用，最轻量的连通性检查）。"""

    client = FeishuClient()

    result = client.get_tenant_access_token()

    assert result["success"] is True
    assert result["data"] is not None


def test_add_task_record():
    """多维表格任务记录写入端点可用。"""

    client = FeishuClient()

    result = client.add_task_record(
        task_name="pytest测试",
        task_type="other",
        tool_name="",
        status="待处理",
    )

    assert result["success"] is True
    assert result["message"] == "飞书任务记录创建成功"
    assert result["data"]["record_id"]


def test_create_calendar_event():
    """飞书日历事件创建端点可用。"""

    client = FeishuClient()

    result = client.create_calendar_event(
        summary="pytest Calendar测试",
        start_time="2026-07-24 15:00",
        end_time="2026-07-24 16:00",
    )

    assert result["success"] is True
    assert result["message"] == "飞书日历创建成功"
