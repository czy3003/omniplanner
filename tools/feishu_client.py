import os
from datetime import datetime

import httpx
from dotenv import load_dotenv

from utils.retry import retry_on_rate_limit

load_dotenv()

"""
FeishuClient
│
├── @retry_on_rate_limit
│   └── get_tenant_access_token()
│
├── get_headers()
│
├── @retry_on_rate_limit
│   └── add_task_record()
│
├── @retry_on_rate_limit
│   └── update_task_status()
│
└── @retry_on_rate_limit
    └── create_calendar_event()
"""


class FeishuClient:
    """
    飞书客户端
    """

    BASE_URL = "https://open.feishu.cn/open-apis"

    def __init__(self):
        self.app_id = os.getenv("FEISHU_APP_ID")
        self.app_secret = os.getenv("FEISHU_APP_SECRET")

        self.bitable_app_token = os.getenv("FEISHU_BITABLE_APP_TOKEN")

        self.table_id = os.getenv("FEISHU_BITABLE_TABLE_ID")

        self.calendar_id = os.getenv("FEISHU_CALENDAR_ID")

        self.access_token = None

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def get_tenant_access_token(self) -> dict:
        """
        获取 tenant_access_token
        """

        url = f"{self.BASE_URL}/auth/v3/tenant_access_token/internal"

        payload = {"app_id": self.app_id, "app_secret": self.app_secret}

        response = httpx.post(url=url, json=payload, timeout=20)

        response.raise_for_status()

        result = response.json()

        if result.get("code") != 0:
            return {
                "success": False,
                "error": (
                    f"获取Token失败 code={result.get('code')}, msg={result.get('msg')}"
                ),
            }

        self.access_token = result["tenant_access_token"]

        return {"success": True, "data": self.access_token, "message": "Token获取成功"}

    def get_headers(self) -> dict:
        """
        获取请求头
        """

        if not self.access_token:
            result = self.get_tenant_access_token()

            if not result["success"]:
                raise Exception(result["error"])

        return {
            "Authorization": (f"Bearer {self.access_token}"),
            "Content-Type": "application/json",
        }

    def datetime_to_timestamp(self, datetime_str: str) -> int:
        """
        将本地系统时间转换为 Unix timestamp

        时间来源：
        当前运行机器系统时间
        """

        dt = datetime.strptime(datetime_str, "%Y-%m-%d %H:%M")

        return int(dt.timestamp())

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def add_task_record(
        self,
        task_name: str,
        task_type: str = "other",
        tool_name: str = "",
        status: str = "待处理",
    ) -> dict:
        """
        创建飞书任务执行记录

        Args:
            task_name: 任务名称
            task_type: 任务类型（knowledge_search/create_calendar/send_email/read_email/other）
            tool_name: 实际调用的 Tool 名称
            status: 任务状态（待处理/进行中/等待确认/已完成/已取消）

        Returns:
            {
                "success": bool,
                "data": {"record_id": str, "raw": dict} | None,
                "message": str
            }
        """
        headers = self.get_headers()

        url = (
            f"{self.BASE_URL}"
            f"/bitable/v1/apps/"
            f"{self.bitable_app_token}"
            f"/tables/"
            f"{self.table_id}"
            f"/records"
        )

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        payload = {
            "fields": {
                "任务名称": task_name,
                "任务类型": task_type,
                "调用工具": tool_name,
                "状态": status,
                "创建时间": current_time,
            }
        }

        response = httpx.post(url=url, headers=headers, json=payload, timeout=20)
        result = response.json()

        if result.get("code") != 0:
            return {
                "success": False,
                "error": result.get("msg"),
                "message": f"创建任务记录失败: {result.get('msg')}",
            }

        record_id = result.get("data", {}).get("record", {}).get("record_id")

        return {
            "success": True,
            "data": {"record_id": record_id, "raw": result},
            "message": "飞书任务记录创建成功",
        }

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def update_task_status(self, record_id: str, status: str) -> dict:
        """
        更新飞书任务执行状态

        Args:
            record_id: 多维表格记录ID
            status: 新状态（待处理/进行中/等待确认/已完成/已取消）

        Returns:
            {
                "success": bool,
                "data": dict | None,
                "message": str
            }
        """
        headers = self.get_headers()

        url = (
            f"{self.BASE_URL}"
            f"/bitable/v1/apps/"
            f"{self.bitable_app_token}"
            f"/tables/"
            f"{self.table_id}"
            f"/records/"
            f"{record_id}"
        )

        execute_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        payload = {"fields": {"状态": status, "执行时间": execute_time}}

        response = httpx.put(url=url, headers=headers, json=payload, timeout=20)
        result = response.json()

        if result.get("code") != 0:
            return {
                "success": False,
                "error": result.get("msg"),
                "message": f"更新任务状态失败: {result.get('msg')}",
            }

        return {
            "success": True,
            "data": result,
            "message": f"任务状态已更新为: {status}",
        }

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def create_calendar_event(
        self, summary: str, start_time: str, end_time: str
    ) -> dict:
        """
        创建飞书日历事件

        Args:
            summary:
                日程标题

            start_time:
                开始时间
                格式:
                YYYY-MM-DD HH:MM

            end_time:
                结束时间
                格式:
                YYYY-MM-DD HH:MM

        Returns:
            飞书API返回结果
        """

        if not self.calendar_id:
            return {"success": False, "error": "缺少 FEISHU_CALENDAR_ID"}

        headers = self.get_headers()

        url = f"{self.BASE_URL}/calendar/v4/calendars/{self.calendar_id}/events"

        start_timestamp = self.datetime_to_timestamp(start_time)

        end_timestamp = self.datetime_to_timestamp(end_time)

        payload = {
            "summary": summary,
            "start_time": {"timestamp": str(start_timestamp)},
            "end_time": {"timestamp": str(end_timestamp)},
        }

        response = httpx.post(url=url, headers=headers, json=payload, timeout=20)

        result = response.json()

        print(result)

        if result.get("code") != 0:
            return {"success": False, "error": f"创建日历失败:{result.get('msg')}"}

        return {"success": True, "data": result, "message": "飞书日历创建成功"}


if __name__ == "__main__":
    """
    模块自测入口（Development Only）

    用于开发阶段验证：
    - Token 获取
    - 飞书接口
    - 多维表格
    - 飞书日历

    正式项目不会执行这里。
    """

    client = FeishuClient()

    print("=" * 50)
    print("测试获取 Token")
    print("=" * 50)

    token_result = client.get_tenant_access_token()

    if token_result["success"]:
        print(token_result["message"])
        print("Token:", token_result["data"][:20] + "...")
    else:
        print("[失败]", token_result["error"])

    print()

    print()
    print("=" * 50)
    print("测试创建任务记录")
    print("=" * 50)

    record_result = client.add_task_record(
        task_name="测试任务-发邮件",
        task_type="send_email",
        tool_name="send_email",
        status="待处理",
    )

    if record_result["success"]:
        print(record_result["message"])
        print("Record ID:", record_result["data"]["record_id"])
        print(record_result["data"]["raw"])

        # 测试更新状态
        print()
        print("=" * 50)
        print("测试更新任务状态")
        print("=" * 50)

        update_result = client.update_task_status(
            record_id=record_result["data"]["record_id"], status="已完成"
        )

        if update_result["success"]:
            print(update_result["message"])
            print(update_result["data"])
        else:
            print("[失败]", update_result["error"])
    else:
        print("[失败]", record_result["error"])

    print()

    print("=" * 50)
    print("测试创建飞书日历")
    print("=" * 50)

    calendar_result = client.create_calendar_event(
        summary="Calendar Success Return测试",
        start_time="2026-07-24 14:00",
        end_time="2026-07-24 15:00",
    )

    if calendar_result["success"]:
        print(calendar_result["message"])
        print(calendar_result["data"])
    else:
        print("[失败]", calendar_result["error"])
