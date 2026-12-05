"""
任务生命周期管理模块

负责：
- 创建任务记录（写入飞书多维表格）
- 更新任务状态（待处理 → 进行中 → 已完成/已取消）
- 统一管理任务状态流转
"""

# 注意：此文件不是用来做【任务规划】的，【任务规划】再extractor.py中实现
from tools.feishu_client import FeishuClient


class TaskManager:
    """
    任务管理器

    封装飞书多维表格的任务记录操作，提供统一的任务生命周期管理接口。
    """

    # 任务类型常量
    TASK_TYPE_KNOWLEDGE_SEARCH = "knowledge_search"
    TASK_TYPE_CREATE_CALENDAR = "create_calendar"
    TASK_TYPE_SEND_EMAIL = "send_email"
    TASK_TYPE_READ_EMAIL = "read_email"
    TASK_TYPE_OTHER = "other"

    # 任务状态常量
    STATUS_PENDING = "待处理"
    STATUS_IN_PROGRESS = "进行中"
    STATUS_WAITING_CONFIRM = "等待确认"
    STATUS_COMPLETED = "已完成"
    STATUS_CANCELLED = "已取消"

    def __init__(self, client: FeishuClient | None = None):
        """
        初始化任务管理器

        Args:
            client: 飞书客户端实例，如果为 None 则自动创建
        """
        self.client = client or FeishuClient()

    def create_task(
        self,
        task_name: str,
        task_type: str = TASK_TYPE_OTHER,
        tool_name: str = "",
        status: str = STATUS_PENDING,
    ) -> dict:
        """
        创建任务记录。

        TaskManager 负责隔离飞书日志层异常。
        飞书日志创建失败只返回失败结果，不向业务执行层抛出异常。
        """

        try:
            result = self.client.add_task_record(
                task_name=task_name,
                task_type=task_type,
                tool_name=tool_name,
                status=status,
            )

        except Exception as exc:
            return {
                "success": False,
                "record_id": None,
                "data": None,
                "message": "创建任务记录时发生异常",
                "error": str(exc),
            }

        if not result.get("success"):
            return {
                "success": False,
                "record_id": None,
                "data": None,
                "message": result.get(
                    "message",
                    "创建任务失败",
                ),
                "error": result.get("error"),
            }

        data = result.get("data") or {}

        return {
            "success": True,
            "record_id": data.get("record_id"),
            "data": data.get("raw"),
            "message": result.get(
                "message",
                "任务记录创建成功",
            ),
            "error": None,
        }

    def update_status(
        self,
        record_id: str,
        status: str,
    ) -> dict:
        """
        更新任务状态。

        TaskManager 负责隔离飞书日志层异常。
        飞书状态更新失败只返回失败结果，不影响业务任务本身。
        """

        if not record_id:
            return {
                "success": False,
                "data": None,
                "message": "更新失败：record_id 不能为空",
                "error": "EMPTY_RECORD_ID",
            }

        try:
            result = self.client.update_task_status(
                record_id=record_id,
                status=status,
            )

        except Exception as exc:
            return {
                "success": False,
                "data": None,
                "message": "更新任务状态时发生异常",
                "error": str(exc),
            }

        if not result.get("success"):
            return {
                "success": False,
                "data": None,
                "message": result.get(
                    "message",
                    "更新任务状态失败",
                ),
                "error": result.get("error"),
            }

        return {
            "success": True,
            "data": result.get("data"),
            "message": result.get(
                "message",
                f"任务状态已更新为: {status}",
            ),
            "error": None,
        }

    def mark_as_in_progress(self, record_id: str) -> dict:
        """
        标记任务为"进行中"

        Args:
            record_id: 多维表格记录ID
        """
        return self.update_status(record_id, self.STATUS_IN_PROGRESS)

    def mark_as_completed(self, record_id: str) -> dict:
        """
        标记任务为"已完成"

        Args:
            record_id: 多维表格记录ID
        """
        return self.update_status(record_id, self.STATUS_COMPLETED)

    def mark_as_cancelled(self, record_id: str) -> dict:
        """
        标记任务为"已取消"

        Args:
            record_id: 多维表格记录ID
        """
        return self.update_status(record_id, self.STATUS_CANCELLED)

    def mark_as_waiting_confirm(self, record_id: str) -> dict:
        """
        标记任务为"等待确认"（HITL 挂起时使用）

        Args:
            record_id: 多维表格记录ID
        """
        return self.update_status(record_id, self.STATUS_WAITING_CONFIRM)


if __name__ == "__main__":
    """
    模块自测入口

    测试任务管理器的完整生命周期：
    创建 → 进行中 → 已完成
    """
    import time

    print("=" * 60)
    print("TaskManager 自测")
    print("=" * 60)

    manager = TaskManager()

    # 测试 1: 创建任务
    print("\n[测试1] 创建任务")
    print("-" * 40)

    create_result = manager.create_task(
        task_name="TaskManager测试-完整生命周期",
        task_type=TaskManager.TASK_TYPE_SEND_EMAIL,
        status=TaskManager.STATUS_PENDING,
    )

    if not create_result["success"]:
        print(f"❌ 创建失败: {create_result.get('error')}")
        print(f"   Message: {create_result.get('message')}")
        exit(1)

    record_id = create_result["record_id"]
    print("✅ 创建成功")
    print(f"   Record ID: {record_id}")
    print(f"   Message: {create_result['message']}")

    # 测试 2: 更新为"进行中"
    print("\n[测试2] 更新状态 → 进行中")
    print("-" * 40)

    progress_result = manager.mark_as_in_progress(record_id)

    if not progress_result["success"]:
        print(f"❌ 更新失败: {progress_result.get('error')}")
        print(f"   Message: {progress_result.get('message')}")
    else:
        print("✅ 更新成功")
        print(f"   Message: {progress_result['message']}")

    # 模拟执行时间
    print("\n   ⏳ 模拟任务执行中...")
    time.sleep(0.5)

    # 测试 3: 更新为"已完成"
    print("\n[测试3] 更新状态 → 已完成")
    print("-" * 40)

    complete_result = manager.mark_as_completed(record_id)

    if not complete_result["success"]:
        print(f"❌ 更新失败: {complete_result.get('error')}")
        print(f"   Message: {complete_result.get('message')}")
    else:
        print("✅ 更新成功")
        print(f"   Message: {complete_result['message']}")

    print("\n" + "=" * 60)
    print("🎉 测试完成！请前往飞书多维表格查看记录")
    print("   - 应有一条记录，状态为'已完成'")
    print("   - 创建时间 和 执行时间 都有具体时间值")
    print("=" * 60)
