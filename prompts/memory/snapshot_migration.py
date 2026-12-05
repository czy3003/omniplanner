"""prompts/memory/snapshot_migration.py - Migration Snapshot 提示词"""

SNAPSHOT_MIGRATION_PROMPT = """你负责为 OmniPlanner 创建 Session Memory Migration Snapshot。

源 Session：
{source_session_id}

请根据该 Session 的完整 Raw History，
生成一个可以被新 Session 继续使用的完整 MemorySnapshot。

【完整 Raw History】
{history_text}

【要求】
1. summary 概括整个 Session 中对后续对话最有价值的上下文。
2. important_facts 保留重要事实。
3. key_decisions 保留已经形成的关键决策、约定和用户偏好。
4. current_task 保留当前仍需要继续推进的任务。
5. 删除无关闲聊和临时信息。
6. 合并重复内容。
7. 不记录工具内部实现细节。
8. 不虚构用户没有表达的信息。
9. 输出完整 MemorySnapshot。
"""
