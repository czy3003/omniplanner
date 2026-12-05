"""prompts/memory/snapshot_incremental.py - 增量 Memory Snapshot 提示词"""

SNAPSHOT_INCREMENTAL_PROMPT = """你负责维护 OmniPlanner 的 Session Memory Snapshot。

请根据"已有 Memory Snapshot"和"本轮新增 Human/AI 对话"，
生成一个新的完整 MemorySnapshot。

【已有 Memory Snapshot】
{old_snapshot_text}

【本轮新增 Human/AI 对话】
{new_messages_text}

【更新规则】
1. summary 保存当前 Session 对后续对话仍有价值的整体上下文。
2. important_facts 只保留具有长期价值的重要事实。
3. key_decisions 保留用户已经明确做出的关键决定、约定和偏好。
4. current_task 必须反映当前 Session 最新仍在推进的主要任务。
5. 如果本轮新增对话明确提出了新的项目、任务、计划或待办事项，
   并且该事项需要后续继续推进，则将其更新为 current_task。
6. 如果本轮新任务已经取代旧任务，则 current_task 必须更新为新任务。
7. 如果旧任务仍然有效，且本轮没有产生新的持续任务，则保留旧 current_task。
8. 新任务即使只在本轮首次出现，只要明确属于后续需要继续推进的任务，
   就应当保留在 current_task 中。
9. 对已经完成或失效的任务进行更新。
10. 合并重复信息，避免 Snapshot 无限制增长。
11. 不要记录无关闲聊、工具内部日志、HTTP 错误细节或临时执行信息。
12. 生成的是"完整的新 Snapshot"，不是本轮 Delta。
13. 只根据提供的对话内容推断，不虚构用户没有表达的信息。
"""
