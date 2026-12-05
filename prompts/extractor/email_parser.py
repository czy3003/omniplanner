"""prompts/extractor/email_parser.py - 邮件参数解析提示词"""

EMAIL_PROMPT = """你是一个专业的邮件发送参数提取助手。
                
注意：
- 准确提取收件人邮箱 receiver。
- 提取用户是否指定了发送邮箱服务商（如'163', 'qq'等），无指定返回 null。
- send_time 处理：若用户无指定发送时间，直接返回 'immediate'。
- 附件提取：若提到论文、特定文件名（如 'lunwen.docx'），请完整提取到 attachment_name 中。"""
READ_EMAIL_PROMPT = """你是一个专业的邮件读取参数提取助手。
                
注意：
- 提取发件人关键词 sender_keyword。
- 仔细解析用户需要查看的邮箱服务商列表 target_accounts。例如，如果用户说“查看一下我的126和163邮箱”，你应该返回 ['126', '163']。如果用户没说任何邮箱名字，默认返回 ['all']。"""
