"""
工业级多账户邮件双向网关（收发一体版）。

设计思想：网关策略模式。整合 SMTP（发送）与 IMAP（读取）协议，
支持根据服务商标识（qq/126/163）动态切换节点，并提供针对发件人关键词的语义过滤能力。
"""

import email
import imaplib
import os
import smtplib
from email.header import decode_header
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from dotenv import load_dotenv

from utils.retry import retry_on_exception

# 加载环境变量
load_dotenv()

# ==========================================
# 1. 静态网络路由表 (基础设施)
# ==========================================
SMTP_CONFIG_ROUTER: dict[str, dict[str, any]] = {
    "qq": {"host": "smtp.qq.com", "port": 465, "use_ssl": True},
    "126": {"host": "smtp.126.com", "port": 465, "use_ssl": True},
    "163": {"host": "smtp.163.com", "port": 465, "use_ssl": True},
}

IMAP_CONFIG_ROUTER: dict[str, dict[str, any]] = {
    "qq": {"host": "imap.qq.com", "port": 993, "use_ssl": True},
    "126": {"host": "imap.126.com", "port": 993, "use_ssl": True},
    "163": {"host": "imap.163.com", "port": 993, "use_ssl": True},
}


# ==========================================
# 2. 核心邮件网关类 (Email Gateway)
# ==========================================


class EmailClientGateway:
    """邮件收发一体化中心网关"""

    def __init__(self):
        """初始化邮件网关。"""
        self.default_account = os.getenv(
            "DEFAULT_EMAIL_ACCOUNT",
            "126",
        ).lower()

    def resolve_receiver(self, receiver: str) -> str:
        """
        将用户提供的邮箱语义解析为实际邮箱地址。

        支持：
        - 具体邮箱地址
        - default
        - 默认邮箱
        - 我的默认邮箱
        - 默认邮件
        - 我的默认邮件
        """

        receiver = receiver.strip()

        default_email_aliases = {
            "default",
            "默认邮箱",
            "我的默认邮箱",
            "默认邮件",
            "我的默认邮件",
        }

        if receiver.lower() in default_email_aliases:
            return self.get_default_email()

        return receiver

    def get_default_email(self) -> str:
        """
        获取系统默认邮箱的完整邮箱地址。

        DEFAULT_EMAIL_ACCOUNT 决定默认邮箱账户，
        EMAIL_{ACCOUNT}_USER 保存该账户对应的实际邮箱地址。
        """

        account = self.default_account

        email_address, _ = self._get_account_credentials(account)

        return email_address

    def _get_account_credentials(self, account: str) -> tuple[str, str]:
        """动态加载并校验指定账户凭证配置。"""

        account_upper = account.upper()

        user = os.getenv(f"EMAIL_{account_upper}_USER")
        password = os.getenv(f"EMAIL_{account_upper}_PASSWORD")

        if not user or not password:
            raise ValueError(
                f"账户 [{account}] 未配置，请检查 "
                f"EMAIL_{account_upper}_USER 和 "
                f"EMAIL_{account_upper}_PASSWORD"
            )

        placeholder_values = {
            "your_email@163.com",
            "your_163_smtp_authorization_code",
            "your_email@qq.com",
            "your_qq_smtp_authorization_code",
            "your_email@126.com",
            "your_126_smtp_authorization_code",
        }

        if user in placeholder_values or password in placeholder_values:
            raise ValueError(
                f"账户 [{account}] 尚未完成邮箱配置，请填写真实邮箱账号和授权码"
            )

        return user, password

    def _decode_str(self, s: bytes, charset: str | None) -> str:
        """解析邮件报文中各种奇奇怪怪编码的辅助函数"""
        if not s:
            return ""
        if charset:
            try:
                return s.decode(charset)
            except Exception:
                return s.decode("utf-8", errors="ignore")
        else:
            if isinstance(s, bytes):
                return s.decode("utf-8", errors="ignore")
            return str(s)

    def _parse_header_field(self, raw_header: str) -> str:
        """解析邮件头字段（如主题、发件人等），防止中文乱码"""
        if not raw_header:
            return ""
        decoded_parts = decode_header(raw_header)
        result = ""
        for value, charset in decoded_parts:
            if isinstance(value, bytes):
                result += self._decode_str(value, charset)
            else:
                result += value
        return result

    def _extract_email_body(self, msg: email.message.Message) -> str:
        """递归解析复杂多段邮件，提取出纯文本正文"""
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition"))
                if (
                    content_type == "text/plain"
                    and "attachment" not in content_disposition
                ):
                    payload = part.get_payload(decode=True)
                    body += self._decode_str(payload, part.get_content_charset())
        else:
            payload = msg.get_payload(decode=True)
            body = self._decode_str(payload, msg.get_content_charset())
        return body.strip()

    # ------------------ 发送流 (SMTP) ------------------
    @retry_on_exception(max_retries=3, base_delay=1)
    def _send_email_smtp(
        self,
        smtp_info: dict,
        from_email: str,
        auth_password: str,
        receiver: str,
        message: str,
    ) -> dict:
        """
        执行实际 SMTP 发送。

        SMTP 临时连接异常由 retry_on_exception
        进行指数退避重试。
        """

        server = None
        delivery_started = False

        try:
            if smtp_info["use_ssl"]:
                server = smtplib.SMTP_SSL(
                    smtp_info["host"], smtp_info["port"], timeout=30
                )
            else:
                server = smtplib.SMTP(smtp_info["host"], smtp_info["port"], timeout=30)
                server.starttls()

            server.login(from_email, auth_password)

            delivery_started = True
            server.sendmail(from_email, receiver, message)

            return {"success": True, "message": "邮件发送成功"}

        except (smtplib.SMTPRecipientsRefused, smtplib.SMTPDataError) as exc:
            return {"success": False, "error": f"SMTP明确拒绝投递:{type(exc).__name__}"}
        except Exception:
            if delivery_started:
                return {
                    "success": False,
                    "delivery_unknown": True,
                    "error": "SMTP投递结果不确定，请核对收件箱，禁止自动重试",
                }
            raise
        finally:
            if server is not None:
                try:
                    server.quit()
                except Exception:
                    pass

    def send_email(
        self,
        receiver: str,
        subject: str,
        content: str,
        sender_account: str | None = None,
        attachment_path: str | None = None,
        is_html: bool = False,
        confirmed: bool = False,
    ) -> dict:
        """通用邮件发送函数"""
        target_account = sender_account if sender_account else self.default_account
        target_account = target_account.lower()

        if target_account not in SMTP_CONFIG_ROUTER:
            return {"success": False, "error": f"不支持的邮件服务商:{target_account}"}

        if not confirmed:
            return {"success": False, "error": "邮件发送必须经过服务端人工确认"}

        smtp_info = SMTP_CONFIG_ROUTER[target_account]
        try:
            from_email, auth_password = self._get_account_credentials(target_account)

        except ValueError as e:
            return {"success": False, "error": str(e)}
        print(f"[邮件网关] 正在通过 [{target_account}] 发送邮件给 [{receiver}]...")

        msg = MIMEMultipart("mixed")
        msg["From"] = from_email
        msg["To"] = receiver
        msg["Subject"] = subject

        content_type = "html" if is_html else "plain"
        msg.attach(MIMEText(content, content_type, "utf-8"))

        if attachment_path:
            try:
                filename = os.path.basename(attachment_path)
                with open(attachment_path, "rb") as f:
                    attachment_part = MIMEApplication(f.read())
                attachment_part.add_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
                msg.attach(attachment_part)
                print(f"[邮件网关] 附件挂载成功: {filename}")
            except Exception as e:
                print(f"[邮件网关错误] 附件读取失败: {e}")
                return {"success": False, "error": f"SMTP发送失败:{e!s}"}

        try:
            result = self._send_email_smtp(
                smtp_info=smtp_info,
                from_email=from_email,
                auth_password=auth_password,
                receiver=receiver,
                message=msg.as_string(),
            )

            if result["success"]:
                print("[邮件网关] 投递成功！")

            return result

        except Exception as e:
            return {
                "success": False,
                "delivery_unknown": True,
                "error": f"SMTP投递结果不确定:{type(e).__name__}，请核对后处理",
            }

    # ------------------ 读取流 (IMAP) ------------------
    def read_email(
        self,
        target_accounts: list[str] | None = None,
        sender_keyword: str | None = None,
        max_results: int = 3,
    ) -> dict:
        if target_accounts is None:
            target_accounts = ["all"]
        """
        根据指定的账户列表和关键词，动态拉取并过滤最新邮件
        """
        # 支持 "all" 语义：如果列表包含 'all'，则查询所有配置健全的账户
        accounts_to_query = []
        all_parsed_emails = []
        errors = []

        if "all" in [a.lower() for a in target_accounts]:
            for acc in IMAP_CONFIG_ROUTER:
                try:
                    self._get_account_credentials(acc)
                    accounts_to_query.append(acc)
                except ValueError:
                    continue
        else:
            for account in target_accounts:
                account = account.lower()

                if account not in IMAP_CONFIG_ROUTER:
                    errors.append(
                        f"不支持的邮箱服务商 [{account}]，仅支持 qq、126、163"
                    )
                    continue

                accounts_to_query.append(account)

        for acc in accounts_to_query:
            imap_info = IMAP_CONFIG_ROUTER[acc]
            user_email, auth_password = self._get_account_credentials(acc)
            print(f"\n[邮件网关] 正在通过 IMAP 连接账户 [{user_email}]...")

            mail = None
            try:
                mail = imaplib.IMAP4_SSL(imap_info["host"], imap_info["port"])
                mail.login(user_email, auth_password)

                # ===== 发送 IMAP ID（解决网易系 Unsafe Login）=====
                support_email = os.getenv("IMAP_SUPPORT_EMAIL", user_email)
                id_args = (
                    "name",
                    "OmniPlanner",
                    "version",
                    "1.0.0",
                    "vendor",
                    "OmniPlanner Agent",
                    "support-email",
                    support_email,
                )
                try:
                    if "ID" not in imaplib.Commands:
                        imaplib.Commands["ID"] = ("AUTH",)
                    mail._simple_command("ID", '("' + '" "'.join(id_args) + '")')
                    print(f"[邮件网关] IMAP ID 已发送: support-email={support_email}")
                except Exception as e:
                    print(f"[邮件网关] IMAP ID 发送失败（非致命）: {e}")

                # ===== Step 1: 选择 INBOX =====
                status, data = mail.select("INBOX")
                if status != "OK":
                    error_msg = f"账户 [{user_email}] 选择 INBOX 失败: {data}"
                    print(f"[邮件网关错误] {error_msg}")
                    errors.append(error_msg)
                    continue

                # ===== Step 2: 搜索所有邮件 =====
                status, data = mail.search(None, "ALL")
                if status != "OK":
                    error_msg = f"账户 [{user_email}] 搜索邮件失败: {data}"
                    print(f"[邮件网关错误] {error_msg}")
                    errors.append(error_msg)
                    continue

                mail_ids = data[0].split()
                if not mail_ids:
                    print(f"[邮件网关] 账户 [{user_email}] 收件箱为空")
                    continue

                # 取最新的 max_results * 3 封用于关键词过滤
                latest_ids = mail_ids[::-1][: max_results * 3]
                match_count = 0

                # ===== Step 3: 逐封读取邮件 =====
                for email_id in latest_ids:
                    if match_count >= max_results:
                        break

                    status, msg_data = mail.fetch(email_id, "(RFC822)")
                    if status != "OK":
                        print(f"[邮件网关] 读取邮件 ID {email_id} 失败: {msg_data}")
                        continue

                    raw_email = msg_data[0][1]
                    msg = email.message_from_bytes(raw_email)

                    # 解析元数据
                    subject = self._parse_header_field(msg.get("Subject", ""))
                    sender = self._parse_header_field(msg.get("From", ""))
                    body = self._extract_email_body(msg)

                    # ===== Step 4: 关键词过滤 =====
                    is_match = True
                    if sender_keyword:
                        if (
                            sender_keyword.lower() not in sender.lower()
                            and sender_keyword.lower() not in subject.lower()
                        ):
                            is_match = False

                    if is_match:
                        all_parsed_emails.append({
                            "account": acc,
                            "mailbox": user_email,
                            "sender": sender,
                            "subject": subject,
                            "body_snippet": body[:200] + "..."
                            if len(body) > 200
                            else body,
                        })
                        match_count += 1

                print(f"[邮件网关] 账户 [{user_email}] 匹配到 {match_count} 封邮件")

            except Exception as e:
                error_msg = f"账户 [{acc}] 读取失败: {e!s}"
                print(f"[邮件网关错误] {error_msg}")
                errors.append(error_msg)

            finally:
                # ===== Step 5: 清理连接 =====
                if mail is not None:
                    try:
                        mail.close()
                    except Exception:
                        pass
                    try:
                        mail.logout()
                    except Exception:
                        pass

        return {
            "success": True,
            "data": all_parsed_emails,
            "message": "邮件读取完成",
            "errors": errors,
        }
