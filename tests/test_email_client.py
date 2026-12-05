"""
tests/test_email_client.py

EmailClientGateway 单元测试。

覆盖：
1. 不支持的邮件服务商返回错误 dict
2. 缺少账户凭证时抛出 ValueError
3. 账户凭证为占位符时抛出 ValueError
4. receiver 语义解析（默认邮箱别名 / 显式邮箱地址）

说明：
- HITL 挂起（SUSPENDED）职责已上移到 core/tools.py 的 send_email
  工具与 core/hitl_manager.py 的 create_email_task，不在本文件覆盖。
- 真实 SMTP/IMAP 收发属于集成测试，不在此文件覆盖。
"""

import pytest
from dotenv import load_dotenv

from tools.email_client import EmailClientGateway

load_dotenv()


# ============================================================
# 1. 不支持的服务商
# ============================================================


def test_send_email_unsupported_provider():
    """
    sender_account 不在 SMTP_CONFIG_ROUTER 中时，
    直接返回包含服务商名称的错误 dict。
    """

    gateway = EmailClientGateway()

    result = gateway.send_email(
        receiver="someone@example.com",
        subject="provider测试",
        content="test",
        sender_account="gmail",
        confirmed=True,
    )

    assert result["success"] is False
    assert "gmail" in result["error"]


# ============================================================
# 2. 账户凭证校验
# ============================================================


def test_get_account_credentials_missing(monkeypatch):
    """账户凭证缺失时抛出 ValueError。"""

    monkeypatch.delenv("EMAIL_163_USER", raising=False)
    monkeypatch.delenv("EMAIL_163_PASSWORD", raising=False)

    gateway = EmailClientGateway()

    with pytest.raises(ValueError):
        gateway._get_account_credentials("163")


def test_get_account_credentials_placeholder(monkeypatch):
    """账户凭证仍为 .env.example 占位符时抛出 ValueError。"""

    monkeypatch.setenv("EMAIL_163_USER", "your_email@163.com")
    monkeypatch.setenv(
        "EMAIL_163_PASSWORD",
        "your_163_smtp_authorization_code",
    )

    gateway = EmailClientGateway()

    with pytest.raises(ValueError):
        gateway._get_account_credentials("163")


# ============================================================
# 3. receiver 语义解析
# ============================================================


def test_resolve_receiver(monkeypatch):
    """
    默认邮箱别名解析为默认邮箱地址；
    具体邮箱地址原样返回。
    """

    gateway = EmailClientGateway()

    monkeypatch.setattr(
        gateway,
        "get_default_email",
        lambda: "default@example.com",
    )

    for alias in [
        "default",
        "默认邮箱",
        "我的默认邮箱",
        "默认邮件",
        "我的默认邮件",
    ]:
        assert gateway.resolve_receiver(alias) == "default@example.com"

    assert gateway.resolve_receiver("someone@example.com") == "someone@example.com"
