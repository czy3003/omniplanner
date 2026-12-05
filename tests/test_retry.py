"""
Day13: retry middleware tests
"""

from unittest.mock import patch

from utils.retry import retry_on_exception, retry_on_rate_limit


def test_rate_limit_retry_success_after_retries(capsys):
    """
    429 -> 429 -> 成功

    验证：
    - 会进行两次重试
    - 退避时间为 1s -> 2s
    - 最终成功
    """

    call_count = 0

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def fake_api():
        nonlocal call_count
        call_count += 1

        if call_count < 3:
            return {
                "success": False,
                "code": 429,
                "msg": "Too Many Requests",
            }

        return {
            "success": True,
            "data": "ok",
        }

    with patch("utils.retry.time.sleep") as mock_sleep:
        result = fake_api()

    assert result["success"] is True
    assert call_count == 3

    mock_sleep.assert_any_call(1)
    mock_sleep.assert_any_call(2)
    assert mock_sleep.call_count == 2

    captured = capsys.readouterr()

    assert "第1次重试，等待1秒" in captured.out
    assert "第2次重试，等待2秒" in captured.out


def test_rate_limit_retry_exhausted(capsys):
    """
    连续 429：

    第一次执行
    第1次重试
    第2次重试
    第3次重试
    第4次仍失败

    验证：
    - 总执行次数为 4
    - sleep 为 1 / 2 / 4
    - 最终返回失败结果
    """

    call_count = 0

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def fake_api():
        nonlocal call_count
        call_count += 1

        return {
            "success": False,
            "code": 429,
            "msg": "Too Many Requests",
        }

    with patch("utils.retry.time.sleep") as mock_sleep:
        result = fake_api()

    assert call_count == 4
    assert result["success"] is False
    assert result["code"] == 429

    assert mock_sleep.call_count == 3
    mock_sleep.assert_any_call(1)
    mock_sleep.assert_any_call(2)
    mock_sleep.assert_any_call(4)

    captured = capsys.readouterr()

    assert "第1次重试，等待1秒" in captured.out
    assert "第2次重试，等待2秒" in captured.out
    assert "第3次重试，等待4秒" in captured.out
    assert "达到最大重试次数" in captured.out


def test_exception_rate_limit_retry():
    """
    异常信息中包含 429 时也应该触发重试。
    """

    call_count = 0

    @retry_on_rate_limit(max_retries=3, base_delay=1)
    def fake_api():
        nonlocal call_count
        call_count += 1

        raise Exception("HTTP 429 Too Many Requests")

    with patch("utils.retry.time.sleep") as mock_sleep:
        result = fake_api()

    assert call_count == 4
    assert result["success"] is False
    assert "429" in result["error"]

    assert mock_sleep.call_count == 3


def test_email_exception_retry():
    """
    SMTP 临时异常：

    前两次失败
    第三次成功

    验证基础异常重试逻辑。
    """

    call_count = 0

    @retry_on_exception(max_retries=3, base_delay=1)
    def fake_smtp():
        nonlocal call_count
        call_count += 1

        if call_count < 3:
            raise ConnectionError("SMTP connection temporarily failed")

        return {
            "success": True,
            "message": "邮件发送成功",
        }

    with patch("utils.retry.time.sleep") as mock_sleep:
        result = fake_smtp()

    assert result["success"] is True
    assert call_count == 3

    assert mock_sleep.call_count == 2
    mock_sleep.assert_any_call(1)
    mock_sleep.assert_any_call(2)
