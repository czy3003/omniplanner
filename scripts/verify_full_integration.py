"""Explicit opt-in Full acceptance. Writes only when --allow-writes is passed.

Run from omniplanner with uv run python -m scripts.verify_full_integration
--allow-writes --receiver YOUR_TEST_MAILBOX. Private raw evidence goes to TEMP.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-writes", action="store_true")
    parser.add_argument("--receiver", required=True)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--calendar-start", help="Local system time: YYYY-MM-DD HH:MM")
    args = parser.parse_args()
    if not args.allow_writes:
        parser.error(
            "Explicit --allow-writes is required; "
            "this creates real email/calendar/log entries."
        )
    run_id = "molten_acceptance_" + uuid4().hex[:10]
    start = (
        datetime.strptime(args.calendar_start, "%Y-%m-%d %H:%M")
        if args.calendar_start
        else (datetime.now() + timedelta(days=1)).replace(
            hour=15,
            minute=0,
            second=0,
            microsecond=0,
        )
    )
    end = start + timedelta(minutes=30)
    private = Path(tempfile.gettempdir()) / "omniplanner-full-evidence" / run_id
    private.mkdir(parents=True)
    evidence = []

    def call(path, payload, label):
        began = datetime.now()
        response = requests.post(args.api + path, json=payload, timeout=240)
        response.raise_for_status()
        data = response.json()
        (private / f"{len(evidence):02d}-{label}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary = {
            "case": label,
            "status": data.get("status"),
            "tools": [
                {"name": t["tool_name"], "success": t["success"]}
                for t in data.get("task_results", [])
            ],
            "usage": data.get("token_usage"),
            "elapsed": round((datetime.now() - began).total_seconds(), 2),
        }
        evidence.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return data

    instruction = (
        "这是OmniPlanner联调测试。请依次完成："
        "1.查询私有知识库报销规范中的餐补标准；"
        f"2.使用126邮箱把餐补标准简要发送给{args.receiver}，"
        f"邮件主题为OmniPlanner联调测试-{run_id}；"
        f"3.创建一个{start:%Y-%m-%d %H:%M}至{end:%Y-%m-%d %H:%M}的飞书日历日程，"
        f"标题为OmniPlanner联调测试-{run_id}。不要邀请任何其他参会人。"
    )
    data = call(
        "/api/v1/agent/run",
        {
            "session_id": run_id,
            "instruction": instruction,
            "token_config": {
                name: False
                for name in [
                    "query_rewrite",
                    "rag_context_compression",
                    "tool_response_compression",
                    "error_message_compression",
                    "conversation_history_compression",
                ]
            },
        },
        "rag-email-calendar",
    )
    seen = set()
    while data.get("status") == "SUSPENDED":
        tid = data["task_id"]
        if tid in seen or len(seen) >= 3:
            raise RuntimeError("Unexpected repeated approval; no retry performed")
        seen.add(tid)
        pending = requests.get(
            args.api + f"/api/v1/sessions/{run_id}/pending", timeout=10
        ).json()
        matching = [p for p in pending.get("tasks", []) if p["task_id"] == tid]
        if not matching or matching[0]["receiver"].lower() != args.receiver.lower():
            raise RuntimeError("Approval receiver mismatch; no send performed")
        data = call(
            "/api/v1/agent/confirm",
            {"task_id": tid, "session_id": run_id, "user_action": "approved"},
            "approve-and-resume",
        )
    if data.get("status") != "COMPLETED":
        raise RuntimeError(
            "Compound task did not complete; "
            "inspect private evidence, do not retry blindly"
        )
    call(
        "/api/v1/agent/run",
        {
            "session_id": run_id,
            "instruction": "谢谢，请用一句话概括你刚才完成的事情，不要调用工具。",
        },
        "same-session-followup",
    )
    call(
        "/api/v1/agent/run",
        {
            "session_id": run_id,
            "instruction": "这是OmniPlanner联调测试。读取我的126邮箱最新3封邮件。",
        },
        "read-126",
    )
    history = requests.get(
        args.api + f"/api/v1/sessions/{run_id}/messages", timeout=15
    ).json()
    print(
        json.dumps(
            {
                "case": "history",
                "messages": len(history.get("messages", [])),
                "session": run_id,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    (private / "history.json").write_text(
        json.dumps(history, ensure_ascii=False), encoding="utf-8"
    )
    (private / "summary.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "Private evidence saved under TEMP/omniplanner-full-evidence/" + run_id,
        flush=True,
    )


if __name__ == "__main__":
    main()
