"""Shared, conservative CNY ledger. Failed calls retain their reservations."""

import json
import threading
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from core.graph import TokenUsageCallback


class BudgetExceeded(RuntimeError):
    pass


class Budget(BaseCallbackHandler):
    raise_error = True

    def __init__(self, path: Path, cap: float = 15):
        self.path, self.cap = path, cap
        self.lock = threading.Lock()
        self.reserved = {}
        self.input = self.output = 0
        self.calls = 0
        self.models = set()
        self.ledger = (
            json.loads(path.read_text("utf-8"))
            if path.exists()
            else {
                "settled_cny": 0.0,
                "reserved_cny": 0.0,
                "cap_cny": cap,
                "pricing": (
                    "2026-12-01 official Flash peak; input 2/output 8 CNY per million"
                ),
            }
        )

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.ledger, ensure_ascii=False, indent=2), "utf-8"
        )

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        # A byte-level token upper bound plus framing reserve, including tool schemas.
        size = len(
            json.dumps(
                [[m.model_dump(mode="json") for m in batch] for batch in messages],
                ensure_ascii=False,
            ).encode("utf-8")
        )
        size += (
            len(
                json.dumps(
                    kwargs.get("invocation_params", {}), default=str, ensure_ascii=False
                ).encode("utf-8")
            )
            + 4096
        )
        reservation = size * 2 / 1_000_000 + 8192 * 8 / 1_000_000
        with self.lock:
            if (
                self.ledger["settled_cny"] + self.ledger["reserved_cny"] + reservation
                > self.cap
            ):
                raise BudgetExceeded("shared CNY budget would be exceeded")
            self.reserved[run_id] = reservation
            self.ledger["reserved_cny"] += reservation
            self.save()

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = TokenUsageCallback._extract_usage(response)
        with self.lock:
            if usage.total:
                self.ledger["reserved_cny"] -= self.reserved.pop(run_id, 0.0)
                self.ledger["settled_cny"] += (
                    usage.input * 2 + usage.output * 8
                ) / 1_000_000
            self.input += usage.input
            self.output += usage.output
            self.calls += 1
            for batch in response.generations:
                for generation in batch:
                    metadata = getattr(
                        getattr(generation, "message", None), "response_metadata", {}
                    )
                    self.models.add(
                        str(
                            metadata.get("model_name", metadata.get("model", "unknown"))
                        )
                    )
            self.save()
