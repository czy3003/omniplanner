"""
evaluation/rag/experiment_scripts/progress.py

Lightweight progress reporter for RAG Evaluation.

Shows:
  - current / total
  - percentage
  - elapsed time
  - ETA (optional)
"""

from __future__ import annotations

import time


class ProgressReporter:
    """Reports evaluation progress to stdout."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.current = 0
        self.start_time = time.perf_counter()
        # Simple moving average of per-query duration for ETA.
        self._recent_durations: list[float] = []

    def update(self, current: int | None = None) -> None:
        if current is not None:
            self.current = current
        else:
            self.current += 1

        elapsed = time.perf_counter() - self.start_time
        pct = (self.current / self.total * 100) if self.total else 0.0

        # ETA from average speed so far.
        if self.current > 0:
            avg_per_query = elapsed / self.current
            remaining = self.total - self.current
            eta_seconds = avg_per_query * remaining
        else:
            eta_seconds = 0.0

        print(
            f"[{self.current}/{self.total}] {pct:5.2f}% "
            f"| elapsed: {_format_time(elapsed)}"
            f"{f' | ETA: {_format_time(eta_seconds)}' if eta_seconds > 0 else ''}"
        )

    def finish(self) -> float:
        elapsed = time.perf_counter() - self.start_time
        print(f"[DONE] {self.current}/{self.total} | total: {_format_time(elapsed)}")
        return elapsed


def _format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:5.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes:02d}:{secs:04.1f}"
    hours = minutes // 60
    minutes = minutes % 60
    return f"{hours:02d}:{minutes:02d}:{secs:04.1f}"
