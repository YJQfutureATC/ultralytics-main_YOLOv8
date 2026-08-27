"""Sliding-window cache for incoming six-DoF pose records."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable


def _timestamp(record: dict[str, Any]) -> float | None:
    value = record.get("source_timestamp_s", record.get("timestamp_s"))
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class WindowSummary:
    size: int
    latest_frame: Any
    duration_s: float


class PoseWindow:
    """Keep the newest pose records by count and optional source-time span."""

    def __init__(self, max_frames: int = 150, max_seconds: float | None = 5.0) -> None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive.")
        if max_seconds is not None and max_seconds <= 0:
            raise ValueError("max_seconds must be positive.")
        self.max_frames = int(max_frames)
        self.max_seconds = max_seconds
        self._records: deque[dict[str, Any]] = deque(maxlen=self.max_frames)

    def append(self, record: dict[str, Any]) -> None:
        self._records.append(dict(record))
        self._trim_by_time()

    def records(self) -> list[dict[str, Any]]:
        return list(self._records)

    def latest(self) -> dict[str, Any] | None:
        return self._records[-1] if self._records else None

    def summary(self) -> WindowSummary:
        latest = self.latest()
        return WindowSummary(
            size=len(self._records),
            latest_frame=latest.get("frame") if latest else None,
            duration_s=self.duration_s,
        )

    @property
    def duration_s(self) -> float:
        timestamps = [item for item in (_timestamp(record) for record in self._records) if item is not None]
        if len(timestamps) < 2:
            return 0.0
        return max(0.0, timestamps[-1] - timestamps[0])

    def _trim_by_time(self) -> None:
        if self.max_seconds is None or not self._records:
            return
        latest_timestamp = _timestamp(self._records[-1])
        if latest_timestamp is None:
            return
        while len(self._records) > 1:
            oldest_timestamp = _timestamp(self._records[0])
            if oldest_timestamp is None or latest_timestamp - oldest_timestamp <= self.max_seconds:
                break
            self._records.popleft()
