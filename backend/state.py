"""In-memory state for the minimal backend example."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class BackendState:
    latest_pose: dict[str, Any] | None = None
    latest_risk: dict[str, Any] | None = None
    latest_alert: dict[str, Any] | None = None
    alert_history: list[dict[str, Any]] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def update_pose(self, pose: dict[str, Any], risk: dict[str, Any]) -> None:
        with self._lock:
            self.latest_pose = dict(pose)
            self.latest_risk = dict(risk)

    def update_alert(self, alert: dict[str, Any]) -> None:
        with self._lock:
            self.latest_alert = dict(alert)
            self.alert_history.append(dict(alert))
            del self.alert_history[:-100]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "latest_pose": self.latest_pose,
                "latest_risk": self.latest_risk,
                "latest_alert": self.latest_alert,
                "alert_history": list(self.alert_history),
            }
