"""Rule-based current risk calculation for six-DoF pose records."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RiskThresholds:
    roll_warning_deg: float = 10.0
    roll_danger_deg: float = 20.0
    pitch_warning_deg: float = 8.0
    pitch_danger_deg: float = 15.0
    runway_yaw_warning_deg: float = 5.0
    runway_yaw_danger_deg: float = 10.0
    cross_track_warning_m: float = 20.0
    cross_track_danger_m: float = 50.0


@dataclass(frozen=True)
class RiskResult:
    score: float
    level: str
    reasons: tuple[str, ...]

    @property
    def reason_text(self) -> str:
        return ",".join(self.reasons) if self.reasons else "none"


@dataclass(frozen=True)
class ConfirmedAlert:
    active: bool
    level: str
    streak: int
    reasons: tuple[str, ...]

    @property
    def reason_text(self) -> str:
        return ",".join(self.reasons) if self.reasons else "none"


def _number(record: dict[str, Any], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric_score(value: float | None, warning: float, danger: float) -> float:
    if value is None or danger <= 0.0:
        return 0.0
    return min(abs(value) / danger, 1.0)


def calculate_current_risk(
    record: dict[str, Any],
    thresholds: RiskThresholds = RiskThresholds(),
) -> RiskResult:
    """Calculate the current-frame risk from one pose JSON record."""

    if record.get("pose_valid") is False or record.get("status") == "invalid":
        return RiskResult(0.0, "invalid", ("pose_invalid",))

    checks = (
        ("roll_deg", _number(record, "roll_deg"), thresholds.roll_warning_deg, thresholds.roll_danger_deg),
        ("pitch_deg", _number(record, "pitch_deg"), thresholds.pitch_warning_deg, thresholds.pitch_danger_deg),
        (
            "runway_relative_yaw_deg",
            _number(record, "runway_relative_yaw_deg"),
            thresholds.runway_yaw_warning_deg,
            thresholds.runway_yaw_danger_deg,
        ),
        ("cross_track_m", _number(record, "cross_track_m"), thresholds.cross_track_warning_m, thresholds.cross_track_danger_m),
    )

    scores = [_metric_score(value, warning, danger) for _, value, warning, danger in checks]
    score = max(scores, default=0.0)
    reasons = tuple(name for name, value, warning, _ in checks if value is not None and abs(value) >= warning)
    if score >= 1.0:
        level = "danger"
    elif reasons:
        level = "warning"
    else:
        level = "normal"
    return RiskResult(score, level, reasons)


def confirm_risk_alert(
    records: list[dict[str, Any]],
    warning_frames: int = 5,
    danger_frames: int = 3,
    thresholds: RiskThresholds = RiskThresholds(),
) -> ConfirmedAlert:
    """Confirm an alert only when recent frames keep reporting risk."""

    risks = [calculate_current_risk(record, thresholds) for record in records]
    danger_streak = _tail_streak(risks, {"danger"})
    if danger_streak >= danger_frames:
        return ConfirmedAlert(True, "danger", danger_streak, risks[-1].reasons)

    warning_streak = _tail_streak(risks, {"warning", "danger"})
    if warning_streak >= warning_frames:
        return ConfirmedAlert(True, "warning", warning_streak, risks[-1].reasons)

    return ConfirmedAlert(False, "none", max(danger_streak, warning_streak), ())


def _tail_streak(risks: list[RiskResult], levels: set[str]) -> int:
    streak = 0
    for risk in reversed(risks):
        if risk.level not in levels:
            break
        streak += 1
    return streak
