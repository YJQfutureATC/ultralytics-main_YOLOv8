"""MQTT publishing helpers for streaming pose estimates."""

from __future__ import annotations

import json
import math
from typing import Any

from .core import PoseEstimate


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def pose_payload(estimate: PoseEstimate) -> str:
    """Return a compact JSON payload for one six-DoF pose estimate."""
    data = {
        key: _json_safe(value)
        for key, value in estimate.to_dict(include_matrices=False).items()
    }
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class MqttPosePublisher:
    def __init__(
        self,
        host: str,
        *,
        port: int = 1883,
        topic: str = "aircraft/pose/6d",
        username: str | None = None,
        password: str | None = None,
        qos: int = 0,
    ) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError(
                "MQTT output needs paho-mqtt. Install it with: pip install paho-mqtt"
            ) from exc

        self.topic = topic
        self.qos = qos
        self.client = mqtt.Client()
        if username is not None:
            self.client.username_pw_set(username, password)
        self.client.connect(host, int(port), 60)
        self.client.loop_start()

    def __call__(self, estimate: PoseEstimate) -> None:
        self.client.publish(self.topic, pose_payload(estimate), qos=self.qos)

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


class MqttTextPublisher:
    def __init__(
        self,
        host: str,
        *,
        port: int = 1883,
        topic: str = "aircraft/risk/alert",
        username: str | None = None,
        password: str | None = None,
        qos: int = 0,
    ) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError(
                "MQTT output needs paho-mqtt. Install it with: pip install paho-mqtt"
            ) from exc

        self.topic = topic
        self.qos = qos
        self.client = mqtt.Client()
        if username is not None:
            self.client.username_pw_set(username, password)
        self.client.connect(host, int(port), 60)
        self.client.loop_start()

    def __call__(self, payload: str) -> None:
        self.client.publish(self.topic, payload, qos=self.qos)

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()
