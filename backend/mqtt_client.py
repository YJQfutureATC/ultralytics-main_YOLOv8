"""MQTT subscription for the minimal backend example."""

from __future__ import annotations

import json

from aircraft_pose.risk import calculate_current_risk

from .state import BackendState


class BackendMqttClient:
    def __init__(
        self,
        state: BackendState,
        *,
        host: str = "localhost",
        port: int = 1883,
        pose_topic: str = "aircraft/pose/6d",
        alert_topic: str = "aircraft/risk/alert",
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError("Install paho-mqtt first: pip install paho-mqtt") from exc

        self.state = state
        self.pose_topic = pose_topic
        self.alert_topic = alert_topic
        self.client = mqtt.Client()
        if username is not None:
            self.client.username_pw_set(username, password)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.connect(host, int(port), 60)

    def start(self) -> None:
        self.client.loop_start()

    def stop(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()

    def _on_connect(self, client, userdata, flags, rc) -> None:
        if rc != 0:
            raise RuntimeError(f"MQTT connection failed with code {rc}")
        client.subscribe([(self.pose_topic, 0), (self.alert_topic, 0)])

    def _on_message(self, client, userdata, message) -> None:
        try:
            payload = json.loads(message.payload.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        if message.topic == self.pose_topic:
            risk = calculate_current_risk(payload)
            self.state.update_pose(
                payload,
                {
                    "score": risk.score,
                    "level": risk.level,
                    "reasons": list(risk.reasons),
                },
            )
        elif message.topic == self.alert_topic:
            self.state.update_alert(payload)
