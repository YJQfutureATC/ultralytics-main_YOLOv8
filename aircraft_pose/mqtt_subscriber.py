"""Small MQTT receiver for checking six-DoF pose messages."""

from __future__ import annotations

import argparse
import json

from .mqtt import MqttTextPublisher
from .risk import calculate_current_risk, confirm_risk_alert
from .window import PoseWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print aircraft pose MQTT messages")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default="aircraft/pose/6d")
    parser.add_argument("--window-frames", type=int, default=150)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--alert-warning-frames", type=int, default=5)
    parser.add_argument("--alert-danger-frames", type=int, default=3)
    parser.add_argument("--alert-topic", default="aircraft/risk/alert")
    parser.add_argument("--username")
    parser.add_argument("--password")
    args = parser.parse_args(argv)
    window = PoseWindow(args.window_frames, args.window_seconds)
    alert_publisher = None

    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError("Install paho-mqtt first: pip install paho-mqtt") from exc

    def on_connect(client, userdata, flags, rc):
        if rc != 0:
            raise RuntimeError(f"MQTT connection failed with code {rc}")
        client.subscribe(args.topic)
        print(f"Listening on mqtt://{args.host}:{args.port}/{args.topic}", flush=True)

    def on_message(client, userdata, message):
        payload = message.payload.decode("utf-8", errors="replace")
        try:
            record = json.loads(payload)
        except json.JSONDecodeError:
            print(f"Invalid JSON: {payload}", flush=True)
            return
        if not isinstance(record, dict):
            print(f"Invalid pose record: {payload}", flush=True)
            return
        window.append(record)
        summary = window.summary()
        risk = calculate_current_risk(record)
        alert = confirm_risk_alert(
            window.records(),
            warning_frames=args.alert_warning_frames,
            danger_frames=args.alert_danger_frames,
        )
        if alert_publisher is None:
            pass
        elif alert.active:
            alert_payload = json.dumps(
                {
                    "frame": summary.latest_frame,
                    "status": record.get("status"),
                    "alert": True,
                    "alert_level": alert.level,
                    "alert_streak": alert.streak,
                    "alert_reasons": list(alert.reasons),
                    "risk_score": risk.score,
                    "risk_level": risk.level,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            alert_publisher(alert_payload)
        print(
            f"window={summary.size}/{args.window_frames} "
            f"span={summary.duration_s:.2f}s frame={summary.latest_frame} "
            f"status={record.get('status')} "
            f"risk={risk.score:.2f} level={risk.level} reasons={risk.reason_text} "
            f"alert={int(alert.active)} alert_level={alert.level} "
            f"alert_streak={alert.streak} alert_reasons={alert.reason_text}",
            flush=True,
        )

    client = mqtt.Client()
    if args.alert_topic:
        alert_publisher = MqttTextPublisher(
            args.host,
            port=args.port,
            topic=args.alert_topic,
            username=args.username,
            password=args.password,
        )
    if args.username is not None:
        client.username_pw_set(args.username, args.password)
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(args.host, args.port, 60)
        client.loop_forever()
    finally:
        if alert_publisher is not None:
            alert_publisher.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
