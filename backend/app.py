"""Minimal HTTP backend for viewing latest aircraft pose and risk state."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .mqtt_client import BackendMqttClient
from .state import BackendState


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the minimal aircraft pose backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mqtt-host", default="localhost")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--pose-topic", default="aircraft/pose/6d")
    parser.add_argument("--alert-topic", default="aircraft/risk/alert")
    parser.add_argument("--mqtt-username")
    parser.add_argument("--mqtt-password")
    parser.add_argument("--no-mqtt", action="store_true", help="Start only the HTTP API, without MQTT subscription")
    args = parser.parse_args(argv)

    state = BackendState()
    mqtt_client = None
    if not args.no_mqtt:
        mqtt_client = BackendMqttClient(
            state,
            host=args.mqtt_host,
            port=args.mqtt_port,
            pose_topic=args.pose_topic,
            alert_topic=args.alert_topic,
            username=args.mqtt_username,
            password=args.mqtt_password,
        )
        mqtt_client.start()

    server = ThreadingHTTPServer((args.host, args.port), _handler(state))
    print(f"Backend listening on http://{args.host}:{args.port}", flush=True)
    if mqtt_client is None:
        print("MQTT subscription disabled", flush=True)
    else:
        print(f"MQTT pose topic: {args.pose_topic}", flush=True)
        print(f"MQTT alert topic: {args.alert_topic}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if mqtt_client is not None:
            mqtt_client.stop()
    return 0


def _handler(state: BackendState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            snapshot = state.snapshot()
            if self.path == "/health":
                self._json({"ok": True})
            elif self.path == "/pose/latest":
                self._json(snapshot["latest_pose"] or {})
            elif self.path == "/risk/latest":
                self._json(snapshot["latest_risk"] or {})
            elif self.path == "/alerts/latest":
                self._json(snapshot["latest_alert"] or {})
            elif self.path == "/alerts/history":
                self._json(snapshot["alert_history"])
            else:
                self.send_error(404, "Not found")

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _json(self, data: Any) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


if __name__ == "__main__":
    raise SystemExit(main())
