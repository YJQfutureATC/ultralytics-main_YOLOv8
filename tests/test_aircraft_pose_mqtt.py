import json

from aircraft_pose.core import PoseEstimate, PoseStatus
from aircraft_pose.mqtt import pose_payload
from aircraft_pose.risk import calculate_current_risk, confirm_risk_alert
from aircraft_pose.window import PoseWindow


def test_pose_payload_is_json_and_converts_nan_to_null():
    payload = pose_payload(
        PoseEstimate(
            frame_id=7,
            source_timestamp_s=1.25,
            status=PoseStatus.MEASURED,
            pose_age_s=0.0,
            roll_deg=float("nan"),
            pitch_deg=2.5,
            yaw_ned_deg=269.0,
            runway_x_m=-100.0,
            runway_y_m=3.0,
            runway_z_m=-4.0,
        )
    )

    data = json.loads(payload)

    assert data["frame"] == 7
    assert data["status"] == "measured"
    assert data["roll_deg"] is None
    assert data["pitch_deg"] == 2.5
    assert data["yaw_ned_deg"] == 269.0
    assert data["runway_x_m"] == -100.0


def test_pose_window_keeps_recent_frames_and_time_span():
    window = PoseWindow(max_frames=4, max_seconds=2.0)

    for frame in range(5):
        window.append({"frame": frame, "source_timestamp_s": float(frame)})

    records = window.records()

    assert [record["frame"] for record in records] == [2, 3, 4]
    assert window.summary().size == 3
    assert window.summary().latest_frame == 4
    assert window.summary().duration_s == 2.0


def test_calculate_current_risk_flags_warning_reasons():
    risk = calculate_current_risk(
        {
            "status": "measured",
            "pose_valid": True,
            "roll_deg": 12.0,
            "pitch_deg": 2.0,
            "runway_relative_yaw_deg": 6.0,
            "cross_track_m": 5.0,
        }
    )

    assert risk.level == "warning"
    assert risk.reasons == ("roll_deg", "runway_relative_yaw_deg")


def test_calculate_current_risk_marks_invalid_pose():
    risk = calculate_current_risk({"status": "invalid", "pose_valid": False})

    assert risk.level == "invalid"
    assert risk.reason_text == "pose_invalid"


def test_confirm_risk_alert_waits_for_consecutive_warning_frames():
    records = [
        {"status": "measured", "pose_valid": True, "roll_deg": value}
        for value in (12.0, 12.0, 2.0, 12.0, 12.0)
    ]

    alert = confirm_risk_alert(records, warning_frames=3)

    assert not alert.active
    assert alert.streak == 2


def test_confirm_risk_alert_flags_consecutive_danger_frames():
    records = [
        {"status": "measured", "pose_valid": True, "roll_deg": value}
        for value in (21.0, 22.0, 23.0)
    ]

    alert = confirm_risk_alert(records, danger_frames=3)

    assert alert.active
    assert alert.level == "danger"
    assert alert.streak == 3
