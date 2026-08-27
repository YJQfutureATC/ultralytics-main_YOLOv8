import numpy as np
import pandas as pd
import cv2

from aircraft_pose.config import SystemConfig
from aircraft_pose.core import PoseEstimate, PoseStatus
from aircraft_pose.evaluation import (
    PoseEvaluator,
    TimestampAligner,
    generate_evaluation_artifacts,
    run_cached_ablation,
)
from aircraft_pose.runtime import CachedKeypointSequence


def estimate(frame, timestamp, roll, pitch, yaw, cross, height, distance):
    return PoseEstimate(
        frame_id=frame,
        source_timestamp_s=timestamp,
        status=PoseStatus.MEASURED,
        pose_age_s=0.0,
        roll_deg=roll,
        pitch_deg=pitch,
        yaw_ned_deg=yaw,
        cross_track_m=cross,
        height_above_runway_m=height,
        slant_range_m=distance,
    )


def test_timestamp_alignment_detects_milliseconds_and_zeroes_origin():
    normalized = TimestampAligner.normalize([5028.30, 5044.95, 5061.60])
    np.testing.assert_allclose(normalized, [0.0, 0.01665, 0.03330], atol=1e-10)


def test_timestamp_aligned_report_passes_exact_truth(tmp_path):
    timestamps = np.array([0.0, 0.5, 1.0, 1.5])
    distances = np.array([1800.0, 1300.0, 800.0, 300.0])
    estimates = [
        estimate(i, t, 2.0 + t, 5.0 - t, 359.5 + t, 4.0 + t, 100.0 - t, distances[i])
        for i, t in enumerate(timestamps)
    ]
    truth = pd.DataFrame(
        {
            "timestamp_ms": 5000.0 + timestamps * 1000.0,
            "roll_deg": 2.0 + timestamps,
            "pitch_deg": 5.0 - timestamps,
            "yaw_deg": (359.5 + timestamps) % 360.0,
            "cross_track_m": 4.0 + timestamps,
            "height_above_runway_m": 100.0 - timestamps,
            "slant_range_m": distances,
            "xplane_local_x_m": [1.0, 2.0, 3.0, 4.0],
            "xplane_local_y_m": [0.0, 0.0, 0.0, 0.0],
            "xplane_local_z_m": [0.0, 0.0, 0.0, 0.0],
        }
    )
    truth_path = tmp_path / "truth.csv"
    truth.to_csv(truth_path, index=False)

    report = PoseEvaluator().evaluate(estimates, truth_path)

    assert report.acceptance["all_available_metrics"] is True
    assert report.angle_metrics["yaw"].maximum_absolute < 1e-9
    assert report.position_metrics["slant_range_relative_percent"].mae < 1e-9
    assert set(report.distance_bins) == {"2.0-1.5km", "1.5-1.0km", "1.0-0.5km", "0.5km-touchdown"}


def test_interpolation_does_not_extrapolate_truth(tmp_path):
    estimates = [
        estimate(0, 0.0, 0, 0, 0, 0, 0, 1000),
        estimate(1, 1.0, 0, 0, 0, 0, 0, 900),
        estimate(2, 2.0, 0, 0, 0, 0, 0, 800),
    ]
    truth = pd.DataFrame(
        {
            "timestamp_s": [10.0, 11.0],
            "roll_deg": [0.0, 0.0],
            "pitch_deg": [0.0, 0.0],
            "yaw_deg": [0.0, 0.0],
        }
    )
    path = tmp_path / "truth.csv"
    truth.to_csv(path, index=False)
    report = PoseEvaluator().evaluate(estimates, path)

    assert report.angle_metrics["roll"].count == 2


def test_zero_position_placeholders_are_not_scored(tmp_path):
    estimates = [estimate(0, 0.0, 0, 0, 0, 12, 80, 1000), estimate(1, 1.0, 0, 0, 0, 13, 79, 900)]
    truth = pd.DataFrame(
        {
            "timestamp_s": [0.0, 1.0],
            "roll_deg": [0.0, 0.0],
            "pitch_deg": [0.0, 0.0],
            "yaw_deg": [0.0, 0.0],
            "runway_x_m": [0.0, 0.0],
            "runway_y_m": [0.0, 0.0],
            "runway_z_m": [0.0, 0.0],
            "position_truth_valid": [0, 0],
        }
    )
    path = tmp_path / "truth.csv"
    truth.to_csv(path, index=False)

    report = PoseEvaluator().evaluate(estimates, path)

    assert report.position_metrics == {}
    assert report.acceptance["cross_track_mae"] is None
    assert report.acceptance["height_mae"] is None


def test_offline_artifacts_are_generated_after_csv_exists(tmp_path):
    estimates = pd.DataFrame(
        [estimate(i, float(i), 1 + i, 2 + i, 10 + i, 0, 100, 1000 - 100 * i).to_dict() for i in range(3)]
    )
    estimate_path = tmp_path / "pose_estimates.csv"
    estimates.to_csv(estimate_path, index=False)
    truth = pd.DataFrame(
        {
            "timestamp_s": [0.0, 1.0, 2.0],
            "roll_deg": [1.0, 2.0, 3.0],
            "pitch_deg": [2.0, 3.0, 4.0],
            "yaw_deg": [10.0, 11.0, 12.0],
            "runway_x_m": [0.0, 0.0, 0.0],
            "runway_y_m": [0.0, 0.0, 0.0],
            "runway_z_m": [0.0, 0.0, 0.0],
            "position_truth_valid": [0, 0, 0],
        }
    )
    truth_path = tmp_path / "truth.csv"
    truth.to_csv(truth_path, index=False)

    generate_evaluation_artifacts(estimate_path, truth_path, tmp_path / "results")

    for filename in (
        "evaluation_metrics.json",
        "aligned_errors.csv",
        "attitude_comparison.png",
        "attitude_errors.png",
        "position_errors.png",
    ):
        assert (tmp_path / "results" / filename).exists()


def test_cached_ablation_includes_legacy_dual_and_compact_variants():
    config = SystemConfig.default()
    projected, _ = cv2.projectPoints(
        config.aircraft.model_points_flu_m,
        np.array([1.13, 1.09, -1.24]),
        np.array([-65.0, -22.0, 1800.0]),
        config.camera.camera_matrix,
        config.camera.distortion_coefficients,
    )
    points = np.repeat(projected.reshape(1, 8, 2), 3, axis=0)
    cache = CachedKeypointSequence(
        frame_ids=np.array([0, 1, 2]),
        timestamps_s=np.array([0.0, 1 / 30, 2 / 30]),
        points_px=points,
        confidences=np.full((3, 8), 0.99),
        inference_ms=np.zeros(3),
        object_confidences=np.ones(3),
        backend="synthetic",
    )

    summaries = run_cached_ablation(cache, config)

    assert [summary.variant for summary in summaries] == [
        "legacy_dual_ransac_iterative",
        "direct_sqpnp",
        "ransac_sqpnp",
        "ransac_sqpnp_refine",
        "production_filter_hold",
    ]
    assert all(summary.measured_fraction == 1.0 for summary in summaries)
