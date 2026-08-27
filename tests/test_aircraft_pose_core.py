from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from aircraft_pose.config import FilterConfig, SystemConfig
from aircraft_pose.core import KeypointDetection, PoseEstimator, PoseStatus, SE3ExponentialFilter, SQPnPPoseSolver
from aircraft_pose.geometry import CoordinateConverter, homogeneous_transform


class UnusedBackend:
    def infer(self, frame):
        raise AssertionError("Synthetic tests use process_keypoints directly")


def projected_detection(config, rvec, tvec, *, noise_px=0.0, outlier_index=None):
    points, _ = cv2.projectPoints(
        config.aircraft.model_points_flu_m,
        np.asarray(rvec, dtype=np.float64).reshape(3, 1),
        np.asarray(tvec, dtype=np.float64).reshape(3, 1),
        config.camera.camera_matrix,
        config.camera.distortion_coefficients,
    )
    points = points.reshape(-1, 2)
    if noise_px:
        rng = np.random.default_rng(7)
        points += rng.normal(0.0, noise_px, points.shape)
    if outlier_index is not None:
        points[outlier_index] += np.array([80.0, -55.0])
    return KeypointDetection(points, np.full(len(points), 0.99), backend="synthetic")


def rotation_error_deg(first, second):
    relative = first[:3, :3].T @ second[:3, :3]
    return float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(relative).as_rotvec())))


def test_ransac_sqpnp_recovers_far_range_pose_with_one_outlier():
    config = SystemConfig.default()
    rvec = np.array([1.13, 1.09, -1.24])
    tvec = np.array([-65.0, -22.0, 1800.0])
    detection = projected_detection(config, rvec, tvec, noise_px=0.15, outlier_index=2)
    solver = SQPnPPoseSolver(
        config.camera.camera_matrix,
        config.camera.distortion_coefficients,
        config.aircraft.model_points_flu_m,
        config.solver,
    )
    result = solver.solve(detection.points_px, detection.confidences)
    expected = homogeneous_transform(cv2.Rodrigues(rvec)[0], tvec)

    assert result.success, result.reason
    assert result.number_inliers >= 7
    assert not result.inlier_mask[2]
    assert rotation_error_deg(expected, result.transform_camera_body_flu) < 1.0
    assert np.linalg.norm(result.tvec.reshape(3) - tvec) / np.linalg.norm(tvec) < 0.03


def test_large_valid_pose_change_is_measured_not_rejected():
    config = SystemConfig.default()
    estimator = PoseEstimator(config, backend=UnusedBackend())
    first = projected_detection(config, [1.10, 1.05, -1.20], [-60.0, -20.0, 1600.0], noise_px=0.05)
    changed = projected_detection(config, [1.35, 0.80, -1.45], [-45.0, 15.0, 1520.0], noise_px=0.05)

    first_result = estimator.process_keypoints(first, 0.0)
    changed_result = estimator.process_keypoints(changed, 1.0 / 30.0)

    assert first_result.status is PoseStatus.MEASURED
    assert changed_result.status is PoseStatus.MEASURED
    assert changed_result.rejection_reason == ""
    assert abs(changed_result.raw_roll_deg - first_result.raw_roll_deg) > 5.0


def test_detection_gap_holds_for_200ms_then_invalidates():
    config = SystemConfig.default()
    estimator = PoseEstimator(config, backend=UnusedBackend())
    valid = projected_detection(config, [1.13, 1.09, -1.24], [-65.0, -22.0, 1800.0])
    invalid = KeypointDetection.invalid(8, "no_aircraft_detection")

    assert estimator.process_keypoints(valid, 0.0).status is PoseStatus.MEASURED
    held = estimator.process_keypoints(invalid, 0.2)
    expired = estimator.process_keypoints(invalid, 0.201)

    assert held.status is PoseStatus.HELD
    assert held.pose_age_s == 0.2
    assert held.rejection_reason == "too_few_valid_keypoints"
    assert expired.status is PoseStatus.INVALID


def test_confidence_cascade_never_uses_points_below_final_floor():
    config = SystemConfig.default()
    detection = projected_detection(config, [1.13, 1.09, -1.24], [-65.0, -22.0, 1800.0])
    confidences = np.array([0.9, 0.8, 0.04, 0.03, 0.02, 0.01, 0.0, 0.0])
    solver = SQPnPPoseSolver(
        config.camera.camera_matrix,
        config.camera.distortion_coefficients,
        config.aircraft.model_points_flu_m,
        config.solver,
    )

    result = solver.solve(detection.points_px, confidences)

    assert not result.success
    assert result.reason == "too_few_valid_keypoints"
    assert result.number_selected == 2
    assert result.selected_confidence_threshold == 0.30


def test_confidence_cascade_uses_first_threshold_with_four_points():
    config = SystemConfig.default()
    detection = projected_detection(config, [1.13, 1.09, -1.24], [-65.0, -22.0, 1800.0])
    confidences = np.array([0.95, 0.90, 0.80, 0.45, 0.44, 0.20, 0.10, 0.0])
    solver = SQPnPPoseSolver(
        config.camera.camera_matrix,
        config.camera.distortion_coefficients,
        config.aircraft.model_points_flu_m,
        config.solver,
    )

    result = solver.solve(detection.points_px, confidences)

    assert result.success, result.reason
    assert result.selected_confidence_threshold == 0.40
    assert result.number_selected == 5


def test_runway_position_products_have_explicit_signs():
    config = SystemConfig.default()
    converter = CoordinateConverter(config.camera, config.aircraft, config.runway)
    desired_runway_position = np.array([-2400.0, 35.0, -120.0])
    transform_runway_camera = converter._t_runway_camera
    camera_position = transform_runway_camera[:3, :3].T @ (
        desired_runway_position - transform_runway_camera[:3, 3]
    )
    transform = homogeneous_transform(np.eye(3), camera_position)

    result = converter.convert(transform)

    np.testing.assert_allclose(result.position_runway_cg_m, desired_runway_position, atol=1e-9)
    assert np.isclose(result.cross_track_m, 35.0)
    assert np.isclose(result.height_above_runway_m, 120.0)
    assert np.isclose(result.distance_to_threshold_m, 2400.0)


def test_filter_has_low_latency_and_no_overshoot():
    config = SystemConfig.default()
    estimator = PoseEstimator(config, backend=UnusedBackend())
    first = projected_detection(config, [1.13, 1.09, -1.24], [-65.0, -22.0, 1800.0])
    second = projected_detection(config, [1.20, 1.02, -1.30], [-60.0, -18.0, 1750.0])
    first_result = estimator.process_keypoints(first, 0.0)
    second_result = estimator.process_keypoints(second, 1.0 / 30.0)

    raw_delta = rotation_error_deg(
        first_result.filtered_transform_camera_body_flu,
        second_result.raw_transform_camera_body_flu,
    )
    filtered_delta = rotation_error_deg(
        first_result.filtered_transform_camera_body_flu,
        second_result.filtered_transform_camera_body_flu,
    )
    assert 0.0 < filtered_delta < raw_delta


def test_so3_filter_takes_short_path_across_heading_wrap():
    pose_filter = SE3ExponentialFilter(FilterConfig(0.05, 0.1, 0.2))
    first = homogeneous_transform(Rotation.from_euler("z", 359.0, degrees=True).as_matrix(), np.zeros(3))
    second = homogeneous_transform(Rotation.from_euler("z", 1.0, degrees=True).as_matrix(), np.zeros(3))

    pose_filter.update(first, 0.0)
    filtered = pose_filter.update(second, 1.0 / 30.0)
    travelled = rotation_error_deg(first, filtered)

    assert 0.0 < travelled < 2.0
