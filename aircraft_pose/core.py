"""Streaming keypoint inference and simplified SQPnP pose core."""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .config import FilterConfig, InferenceConfig, SolverConfig, SystemConfig
from .geometry import CoordinateConverter, PoseProducts, homogeneous_transform, rvec_tvec_to_transform


NAN = float("nan")


class PoseStatus(str, Enum):
    MEASURED = "measured"
    HELD = "held"
    INVALID = "invalid"


@dataclass(frozen=True)
class KeypointDetection:
    points_px: np.ndarray
    confidences: np.ndarray
    inference_ms: float = 0.0
    object_confidence: float = NAN
    backend: str = "unknown"
    reason: str = ""

    @classmethod
    def invalid(
        cls,
        number_of_keypoints: int,
        reason: str,
        inference_ms: float = 0.0,
        backend: str = "unknown",
    ) -> "KeypointDetection":
        return cls(
            np.full((number_of_keypoints, 2), np.nan, dtype=np.float64),
            np.zeros(number_of_keypoints, dtype=np.float64),
            float(inference_ms),
            backend=backend,
            reason=reason,
        )


class KeypointBackend(Protocol):
    def infer(self, frame: np.ndarray) -> KeypointDetection:
        """Infer ordered aircraft keypoints from one BGR frame."""


class UltralyticsKeypointBackend:
    """YOLO-Pose backend supporting TensorRT engines and PyTorch CUDA weights."""

    def __init__(self, config: InferenceConfig, number_of_keypoints: int) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Ultralytics is required for video keypoint inference.") from exc

        self._yolo_class = YOLO
        self.config = config
        self.number_of_keypoints = int(number_of_keypoints)
        engine = config.engine_path
        model_path = engine if engine is not None and engine.exists() else config.model_path
        if model_path is None or not Path(model_path).exists():
            raise FileNotFoundError(f"Pose model not found: {model_path}")
        if Path(model_path).suffix.lower() == ".engine":
            try:
                import tensorrt  # noqa: F401
            except ImportError as exc:
                if config.allow_pytorch_fallback and config.model_path.exists():
                    warnings.warn(
                        "TensorRT engine was configured but the 'tensorrt' Python package is not "
                        "installed in this environment; falling back to the configured PyTorch model.",
                        RuntimeWarning,
                    )
                    model_path = config.model_path
                else:
                    raise RuntimeError(
                        "TensorRT backend requested, but the 'tensorrt' package is missing from "
                        "this Python environment. Install TensorRT 10.8 in the same environment "
                        "used to run this script, or use --backend pytorch."
                    ) from exc
        self.model_path = Path(model_path)
        self.backend_name = "tensorrt_fp16" if self.model_path.suffix.lower() == ".engine" else "pytorch"
        self._check_pytorch_device()
        self._load_model()

    def _check_pytorch_device(self) -> None:
        if self.backend_name != "pytorch" or self.config.device.lower() == "cpu":
            return
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for the configured CUDA fallback backend.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"PyTorch CUDA is unavailable, so device {self.config.device!r} cannot provide the "
                "real-time fallback. Install the CUDA build or explicitly select --device cpu for diagnostics."
            )

    def _load_model(self) -> None:
        # TensorRT filenames do not encode the task reliably; without this,
        # Ultralytics may parse the 29-channel pose tensor as plain detection.
        self.model = self._yolo_class(str(self.model_path), task="pose")

    def _fallback_to_pytorch(self, engine_error: Exception) -> bool:
        if (
            self.backend_name != "tensorrt_fp16"
            or not self.config.allow_pytorch_fallback
            or not self.config.model_path.exists()
        ):
            return False
        warnings.warn(
            f"TensorRT engine initialization/inference failed ({engine_error}); falling back to PyTorch CUDA.",
            RuntimeWarning,
        )
        self.model_path = self.config.model_path
        self.backend_name = "pytorch"
        self._check_pytorch_device()
        self._load_model()
        return True

    def _predict(self, frame: np.ndarray):
        return self.model.predict(
            frame,
            verbose=False,
            imgsz=self.config.image_size,
            conf=self.config.object_confidence,
            max_det=self.config.maximum_detections,
            device=self.config.device,
            half=(self.config.half and self.backend_name != "tensorrt_fp16"),
        )

    def warmup(self, frame: np.ndarray, iterations: int = 3) -> None:
        for _ in range(max(1, int(iterations))):
            self.infer(frame)

    def infer(self, frame: np.ndarray) -> KeypointDetection:
        start = time.perf_counter()
        try:
            results = self._predict(frame)
        except Exception as exc:
            if self._fallback_to_pytorch(exc):
                try:
                    results = self._predict(frame)
                except Exception as fallback_exc:
                    elapsed = (time.perf_counter() - start) * 1000.0
                    raise RuntimeError(
                        f"TensorRT failed and PyTorch fallback also failed on device "
                        f"{self.config.device!r}: {fallback_exc}"
                    ) from fallback_exc
            else:
                elapsed = (time.perf_counter() - start) * 1000.0
                raise RuntimeError(
                    f"Keypoint inference failed using {self.backend_name} on device "
                    f"{self.config.device!r}: {exc}"
                ) from exc
        elapsed = (time.perf_counter() - start) * 1000.0
        if not results:
            return KeypointDetection.invalid(
                self.number_of_keypoints, "no_inference_result", elapsed, self.backend_name
            )
        result = results[0]
        keypoints = result.keypoints
        if keypoints is None or len(keypoints) == 0:
            return KeypointDetection.invalid(
                self.number_of_keypoints, "no_aircraft_detection", elapsed, self.backend_name
            )

        if result.boxes is not None and len(result.boxes) > 0:
            box_confidences = result.boxes.conf.detach().cpu().numpy().astype(np.float64)
            detection_index = int(np.argmax(box_confidences))
            object_confidence = float(box_confidences[detection_index])
        else:
            detection_index = 0
            object_confidence = NAN

        xy = keypoints.xy[detection_index].detach().cpu().numpy().astype(np.float64)
        if keypoints.conf is None:
            confidence = np.ones(len(xy), dtype=np.float64)
        else:
            confidence = keypoints.conf[detection_index].detach().cpu().numpy().astype(np.float64)
        if len(xy) < self.number_of_keypoints:
            return KeypointDetection.invalid(
                self.number_of_keypoints, "insufficient_model_keypoints", elapsed, self.backend_name
            )
        xy = xy[: self.number_of_keypoints]
        confidence = confidence[: self.number_of_keypoints]
        absent = (confidence <= 0.0) | ~np.isfinite(xy).all(axis=1) | np.all(xy == 0.0, axis=1)
        xy[absent] = np.nan
        confidence[absent] = 0.0
        return KeypointDetection(xy, confidence, elapsed, object_confidence, self.backend_name)


@dataclass(frozen=True)
class PoseMeasurement:
    success: bool
    transform_camera_body_flu: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    selected_mask: np.ndarray
    inlier_mask: np.ndarray
    number_selected: int
    number_inliers: int
    selected_confidence_threshold: float
    keypoint_spread_px: float
    ransac_threshold_px: float
    inlier_rmse_px: float
    all_selected_rmse_px: float
    method: str
    refined: bool
    reason: str


class SQPnPPoseSolver:
    """One-pass SQPnP solver with optional RANSAC and conditional LM refinement."""

    def __init__(self, camera_matrix: np.ndarray, distortion: np.ndarray, model_points: np.ndarray, config: SolverConfig):
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
        self.model_points = np.asarray(model_points, dtype=np.float64).reshape(-1, 3)
        self.config = config

    @staticmethod
    def _spread(points: np.ndarray) -> float:
        if len(points) < 2:
            return 0.0
        differences = points[:, None, :] - points[None, :, :]
        return float(np.max(np.linalg.norm(differences, axis=2)))

    def _select(self, points: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, float]:
        finite = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
        selected = np.zeros_like(finite)
        for threshold in self.config.confidence_thresholds:
            selected = finite & (confidence >= threshold)
            if int(np.sum(selected)) >= 4:
                return selected, float(threshold)
        # Never admit points below the configured final confidence floor.
        return selected, float(self.config.confidence_thresholds[-1])

    def _errors(self, model_points: np.ndarray, image_points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        projected, _ = cv2.projectPoints(
            model_points,
            rvec,
            tvec,
            self.camera_matrix,
            self.distortion,
        )
        return np.linalg.norm(projected.reshape(-1, 2) - image_points.reshape(-1, 2), axis=1)

    def _failure(
        self,
        reason: str,
        selected_mask: np.ndarray,
        selected_threshold: float = NAN,
        spread: float = 0.0,
        ransac_threshold: float = NAN,
    ) -> PoseMeasurement:
        number = len(self.model_points)
        return PoseMeasurement(
            False,
            np.eye(4),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            selected_mask.copy(),
            np.zeros(number, dtype=bool),
            int(np.sum(selected_mask)),
            0,
            float(selected_threshold),
            float(spread),
            float(ransac_threshold),
            NAN,
            NAN,
            self.config.mode,
            False,
            reason,
        )

    def solve(self, points_px: np.ndarray, confidence: np.ndarray) -> PoseMeasurement:
        points = np.asarray(points_px, dtype=np.float64)
        confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
        number = len(self.model_points)
        if points.shape != (number, 2) or confidence.shape != (number,):
            return self._failure("invalid_keypoint_shape", np.zeros(number, dtype=bool))
        selected_mask, selected_threshold = self._select(points, confidence)
        if int(np.sum(selected_mask)) < 4:
            return self._failure("too_few_valid_keypoints", selected_mask, selected_threshold)

        selected_indices = np.flatnonzero(selected_mask)
        object_points = self.model_points[selected_mask]
        image_points = points[selected_mask]
        spread = self._spread(image_points)
        ransac_threshold = float(np.clip(6.0 + (300.0 - spread) * 0.03, 6.0, 15.0))

        try:
            if self.config.mode == "direct":
                ok, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    self.camera_matrix,
                    self.distortion,
                    flags=cv2.SOLVEPNP_SQPNP,
                )
                local_inliers = np.arange(len(object_points), dtype=int)
                method = "sqpnp_direct"
            else:
                ok, rvec, tvec, returned_inliers = cv2.solvePnPRansac(
                    object_points,
                    image_points,
                    self.camera_matrix,
                    self.distortion,
                    flags=cv2.SOLVEPNP_SQPNP,
                    iterationsCount=self.config.ransac_iterations,
                    reprojectionError=ransac_threshold,
                    confidence=self.config.ransac_confidence,
                )
                local_inliers = (
                    np.asarray(returned_inliers, dtype=int).reshape(-1)
                    if returned_inliers is not None
                    else np.empty(0, dtype=int)
                )
                method = "sqpnp_ransac"
        except cv2.error:
            return self._failure("sqpnp_failed", selected_mask, selected_threshold, spread, ransac_threshold)

        if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            return self._failure("sqpnp_failed", selected_mask, selected_threshold, spread, ransac_threshold)
        if len(local_inliers) < self.config.minimum_inliers:
            return self._failure("too_few_ransac_inliers", selected_mask, selected_threshold, spread, ransac_threshold)

        refined = False
        inlier_objects = object_points[local_inliers]
        inlier_images = image_points[local_inliers]
        original_inlier_errors = self._errors(inlier_objects, inlier_images, rvec, tvec)
        original_inlier_rmse = float(np.sqrt(np.mean(original_inlier_errors**2)))
        if self.config.mode == "ransac_refine" and len(local_inliers) >= self.config.refine_minimum_inliers:
            try:
                refined_rvec, refined_tvec = cv2.solvePnPRefineLM(
                    inlier_objects,
                    inlier_images,
                    self.camera_matrix,
                    self.distortion,
                    rvec.copy(),
                    tvec.copy(),
                )
                refined_errors = self._errors(inlier_objects, inlier_images, refined_rvec, refined_tvec)
                refined_rmse = float(np.sqrt(np.mean(refined_errors**2)))
                if np.isfinite(refined_rmse) and refined_rmse <= original_inlier_rmse:
                    rvec, tvec = refined_rvec, refined_tvec
                    original_inlier_rmse = refined_rmse
                    refined = True
                    method = "sqpnp_ransac_refine_lm"
            except cv2.error:
                pass

        transform = rvec_tvec_to_transform(rvec, tvec)
        rotation = transform[:3, :3]
        inlier_depths = (rotation @ inlier_objects.T).T[:, 2] + float(tvec[2, 0])
        all_errors = self._errors(object_points, image_points, rvec, tvec)
        all_rmse = float(np.sqrt(np.mean(all_errors**2)))
        reason = ""
        if np.any(inlier_depths <= 0.0):
            reason = "non_positive_depth"

        # RANSAC deliberately excludes mismatched detections.  The all-point RMSE
        # remains useful diagnostics, but must not veto an otherwise well-supported
        # inlier solution (one bad keypoint can make that value arbitrarily large).

        inlier_mask = np.zeros(number, dtype=bool)
        inlier_mask[selected_indices[local_inliers]] = True
        return PoseMeasurement(
            not reason,
            transform,
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            np.asarray(tvec, dtype=np.float64).reshape(3, 1),
            selected_mask,
            inlier_mask,
            len(selected_indices),
            len(local_inliers),
            selected_threshold,
            spread,
            ransac_threshold,
            original_inlier_rmse,
            all_rmse,
            method,
            refined,
            reason,
        )


class SE3ExponentialFilter:
    """Causal low-latency SO(3) geodesic and translation exponential filter."""

    def __init__(self, config: FilterConfig) -> None:
        self.config = config
        self.transform: np.ndarray | None = None
        self.timestamp_s: float | None = None

    def reset(self) -> None:
        self.transform = None
        self.timestamp_s = None

    @staticmethod
    def _alpha(delta_time_s: float, time_constant_s: float) -> float:
        return float(np.clip(1.0 - math.exp(-max(delta_time_s, 0.0) / time_constant_s), 0.0, 1.0))

    def update(self, candidate: np.ndarray, timestamp_s: float) -> np.ndarray:
        candidate = np.asarray(candidate, dtype=np.float64).reshape(4, 4)
        if self.transform is None or self.timestamp_s is None or timestamp_s <= self.timestamp_s:
            self.transform = candidate.copy()
            self.timestamp_s = float(timestamp_s)
            return self.transform.copy()
        delta_time = float(timestamp_s - self.timestamp_s)
        alpha_rotation = self._alpha(delta_time, self.config.rotation_time_constant_s)
        alpha_translation = self._alpha(delta_time, self.config.translation_time_constant_s)
        previous_rotation = self.transform[:3, :3]
        relative = previous_rotation.T @ candidate[:3, :3]
        relative_vector = Rotation.from_matrix(relative).as_rotvec()
        filtered_rotation = previous_rotation @ Rotation.from_rotvec(alpha_rotation * relative_vector).as_matrix()
        previous_translation = self.transform[:3, 3]
        filtered_translation = previous_translation + alpha_translation * (
            candidate[:3, 3] - previous_translation
        )
        self.transform = homogeneous_transform(filtered_rotation, filtered_translation)
        self.timestamp_s = float(timestamp_s)
        return self.transform.copy()


@dataclass
class PoseEstimate:
    frame_id: int
    source_timestamp_s: float
    status: PoseStatus
    pose_age_s: float
    raw_roll_deg: float = NAN
    raw_pitch_deg: float = NAN
    raw_yaw_ned_deg: float = NAN
    roll_deg: float = NAN
    pitch_deg: float = NAN
    yaw_ned_deg: float = NAN
    runway_relative_yaw_deg: float = NAN
    cross_track_m: float = NAN
    height_above_runway_m: float = NAN
    slant_range_m: float = NAN
    runway_x_m: float = NAN
    distance_to_threshold_m: float = NAN
    runway_y_m: float = NAN
    runway_z_m: float = NAN
    object_confidence: float = NAN
    mean_keypoint_confidence: float = NAN
    minimum_keypoint_confidence: float = NAN
    number_keypoints_used: int = 0
    number_inliers: int = 0
    selected_confidence_threshold: float = NAN
    keypoint_confidences: tuple[float, ...] = ()
    keypoint_spread_px: float = NAN
    reprojection_rmse_px: float = NAN
    all_point_reprojection_rmse_px: float = NAN
    solver_method: str = "none"
    rejection_reason: str = ""
    inference_backend: str = "unknown"
    decode_ms: float = 0.0
    inference_ms: float = 0.0
    pnp_ms: float = 0.0
    filter_ms: float = 0.0
    total_ms: float = 0.0
    raw_transform_camera_body_flu: np.ndarray = field(default_factory=lambda: np.full((4, 4), np.nan))
    filtered_transform_camera_body_flu: np.ndarray = field(default_factory=lambda: np.full((4, 4), np.nan))

    @property
    def pose_valid(self) -> bool:
        return self.status is not PoseStatus.INVALID

    @property
    def measurement_valid(self) -> bool:
        return self.status is PoseStatus.MEASURED

    def to_dict(self, include_matrices: bool = False) -> dict[str, object]:
        result: dict[str, object] = {
            "frame": self.frame_id,
            "source_timestamp_s": self.source_timestamp_s,
            "status": self.status.value,
            "pose_valid": self.pose_valid,
            "measurement_valid": self.measurement_valid,
            "pose_age_s": self.pose_age_s,
            "raw_roll_deg": self.raw_roll_deg,
            "raw_pitch_deg": self.raw_pitch_deg,
            "raw_yaw_ned_deg": self.raw_yaw_ned_deg,
            "roll_deg": self.roll_deg,
            "pitch_deg": self.pitch_deg,
            "yaw_ned_deg": self.yaw_ned_deg,
            "runway_relative_yaw_deg": self.runway_relative_yaw_deg,
            "cross_track_m": self.cross_track_m,
            "height_above_runway_m": self.height_above_runway_m,
            "slant_range_m": self.slant_range_m,
            "runway_x_m": self.runway_x_m,
            "distance_to_threshold_m": self.distance_to_threshold_m,
            "runway_y_m": self.runway_y_m,
            "runway_z_m": self.runway_z_m,
            "object_confidence": self.object_confidence,
            "mean_keypoint_confidence": self.mean_keypoint_confidence,
            "minimum_keypoint_confidence": self.minimum_keypoint_confidence,
            "number_keypoints_used": self.number_keypoints_used,
            "number_inliers": self.number_inliers,
            "selected_confidence_threshold": self.selected_confidence_threshold,
            "keypoint_spread_px": self.keypoint_spread_px,
            "reprojection_rmse_px": self.reprojection_rmse_px,
            "all_point_reprojection_rmse_px": self.all_point_reprojection_rmse_px,
            "solver_method": self.solver_method,
            "rejection_reason": self.rejection_reason,
            "inference_backend": self.inference_backend,
            "decode_ms": self.decode_ms,
            "inference_ms": self.inference_ms,
            "pnp_ms": self.pnp_ms,
            "filter_ms": self.filter_ms,
            "total_ms": self.total_ms,
        }
        for index, confidence in enumerate(self.keypoint_confidences):
            result[f"keypoint_{index}_confidence"] = float(confidence)
        if include_matrices:
            for prefix, matrix in (
                ("raw_T_camera_body_flu", self.raw_transform_camera_body_flu),
                ("filtered_T_camera_body_flu", self.filtered_transform_camera_body_flu),
            ):
                for row in range(4):
                    for column in range(4):
                        result[f"{prefix}_{row}{column}"] = float(matrix[row, column])
        return result


class PoseEstimator:
    """Stateful streaming frame/keypoint-to-six-DoF estimator."""

    def __init__(self, config: SystemConfig, backend: KeypointBackend | None = None) -> None:
        self.config = config
        if backend is None:
            if config.inference is None:
                raise ValueError("An inference configuration or explicit keypoint backend is required.")
            backend = UltralyticsKeypointBackend(config.inference, len(config.aircraft.keypoint_names))
        self.backend = backend
        self.solver = SQPnPPoseSolver(
            config.camera.camera_matrix,
            config.camera.distortion_coefficients,
            config.aircraft.model_points_flu_m,
            config.solver,
        )
        self.converter = CoordinateConverter(config.camera, config.aircraft, config.runway)
        self.pose_filter = SE3ExponentialFilter(config.pose_filter)
        self._next_frame_id = 0
        self._last_measurement_timestamp_s: float | None = None
        self._last_filtered_transform: np.ndarray | None = None

    def reset(self) -> None:
        self.pose_filter.reset()
        self._next_frame_id = 0
        self._last_measurement_timestamp_s = None
        self._last_filtered_transform = None

    def warmup(self, frame: np.ndarray, iterations: int = 3) -> None:
        """Warm the selected inference backend without altering pose/filter state."""
        count = max(0, int(iterations))
        if count == 0:
            return
        backend_warmup = getattr(self.backend, "warmup", None)
        if callable(backend_warmup):
            backend_warmup(frame, count)
        else:
            for _ in range(count):
                self.backend.infer(frame)

    def process_frame(
        self,
        frame: np.ndarray,
        source_timestamp_s: float,
        *,
        frame_id: int | None = None,
        decode_ms: float = 0.0,
    ) -> PoseEstimate:
        start = time.perf_counter()
        detection = self.backend.infer(frame)
        return self.process_keypoints(
            detection,
            source_timestamp_s,
            frame_id=frame_id,
            decode_ms=decode_ms,
            processing_start=start,
        )

    def process_keypoints(
        self,
        detection: KeypointDetection,
        source_timestamp_s: float,
        *,
        frame_id: int | None = None,
        decode_ms: float = 0.0,
        processing_start: float | None = None,
    ) -> PoseEstimate:
        start = time.perf_counter() if processing_start is None else processing_start
        if frame_id is None:
            frame_id = self._next_frame_id
        self._next_frame_id = max(self._next_frame_id, int(frame_id) + 1)
        pnp_start = time.perf_counter()
        measurement = self.solver.solve(detection.points_px, detection.confidences)
        pnp_ms = (time.perf_counter() - pnp_start) * 1000.0
        finite_confidence = detection.confidences[np.isfinite(detection.confidences)]
        mean_confidence = float(np.mean(finite_confidence)) if finite_confidence.size else NAN
        minimum_confidence = float(np.min(finite_confidence)) if finite_confidence.size else NAN

        raw_products: PoseProducts | None = None
        filtered_products: PoseProducts | None = None
        filter_ms = 0.0
        status = PoseStatus.INVALID
        pose_age = NAN
        rejection_reason = measurement.reason or detection.reason
        raw_transform = np.full((4, 4), np.nan)
        filtered_transform = np.full((4, 4), np.nan)

        if measurement.success:
            raw_transform = measurement.transform_camera_body_flu.copy()
            raw_products = self.converter.convert(raw_transform)
            filter_start = time.perf_counter()
            filtered_transform = self.pose_filter.update(raw_transform, float(source_timestamp_s))
            filter_ms = (time.perf_counter() - filter_start) * 1000.0
            filtered_products = self.converter.convert(filtered_transform)
            self._last_filtered_transform = filtered_transform.copy()
            self._last_measurement_timestamp_s = float(source_timestamp_s)
            status = PoseStatus.MEASURED
            pose_age = 0.0
            rejection_reason = ""
        elif self._last_filtered_transform is not None and self._last_measurement_timestamp_s is not None:
            pose_age = max(0.0, float(source_timestamp_s) - self._last_measurement_timestamp_s)
            if pose_age <= self.config.pose_filter.maximum_hold_s + 1e-12:
                filtered_transform = self._last_filtered_transform.copy()
                filtered_products = self.converter.convert(filtered_transform)
                status = PoseStatus.HELD

        total_ms = float(decode_ms) + (time.perf_counter() - start) * 1000.0
        estimate = PoseEstimate(
            frame_id=int(frame_id),
            source_timestamp_s=float(source_timestamp_s),
            status=status,
            pose_age_s=pose_age,
            object_confidence=float(detection.object_confidence),
            mean_keypoint_confidence=mean_confidence,
            minimum_keypoint_confidence=minimum_confidence,
            number_keypoints_used=measurement.number_selected,
            number_inliers=measurement.number_inliers,
            selected_confidence_threshold=measurement.selected_confidence_threshold,
            keypoint_confidences=tuple(float(value) for value in detection.confidences),
            keypoint_spread_px=measurement.keypoint_spread_px,
            reprojection_rmse_px=measurement.inlier_rmse_px,
            all_point_reprojection_rmse_px=measurement.all_selected_rmse_px,
            solver_method=measurement.method,
            rejection_reason=rejection_reason,
            inference_backend=detection.backend,
            decode_ms=float(decode_ms),
            inference_ms=float(detection.inference_ms),
            pnp_ms=pnp_ms,
            filter_ms=filter_ms,
            total_ms=total_ms,
            raw_transform_camera_body_flu=raw_transform,
            filtered_transform_camera_body_flu=filtered_transform,
        )
        if raw_products is not None:
            estimate.raw_roll_deg = raw_products.roll_deg
            estimate.raw_pitch_deg = raw_products.pitch_deg
            estimate.raw_yaw_ned_deg = raw_products.yaw_ned_deg
        if filtered_products is not None:
            estimate.roll_deg = filtered_products.roll_deg
            estimate.pitch_deg = filtered_products.pitch_deg
            estimate.yaw_ned_deg = filtered_products.yaw_ned_deg
            estimate.runway_relative_yaw_deg = filtered_products.runway_relative_yaw_deg
            estimate.cross_track_m = filtered_products.cross_track_m
            estimate.height_above_runway_m = filtered_products.height_above_runway_m
            estimate.slant_range_m = filtered_products.slant_range_m
            estimate.runway_x_m = filtered_products.runway_x_m
            estimate.distance_to_threshold_m = filtered_products.distance_to_threshold_m
            estimate.runway_y_m = filtered_products.cross_track_m
            estimate.runway_z_m = -filtered_products.height_above_runway_m
        return estimate
