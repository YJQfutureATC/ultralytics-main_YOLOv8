"""
真值只做误差判定,做xyz估计
Aircraft Landing Pose Estimation — Runway/NED Corrected Online System
====================================================================

Core design principles
----------------------
1. Ground truth is NEVER used by the online pose-estimation pipeline.
2. Per-frame pose is estimated from 2-D keypoints and the 3-D aircraft model.
3. OpenCV PnP directly provides the aircraft-model-to-camera transform:
       p_camera = R_camera_body @ p_body + t_camera_body
4. Camera installation elevation and azimuth are fixed scene parameters. They
   are used only for camera-to-NED/runway coordinate conversion.
5. The absolute output heading is expressed in local NED and can therefore be
   compared with X-Plane true heading. Runway-relative yaw is output separately.
6. Temporal filtering is causal. A nominal window of N uses 1, 2, ..., N
   accepted measurements during start-up.
7. Short detection gaps use a robust predictor. By default, attitude is held
   during a short gap instead of extrapolating noisy frame-to-frame angular
   velocity; translation uses a damped, robustly estimated velocity.
8. Every output is labelled measured / predicted / invalid.
9. Ground truth is loaded only after online inference, solely for evaluation.

Coordinate conventions
----------------------
OpenCV camera frame C:
    x: image right, y: image down, z: optical axis forward

Aircraft model frame B_FLU:
    x: aircraft forward, y: aircraft left, z: aircraft up

Aircraft standard frame B_FRD:
    x: aircraft forward, y: aircraft right, z: aircraft down

Local navigation frame N (NED):
    x: true north, y: east, z: down

Runway frame R:
    x: landing direction, y: right of runway, z: down;
    origin: landing threshold. The camera is approximately 1000 m before the
    threshold on the extended centreline for the present experiment.

Python 3.10+ | OpenCV 4.x | NumPy | SciPy
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.spatial.transform import Rotation


# ============================================================================
# Common helpers
# ============================================================================

EPS = 1e-12


def _as_col3(x: np.ndarray | Sequence[float]) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(3, 1)


def _is_finite_transform(T: np.ndarray) -> bool:
    return T.shape == (4, 4) and np.all(np.isfinite(T))


def _wrap_angle_deg(angle: float) -> float:
    return float((angle + 180.0) % 360.0 - 180.0)


def _yaw_error_deg(est: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return (est - gt + 180.0) % 360.0 - 180.0


def _rotation_geodesic_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_rel = R_a.T @ R_b
    return float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(R_rel).as_rotvec())))


def _homogeneous_transform(R_ab: np.ndarray, t_ab: np.ndarray) -> np.ndarray:
    T_ab = np.eye(4, dtype=np.float64)
    T_ab[:3, :3] = np.asarray(R_ab, dtype=np.float64).reshape(3, 3)
    T_ab[:3, 3:4] = _as_col3(t_ab)
    return T_ab


def invert_transform(T_ab: np.ndarray) -> np.ndarray:
    """Return T_ba for a transform T_ab satisfying p_a = T_ab p_b."""
    R_ab = T_ab[:3, :3]
    t_ab = T_ab[:3, 3:4]
    return _homogeneous_transform(R_ab.T, -R_ab.T @ t_ab)


def transform_point(T_ab: np.ndarray, point_b: np.ndarray) -> np.ndarray:
    p_b = _as_col3(point_b)
    return T_ab[:3, :3] @ p_b + T_ab[:3, 3:4]


def matrix_to_rvec_tvec(T_camera_body: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rvec, _ = cv2.Rodrigues(T_camera_body[:3, :3])
    tvec = T_camera_body[:3, 3:4].copy()
    return rvec, tvec


def rvec_tvec_to_transform(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """
    Construct T_camera_body from OpenCV PnP output.

    OpenCV convention:
        p_camera = R_camera_body @ p_body + t_camera_body
    """
    R_camera_body, _ = cv2.Rodrigues(_as_col3(rvec))
    return _homogeneous_transform(R_camera_body, tvec)


# ============================================================================
# 1. CameraModel and fixed runway geometry
# ============================================================================

@dataclass
class CameraModel:
    """Camera intrinsics and fixed installation pitch/roll parameters."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray = field(
        default_factory=lambda: np.zeros(5, dtype=np.float64)
    )

    # Camera installation attitude.
    # elevation_deg is the camera pitch: positive means optical axis points up.
    # roll_deg follows the OpenCV camera right-hand convention about +z:
    # positive roll rotates image +x toward image +y (clockwise in the image).
    elevation_deg: float = 3.488
    roll_deg: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx],
             [0.0, self.fy, self.cy],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @classmethod
    def from_fov(
        cls,
        image_width: int,
        image_height: int,
        horizontal_fov_deg: float,
        vertical_fov_deg: float,
        elevation_deg: float = 3.488,
        roll_deg: float = 0.0,
    ) -> "CameraModel":
        fx = (image_width / 2.0) / np.tan(np.deg2rad(horizontal_fov_deg / 2.0))
        fy = (image_height / 2.0) / np.tan(np.deg2rad(vertical_fov_deg / 2.0))
        return cls(
            fx=fx,
            fy=fy,
            cx=image_width / 2.0,
            cy=image_height / 2.0,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            elevation_deg=elevation_deg,
            roll_deg=roll_deg,
        )

    def validate(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Camera focal lengths fx and fy must be positive.")
        if np.asarray(self.dist_coeffs).size not in (4, 5, 8, 12, 14):
            raise ValueError("Unsupported OpenCV distortion coefficient count.")
        self.dist_coeffs = np.asarray(
            self.dist_coeffs, dtype=np.float64
        ).reshape(-1)
        self.elevation_deg = float(self.elevation_deg)
        self.roll_deg = _wrap_angle_deg(float(self.roll_deg))


@dataclass
class RunwayGeometry:
    """
    Fixed scene geometry used after PnP.

    landing_heading_true_deg:
        True-north heading of the landing direction used by the local NED
        conversion. Do not automatically equate this with the painted runway
        number: a runway designator is a rounded magnetic direction.

    camera_view_heading_true_deg:
        True-north heading of the camera optical axis. For a camera on the east
        approach extension looking toward the incoming aircraft while landing
        westbound on 28L, this is approximately reciprocal to the landing
        heading: 268 + 180 -> 100 deg.

    camera_to_threshold_distance_m:
        Along-centreline distance from camera to landing threshold. In runway
        coordinates, the camera is at x=-distance.
    """

    runway_designator: str = "09R/27L"
    landing_heading_true_deg: float = 268.0
    camera_view_heading_true_deg: Optional[float] = 90.968
    camera_to_threshold_distance_m: float = 1000.0
    camera_cross_track_offset_m: float = 0.0
    camera_height_above_threshold_m: float = 0.0

    def validate(self) -> None:
        self.landing_heading_true_deg = float(
            self.landing_heading_true_deg % 360.0
        )
        if self.camera_view_heading_true_deg is None:
            self.camera_view_heading_true_deg = (
                self.landing_heading_true_deg + 180.0
            ) % 360.0
        else:
            self.camera_view_heading_true_deg = float(
                self.camera_view_heading_true_deg % 360.0
            )
        if self.camera_to_threshold_distance_m < 0:
            raise ValueError("camera_to_threshold_distance_m must be non-negative.")

    @property
    def camera_position_runway_m(self) -> np.ndarray:
        # Runway R: x landing direction, y right, z down.
        return np.array(
            [
                -float(self.camera_to_threshold_distance_m),
                float(self.camera_cross_track_offset_m),
                -float(self.camera_height_above_threshold_m),
            ],
            dtype=np.float64,
        )

# ============================================================================
# 2. AircraftModel
# ============================================================================

KEYPOINT_NAMES = [
    "head",
    "left_wing",
    "right_wing",
    "left_engine",
    "right_engine",
    "left_gear",
    "right_gear",
    "central_gear",
]

A320_BODY_POINTS_FLU = np.array(
    [
        [17.78, 0.0, -0.67569],
        [-3.8082, 17.095, 0.52299],
        [-3.7994, -17.039, 0.46630],
        [5.8739, 5.9016, -2.0516],
        [5.8511, -5.9025, -2.0535],
        [0.18349, 3.6416, -3.2156],
        [0.18349, -3.6623, -3.2096],
        [12.708, 0.027802, -3.5192],
    ],
    dtype=np.float64,
)


@dataclass
class AircraftModel:
    """
    3-D aircraft keypoint model.

    model_points_flu are expressed in the aircraft FLU frame. The PnP tvec is
    the camera-frame location of this model origin. If a different reference
    point (for example the aircraft centre of gravity) is required, specify its
    FLU coordinates in reference_point_flu_m.
    """

    keypoint_names: Sequence[str]
    model_points_flu: np.ndarray
    reference_point_flu_m: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )

    # p_FLU = R_FLU_FRD p_FRD
    R_flu_from_frd: np.ndarray = field(
        default_factory=lambda: np.diag([1.0, -1.0, -1.0])
    )

    def validate(self) -> None:
        self.model_points_flu = np.asarray(self.model_points_flu, dtype=np.float64)
        if self.model_points_flu.ndim != 2 or self.model_points_flu.shape[1] != 3:
            raise ValueError("Aircraft 3-D keypoints must have shape (N, 3).")
        if len(self.keypoint_names) != len(self.model_points_flu):
            raise ValueError("Keypoint names and 3-D points have different lengths.")
        if len(self.model_points_flu) < 4:
            raise ValueError("At least four 3-D points are required for PnP.")
        self.reference_point_flu_m = np.asarray(
            self.reference_point_flu_m, dtype=np.float64
        ).reshape(3)
        self.R_flu_from_frd = np.asarray(
            self.R_flu_from_frd, dtype=np.float64
        ).reshape(3, 3)

    @property
    def num_keypoints(self) -> int:
        return len(self.model_points_flu)


# ============================================================================
# 3. KeypointDetector
# ============================================================================

class KeypointDetector:
    """Load YOLO keypoints from text files or run a YOLO pose model."""

    def __init__(
        self,
        num_keypoints: int,
        image_width: int,
        image_height: int,
    ) -> None:
        self.num_keypoints = int(num_keypoints)
        self.image_width = int(image_width)
        self.image_height = int(image_height)

    def load_from_txt(
        self,
        txt_dir: str | Path,
        num_frames: int,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        all_pts: List[np.ndarray] = []
        all_confs: List[np.ndarray] = []
        txt_dir = Path(txt_dir)

        for frame_id in range(num_frames):
            fname = txt_dir / f"{frame_id:06d}.txt"
            if not fname.exists() or fname.stat().st_size == 0:
                all_pts.append(np.full((self.num_keypoints, 2), np.nan))
                all_confs.append(np.zeros(self.num_keypoints))
                continue

            try:
                line = fname.read_text(encoding="utf-8").splitlines()[0].strip()
                parts = line.split()
                expected = 5 + self.num_keypoints * 3
                if len(parts) < expected:
                    raise ValueError("YOLO line has too few values.")

                kp = np.asarray(
                    list(map(float, parts[5:expected])), dtype=np.float64
                ).reshape(self.num_keypoints, 3)
                pts = np.column_stack(
                    [kp[:, 0] * self.image_width, kp[:, 1] * self.image_height]
                )
                confs = kp[:, 2].copy()

                # Convert explicitly absent keypoints to NaN.
                absent = (confs <= 0.0) | np.all(pts == 0.0, axis=1)
                pts[absent] = np.nan

                all_pts.append(pts)
                all_confs.append(confs)
            except (ValueError, IndexError, OSError):
                all_pts.append(np.full((self.num_keypoints, 2), np.nan))
                all_confs.append(np.zeros(self.num_keypoints))

        return all_pts, all_confs

    def run_yolo(
        self,
        video_path: str | Path,
        model_path: str | Path,
        imgsz: int = 1280,
        conf: float = 0.15,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required when running YOLO inference."
            ) from exc

        model = YOLO(str(model_path))
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        all_pts: List[np.ndarray] = []
        all_confs: List[np.ndarray] = []
        frame_id = 0

        print(f"  YOLO inference: imgsz={imgsz}, conf={conf}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            try:
                results = model.predict(
                    frame, verbose=False, imgsz=imgsz, conf=conf
                )
                if not results or results[0].keypoints is None:
                    raise ValueError("No keypoints returned.")

                keypoints = results[0].keypoints
                if len(keypoints) == 0 or keypoints.xy.shape[1] < self.num_keypoints:
                    raise ValueError("Insufficient keypoints returned.")

                pts = keypoints.xy[0].cpu().numpy()[: self.num_keypoints].astype(np.float64)
                confs = keypoints.conf[0].cpu().numpy()[: self.num_keypoints].astype(np.float64)

                absent = (confs <= 0.0) | np.all(pts == 0.0, axis=1)
                pts[absent] = np.nan

                if np.sum(np.isfinite(pts).all(axis=1)) < 1:
                    raise ValueError("Degenerate keypoint result.")

                all_pts.append(pts)
                all_confs.append(confs)
            except Exception:
                all_pts.append(np.full((self.num_keypoints, 2), np.nan))
                all_confs.append(np.zeros(self.num_keypoints))

            frame_id += 1
            if frame_id % 100 == 0:
                print(f"  YOLO: {frame_id}/{total}")

        cap.release()
        return all_pts, all_confs, frame_id


# ============================================================================
# 4. PoseMeasurement
# ============================================================================

@dataclass
class PoseMeasurementResult:
    success: bool
    rvec: np.ndarray
    tvec: np.ndarray
    T_camera_body_flu: np.ndarray
    inlier_mask: np.ndarray
    rmse_px: float
    spread_px: float
    n_points_used: int
    method: str
    ransac_threshold_px: float
    reject_reason: str = ""


class PoseMeasurement:
    """Multi-strategy SQPnP measurement module."""

    def __init__(
        self,
        camera: CameraModel,
        aircraft: AircraftModel,
        confidence_thresholds: Sequence[float] = (0.30, 0.15, 0.05),
        ransac_iterations: int = 300,
        ransac_confidence: float = 0.995,
    ) -> None:
        self.camera = camera
        self.aircraft = aircraft
        self.confidence_thresholds = tuple(confidence_thresholds)
        self.ransac_iterations = int(ransac_iterations)
        self.ransac_confidence = float(ransac_confidence)

    @staticmethod
    def _keypoint_spread_px(pts_2d: np.ndarray) -> float:
        valid = np.asarray(pts_2d, dtype=np.float64)
        valid = valid[np.isfinite(valid).all(axis=1)]
        if len(valid) < 2:
            return 0.0
        diffs = valid[:, None, :] - valid[None, :, :]
        return float(np.max(np.linalg.norm(diffs, axis=2)))

    def _reprojection_errors(
        self,
        pts_3d: np.ndarray,
        pts_2d: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
    ) -> np.ndarray:
        projected, _ = cv2.projectPoints(
            pts_3d,
            rvec,
            tvec,
            self.camera.K,
            self.camera.dist_coeffs,
        )
        return np.linalg.norm(projected.reshape(-1, 2) - pts_2d, axis=1)

    def _select_valid_points(
        self,
        pts_2d: np.ndarray,
        confidence: Optional[np.ndarray],
    ) -> np.ndarray:
        finite = np.isfinite(pts_2d).all(axis=1)
        if confidence is None:
            return finite

        confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
        for threshold in self.confidence_thresholds:
            candidate = finite & (confidence >= threshold)
            if np.sum(candidate) >= 4:
                return candidate

        # Last resort: use every finite point when at least four are available.
        return finite

    def solve(
        self,
        pts_2d: np.ndarray,
        confidence: Optional[np.ndarray] = None,
        warmstart_T_camera_body: Optional[np.ndarray] = None,
    ) -> PoseMeasurementResult:
        pts_2d = np.asarray(pts_2d, dtype=np.float64)
        n_total = self.aircraft.num_keypoints
        empty_mask = np.zeros(n_total, dtype=bool)

        if pts_2d.shape != (n_total, 2):
            return PoseMeasurementResult(
                False,
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                np.eye(4),
                empty_mask,
                np.nan,
                0.0,
                0,
                "none",
                np.nan,
                "invalid_keypoint_shape",
            )

        mask = self._select_valid_points(pts_2d, confidence)
        n_used = int(np.sum(mask))
        if n_used < 4:
            return PoseMeasurementResult(
                False,
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                np.eye(4),
                empty_mask,
                np.nan,
                self._keypoint_spread_px(pts_2d),
                n_used,
                "none",
                np.nan,
                "too_few_valid_keypoints",
            )

        p3 = self.aircraft.model_points_flu[mask].reshape(-1, 1, 3)
        p2 = pts_2d[mask].reshape(-1, 1, 2)
        spread = self._keypoint_spread_px(pts_2d[mask])
        ransac_threshold = float(
            np.clip(6.0 + (300.0 - spread) * 0.03, 6.0, 15.0)
        )

        best_rvec: Optional[np.ndarray] = None
        best_tvec: Optional[np.ndarray] = None
        best_rmse = np.inf
        best_score = np.inf
        best_method = "none"

        def candidate_score(
            rvec_candidate: np.ndarray,
            tvec_candidate: np.ndarray,
            rmse_candidate: float,
        ) -> float:
            # Reprojection RMSE is the principal term. A mild continuity
            # penalty prevents switching between near-equivalent PnP branches
            # merely for a fractional-pixel RMSE improvement.
            score = float(rmse_candidate)
            if (
                warmstart_T_camera_body is not None
                and _is_finite_transform(warmstart_T_camera_body)
            ):
                T_candidate = rvec_tvec_to_transform(
                    rvec_candidate, tvec_candidate
                )
                rotation_difference_deg = _rotation_geodesic_deg(
                    warmstart_T_camera_body[:3, :3],
                    T_candidate[:3, :3],
                )
                reference_range = max(
                    float(np.linalg.norm(warmstart_T_camera_body[:3, 3])),
                    10.0,
                )
                relative_translation_difference = float(
                    np.linalg.norm(
                        T_candidate[:3, 3]
                        - warmstart_T_camera_body[:3, 3]
                    ) / reference_range
                )
                score += (
                    0.04 * rotation_difference_deg
                    + 2.0 * relative_translation_difference
                )
            return score

        # Strategy 1: SQPnP + RANSAC.
        try:
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                p3,
                p2,
                self.camera.K,
                self.camera.dist_coeffs,
                flags=cv2.SOLVEPNP_SQPNP,
                iterationsCount=self.ransac_iterations,
                reprojectionError=ransac_threshold,
                confidence=self.ransac_confidence,
            )
            if ok and np.all(np.isfinite(tvec)) and tvec[2, 0] > 0:
                errors = self._reprojection_errors(
                    self.aircraft.model_points_flu[mask],
                    pts_2d[mask],
                    rvec,
                    tvec,
                )
                rmse = float(np.sqrt(np.mean(errors**2)))
                score = candidate_score(rvec, tvec, rmse)
                if score < best_score:
                    best_rvec, best_tvec = rvec, tvec
                    best_rmse = rmse
                    best_score = score
                    best_method = "sqpnp_ransac"
        except cv2.error:
            pass

        # Strategy 2: iterative warm start from a previous accepted/predicted pose.
        if warmstart_T_camera_body is not None and _is_finite_transform(
            warmstart_T_camera_body
        ):
            try:
                guess_rvec, guess_tvec = matrix_to_rvec_tvec(
                    warmstart_T_camera_body
                )
                ok, rvec, tvec = cv2.solvePnP(
                    p3,
                    p2,
                    self.camera.K,
                    self.camera.dist_coeffs,
                    rvec=guess_rvec.copy(),
                    tvec=guess_tvec.copy(),
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok and np.all(np.isfinite(tvec)) and tvec[2, 0] > 0:
                    errors = self._reprojection_errors(
                        self.aircraft.model_points_flu[mask],
                        pts_2d[mask],
                        rvec,
                        tvec,
                    )
                    rmse = float(np.sqrt(np.mean(errors**2)))
                    score = candidate_score(rvec, tvec, rmse)
                    if score < best_score:
                        best_rvec, best_tvec = rvec, tvec
                        best_rmse = rmse
                        best_score = score
                        best_method = "warmstart_iterative"
            except cv2.error:
                pass

        # Strategy 3: direct SQPnP on all selected points.
        if best_rvec is None:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    p3,
                    p2,
                    self.camera.K,
                    self.camera.dist_coeffs,
                    flags=cv2.SOLVEPNP_SQPNP,
                )
                if ok and np.all(np.isfinite(tvec)) and tvec[2, 0] > 0:
                    errors = self._reprojection_errors(
                        self.aircraft.model_points_flu[mask],
                        pts_2d[mask],
                        rvec,
                        tvec,
                    )
                    best_rvec, best_tvec = rvec, tvec
                    best_rmse = float(np.sqrt(np.mean(errors**2)))
                    best_method = "sqpnp_direct"
            except cv2.error:
                pass

        if best_rvec is None or best_tvec is None:
            return PoseMeasurementResult(
                False,
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                np.eye(4),
                empty_mask,
                np.nan,
                spread,
                n_used,
                "none",
                ransac_threshold,
                "pnp_all_strategies_failed",
            )

        residuals = self._reprojection_errors(
            self.aircraft.model_points_flu[mask],
            pts_2d[mask],
            best_rvec,
            best_tvec,
        )
        local_inliers = residuals < max(ransac_threshold, 8.0)
        inlier_mask = np.zeros(n_total, dtype=bool)
        selected_indices = np.where(mask)[0]
        inlier_mask[selected_indices[local_inliers]] = True

        T_camera_body_flu = rvec_tvec_to_transform(best_rvec, best_tvec)
        return PoseMeasurementResult(
            True,
            best_rvec.copy(),
            best_tvec.copy(),
            T_camera_body_flu,
            inlier_mask,
            best_rmse,
            spread,
            n_used,
            best_method,
            ransac_threshold,
            "",
        )


# ============================================================================
# 5. PoseQualityGate
# ============================================================================

@dataclass
class PoseGateDecision:
    accepted: bool
    reason: str
    adaptive_rmse_threshold_px: float
    distance_m: float
    position_speed_mps: float = np.nan
    angular_rate_deg_s: float = np.nan


@dataclass
class _GateHistoryItem:
    timestamp_s: float
    distance_m: float
    rmse_px: float
    spread_px: float
    T_camera_body_flu: np.ndarray


class PoseQualityGate:
    """
    Measurement validity gate.

    Far-range PnP translation and attitude are poorly conditioned because the
    keypoint footprint is small. Therefore, instantaneous metric speed and
    angular-rate checks are activated only after the keypoint spread is large
    enough. Before that, validity relies primarily on finite geometry, positive
    depth, inliers and reprojection error. This prevents valid far-range frames
    from alternating unnecessarily between measured and predicted states.

    check() never changes history. commit() is called only after every stage has
    accepted the frame.
    """

    def __init__(
        self,
        base_rmse_threshold_px: float = 8.0,
        max_rmse_threshold_px: float = 20.0,
        history_window: int = 60,
        rmse_climb_factor: float = 6.0,
        max_keypoint_spread_px: float = 900.0,
        min_inliers: int = 4,
        min_depth_m: float = 1.0,
        max_distance_m: float = 50000.0,
        max_position_speed_mps: float = 300.0,
        max_angular_rate_deg_s: float = 120.0,
        min_spread_for_motion_gate_px: float = 90.0,
        geometry_reference_spread_px: float = 150.0,
        max_geometry_relax_factor: float = 3.0,
    ) -> None:
        self.base_rmse_threshold_px = float(base_rmse_threshold_px)
        self.max_rmse_threshold_px = float(max_rmse_threshold_px)
        self.history_window = int(history_window)
        self.rmse_climb_factor = float(rmse_climb_factor)
        self.max_keypoint_spread_px = float(max_keypoint_spread_px)
        self.min_inliers = int(min_inliers)
        self.min_depth_m = float(min_depth_m)
        self.max_distance_m = float(max_distance_m)
        self.max_position_speed_mps = float(max_position_speed_mps)
        self.max_angular_rate_deg_s = float(max_angular_rate_deg_s)
        self.min_spread_for_motion_gate_px = float(
            min_spread_for_motion_gate_px
        )
        self.geometry_reference_spread_px = float(
            geometry_reference_spread_px
        )
        self.max_geometry_relax_factor = float(max_geometry_relax_factor)
        self.history: List[_GateHistoryItem] = []

    def reset(self) -> None:
        self.history.clear()

    def _geometry_relax_factor(self, spread_px: float) -> float:
        spread = max(float(spread_px), 1.0)
        return float(
            np.clip(
                self.geometry_reference_spread_px / spread,
                1.0,
                self.max_geometry_relax_factor,
            )
        )

    def _adaptive_rmse_threshold(self, distance_m: float) -> float:
        if len(self.history) < 5:
            return self.base_rmse_threshold_px

        recent = self.history[-self.history_window :]
        distances = np.array([item.distance_m for item in recent])
        rmses = np.array([item.rmse_px for item in recent])
        similar = (distances >= distance_m * 0.8) & (distances <= distance_m * 1.2)

        if np.sum(similar) < 3:
            return self.base_rmse_threshold_px

        similar_rmses = rmses[similar]
        median = float(np.median(similar_rmses))
        mad = float(np.median(np.abs(similar_rmses - median)))
        threshold = median + 4.0 * max(mad, 0.5)
        return float(
            np.clip(
                threshold,
                self.base_rmse_threshold_px,
                self.max_rmse_threshold_px,
            )
        )

    def check(
        self,
        measurement: PoseMeasurementResult,
        timestamp_s: float,
        reference_T_camera_body: Optional[np.ndarray] = None,
    ) -> PoseGateDecision:
        if not measurement.success:
            return PoseGateDecision(False, measurement.reject_reason, np.nan, np.nan)

        T = measurement.T_camera_body_flu
        if not _is_finite_transform(T):
            return PoseGateDecision(False, "non_finite_transform", np.nan, np.nan)

        R = T[:3, :3]
        t = T[:3, 3]
        determinant = float(np.linalg.det(R))
        orthogonality_error = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
        distance_m = float(np.linalg.norm(t))

        if abs(determinant - 1.0) > 1e-3 or orthogonality_error > 1e-3:
            return PoseGateDecision(False, "invalid_rotation_matrix", np.nan, distance_m)
        if t[2] <= self.min_depth_m:
            return PoseGateDecision(False, "non_positive_or_too_small_depth", np.nan, distance_m)
        if distance_m > self.max_distance_m:
            return PoseGateDecision(False, "distance_exceeds_configured_maximum", np.nan, distance_m)
        if int(np.sum(measurement.inlier_mask)) < self.min_inliers:
            return PoseGateDecision(False, "too_few_pnp_inliers", np.nan, distance_m)
        if measurement.spread_px > self.max_keypoint_spread_px:
            return PoseGateDecision(
                False,
                f"keypoint_spread={measurement.spread_px:.1f}px_exceeds_"
                f"{self.max_keypoint_spread_px:.1f}px",
                np.nan,
                distance_m,
            )
        if not np.isfinite(measurement.rmse_px):
            return PoseGateDecision(False, "non_finite_reprojection_rmse", np.nan, distance_m)
        if measurement.rmse_px > self.max_rmse_threshold_px:
            return PoseGateDecision(
                False,
                f"rmse={measurement.rmse_px:.2f}px_exceeds_hard_max",
                self.max_rmse_threshold_px,
                distance_m,
            )

        # Detect an abrupt RMSE failure, but do not confuse the natural
        # close-range RMSE increase with a catastrophic jump.
        if len(self.history) >= 10:
            recent = self.history[-20:]
            recent_rmse = np.array([item.rmse_px for item in recent])
            recent_spread = np.array([item.spread_px for item in recent])
            recent_median = float(np.median(recent_rmse))
            spread_median = float(np.median(recent_spread))
            geometry_is_changing = measurement.spread_px > 1.25 * max(spread_median, 1.0)
            if (
                not geometry_is_changing
                and recent_median > 0
                and measurement.rmse_px > self.rmse_climb_factor * recent_median
            ):
                return PoseGateDecision(
                    False,
                    (
                        f"rmse_climb={measurement.rmse_px:.2f}px_exceeds_"
                        f"{self.rmse_climb_factor:.1f}x_median_"
                        f"{recent_median:.2f}px"
                    ),
                    np.nan,
                    distance_m,
                )

        adaptive_threshold = self._adaptive_rmse_threshold(distance_m)
        if measurement.rmse_px >= adaptive_threshold:
            return PoseGateDecision(
                False,
                (
                    f"rmse={measurement.rmse_px:.2f}px_not_below_"
                    f"adaptive_threshold={adaptive_threshold:.2f}px"
                ),
                adaptive_threshold,
                distance_m,
            )

        position_speed = np.nan
        angular_rate = np.nan
        spread = float(measurement.spread_px)
        relax = self._geometry_relax_factor(spread)

        # At small keypoint spread, metric depth and orientation are too noisy
        # for a hard frame-to-frame motion gate. Activate it only once geometry
        # becomes sufficiently informative.
        if self.history and spread >= self.min_spread_for_motion_gate_px:
            previous = self.history[-1]
            dt = timestamp_s - previous.timestamp_s
            if dt > EPS:
                position_speed = float(
                    np.linalg.norm(T[:3, 3] - previous.T_camera_body_flu[:3, 3]) / dt
                )
                angular_rate = (
                    _rotation_geodesic_deg(
                        previous.T_camera_body_flu[:3, :3], T[:3, :3]
                    )
                    / dt
                )
                allowed_position_speed = self.max_position_speed_mps * relax
                allowed_angular_rate = self.max_angular_rate_deg_s * relax
                if position_speed > allowed_position_speed:
                    return PoseGateDecision(
                        False,
                        (
                            f"position_speed={position_speed:.1f}mps_exceeds_"
                            f"geometry_limit={allowed_position_speed:.1f}mps"
                        ),
                        adaptive_threshold,
                        distance_m,
                        position_speed,
                        angular_rate,
                    )
                if angular_rate > allowed_angular_rate:
                    return PoseGateDecision(
                        False,
                        (
                            f"angular_rate={angular_rate:.1f}degps_exceeds_"
                            f"geometry_limit={allowed_angular_rate:.1f}degps"
                        ),
                        adaptive_threshold,
                        distance_m,
                        position_speed,
                        angular_rate,
                    )

        # Optional innovation check against the robust tracker warm start. It is
        # also disabled at very small spreads to avoid rejecting far-range PnP.
        if (
            reference_T_camera_body is not None
            and _is_finite_transform(reference_T_camera_body)
            and spread >= self.min_spread_for_motion_gate_px
        ):
            position_innovation = float(
                np.linalg.norm(T[:3, 3] - reference_T_camera_body[:3, 3])
            )
            rotation_innovation = _rotation_geodesic_deg(
                reference_T_camera_body[:3, :3], T[:3, :3]
            )
            allowed_position_innovation = max(5.0, 0.04 * distance_m * relax)
            allowed_rotation_innovation = max(4.0, 6.0 * relax)
            if position_innovation > allowed_position_innovation:
                return PoseGateDecision(
                    False,
                    (
                        f"position_innovation={position_innovation:.1f}m_exceeds_"
                        f"{allowed_position_innovation:.1f}m"
                    ),
                    adaptive_threshold,
                    distance_m,
                    position_speed,
                    angular_rate,
                )
            if rotation_innovation > allowed_rotation_innovation:
                return PoseGateDecision(
                    False,
                    (
                        f"rotation_innovation={rotation_innovation:.1f}deg_exceeds_"
                        f"{allowed_rotation_innovation:.1f}deg"
                    ),
                    adaptive_threshold,
                    distance_m,
                    position_speed,
                    angular_rate,
                )

        return PoseGateDecision(
            True,
            "quality_gate_ok",
            adaptive_threshold,
            distance_m,
            position_speed,
            angular_rate,
        )

    def commit(
        self,
        measurement: PoseMeasurementResult,
        timestamp_s: float,
    ) -> None:
        self.history.append(
            _GateHistoryItem(
                timestamp_s=float(timestamp_s),
                distance_m=float(np.linalg.norm(measurement.tvec)),
                rmse_px=float(measurement.rmse_px),
                spread_px=float(measurement.spread_px),
                T_camera_body_flu=measurement.T_camera_body_flu.copy(),
            )
        )
        if len(self.history) > self.history_window:
            self.history = self.history[-self.history_window :]

# ============================================================================
# 6. CausalPoseFilter
# ============================================================================

@dataclass
class PoseFilterResult:
    T_camera_body_flu: np.ndarray
    history_length: int
    filter_ready: bool
    total_weight: float


@dataclass
class _FilterHistoryItem:
    frame_id: int
    timestamp_s: float
    T_camera_body_flu: np.ndarray


class CausalPoseFilter:
    """
    Causal bilateral pose filter on SE(3).

    Rotation is averaged through a weighted Markley quaternion average rather
    than by directly averaging Rodrigues vectors. Translation is averaged in
    Euclidean space. The current candidate is included without changing the
    stored history; commit() is called only after the final frame is accepted.
    """

    def __init__(
        self,
        fps: float,
        window: int = 5,
        sigma_time_frames: float = 2.0,
        sigma_rotation_deg: float = 3.0,
        sigma_translation_m: float = 20.0,
        relative_translation_sigma: float = 0.025,
    ) -> None:
        if window < 1:
            raise ValueError("Filter window must be at least one.")
        self.fps = float(fps)
        self.window = int(window)
        self.sigma_time_frames = float(sigma_time_frames)
        self.sigma_rotation_rad = float(np.deg2rad(sigma_rotation_deg))
        self.sigma_translation_m = float(sigma_translation_m)
        self.relative_translation_sigma = float(relative_translation_sigma)
        self.history: List[_FilterHistoryItem] = []

    def reset(self) -> None:
        self.history.clear()

    @staticmethod
    def _weighted_quaternion_average(
        rotations: Sequence[np.ndarray],
        weights: np.ndarray,
    ) -> np.ndarray:
        # scipy quaternions are [x, y, z, w]. Markley averaging is sign-invariant.
        quaternions = np.array(
            [Rotation.from_matrix(R).as_quat() for R in rotations],
            dtype=np.float64,
        )
        accumulator = np.zeros((4, 4), dtype=np.float64)
        for q, w in zip(quaternions, weights):
            accumulator += float(w) * np.outer(q, q)
        eigenvalues, eigenvectors = np.linalg.eigh(accumulator)
        q_mean = eigenvectors[:, int(np.argmax(eigenvalues))]
        q_mean /= max(np.linalg.norm(q_mean), EPS)
        return Rotation.from_quat(q_mean).as_matrix()

    def filter_candidate(
        self,
        T_candidate: np.ndarray,
        frame_id: int,
        timestamp_s: float,
    ) -> PoseFilterResult:
        candidate = _FilterHistoryItem(
            frame_id=int(frame_id),
            timestamp_s=float(timestamp_s),
            T_camera_body_flu=T_candidate.copy(),
        )
        items = (self.history + [candidate])[-self.window :]
        history_length = len(items)

        if history_length == 1:
            return PoseFilterResult(
                T_candidate.copy(),
                history_length=1,
                filter_ready=self.window == 1,
                total_weight=1.0,
            )

        R_current = T_candidate[:3, :3]
        t_current = T_candidate[:3, 3]
        translation_sigma = max(
            self.sigma_translation_m,
            self.relative_translation_sigma * float(np.linalg.norm(t_current)),
        )
        weights: List[float] = []

        for item in items:
            actual_frame_gap = max(0.0, (timestamp_s - item.timestamp_s) * self.fps)
            rotation_distance = np.deg2rad(
                _rotation_geodesic_deg(item.T_camera_body_flu[:3, :3], R_current)
            )
            translation_distance = float(
                np.linalg.norm(item.T_camera_body_flu[:3, 3] - t_current)
            )

            w_time = np.exp(
                -0.5 * (actual_frame_gap / max(self.sigma_time_frames, EPS)) ** 2
            )
            w_rotation = np.exp(
                -0.5 * (rotation_distance / max(self.sigma_rotation_rad, EPS)) ** 2
            )
            w_translation = np.exp(
                -0.5
                * (translation_distance / max(translation_sigma, EPS)) ** 2
            )
            weights.append(float(w_time * w_rotation * w_translation))

        weights_array = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(weights_array)) or np.sum(weights_array) < EPS:
            weights_array = np.zeros(history_length, dtype=np.float64)
            weights_array[-1] = 1.0
        weights_array /= np.sum(weights_array)

        rotations = [item.T_camera_body_flu[:3, :3] for item in items]
        translations = np.array(
            [item.T_camera_body_flu[:3, 3] for item in items], dtype=np.float64
        )
        R_filtered = self._weighted_quaternion_average(rotations, weights_array)
        t_filtered = np.sum(translations * weights_array[:, None], axis=0)

        return PoseFilterResult(
            _homogeneous_transform(R_filtered, t_filtered),
            history_length=history_length,
            filter_ready=history_length >= self.window,
            total_weight=float(np.sum(weights_array)),
        )

    def commit(
        self,
        T_raw_measurement: np.ndarray,
        frame_id: int,
        timestamp_s: float,
    ) -> None:
        # Store RAW accepted measurements, preventing feedback accumulation.
        self.history.append(
            _FilterHistoryItem(
                frame_id=int(frame_id),
                timestamp_s=float(timestamp_s),
                T_camera_body_flu=T_raw_measurement.copy(),
            )
        )
        if len(self.history) > self.window:
            self.history = self.history[-self.window :]


# ============================================================================
# 7. PoseTracker
# ============================================================================

@dataclass
class _TrackerState:
    timestamp_s: float
    T_camera_body_flu: np.ndarray


class PoseTracker:
    """
    Robust short-gap predictor.

    The previous implementation estimated angular velocity from only the last
    two accepted frames. At 60 Hz, a small PnP orientation perturbation could
    become a large deg/s estimate and was then extrapolated over as many as
    0.25 s, creating the blue attitude spikes. This implementation:

    1. estimates velocity from several recent accepted states;
    2. takes a component-wise median of consecutive velocity estimates;
    3. clips linear and angular velocity;
    4. damps extrapolation as prediction age increases;
    5. uses attitude hold by default, which is safest for short landing-video
       detection gaps and prevents extrapolated attitude spikes.
    """

    def __init__(
        self,
        max_prediction_gap_s: float = 0.20,
        history_size: int = 10,
        attitude_prediction_mode: str = "hold",
        max_linear_speed_mps: float = 120.0,
        max_angular_speed_deg_s: float = 8.0,
        damping_time_constant_s: float = 0.12,
        max_predicted_rotation_deg: float = 1.0,
    ) -> None:
        if attitude_prediction_mode not in ("hold", "damped_velocity"):
            raise ValueError(
                "attitude_prediction_mode must be 'hold' or 'damped_velocity'."
            )
        self.max_prediction_gap_s = float(max_prediction_gap_s)
        self.history_size = max(2, int(history_size))
        self.attitude_prediction_mode = attitude_prediction_mode
        self.max_linear_speed_mps = float(max_linear_speed_mps)
        self.max_angular_speed_rad_s = float(
            np.deg2rad(max_angular_speed_deg_s)
        )
        self.damping_time_constant_s = float(damping_time_constant_s)
        self.max_predicted_rotation_rad = float(
            np.deg2rad(max_predicted_rotation_deg)
        )
        self.accepted_states: List[_TrackerState] = []
        self.last_prediction_info: Dict[str, float | str] = {}

    def reset(self) -> None:
        self.accepted_states.clear()
        self.last_prediction_info = {}

    @staticmethod
    def _clip_vector_norm(vector: np.ndarray, maximum_norm: float) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(vector))
        if norm <= maximum_norm or norm < EPS:
            return vector
        return vector * (maximum_norm / norm)

    def correct(self, T_filtered: np.ndarray, timestamp_s: float) -> None:
        self.accepted_states.append(
            _TrackerState(float(timestamp_s), T_filtered.copy())
        )
        if len(self.accepted_states) > self.history_size:
            self.accepted_states = self.accepted_states[-self.history_size :]

    def _robust_motion_rates(self) -> Tuple[np.ndarray, np.ndarray, int]:
        if len(self.accepted_states) < 2:
            return np.zeros(3), np.zeros(3), 0

        linear_rates: List[np.ndarray] = []
        angular_rates: List[np.ndarray] = []
        for first, second in zip(
            self.accepted_states[:-1], self.accepted_states[1:]
        ):
            dt = second.timestamp_s - first.timestamp_s
            if dt <= EPS or dt > 0.5:
                continue

            linear = (
                second.T_camera_body_flu[:3, 3]
                - first.T_camera_body_flu[:3, 3]
            ) / dt

            R_increment = (
                first.T_camera_body_flu[:3, :3].T
                @ second.T_camera_body_flu[:3, :3]
            )
            angular = Rotation.from_matrix(R_increment).as_rotvec() / dt

            # Remove completely implausible pair estimates before the median.
            if np.linalg.norm(linear) <= 5.0 * self.max_linear_speed_mps:
                linear_rates.append(linear)
            if np.linalg.norm(angular) <= 10.0 * self.max_angular_speed_rad_s:
                angular_rates.append(angular)

        if linear_rates:
            linear_velocity = np.median(np.vstack(linear_rates), axis=0)
        else:
            linear_velocity = np.zeros(3)
        if angular_rates:
            angular_velocity = np.median(np.vstack(angular_rates), axis=0)
        else:
            angular_velocity = np.zeros(3)

        linear_velocity = self._clip_vector_norm(
            linear_velocity, self.max_linear_speed_mps
        )
        angular_velocity = self._clip_vector_norm(
            angular_velocity, self.max_angular_speed_rad_s
        )
        return linear_velocity, angular_velocity, max(
            len(linear_rates), len(angular_rates)
        )

    def predict(self, timestamp_s: float) -> Optional[np.ndarray]:
        self.last_prediction_info = {}
        if not self.accepted_states:
            return None

        last = self.accepted_states[-1]
        age_s = float(timestamp_s - last.timestamp_s)
        if age_s < -EPS or age_s > self.max_prediction_gap_s:
            return None
        if age_s <= EPS:
            return last.T_camera_body_flu.copy()

        linear_velocity, angular_velocity, pair_count = self._robust_motion_rates()
        tau = max(self.damping_time_constant_s, EPS)
        effective_dt = tau * (1.0 - np.exp(-age_s / tau))

        t_last = last.T_camera_body_flu[:3, 3]
        t_predicted = t_last + linear_velocity * effective_dt
        R_last = last.T_camera_body_flu[:3, :3]

        if self.attitude_prediction_mode == "hold":
            R_predicted = R_last.copy()
            predicted_rotation_deg = 0.0
        else:
            rotation_vector = angular_velocity * effective_dt
            rotation_norm = float(np.linalg.norm(rotation_vector))
            if rotation_norm > self.max_predicted_rotation_rad > 0:
                rotation_vector *= self.max_predicted_rotation_rad / rotation_norm
            R_predicted = R_last @ Rotation.from_rotvec(rotation_vector).as_matrix()
            predicted_rotation_deg = float(np.rad2deg(np.linalg.norm(rotation_vector)))

        T_predicted = _homogeneous_transform(R_predicted, t_predicted)
        if T_predicted[2, 3] <= 0 or not _is_finite_transform(T_predicted):
            return None

        self.last_prediction_info = {
            "prediction_age_s": age_s,
            "prediction_effective_dt_s": effective_dt,
            "tracker_rate_pair_count": float(pair_count),
            "tracker_linear_speed_mps": float(np.linalg.norm(linear_velocity)),
            "tracker_angular_speed_deg_s": float(
                np.rad2deg(np.linalg.norm(angular_velocity))
            ),
            "predicted_rotation_deg": predicted_rotation_deg,
            "attitude_prediction_mode": self.attitude_prediction_mode,
        }
        return T_predicted

    def warmstart(self, timestamp_s: float) -> Optional[np.ndarray]:
        return self.predict(timestamp_s)

# ============================================================================
# 8. CoordinateConverter
# ============================================================================

class CoordinateConverter:
    """
    Convert body-to-camera pose into local NED and runway products.

    The former code treated camera optical forward as runway forward. In the
    present geometry the camera is on the eastern approach extension and looks
    approximately east toward the incoming aircraft, while the aircraft lands
    westbound. Consequently an aircraft aligned with 28L appears at roughly
    180 deg in the camera-aligned runway frame. Absolute heading requires the
    camera azimuth in NED; this is a fixed coordinate transform, not a GT bias.
    """

    def __init__(
        self,
        camera: CameraModel,
        aircraft: AircraftModel,
        runway: RunwayGeometry,
    ) -> None:
        self.camera = camera
        self.aircraft = aircraft
        self.runway = runway

    def R_ned_from_camera(self) -> np.ndarray:
        """
        Camera basis vectors expressed in NED, including measured yaw, pitch
        and roll installation angles.

        OpenCV camera frame:
            x: image right, y: image down, z: optical forward.

        Fixed camera attitude:
            yaw   = true-north heading of optical forward;
            pitch = elevation_deg, positive optical-axis upward;
            roll  = right-hand rotation about camera +z, positive clockwise
                    in the image because image +y points downward.

        Ground truth is not involved in this transform.
        """
        yaw = np.deg2rad(float(self.runway.camera_view_heading_true_deg))
        pitch = np.deg2rad(float(self.camera.elevation_deg))
        roll = np.deg2rad(float(self.camera.roll_deg))

        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)

        # Zero-roll camera axes expressed in NED.
        x0 = np.array([-sy, cy, 0.0], dtype=np.float64)
        y0 = np.array([sp * cy, sp * sy, cp], dtype=np.float64)
        z0 = np.array([cp * cy, cp * sy, -sp], dtype=np.float64)
        R_ned_camera_zero_roll = np.column_stack([x0, y0, z0])

        # Camera-frame roll about optical axis (+z). With roll=0 deg this is
        # exactly the zero-roll installation matrix above.
        cr, sr = np.cos(roll), np.sin(roll)
        R_roll_about_camera_z = np.array(
            [[cr, -sr, 0.0],
             [sr,  cr, 0.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        R_ned_camera = R_ned_camera_zero_roll @ R_roll_about_camera_z

        # Numerical orthonormalization guards against accumulated roundoff.
        u, _, vt = np.linalg.svd(R_ned_camera)
        R_ned_camera = u @ vt
        if np.linalg.det(R_ned_camera) < 0:
            u[:, -1] *= -1.0
            R_ned_camera = u @ vt
        return R_ned_camera

    def R_ned_from_runway(self) -> np.ndarray:
        heading = np.deg2rad(self.runway.landing_heading_true_deg)
        c, s = np.cos(heading), np.sin(heading)
        # Columns: runway forward, runway right, runway down in NED.
        return np.array(
            [[c, -s, 0.0],
             [s,  c, 0.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def T_ned_from_camera(self) -> np.ndarray:
        # Local NED origin is the camera reference point.
        return _homogeneous_transform(
            self.R_ned_from_camera(), np.zeros(3, dtype=np.float64)
        )

    def T_runway_from_camera(self) -> np.ndarray:
        R_runway_from_ned = self.R_ned_from_runway().T
        R_runway_from_camera = R_runway_from_ned @ self.R_ned_from_camera()
        return _homogeneous_transform(
            R_runway_from_camera,
            self.runway.camera_position_runway_m,
        )

    def convert(self, T_camera_body_flu: np.ndarray) -> Dict[str, np.ndarray]:
        R_camera_body_flu = T_camera_body_flu[:3, :3]
        t_camera_body_origin = T_camera_body_flu[:3, 3:4]

        # Change only the body-axis basis from FRD to FLU. Translation remains
        # the location of the same model origin.
        R_camera_body_frd = R_camera_body_flu @ self.aircraft.R_flu_from_frd
        T_camera_body_frd = _homogeneous_transform(
            R_camera_body_frd, t_camera_body_origin
        )

        T_ned_camera = self.T_ned_from_camera()
        T_runway_camera = self.T_runway_from_camera()
        T_ned_body_frd = T_ned_camera @ T_camera_body_frd
        T_runway_body_frd = T_runway_camera @ T_camera_body_frd

        position_camera_reference = transform_point(
            T_camera_body_flu, self.aircraft.reference_point_flu_m
        )
        position_ned_reference = transform_point(
            T_ned_camera, position_camera_reference
        )
        position_runway_reference = transform_point(
            T_runway_camera, position_camera_reference
        )

        return {
            "T_camera_body_flu": T_camera_body_flu.copy(),
            "T_camera_body_frd": T_camera_body_frd,
            "T_ned_body_frd": T_ned_body_frd,
            "T_runway_body_frd": T_runway_body_frd,
            "position_camera_model_origin_m": t_camera_body_origin.copy(),
            "position_camera_reference_m": position_camera_reference,
            "position_ned_reference_m": position_ned_reference,
            "position_runway_reference_m": position_runway_reference,
        }

    @staticmethod
    def euler_zyx_deg(R_reference_body_frd: np.ndarray) -> Tuple[float, float, float]:
        """
        Return roll, pitch, yaw/heading for:
            R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

        Gimbal lock occurs only near |pitch|=90 deg. A 90 deg or constant yaw
        error with pitch near 0 deg is therefore a reference-frame azimuth
        problem, not an Euler singularity.
        """
        R = np.asarray(R_reference_body_frd, dtype=np.float64).reshape(3, 3)
        sp = float(np.clip(-R[2, 0], -1.0, 1.0))
        pitch = np.arcsin(sp)

        if abs(sp) < 0.99999:
            roll = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = 0.0
            yaw = np.arctan2(-R[0, 1], R[1, 1])

        return (
            float(np.rad2deg(roll)),
            float(np.rad2deg(pitch)),
            float(np.rad2deg(yaw) % 360.0),
        )

# ============================================================================
# 9. AttitudeOutput
# ============================================================================

class AttitudeOutput:
    """Build user-facing pose records and mark flight-state anomalies."""

    def __init__(
        self,
        roll_abnormal_deg: float = 20.0,
        pitch_min_deg: float = -8.0,
        pitch_max_deg: float = 18.0,
        angular_rate_abnormal_deg_s: float = 30.0,
    ) -> None:
        self.roll_abnormal_deg = float(roll_abnormal_deg)
        self.pitch_min_deg = float(pitch_min_deg)
        self.pitch_max_deg = float(pitch_max_deg)
        self.angular_rate_abnormal_deg_s = float(angular_rate_abnormal_deg_s)
        self.previous_attitude: Optional[Tuple[float, float, float, float]] = None

    def reset(self) -> None:
        self.previous_attitude = None

    def classify(
        self,
        roll_deg: float,
        pitch_deg: float,
        heading_deg: float,
        timestamp_s: float,
    ) -> Dict[str, object]:
        excessive_roll = abs(roll_deg) > self.roll_abnormal_deg
        excessive_pitch = (
            pitch_deg < self.pitch_min_deg or pitch_deg > self.pitch_max_deg
        )
        excessive_rate = False
        roll_rate = pitch_rate = yaw_rate = np.nan

        if self.previous_attitude is not None:
            prev_roll, prev_pitch, prev_heading, prev_time = self.previous_attitude
            dt = timestamp_s - prev_time
            if dt > EPS:
                roll_rate = (roll_deg - prev_roll) / dt
                pitch_rate = (pitch_deg - prev_pitch) / dt
                yaw_rate = _wrap_angle_deg(heading_deg - prev_heading) / dt
                excessive_rate = max(
                    abs(roll_rate), abs(pitch_rate), abs(yaw_rate)
                ) > self.angular_rate_abnormal_deg_s

        self.previous_attitude = (
            roll_deg, pitch_deg, heading_deg, timestamp_s
        )
        abnormal = excessive_roll or excessive_pitch or excessive_rate
        reasons: List[str] = []
        if excessive_roll:
            reasons.append("excessive_roll")
        if excessive_pitch:
            reasons.append("excessive_pitch")
        if excessive_rate:
            reasons.append("excessive_attitude_rate")

        return {
            "flight_state": "abnormal" if abnormal else "normal",
            "abnormal_reason": ";".join(reasons),
            "is_abnormal_roll": excessive_roll,
            "is_abnormal_pitch": excessive_pitch,
            "is_abnormal_rate": excessive_rate,
            "roll_rate_deg_s": roll_rate,
            "pitch_rate_deg_s": pitch_rate,
            "yaw_rate_deg_s": yaw_rate,
        }

    @staticmethod
    def invalid_record(frame_id: int, timestamp_s: float, reason: str) -> Dict:
        nan3 = np.full((3, 1), np.nan)
        nan4 = np.full((4, 4), np.nan)
        return {
            "frame": int(frame_id),
            "time_s": float(timestamp_s),
            "pose_valid": False,
            "measurement_valid": False,
            "pose_source": "invalid",
            "reject_reason": reason,
            "roll": np.nan,
            "pitch": np.nan,
            "yaw": np.nan,
            "heading_ned": np.nan,
            "yaw_runway_relative": np.nan,
            "roll_rate_deg_s": np.nan,
            "pitch_rate_deg_s": np.nan,
            "yaw_rate_deg_s": np.nan,
            "flight_state": "unknown",
            "abnormal_reason": "",
            "is_abnormal_roll": False,
            "is_abnormal_pitch": False,
            "is_abnormal_rate": False,
            "raw_rvec": nan3.copy(),
            "raw_tvec": nan3.copy(),
            "filtered_rvec": nan3.copy(),
            "filtered_tvec": nan3.copy(),
            "T_camera_body_flu": nan4.copy(),
            "T_camera_body_frd": nan4.copy(),
            "T_ned_body_frd": nan4.copy(),
            "T_runway_body_frd": nan4.copy(),
            "position_camera_model_origin_m": nan3.copy(),
            "position_camera_reference_m": nan3.copy(),
            "position_ned_reference_m": nan3.copy(),
            "position_runway_reference_m": nan3.copy(),
            "rmse": np.nan,
            "inlier_count": 0,
            "filter_history_length": 0,
            "filter_ready": False,
            "pnp_method": "none",
        }

    def build_record(
        self,
        frame_id: int,
        timestamp_s: float,
        pose_source: str,
        T_output: np.ndarray,
        converted: Dict[str, np.ndarray],
        measurement: Optional[PoseMeasurementResult],
        filter_result: Optional[PoseFilterResult],
        reject_reason: str = "",
    ) -> Dict:
        roll, pitch, heading_ned = CoordinateConverter.euler_zyx_deg(
            converted["T_ned_body_frd"][:3, :3]
        )
        _, _, yaw_runway_360 = CoordinateConverter.euler_zyx_deg(
            converted["T_runway_body_frd"][:3, :3]
        )
        yaw_runway_relative = _wrap_angle_deg(yaw_runway_360)

        state = self.classify(roll, pitch, heading_ned, timestamp_s)
        filtered_rvec, filtered_tvec = matrix_to_rvec_tvec(T_output)

        if measurement is not None and measurement.success:
            raw_rvec = measurement.rvec.copy()
            raw_tvec = measurement.tvec.copy()
            rmse = measurement.rmse_px
            inlier_count = int(np.sum(measurement.inlier_mask))
            pnp_method = measurement.method
        else:
            raw_rvec = np.full((3, 1), np.nan)
            raw_tvec = np.full((3, 1), np.nan)
            rmse = np.nan
            inlier_count = 0
            pnp_method = "none"

        record = {
            "frame": int(frame_id),
            "time_s": float(timestamp_s),
            "pose_valid": True,
            "measurement_valid": pose_source == "measured",
            "pose_source": pose_source,
            "reject_reason": reject_reason,
            "roll": roll,
            "pitch": pitch,
            # Backward-compatible yaw field now means absolute NED heading.
            "yaw": heading_ned,
            "heading_ned": heading_ned,
            "yaw_runway_relative": yaw_runway_relative,
            "raw_rvec": raw_rvec,
            "raw_tvec": raw_tvec,
            "filtered_rvec": filtered_rvec,
            "filtered_tvec": filtered_tvec,
            "rmse": rmse,
            "inlier_count": inlier_count,
            "pnp_method": pnp_method,
            "filter_history_length": (
                filter_result.history_length if filter_result is not None else 0
            ),
            "filter_ready": (
                filter_result.filter_ready if filter_result is not None else False
            ),
        }
        record.update(converted)
        record.update(state)
        return record

# ============================================================================
# Online pipeline orchestration
# ============================================================================

class OnlinePosePipeline:
    """Online pipeline. This class has no ground-truth input or dependency."""

    def __init__(
        self,
        measurement_solver: PoseMeasurement,
        quality_gate: PoseQualityGate,
        pose_filter: CausalPoseFilter,
        tracker: PoseTracker,
        converter: CoordinateConverter,
        output_builder: AttitudeOutput,
        fps: float,
        enable_prediction: bool = True,
    ) -> None:
        self.measurement_solver = measurement_solver
        self.quality_gate = quality_gate
        self.pose_filter = pose_filter
        self.tracker = tracker
        self.converter = converter
        self.output_builder = output_builder
        self.fps = float(fps)
        self.enable_prediction = bool(enable_prediction)

    @staticmethod
    def _has_detection(pts: np.ndarray, conf: np.ndarray) -> bool:
        finite_count = int(np.sum(np.isfinite(pts).all(axis=1)))
        return finite_count >= 4 and np.sum(np.asarray(conf) > 0.05) >= 4

    @staticmethod
    def _validate_filtered_transform(T: np.ndarray) -> Tuple[bool, str]:
        if not _is_finite_transform(T):
            return False, "filtered_transform_non_finite"
        if T[2, 3] <= 0:
            return False, "filtered_depth_non_positive"
        R = T[:3, :3]
        if abs(np.linalg.det(R) - 1.0) > 1e-3:
            return False, "filtered_rotation_invalid"
        return True, "filtered_transform_ok"

    def run(
        self,
        all_pts: Sequence[np.ndarray],
        all_confs: Sequence[np.ndarray],
        enable_diagnostics: bool = True,
    ) -> Tuple[List[Dict], List[Dict]]:
        if len(all_pts) != len(all_confs):
            raise ValueError("all_pts and all_confs must have equal lengths.")

        records: List[Dict] = []
        diagnostics: List[Dict] = []
        measured_count = predicted_count = invalid_count = 0

        for frame_id, (pts, conf) in enumerate(zip(all_pts, all_confs)):
            timestamp_s = frame_id / self.fps
            diag: Dict = {
                "frame": frame_id,
                "time_s": timestamp_s,
                "has_yolo_det": False,
                "pose_source": "invalid",
                "reject_reason": "",
            }

            measurement: Optional[PoseMeasurementResult] = None
            filter_result: Optional[PoseFilterResult] = None
            output_T: Optional[np.ndarray] = None
            reject_reason = ""

            has_detection = self._has_detection(pts, conf)
            diag["has_yolo_det"] = has_detection
            finite_conf = np.asarray(conf)[np.isfinite(conf)]
            if finite_conf.size:
                diag["mean_conf"] = float(np.mean(finite_conf))
                diag["min_conf"] = float(np.min(finite_conf))
                diag["n_high_conf"] = int(np.sum(finite_conf >= 0.3))

            if has_detection:
                warmstart = self.tracker.warmstart(timestamp_s)
                measurement = self.measurement_solver.solve(
                    pts,
                    conf,
                    warmstart_T_camera_body=warmstart,
                )

                diag.update(
                    {
                        "n_pts_used": measurement.n_points_used,
                        "spread_px": measurement.spread_px,
                        "ransac_reproj_thresh": measurement.ransac_threshold_px,
                        "pnp_method": measurement.method,
                        "pnp_rmse": measurement.rmse_px,
                        "inlier_count": int(np.sum(measurement.inlier_mask)),
                    }
                )

                if measurement.success:
                    gate_decision = self.quality_gate.check(
                        measurement,
                        timestamp_s,
                        reference_T_camera_body=warmstart,
                    )
                    diag.update(
                        {
                            "gate_result": gate_decision.reason,
                            "adaptive_rmse_threshold_px": (
                                gate_decision.adaptive_rmse_threshold_px
                            ),
                            "distance_m": gate_decision.distance_m,
                            "position_speed_mps": gate_decision.position_speed_mps,
                            "angular_rate_deg_s": gate_decision.angular_rate_deg_s,
                        }
                    )

                    if gate_decision.accepted:
                        filter_result = self.pose_filter.filter_candidate(
                            measurement.T_camera_body_flu,
                            frame_id,
                            timestamp_s,
                        )
                        final_ok, final_reason = self._validate_filtered_transform(
                            filter_result.T_camera_body_flu
                        )
                        diag["final_pose_check"] = final_reason

                        if final_ok:
                            # Commit all state only after every check has passed.
                            self.quality_gate.commit(measurement, timestamp_s)
                            self.pose_filter.commit(
                                measurement.T_camera_body_flu,
                                frame_id,
                                timestamp_s,
                            )
                            self.tracker.correct(
                                filter_result.T_camera_body_flu, timestamp_s
                            )
                            output_T = filter_result.T_camera_body_flu
                            diag["pose_source"] = "measured"
                        else:
                            reject_reason = final_reason
                    else:
                        reject_reason = gate_decision.reason
                else:
                    reject_reason = measurement.reject_reason
            else:
                reject_reason = "no_yolo_detection_or_too_few_keypoints"

            if output_T is None and self.enable_prediction:
                predicted_T = self.tracker.predict(timestamp_s)
                if predicted_T is not None:
                    output_T = predicted_T
                    diag["pose_source"] = "predicted"
                    diag["prediction_reason"] = reject_reason
                    diag.update(self.tracker.last_prediction_info)

            if output_T is not None:
                converted = self.converter.convert(output_T)
                record = self.output_builder.build_record(
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    pose_source=diag["pose_source"],
                    T_output=output_T,
                    converted=converted,
                    measurement=(
                        measurement if diag["pose_source"] == "measured" else None
                    ),
                    filter_result=(
                        filter_result if diag["pose_source"] == "measured" else None
                    ),
                    reject_reason=(
                        "" if diag["pose_source"] == "measured" else reject_reason
                    ),
                )
                if diag["pose_source"] == "measured":
                    measured_count += 1
                else:
                    predicted_count += 1
            else:
                diag["pose_source"] = "invalid"
                diag["reject_reason"] = reject_reason
                record = self.output_builder.invalid_record(
                    frame_id, timestamp_s, reject_reason
                )
                invalid_count += 1

            if not diag["reject_reason"] and diag["pose_source"] == "invalid":
                diag["reject_reason"] = reject_reason
            records.append(record)
            if enable_diagnostics:
                diagnostics.append(diag)

            if (frame_id + 1) % 200 == 0:
                print(
                    f"  Processed {frame_id + 1}/{len(all_pts)}: "
                    f"measured={measured_count}, predicted={predicted_count}, "
                    f"invalid={invalid_count}"
                )

        print("\n  Online pipeline summary:")
        print(f"    Total frames:       {len(records)}")
        print(f"    Measured poses:     {measured_count}")
        print(f"    Predicted poses:    {predicted_count}")
        print(f"    Invalid frames:     {invalid_count}")

        if enable_diagnostics:
            print_rejection_diagnostics(diagnostics, self.fps)

        return records, diagnostics


# ============================================================================
# Result I/O
# ============================================================================


def _format_float(value: object, precision: int = 6) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    return f"{numeric:.{precision}f}" if np.isfinite(numeric) else ""


def _flatten_matrix_fields(
    row: Dict[str, object],
    prefix: str,
    matrix: np.ndarray,
) -> None:
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        return
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            row[f"{prefix}_{i}{j}"] = _format_float(matrix[i, j], 8)


def save_results_csv(
    path: str | Path,
    records: Sequence[Dict],
) -> None:
    base_fields = [
        "frame", "time_s", "pose_valid", "measurement_valid", "pose_source",
        "reject_reason", "flight_state", "abnormal_reason",
        "is_abnormal_roll", "is_abnormal_pitch", "is_abnormal_rate",
        "roll_deg", "pitch_deg", "yaw_deg", "heading_ned_deg",
        "yaw_runway_relative_deg",
        "roll_rate_deg_s", "pitch_rate_deg_s", "yaw_rate_deg_s",
        "raw_rvec_x", "raw_rvec_y", "raw_rvec_z",
        "raw_tvec_x_m", "raw_tvec_y_m", "raw_tvec_z_m",
        "filtered_rvec_x", "filtered_rvec_y", "filtered_rvec_z",
        "filtered_tvec_x_m", "filtered_tvec_y_m", "filtered_tvec_z_m",
        "camera_model_origin_x_m", "camera_model_origin_y_m",
        "camera_model_origin_z_m", "camera_reference_x_m",
        "camera_reference_y_m", "camera_reference_z_m",
        "ned_reference_north_m", "ned_reference_east_m", "ned_reference_down_m",
        "runway_reference_x_m", "runway_reference_y_m", "runway_reference_z_m",
        "rmse_px", "inlier_count", "pnp_method",
        "filter_history_length", "filter_ready",
    ]
    matrix_fields: List[str] = []
    for prefix in (
        "T_camera_body_flu",
        "T_camera_body_frd",
        "T_ned_body_frd",
        "T_runway_body_frd",
    ):
        matrix_fields.extend([f"{prefix}_{i}{j}" for i in range(4) for j in range(4)])
    fields = base_fields + matrix_fields

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()

        for record in records:
            raw_rvec = np.asarray(record["raw_rvec"]).reshape(3)
            raw_tvec = np.asarray(record["raw_tvec"]).reshape(3)
            filtered_rvec = np.asarray(record["filtered_rvec"]).reshape(3)
            filtered_tvec = np.asarray(record["filtered_tvec"]).reshape(3)
            p_origin = np.asarray(record["position_camera_model_origin_m"]).reshape(3)
            p_camera_ref = np.asarray(record["position_camera_reference_m"]).reshape(3)
            p_ned_ref = np.asarray(record["position_ned_reference_m"]).reshape(3)
            p_runway_ref = np.asarray(record["position_runway_reference_m"]).reshape(3)

            row: Dict[str, object] = {
                "frame": record["frame"],
                "time_s": _format_float(record["time_s"], 6),
                "pose_valid": int(bool(record["pose_valid"])),
                "measurement_valid": int(bool(record["measurement_valid"])),
                "pose_source": record["pose_source"],
                "reject_reason": record["reject_reason"],
                "flight_state": record["flight_state"],
                "abnormal_reason": record["abnormal_reason"],
                "is_abnormal_roll": int(bool(record["is_abnormal_roll"])),
                "is_abnormal_pitch": int(bool(record["is_abnormal_pitch"])),
                "is_abnormal_rate": int(bool(record["is_abnormal_rate"])),
                "roll_deg": _format_float(record["roll"], 6),
                "pitch_deg": _format_float(record["pitch"], 6),
                "yaw_deg": _format_float(record["yaw"], 6),
                "heading_ned_deg": _format_float(record["heading_ned"], 6),
                "yaw_runway_relative_deg": _format_float(
                    record["yaw_runway_relative"], 6
                ),
                "roll_rate_deg_s": _format_float(record["roll_rate_deg_s"], 6),
                "pitch_rate_deg_s": _format_float(record["pitch_rate_deg_s"], 6),
                "yaw_rate_deg_s": _format_float(record["yaw_rate_deg_s"], 6),
                "raw_rvec_x": _format_float(raw_rvec[0], 8),
                "raw_rvec_y": _format_float(raw_rvec[1], 8),
                "raw_rvec_z": _format_float(raw_rvec[2], 8),
                "raw_tvec_x_m": _format_float(raw_tvec[0], 6),
                "raw_tvec_y_m": _format_float(raw_tvec[1], 6),
                "raw_tvec_z_m": _format_float(raw_tvec[2], 6),
                "filtered_rvec_x": _format_float(filtered_rvec[0], 8),
                "filtered_rvec_y": _format_float(filtered_rvec[1], 8),
                "filtered_rvec_z": _format_float(filtered_rvec[2], 8),
                "filtered_tvec_x_m": _format_float(filtered_tvec[0], 6),
                "filtered_tvec_y_m": _format_float(filtered_tvec[1], 6),
                "filtered_tvec_z_m": _format_float(filtered_tvec[2], 6),
                "camera_model_origin_x_m": _format_float(p_origin[0], 6),
                "camera_model_origin_y_m": _format_float(p_origin[1], 6),
                "camera_model_origin_z_m": _format_float(p_origin[2], 6),
                "camera_reference_x_m": _format_float(p_camera_ref[0], 6),
                "camera_reference_y_m": _format_float(p_camera_ref[1], 6),
                "camera_reference_z_m": _format_float(p_camera_ref[2], 6),
                "ned_reference_north_m": _format_float(p_ned_ref[0], 6),
                "ned_reference_east_m": _format_float(p_ned_ref[1], 6),
                "ned_reference_down_m": _format_float(p_ned_ref[2], 6),
                "runway_reference_x_m": _format_float(p_runway_ref[0], 6),
                "runway_reference_y_m": _format_float(p_runway_ref[1], 6),
                "runway_reference_z_m": _format_float(p_runway_ref[2], 6),
                "rmse_px": _format_float(record["rmse"], 6),
                "inlier_count": record["inlier_count"],
                "pnp_method": record["pnp_method"],
                "filter_history_length": record["filter_history_length"],
                "filter_ready": int(bool(record["filter_ready"])),
            }
            for prefix in (
                "T_camera_body_flu",
                "T_camera_body_frd",
                "T_ned_body_frd",
                "T_runway_body_frd",
            ):
                _flatten_matrix_fields(row, prefix, record[prefix])
            writer.writerow(row)


def save_diagnostics_csv(path: str | Path, diagnostics: Sequence[Dict]) -> None:
    fields = [
        "frame", "time_s", "has_yolo_det", "mean_conf", "min_conf",
        "n_high_conf", "n_pts_used", "spread_px", "ransac_reproj_thresh",
        "pnp_method", "pnp_rmse", "inlier_count", "gate_result",
        "adaptive_rmse_threshold_px", "distance_m", "position_speed_mps",
        "angular_rate_deg_s", "final_pose_check", "pose_source",
        "prediction_reason", "prediction_age_s", "prediction_effective_dt_s",
        "tracker_rate_pair_count", "tracker_linear_speed_mps",
        "tracker_angular_speed_deg_s", "predicted_rotation_deg",
        "attitude_prediction_mode", "reject_reason",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for diag in diagnostics:
            row = {key: diag.get(key, "") for key in fields}
            for key in (
                "time_s", "mean_conf", "min_conf", "spread_px",
                "ransac_reproj_thresh", "pnp_rmse",
                "adaptive_rmse_threshold_px", "distance_m",
                "position_speed_mps", "angular_rate_deg_s",
                "prediction_age_s", "prediction_effective_dt_s",
                "tracker_rate_pair_count", "tracker_linear_speed_mps",
                "tracker_angular_speed_deg_s", "predicted_rotation_deg",
            ):
                if key in diag:
                    row[key] = _format_float(diag.get(key), 6)
            writer.writerow(row)


def save_system_configuration(
    path: str | Path,
    camera: CameraModel,
    runway: RunwayGeometry,
    aircraft: AircraftModel,
    fps: float,
    pose_filter: CausalPoseFilter,
    tracker: PoseTracker,
) -> None:
    config = {
        "important_note": (
            "Ground truth is excluded from online pose estimation and is used "
            "only by the evaluation module after inference."
        ),
        "camera": {
            "fx": camera.fx,
            "fy": camera.fy,
            "cx": camera.cx,
            "cy": camera.cy,
            "dist_coeffs": camera.dist_coeffs.tolist(),
            "fixed_camera_pitch_deg": camera.elevation_deg,
            "fixed_camera_roll_deg": camera.roll_deg,
            "fixed_camera_yaw_true_deg": runway.camera_view_heading_true_deg,
        },
        "runway": {
            "designator": runway.runway_designator,
            "landing_heading_true_deg": runway.landing_heading_true_deg,
            "camera_to_threshold_distance_m": runway.camera_to_threshold_distance_m,
            "camera_position_runway_m": runway.camera_position_runway_m.tolist(),
            "heading_warning": (
                "Runway numbers are rounded magnetic directions. For comparison "
                "with X-Plane true heading, enter the exact true bearing from "
                "airport metadata rather than blindly using 268."
            ),
        },
        "aircraft": {
            "coordinate_frame": "FLU: x forward, y left, z up",
            "model_origin_meaning": (
                "PnP tvec is the camera-frame position of this model origin."
            ),
            "reference_point_flu_m": aircraft.reference_point_flu_m.tolist(),
            "keypoint_names": list(aircraft.keypoint_names),
        },
        "pipeline": {
            "fps": fps,
            "filter_window_measurements": pose_filter.window,
            "filter_sigma_time_frames": pose_filter.sigma_time_frames,
            "filter_sigma_rotation_deg": np.rad2deg(
                pose_filter.sigma_rotation_rad
            ),
            "filter_sigma_translation_m": pose_filter.sigma_translation_m,
            "filter_relative_translation_sigma": (
                pose_filter.relative_translation_sigma
            ),
            "max_prediction_gap_s": tracker.max_prediction_gap_s,
            "tracker_history_size": tracker.history_size,
            "attitude_prediction_mode": tracker.attitude_prediction_mode,
            "tracker_max_linear_speed_mps": tracker.max_linear_speed_mps,
            "tracker_max_angular_speed_deg_s": np.rad2deg(
                tracker.max_angular_speed_rad_s
            ),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

# ============================================================================
# 10. Evaluation — ground truth is allowed only in this section
# ============================================================================

class PoseEvaluation:
    """Ground-truth loading, plotting and error statistics."""

    @staticmethod
    def load_xplane_csv(path: str | Path) -> Dict[str, np.ndarray]:
        import pandas as pd

        dataframe = pd.read_csv(path)
        dataframe.columns = [column.strip().lower() for column in dataframe.columns]
        rename_map: Dict[str, str] = {}
        columns = set(dataframe.columns)

        if "roll_deg" in columns and "roll" not in columns:
            rename_map["roll_deg"] = "roll"
        if "pitch_deg" in columns and "pitch" not in columns:
            rename_map["pitch_deg"] = "pitch"
        if "yaw_deg" in columns and "yaw" not in columns:
            rename_map["yaw_deg"] = "yaw"
        if "heading" in columns and "yaw" not in columns and "yaw_deg" not in columns:
            rename_map["heading"] = "yaw"
        if "frame_id" in columns and "frame" not in columns:
            rename_map["frame_id"] = "frame"
        if "timestamp" in columns and "time" not in columns:
            rename_map["timestamp"] = "time"

        if rename_map:
            dataframe.rename(columns=rename_map, inplace=True)
        return {column: dataframe[column].to_numpy() for column in dataframe.columns}

    @classmethod
    def load_gt_by_frame(
        cls,
        xplane_csv_path: str | Path,
        num_frames: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nan_array = np.full(num_frames, np.nan)
        path = Path(xplane_csv_path)
        if not path.exists():
            return nan_array.copy(), nan_array.copy(), nan_array.copy()

        data = cls.load_xplane_csv(path)
        lengths = [len(data[key]) for key in ("roll", "pitch", "yaw") if key in data]
        if not lengths:
            return nan_array.copy(), nan_array.copy(), nan_array.copy()

        n = min(num_frames, max(lengths))
        gt_roll = nan_array.copy()
        gt_pitch = nan_array.copy()
        gt_yaw = nan_array.copy()
        if "roll" in data:
            gt_roll[: min(n, len(data["roll"]))] = data["roll"][:n]
        if "pitch" in data:
            gt_pitch[: min(n, len(data["pitch"]))] = data["pitch"][:n]
        if "yaw" in data:
            gt_yaw[: min(n, len(data["yaw"]))] = data["yaw"][:n]
        return gt_roll, gt_pitch, gt_yaw

    @staticmethod
    def _estimated_array(records: Sequence[Dict], key: str) -> np.ndarray:
        return np.array(
            [record[key] if record["pose_valid"] else np.nan for record in records],
            dtype=np.float64,
        )

    @classmethod
    def compute_error_statistics(
        cls,
        records: Sequence[Dict],
        xplane_csv_path: str | Path,
        stable_range_s: Tuple[float, float] = (10.0, 25.0),
        fps: float = 60.0,
        measured_only: bool = False,
    ) -> Dict[str, Dict]:
        path = Path(xplane_csv_path)
        if not path.exists():
            print(f"  [!] Ground truth not found: {path}")
            return {}

        num_frames = len(records)
        gt_roll, gt_pitch, gt_yaw = cls.load_gt_by_frame(path, num_frames)
        ground_truth = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}
        source_mask = np.array(
            [
                record["measurement_valid"] if measured_only else record["pose_valid"]
                for record in records
            ],
            dtype=bool,
        )

        stable_start = int(stable_range_s[0] * fps)
        stable_end = min(int(stable_range_s[1] * fps), num_frames)
        stable_mask = np.zeros(num_frames, dtype=bool)
        stable_mask[stable_start:stable_end] = True
        thresholds = [0.5, 1.0, 2.0, 3.0]
        stats: Dict[str, Dict] = {}

        for key in ("roll", "pitch", "yaw"):
            estimate = cls._estimated_array(records, key)
            gt = ground_truth[key]
            valid = source_mask & np.isfinite(estimate) & np.isfinite(gt)
            if not np.any(valid):
                continue

            error = estimate[valid] - gt[valid]
            if key == "yaw":
                error = _yaw_error_deg(estimate[valid], gt[valid])

            mae = float(np.mean(np.abs(error)))
            rmse = float(np.sqrt(np.mean(error**2)))
            stats[key] = {
                "mae": mae,
                "rmse": rmse,
                "n_valid": int(np.sum(valid)),
            }

            stable_valid = valid & stable_mask
            if np.any(stable_valid):
                stable_error = estimate[stable_valid] - gt[stable_valid]
                if key == "yaw":
                    stable_error = _yaw_error_deg(
                        estimate[stable_valid], gt[stable_valid]
                    )
                absolute_error = np.abs(stable_error)
                bins = {
                    f"<={threshold}": float(
                        100.0 * np.mean(absolute_error <= threshold)
                    )
                    for threshold in thresholds
                }
                bins[">3.0"] = float(100.0 * np.mean(absolute_error > 3.0))
                stats[key]["bins"] = bins
                stats[key]["n_stable"] = int(len(absolute_error))

            source_label = "measured" if measured_only else "valid output"
            print(
                f"  {key:>6s} ({source_label}): MAE={mae:.3f} deg, "
                f"RMSE={rmse:.3f} deg, N={np.sum(valid)}"
            )

        return stats

    @staticmethod
    def print_error_summary(stats: Dict[str, Dict], title: str) -> None:
        print("\n" + "=" * 62)
        print(f"  {title}")
        print("=" * 62)
        print(f"  {'Angle':<8s} | {'MAE':>9s} | {'RMSE':>9s} | {'N':>7s}")
        print("  " + "-" * 53)
        for key in ("roll", "pitch", "yaw"):
            values = stats.get(key, {})
            print(
                f"  {key:<8s} | {values.get('mae', np.nan):>8.3f} | "
                f"{values.get('rmse', np.nan):>8.3f} | "
                f"{values.get('n_valid', 0):>7d}"
            )
        print("=" * 62)

    @classmethod
    def plot_attitude_comparison(
        cls,
        records: Sequence[Dict],
        xplane_csv_path: str | Path,
        output_path: str | Path,
        fps: float,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        num_frames = len(records)
        time_s = np.arange(num_frames) / fps
        gt_roll, gt_pitch, gt_yaw = cls.load_gt_by_frame(
            xplane_csv_path, num_frames
        )
        ground_truth = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}
        labels = {
            "roll": "Roll (deg)",
            "pitch": "Pitch (deg)",
            "yaw": "True heading / yaw in NED (deg)",
        }

        figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        for axis, key in zip(axes, ("roll", "pitch", "yaw")):
            estimate = cls._estimated_array(records, key)
            measured = np.array(
                [record["measurement_valid"] for record in records], dtype=bool
            )
            predicted = np.array(
                [record["pose_source"] == "predicted" for record in records], dtype=bool
            )
            gt = ground_truth[key]

            display_estimate = estimate.copy()
            if key == "yaw" and np.any(np.isfinite(gt)):
                reference = float(np.nanmean(gt))
                display_estimate -= np.round((display_estimate - reference) / 360.0) * 360.0

            axis.plot(time_s, gt, "k-", linewidth=2.0, label="X-Plane GT", alpha=0.8)
            axis.plot(
                time_s,
                display_estimate,
                linewidth=0.9,
                alpha=0.60,
                label="Continuous online output",
            )
            axis.plot(
                time_s[measured],
                display_estimate[measured],
                "r.",
                markersize=2.0,
                label="Measured",
                alpha=0.85,
            )
            axis.plot(
                time_s[predicted],
                display_estimate[predicted],
                "b.",
                markersize=1.8,
                label="Predicted",
                alpha=0.60,
            )
            axis.set_ylabel(labels[key])
            axis.grid(True, alpha=0.3)
            axis.legend(loc="upper right", fontsize=9)

        axes[-1].set_xlabel("Time (s)")
        figure.suptitle("Online Pose Estimate vs Ground Truth")
        figure.tight_layout()
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)

    @classmethod
    def plot_attitude_error(
        cls,
        records: Sequence[Dict],
        xplane_csv_path: str | Path,
        output_path: str | Path,
        fps: float,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        num_frames = len(records)
        time_s = np.arange(num_frames) / fps
        gt_roll, gt_pitch, gt_yaw = cls.load_gt_by_frame(
            xplane_csv_path, num_frames
        )
        ground_truth = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

        figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        for axis, key in zip(axes, ("roll", "pitch", "yaw")):
            estimate = cls._estimated_array(records, key)
            gt = ground_truth[key]
            error = estimate - gt
            if key == "yaw":
                error = _yaw_error_deg(estimate, gt)
            valid = np.isfinite(error)
            mae = float(np.mean(np.abs(error[valid]))) if np.any(valid) else np.nan
            axis.plot(time_s, error, "r-", linewidth=1.0, alpha=0.85)
            axis.axhline(0.0, linewidth=0.6, alpha=0.5)
            axis.set_ylabel(f"{key.title()} error (deg)")
            axis.set_title(f"MAE = {mae:.3f} deg")
            axis.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Time (s)")
        figure.suptitle("Per-frame Attitude Error")
        figure.tight_layout()
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)

    @classmethod
    def compute_fluctuation_statistics(
        cls,
        records: Sequence[Dict],
        xplane_csv_path: Optional[str | Path] = None,
        fps: float = 60.0,
        min_prominence_deg: float = 0.2,
    ) -> Dict[str, Dict]:
        num_frames = len(records)
        estimates = {
            key: cls._estimated_array(records, key)
            for key in ("roll", "pitch", "yaw")
        }
        ground_truth: Dict[str, Optional[np.ndarray]] = {
            "roll": None,
            "pitch": None,
            "yaw": None,
        }
        if xplane_csv_path and Path(xplane_csv_path).exists():
            gt_roll, gt_pitch, gt_yaw = cls.load_gt_by_frame(
                xplane_csv_path, num_frames
            )
            ground_truth = {"roll": gt_roll, "pitch": gt_pitch, "yaw": gt_yaw}

        all_stats: Dict[str, Dict] = {}
        for key in ("roll", "pitch", "yaw"):
            signal = estimates[key].copy()
            valid = np.isfinite(signal)
            if np.sum(valid) < 10:
                continue
            indices = np.arange(num_frames)
            interpolated = signal.copy()
            interpolated[~valid] = np.interp(
                indices[~valid], indices[valid], signal[valid]
            )

            minimum_distance = max(1, int(fps * 0.3))
            peaks, _ = find_peaks(
                interpolated,
                prominence=min_prominence_deg,
                distance=minimum_distance,
            )
            troughs, _ = find_peaks(
                -interpolated,
                prominence=min_prominence_deg,
                distance=minimum_distance,
            )
            extrema = np.sort(np.concatenate([peaks, troughs]))
            amplitudes = np.array(
                [
                    abs(interpolated[extrema[i]] - interpolated[extrema[i - 1]])
                    for i in range(1, len(extrema))
                ],
                dtype=np.float64,
            )
            if amplitudes.size == 0:
                amplitudes = np.array([0.0])

            values: Dict[str, float | int] = {
                "n_peaks": len(peaks),
                "n_troughs": len(troughs),
                "n_cycles": len(amplitudes),
                "amp_mean": float(np.mean(amplitudes)),
                "amp_median": float(np.median(amplitudes)),
                "amp_max": float(np.max(amplitudes)),
                "amp_min": float(np.min(amplitudes)),
                "amp_std": float(np.std(amplitudes)),
                "amp_p90": float(np.percentile(amplitudes, 90)),
                "signal_range": float(np.nanmax(signal) - np.nanmin(signal)),
            }

            gt = ground_truth[key]
            if gt is not None:
                error = signal - gt
                if key == "yaw":
                    error = _yaw_error_deg(signal, gt)
                error_valid = np.isfinite(error)
                if np.sum(error_valid) > 10:
                    error_interp = error.copy()
                    error_interp[~error_valid] = np.interp(
                        indices[~error_valid],
                        indices[error_valid],
                        error[error_valid],
                    )
                    error_peaks, _ = find_peaks(
                        error_interp,
                        prominence=min_prominence_deg * 0.5,
                        distance=minimum_distance,
                    )
                    error_troughs, _ = find_peaks(
                        -error_interp,
                        prominence=min_prominence_deg * 0.5,
                        distance=minimum_distance,
                    )
                    error_extrema = np.sort(
                        np.concatenate([error_peaks, error_troughs])
                    )
                    error_amplitudes = np.array(
                        [
                            abs(
                                error_interp[error_extrema[i]]
                                - error_interp[error_extrema[i - 1]]
                            )
                            for i in range(1, len(error_extrema))
                        ],
                        dtype=np.float64,
                    )
                    if error_amplitudes.size == 0:
                        error_amplitudes = np.array([0.0])
                    values.update(
                        {
                            "err_amp_mean": float(np.mean(error_amplitudes)),
                            "err_amp_median": float(np.median(error_amplitudes)),
                            "err_amp_max": float(np.max(error_amplitudes)),
                            "err_amp_p90": float(
                                np.percentile(error_amplitudes, 90)
                            ),
                            "err_range": float(
                                np.nanmax(error) - np.nanmin(error)
                            ),
                            "err_n_cycles": len(error_amplitudes),
                        }
                    )
            all_stats[key] = values

        return all_stats

    @staticmethod
    def save_fluctuation_csv(
        path: str | Path,
        fluctuation_stats: Dict[str, Dict],
    ) -> None:
        fields = [
            "angle",
            "n_peaks",
            "n_troughs",
            "n_cycles",
            "amp_mean",
            "amp_median",
            "amp_max",
            "amp_min",
            "amp_std",
            "amp_p90",
            "signal_range",
            "err_amp_mean",
            "err_amp_median",
            "err_amp_max",
            "err_amp_p90",
            "err_range",
            "err_n_cycles",
        ]
        with Path(path).open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for key in ("roll", "pitch", "yaw"):
                values = fluctuation_stats.get(key, {})
                row = {"angle": key}
                for field_name in fields[1:]:
                    row[field_name] = (
                        _format_float(values[field_name], 6)
                        if field_name in values
                        else ""
                    )
                writer.writerow(row)


# ============================================================================
# Diagnostic plotting independent of ground truth
# ============================================================================


def print_rejection_diagnostics(diagnostics: Sequence[Dict], fps: float) -> None:
    candidate_reasons: Dict[str, int] = {}
    invalid_reasons: Dict[str, int] = {}
    gaps: List[Tuple[int, int, int]] = []
    gap_start: Optional[int] = None

    for diag in diagnostics:
        source = diag.get("pose_source", "invalid")
        reason = (
            diag.get("prediction_reason", "")
            or diag.get("reject_reason", "")
            or diag.get("gate_result", "")
        )
        has_candidate = np.isfinite(float(diag.get("pnp_rmse", np.nan)))
        if source != "measured" and has_candidate:
            candidate_reasons[reason or "candidate_not_accepted"] = (
                candidate_reasons.get(reason or "candidate_not_accepted", 0) + 1
            )
        if source == "invalid":
            invalid_reasons[reason or "unknown"] = (
                invalid_reasons.get(reason or "unknown", 0) + 1
            )
            if gap_start is None:
                gap_start = int(diag["frame"])
        elif gap_start is not None:
            gap_end = int(diag["frame"])
            if gap_end - gap_start >= 10:
                gaps.append((gap_start, gap_end, gap_end - gap_start))
            gap_start = None

    if gap_start is not None and diagnostics:
        gap_end = int(diagnostics[-1]["frame"]) + 1
        if gap_end - gap_start >= 10:
            gaps.append((gap_start, gap_end, gap_end - gap_start))

    if candidate_reasons:
        print("\n  PnP candidates replaced by prediction/rejection:")
        for reason, count in sorted(
            candidate_reasons.items(), key=lambda item: -item[1]
        ):
            print(f"    {count:>5d}: {reason[:110]}")

    if invalid_reasons:
        print("\n  Invalid-frame reasons:")
        for reason, count in sorted(
            invalid_reasons.items(), key=lambda item: -item[1]
        ):
            print(f"    {count:>5d}: {reason[:110]}")

    if gaps:
        print("\n  Significant invalid gaps (>=10 frames):")
        for start, end, length in gaps[:10]:
            print(
                f"    frames {start}-{end - 1}: "
                f"{start / fps:.2f}s-{(end - 1) / fps:.2f}s, "
                f"length={length} ({length / fps:.2f}s)"
            )


def plot_reprojection_error(
    records: Sequence[Dict],
    output_path: str | Path,
    fps: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_s = np.arange(len(records)) / fps
    rmse = np.array([record["rmse"] for record in records], dtype=np.float64)
    mean_rmse = float(np.nanmean(rmse)) if np.any(np.isfinite(rmse)) else np.nan

    figure, axis = plt.subplots(figsize=(14, 4))
    axis.plot(time_s, rmse, "r.", markersize=2.0, alpha=0.8)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("PnP RMSE (px)")
    axis.set_title(f"Measured-frame Reprojection Error, mean={mean_rmse:.3f}px")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_diagnostics(
    diagnostics: Sequence[Dict],
    output_path: str | Path,
    fps: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = np.array([diag["frame"] for diag in diagnostics], dtype=int)
    time_s = frames / fps
    rmse = np.array([diag.get("pnp_rmse", np.nan) for diag in diagnostics])
    spread = np.array([diag.get("spread_px", np.nan) for diag in diagnostics])
    source = np.array([diag.get("pose_source", "invalid") for diag in diagnostics])

    figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    measured = source == "measured"
    predicted = source == "predicted"
    invalid = source == "invalid"
    rejected_candidate = np.isfinite(rmse) & ~measured

    axes[0].scatter(time_s[measured], rmse[measured], s=4, label="Accepted measurement")
    axes[0].scatter(
        time_s[rejected_candidate],
        rmse[rejected_candidate],
        s=4,
        label="PnP candidate replaced/rejected",
    )
    axes[0].set_ylabel("PnP RMSE (px)")
    axes[0].set_title("PnP measurement quality")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    valid_spread = np.isfinite(spread)
    axes[1].plot(time_s[valid_spread], spread[valid_spread], linewidth=0.8)
    axes[1].set_ylabel("Keypoint spread (px)")
    axes[1].set_title("Keypoint geometry")
    axes[1].grid(True, alpha=0.3)

    axes[2].fill_between(time_s, 0, measured.astype(float), alpha=0.5, label="Measured")
    axes[2].fill_between(time_s, 0, predicted.astype(float), alpha=0.4, label="Predicted")
    axes[2].fill_between(time_s, 0, invalid.astype(float), alpha=0.3, label="Invalid")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Status")
    axes[2].set_yticks([0, 1])
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=9)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

# ============================================================================
# Optional post-processing smoothing (not used by default)
# ============================================================================


def smooth_valid_series(values: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(values)
    if np.sum(finite) == 0:
        return values
    if window % 2 == 0:
        window += 1
    if window <= polyorder:
        window = polyorder + 2 + ((polyorder + 2) % 2 == 0)
    indices = np.arange(len(values))
    values[~finite] = np.interp(indices[~finite], indices[finite], values[finite])
    if len(values) < window:
        return values
    return savgol_filter(values, window_length=window, polyorder=polyorder)


# ============================================================================
# Main configuration and execution
# ============================================================================


def main() -> None:
    # ----------------------------------------------------------------------
    # User paths
    # ----------------------------------------------------------------------
    VIDEO_PATH = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_normal08_vedio.avi"
    MODEL_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\Tracy\2025-11-19_21-30-03yolo11--pose\weights\best.pt"
    YOLO_TXT_DIR = ""

    # IMPORTANT: this path is not read until the online pipeline has completed.
    XPLANE_CSV = r"F:\copy_lenovo\XplaneDatasets\keypoint_net_datasets\-5s_normal08_vedio\-5s_xplane_attitude.csv"

    OUTPUT_DIR = Path(
        r"C:\Users\Tracy\Desktop\real-time_pose\new_normal08"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------
    # System constants
    # ----------------------------------------------------------------------
    IMAGE_WIDTH = 2560
    IMAGE_HEIGHT = 1440
    FPS = 60.0

    # Replace these FOV-derived intrinsics with laboratory calibration values
    # for accurate metric translation.
    camera = CameraModel.from_fov(
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        horizontal_fov_deg=65.0,
        vertical_fov_deg=40.93,
        elevation_deg=3.488,  # measured fixed camera pitch/elevation
        roll_deg=0.0,           # measured fixed camera roll
    )
    camera.validate()

    # Runway 28L is the westbound landing direction. The painted number 28 is
    # a rounded magnetic direction; for exact comparison with X-Plane hding,
    # replace 280.0 below with the exact TRUE runway bearing from airport
    # metadata. With the camera on the eastern approach extension looking
    # toward the incoming aircraft. The measured optical-axis true heading is
    # 90.968 deg; use this measured value rather than the approximate reciprocal.
    runway = RunwayGeometry(
        runway_designator="09R/27L",
        landing_heading_true_deg=268.0,
        camera_view_heading_true_deg=90.968,  # measured fixed camera yaw/heading
        camera_to_threshold_distance_m=1000.0,
        camera_cross_track_offset_m=0.0,
        camera_height_above_threshold_m=0.0,
    )
    runway.validate()

    print("  Fixed camera installation attitude (NED reference):")
    print(f"    yaw/heading = {runway.camera_view_heading_true_deg:.3f} deg")
    print(f"    pitch       = {camera.elevation_deg:.3f} deg")
    print(f"    roll        = {camera.roll_deg:.3f} deg")

    # reference_point_flu_m defaults to the model origin. Replace it with the
    # aircraft centre-of-gravity coordinates in the FLU model if known.
    aircraft = AircraftModel(
        keypoint_names=KEYPOINT_NAMES,
        model_points_flu=A320_BODY_POINTS_FLU,
        reference_point_flu_m=np.array([0.0, 0.0, 0.0]),
    )
    aircraft.validate()

    # ----------------------------------------------------------------------
    # Ten-module system construction
    # ----------------------------------------------------------------------
    detector = KeypointDetector(
        num_keypoints=aircraft.num_keypoints,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
    )
    measurement_solver = PoseMeasurement(camera, aircraft)
    quality_gate = PoseQualityGate(
        base_rmse_threshold_px=8.0,
        max_rmse_threshold_px=20.0,
        history_window=60,
        rmse_climb_factor=6.0,
        max_keypoint_spread_px=900.0,
        min_inliers=4,
        max_position_speed_mps=300.0,
        max_angular_rate_deg_s=120.0,
        min_spread_for_motion_gate_px=90.0,
        geometry_reference_spread_px=150.0,
        max_geometry_relax_factor=3.0,
    )
    pose_filter = CausalPoseFilter(
        fps=FPS,
        window=7,
        sigma_time_frames=3.0,
        sigma_rotation_deg=5.0,
        sigma_translation_m=25.0,
        relative_translation_sigma=0.025,
    )
    tracker = PoseTracker(
        max_prediction_gap_s=0.20,
        history_size=10,
        attitude_prediction_mode="hold",
        max_linear_speed_mps=120.0,
        max_angular_speed_deg_s=8.0,
        damping_time_constant_s=0.12,
        max_predicted_rotation_deg=1.0,
    )
    converter = CoordinateConverter(camera, aircraft, runway)
    output_builder = AttitudeOutput(
        roll_abnormal_deg=20.0,
        pitch_min_deg=-8.0,
        pitch_max_deg=18.0,
        angular_rate_abnormal_deg_s=30.0,
    )
    pipeline = OnlinePosePipeline(
        measurement_solver=measurement_solver,
        quality_gate=quality_gate,
        pose_filter=pose_filter,
        tracker=tracker,
        converter=converter,
        output_builder=output_builder,
        fps=FPS,
        enable_prediction=True,
    )

    print("=" * 72)
    print("Aircraft Landing Pose Estimation — Refactored Online System")
    print("Ground truth is excluded from the online estimation chain.")
    print(
        f"Runway {runway.runway_designator}: landing true heading "
        f"{runway.landing_heading_true_deg:.1f} deg, camera view heading "
        f"{runway.camera_view_heading_true_deg:.1f} deg"
    )
    print("=" * 72)

    # ----------------------------------------------------------------------
    # 1. Keypoint acquisition
    # ----------------------------------------------------------------------
    if YOLO_TXT_DIR and Path(YOLO_TXT_DIR).exists():
        txt_files = list(Path(YOLO_TXT_DIR).glob("*.txt"))
        num_frames = len(txt_files)
        print(f"\n[1] Loading keypoints from: {YOLO_TXT_DIR}")
        all_pts, all_confs = detector.load_from_txt(
            YOLO_TXT_DIR, num_frames
        )
    else:
        print(f"\n[1] Running YOLO on: {VIDEO_PATH}")
        all_pts, all_confs, num_frames = detector.run_yolo(
            VIDEO_PATH,
            MODEL_PATH,
            imgsz=1280,
            conf=0.15,
        )

    detection_count = sum(
        OnlinePosePipeline._has_detection(pts, conf)
        for pts, conf in zip(all_pts, all_confs)
    )
    print(
        f"    Keypoint-valid frames: {detection_count}/{len(all_pts)} "
        f"({100.0 * detection_count / max(len(all_pts), 1):.1f}%)"
    )

    # ----------------------------------------------------------------------
    # 2. Online pose estimation — NO ground truth is supplied here
    # ----------------------------------------------------------------------
    print("\n[2] Running online keypoint-to-pose pipeline")
    records, diagnostics = pipeline.run(
        all_pts,
        all_confs,
        enable_diagnostics=True,
    )

    # ----------------------------------------------------------------------
    # 3. Save online outputs
    # ----------------------------------------------------------------------
    result_csv = OUTPUT_DIR / "pose_result_complete.csv"
    diagnostic_csv = OUTPUT_DIR / "diagnostics.csv"
    config_json = OUTPUT_DIR / "system_configuration.json"
    save_results_csv(result_csv, records)
    save_diagnostics_csv(diagnostic_csv, diagnostics)
    save_system_configuration(
        config_json, camera, runway, aircraft, FPS, pose_filter, tracker
    )
    print(f"\n[3] Saved pose results: {result_csv}")
    print(f"    Saved diagnostics:  {diagnostic_csv}")
    print(f"    Saved configuration:{config_json}")

    # ----------------------------------------------------------------------
    # 4. Ground-truth-free diagnostics
    # ----------------------------------------------------------------------
    plot_reprojection_error(
        records,
        OUTPUT_DIR / "reprojection_error.png",
        FPS,
    )
    plot_diagnostics(
        diagnostics,
        OUTPUT_DIR / "pipeline_diagnostics.png",
        FPS,
    )

    # ----------------------------------------------------------------------
    # 5. Offline evaluation — ground truth first appears here
    # ----------------------------------------------------------------------
    gt_path = Path(XPLANE_CSV)
    if gt_path.exists():
        print("\n[5] Offline evaluation against X-Plane ground truth")
        evaluator = PoseEvaluation()

        all_valid_stats = evaluator.compute_error_statistics(
            records,
            gt_path,
            stable_range_s=(10.0, 25.0),
            fps=FPS,
            measured_only=False,
        )
        evaluator.print_error_summary(
            all_valid_stats,
            "ATTITUDE ERROR — ALL VALID OUTPUTS",
        )

        measured_stats = evaluator.compute_error_statistics(
            records,
            gt_path,
            stable_range_s=(10.0, 25.0),
            fps=FPS,
            measured_only=True,
        )
        evaluator.print_error_summary(
            measured_stats,
            "ATTITUDE ERROR — PNP-MEASURED FRAMES ONLY",
        )

        evaluator.plot_attitude_comparison(
            records,
            gt_path,
            OUTPUT_DIR / "attitude_comparison.png",
            FPS,
        )
        evaluator.plot_attitude_error(
            records,
            gt_path,
            OUTPUT_DIR / "attitude_error.png",
            FPS,
        )

        fluctuation_stats = evaluator.compute_fluctuation_statistics(
            records,
            gt_path,
            fps=FPS,
        )
        evaluator.save_fluctuation_csv(
            OUTPUT_DIR / "fluctuation_analysis.csv",
            fluctuation_stats,
        )
    else:
        print("\n[5] Ground truth not found; offline evaluation skipped.")

    print("\nDone.")


if __name__ == "__main__":
    # Compatibility entry point.  The original experimental classes remain
    # importable from this module, while command-line execution uses the compact,
    # streaming implementation in ``aircraft_pose``.
    from aircraft_pose.cli import main as streamlined_main

    raise SystemExit(streamlined_main())
