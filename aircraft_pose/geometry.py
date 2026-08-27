"""Coordinate transforms and cached runway/NED pose products."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import AircraftConfig, CameraConfig, RunwayConfig


def homogeneous_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def rvec_tvec_to_transform(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return homogeneous_transform(rotation, tvec)


def transform_to_rvec_tvec(transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rvec, _ = cv2.Rodrigues(np.asarray(transform[:3, :3], dtype=np.float64))
    return rvec, np.asarray(transform[:3, 3], dtype=np.float64).reshape(3, 1)


def transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    point = np.asarray(point, dtype=np.float64).reshape(3)
    return transform[:3, :3] @ point + transform[:3, 3]


def euler_zyx_deg(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return roll, pitch and wrapped yaw for Rz(yaw) Ry(pitch) Rx(roll)."""
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    sine_pitch = float(np.clip(-rotation[2, 0], -1.0, 1.0))
    pitch = np.arcsin(sine_pitch)
    if abs(sine_pitch) < 0.99999:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
    return float(np.rad2deg(roll)), float(np.rad2deg(pitch)), float(np.rad2deg(yaw) % 360.0)


@dataclass(frozen=True)
class PoseProducts:
    roll_deg: float
    pitch_deg: float
    yaw_ned_deg: float
    runway_relative_yaw_deg: float
    cross_track_m: float
    height_above_runway_m: float
    slant_range_m: float
    runway_x_m: float
    distance_to_threshold_m: float
    position_camera_cg_m: np.ndarray
    position_runway_cg_m: np.ndarray
    transform_camera_body_flu: np.ndarray
    transform_ned_body_frd: np.ndarray
    transform_runway_body_frd: np.ndarray


class CoordinateConverter:
    """Convert camera-from-body FLU transforms into cached NED/runway products."""

    _R_FLU_FROM_FRD = np.diag([1.0, -1.0, -1.0])

    def __init__(self, camera: CameraConfig, aircraft: AircraftConfig, runway: RunwayConfig) -> None:
        self.aircraft = aircraft
        yaw = np.deg2rad(runway.camera_view_heading_true_deg)
        pitch = np.deg2rad(camera.elevation_deg)
        roll = np.deg2rad(camera.roll_deg)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        x_zero = np.array([-sy, cy, 0.0], dtype=np.float64)
        y_zero = np.array([sp * cy, sp * sy, cp], dtype=np.float64)
        z_zero = np.array([cp * cy, cp * sy, -sp], dtype=np.float64)
        camera_zero = np.column_stack([x_zero, y_zero, z_zero])
        cr, sr = np.cos(roll), np.sin(roll)
        camera_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        ned_from_camera = camera_zero @ camera_roll
        determinant = float(np.linalg.det(ned_from_camera))
        orthogonality_error = float(
            np.linalg.norm(ned_from_camera.T @ ned_from_camera - np.eye(3), ord="fro")
        )
        if not np.isfinite(determinant) or determinant <= 0.0 or orthogonality_error > 1e-9:
            raise ValueError("Analytic camera-to-NED rotation is invalid.")
        self._r_ned_camera = ned_from_camera

        heading = np.deg2rad(runway.landing_heading_true_deg)
        c, s = np.cos(heading), np.sin(heading)
        r_ned_runway = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self._t_ned_camera = homogeneous_transform(self._r_ned_camera, np.zeros(3))
        self._t_runway_camera = homogeneous_transform(
            r_ned_runway.T @ self._r_ned_camera,
            runway.camera_position_runway_m,
        )

    def convert(self, transform_camera_body_flu: np.ndarray) -> PoseProducts:
        transform = np.asarray(transform_camera_body_flu, dtype=np.float64).reshape(4, 4)
        rotation_camera_body_frd = transform[:3, :3] @ self._R_FLU_FROM_FRD
        transform_camera_body_frd = homogeneous_transform(rotation_camera_body_frd, transform[:3, 3])
        transform_ned_body_frd = self._t_ned_camera @ transform_camera_body_frd
        transform_runway_body_frd = self._t_runway_camera @ transform_camera_body_frd

        position_camera_cg = transform_point(transform, self.aircraft.cg_flu_m)
        position_runway_cg = transform_point(self._t_runway_camera, position_camera_cg)
        roll, pitch, yaw_ned = euler_zyx_deg(transform_ned_body_frd[:3, :3])
        _, _, runway_yaw = euler_zyx_deg(transform_runway_body_frd[:3, :3])
        runway_relative_yaw = float((runway_yaw + 180.0) % 360.0 - 180.0)
        runway_x = float(position_runway_cg[0])
        return PoseProducts(
            roll_deg=roll,
            pitch_deg=pitch,
            yaw_ned_deg=yaw_ned,
            runway_relative_yaw_deg=runway_relative_yaw,
            cross_track_m=float(position_runway_cg[1]),
            height_above_runway_m=float(-position_runway_cg[2]),
            slant_range_m=float(np.linalg.norm(position_camera_cg)),
            runway_x_m=runway_x,
            distance_to_threshold_m=float(-runway_x),
            position_camera_cg_m=position_camera_cg,
            position_runway_cg_m=position_runway_cg,
            transform_camera_body_flu=transform.copy(),
            transform_ned_body_frd=transform_ned_body_frd,
            transform_runway_body_frd=transform_runway_body_frd,
        )
