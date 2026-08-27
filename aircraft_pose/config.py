"""Validated configuration for the aircraft pose-estimation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


KEYPOINT_NAMES = (
    "head",
    "left_wing",
    "right_wing",
    "left_engine",
    "right_engine",
    "left_gear",
    "right_gear",
    "central_gear",
)

A320_BODY_POINTS_FLU_M = np.array(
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


def _array(value: Sequence[float] | Sequence[Sequence[float]], shape: tuple[int, ...]) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"Expected array shape {shape}, got {result.shape}.")
    if not np.all(np.isfinite(result)):
        raise ValueError("Configuration arrays must contain only finite values.")
    return result


@dataclass(frozen=True)
class CameraConfig:
    image_width: int
    image_height: int
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    elevation_deg: float
    roll_deg: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "CameraConfig":
        width = int(data["image_width"])
        height = int(data["image_height"])
        matrix = _array(data["camera_matrix"], (3, 3))
        distortion = np.asarray(data.get("distortion_coefficients", [0.0] * 5), dtype=np.float64).reshape(-1)
        if distortion.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(distortion)):
            raise ValueError("Unsupported or non-finite distortion coefficients.")
        if width <= 0 or height <= 0 or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("Image dimensions and focal lengths must be positive.")
        return cls(
            width,
            height,
            matrix,
            distortion,
            float(data.get("elevation_deg", 0.0)),
            float(data.get("roll_deg", 0.0)),
        )


@dataclass(frozen=True)
class RunwayConfig:
    designator: str
    landing_heading_true_deg: float
    camera_view_heading_true_deg: float
    camera_position_runway_m: np.ndarray

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "RunwayConfig":
        return cls(
            str(data.get("designator", "unknown")),
            float(data["landing_heading_true_deg"]) % 360.0,
            float(data["camera_view_heading_true_deg"]) % 360.0,
            _array(data["camera_position_runway_m"], (3,)),
        )


@dataclass(frozen=True)
class AircraftConfig:
    keypoint_names: tuple[str, ...]
    model_points_flu_m: np.ndarray
    cg_flu_m: np.ndarray

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "AircraftConfig":
        names = tuple(str(name) for name in data["keypoint_names"])
        points = np.asarray(data["model_points_flu_m"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
            raise ValueError("Aircraft keypoints must have shape (N, 3), N >= 4.")
        if len(names) != len(points) or len(set(names)) != len(names):
            raise ValueError("Keypoint names must be unique and match the 3-D points.")
        if not np.all(np.isfinite(points)):
            raise ValueError("Aircraft model points must be finite.")
        return cls(names, points, _array(data.get("cg_flu_m", [0.0, 0.0, 0.0]), (3,)))


@dataclass(frozen=True)
class SolverConfig:
    confidence_thresholds: tuple[float, ...] = (0.50, 0.40, 0.30)
    ransac_iterations: int = 300
    ransac_confidence: float = 0.995
    minimum_inliers: int = 4
    refine_minimum_inliers: int = 6
    mode: str = "ransac_refine"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SolverConfig":
        result = cls(
            tuple(float(x) for x in data.get("confidence_thresholds", (0.50, 0.40, 0.30))),
            int(data.get("ransac_iterations", 300)),
            float(data.get("ransac_confidence", 0.995)),
            int(data.get("minimum_inliers", 4)),
            int(data.get("refine_minimum_inliers", 6)),
            str(data.get("mode", "ransac_refine")),
        )
        if result.mode not in {"direct", "ransac", "ransac_refine"}:
            raise ValueError("Solver mode must be direct, ransac, or ransac_refine.")
        if not result.confidence_thresholds or any(x < 0 or x > 1 for x in result.confidence_thresholds):
            raise ValueError("Keypoint confidence thresholds must be within [0, 1].")
        if result.minimum_inliers < 4 or result.refine_minimum_inliers < result.minimum_inliers:
            raise ValueError("Invalid inlier thresholds.")
        return result


@dataclass(frozen=True)
class FilterConfig:
    rotation_time_constant_s: float = 0.050
    translation_time_constant_s: float = 0.100
    maximum_hold_s: float = 0.200

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "FilterConfig":
        result = cls(
            float(data.get("rotation_time_constant_s", 0.050)),
            float(data.get("translation_time_constant_s", 0.100)),
            float(data.get("maximum_hold_s", 0.200)),
        )
        if min(result.rotation_time_constant_s, result.translation_time_constant_s) <= 0:
            raise ValueError("Filter time constants must be positive.")
        if result.maximum_hold_s < 0:
            raise ValueError("maximum_hold_s must be non-negative.")
        return result


@dataclass(frozen=True)
class InferenceConfig:
    model_path: Path
    engine_path: Path | None = None
    image_size: int = 1280
    object_confidence: float = 0.15
    device: str = "0"
    half: bool = True
    maximum_detections: int = 1
    allow_pytorch_fallback: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], base_dir: Path) -> "InferenceConfig":
        def resolve(value: str | None) -> Path | None:
            if not value:
                return None
            path = Path(value)
            return path if path.is_absolute() else (base_dir / path).resolve()

        result = cls(
            resolve(str(data["model_path"])),
            resolve(data.get("engine_path")),
            int(data.get("image_size", 1280)),
            float(data.get("object_confidence", 0.15)),
            str(data.get("device", "0")),
            bool(data.get("half", True)),
            int(data.get("maximum_detections", 1)),
            bool(data.get("allow_pytorch_fallback", True)),
        )
        if result.image_size <= 0 or not 0 <= result.object_confidence <= 1:
            raise ValueError("Invalid inference image size or confidence.")
        return result


@dataclass(frozen=True)
class RuntimeConfig:
    output_rate_hz: float = 30.0
    evaluation_mode: bool = False
    print_each_estimate: bool = True
    flush_each_row: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "RuntimeConfig":
        result = cls(
            float(data.get("output_rate_hz", 30.0)),
            bool(data.get("evaluation_mode", False)),
            bool(data.get("print_each_estimate", True)),
            bool(data.get("flush_each_row", True)),
        )
        if result.output_rate_hz <= 0:
            raise ValueError("output_rate_hz must be positive.")
        return result


@dataclass(frozen=True)
class OfflineTestConfig:
    enabled: bool = True
    ground_truth_path: Path | None = None
    zero_time_origins: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], base_dir: Path) -> "OfflineTestConfig":
        value = data.get("ground_truth_path")
        path = None
        if value:
            path = Path(str(value))
            if not path.is_absolute():
                path = (base_dir / path).resolve()
        return cls(
            bool(data.get("enabled", True)),
            path,
            bool(data.get("zero_time_origins", True)),
        )


@dataclass(frozen=True)
class ResultsConfig:
    root_directory: Path
    include_matrices: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], base_dir: Path) -> "ResultsConfig":
        path = Path(str(data.get("root_directory", "../results")))
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        return cls(path, bool(data.get("include_matrices", False)))


@dataclass(frozen=True)
class SystemConfig:
    camera: CameraConfig
    runway: RunwayConfig
    aircraft: AircraftConfig
    solver: SolverConfig = field(default_factory=SolverConfig)
    pose_filter: FilterConfig = field(default_factory=FilterConfig)
    inference: InferenceConfig | None = None
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    offline_test: OfflineTestConfig = field(default_factory=OfflineTestConfig)
    results: ResultsConfig | None = None
    source_path: Path | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SystemConfig":
        config_path = Path(path).resolve()
        with config_path.open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream) or {}
        base_dir = config_path.parent
        source = data.get("source_path")
        source_path = None
        if source:
            source_path = Path(source)
            if not source_path.is_absolute():
                source_path = (base_dir / source_path).resolve()
        inference_data = data.get("inference")
        return cls(
            camera=CameraConfig.from_mapping(data["camera"]),
            runway=RunwayConfig.from_mapping(data["runway"]),
            aircraft=AircraftConfig.from_mapping(data["aircraft"]),
            solver=SolverConfig.from_mapping(data.get("solver", {})),
            pose_filter=FilterConfig.from_mapping(data.get("filter", {})),
            inference=(InferenceConfig.from_mapping(inference_data, base_dir) if inference_data else None),
            runtime=RuntimeConfig.from_mapping(data.get("runtime", {})),
            offline_test=OfflineTestConfig.from_mapping(data.get("offline_test", {}), base_dir),
            results=ResultsConfig.from_mapping(data.get("results", {}), base_dir),
            source_path=source_path,
        )

    @classmethod
    def default(cls) -> "SystemConfig":
        root = Path(__file__).resolve().parent
        return cls.from_yaml(root / "default_config.yaml")

    def with_solver_mode(self, mode: str) -> "SystemConfig":
        from dataclasses import replace

        return replace(self, solver=replace(self.solver, mode=mode))
