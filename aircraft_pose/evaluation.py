"""Timestamp-aligned accuracy evaluation and cached-keypoint ablations."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

from .config import FilterConfig, SystemConfig
from .core import KeypointDetection, PoseEstimate, PoseEstimator, PoseStatus
from .geometry import CoordinateConverter, rvec_tvec_to_transform, transform_to_rvec_tvec

if TYPE_CHECKING:
    from .runtime import CachedKeypointSequence


ANGLE_COLUMNS = {
    "roll": ("roll_deg", "roll"),
    "pitch": ("pitch_deg", "pitch"),
    "yaw": ("yaw_ned_deg", "yaw_deg", "yaw", "heading_true_deg", "heading"),
}
POSITION_COLUMNS = {
    "cross_track_m": ("cross_track_m", "runway_y_m"),
    "height_above_runway_m": ("height_above_runway_m", "height_m", "runway_height_m", "runway_z_m"),
    "slant_range_m": ("slant_range_m", "distance_m", "range_m"),
    "runway_x_m": ("runway_x_m",),
    "runway_y_m": ("runway_y_m", "cross_track_m"),
    "runway_z_m": ("runway_z_m",),
}


def _first_column(dataframe: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate
    return None


def _yaw_error(estimate: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    return (estimate - ground_truth + 180.0) % 360.0 - 180.0


class TimestampAligner:
    """Normalize timestamp units/origins and interpolate truth onto video samples."""

    @staticmethod
    def normalize(
        timestamps: Sequence[float],
        *,
        zero_origin: bool = True,
        unit: str | None = None,
    ) -> np.ndarray:
        values = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if len(values) == 0 or not np.all(np.isfinite(values)):
            raise ValueError("Timestamps must be a non-empty finite sequence.")
        differences = np.diff(values)
        positive = differences[differences > 0]
        if unit == "ms" or (unit is None and positive.size and float(np.median(positive)) > 1.0):
            values = values / 1000.0
        elif unit not in {None, "s"}:
            raise ValueError("Timestamp unit must be 's', 'ms', or None.")
        if np.any(np.diff(values) <= 0):
            raise ValueError("Timestamps must be strictly increasing after unit normalization.")
        if zero_origin:
            values = values - values[0]
        return values

    @staticmethod
    def linear(source_time: np.ndarray, values: np.ndarray, target_time: np.ndarray) -> np.ndarray:
        finite = np.isfinite(source_time) & np.isfinite(values)
        if int(np.sum(finite)) < 2:
            return np.full_like(target_time, np.nan, dtype=np.float64)
        return np.interp(
            target_time,
            source_time[finite],
            values[finite],
            left=np.nan,
            right=np.nan,
        )

    @staticmethod
    def angle(source_time: np.ndarray, values_deg: np.ndarray, target_time: np.ndarray) -> np.ndarray:
        finite = np.isfinite(source_time) & np.isfinite(values_deg)
        if int(np.sum(finite)) < 2:
            return np.full_like(target_time, np.nan, dtype=np.float64)
        unwrapped = np.unwrap(np.deg2rad(values_deg[finite]))
        interpolated = np.interp(
            target_time,
            source_time[finite],
            unwrapped,
            left=np.nan,
            right=np.nan,
        )
        return np.rad2deg(interpolated) % 360.0


@dataclass(frozen=True)
class ErrorMetric:
    count: int
    mae: float
    rmse: float
    p95_absolute: float
    maximum_absolute: float


@dataclass(frozen=True)
class EvaluationReport:
    angle_metrics: dict[str, ErrorMetric]
    position_metrics: dict[str, ErrorMetric]
    distance_bins: dict[str, dict[str, ErrorMetric]]
    measured_fraction: float
    valid_fraction: float
    acceptance: dict[str, bool | None]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


class PoseEvaluator:
    """Evaluate compact pose outputs against synchronized X-Plane truth."""

    DISTANCE_BINS_M = (
        (1500.0, 2000.0, "2.0-1.5km"),
        (1000.0, 1500.0, "1.5-1.0km"),
        (500.0, 1000.0, "1.0-0.5km"),
        (0.0, 500.0, "0.5km-touchdown"),
    )

    @staticmethod
    def _metric(error: np.ndarray) -> ErrorMetric:
        finite = error[np.isfinite(error)]
        if not len(finite):
            return ErrorMetric(0, np.nan, np.nan, np.nan, np.nan)
        absolute = np.abs(finite)
        return ErrorMetric(
            len(finite),
            float(np.mean(absolute)),
            float(np.sqrt(np.mean(finite**2))),
            float(np.percentile(absolute, 95)),
            float(np.max(absolute)),
        )

    @staticmethod
    def _estimate_dataframe(estimates: Iterable[PoseEstimate] | pd.DataFrame | str | Path) -> pd.DataFrame:
        if isinstance(estimates, (str, Path)):
            dataframe = pd.read_csv(estimates)
        elif isinstance(estimates, pd.DataFrame):
            dataframe = estimates.copy()
        else:
            dataframe = pd.DataFrame([estimate.to_dict() for estimate in estimates])
        dataframe.columns = [str(column).strip().lower() for column in dataframe.columns]
        if "source_timestamp_s" not in dataframe and "time_s" in dataframe:
            dataframe["source_timestamp_s"] = dataframe["time_s"]
        if "status" not in dataframe and "pose_source" in dataframe:
            dataframe["status"] = dataframe["pose_source"].replace({"predicted": "held"})
        return dataframe

    @staticmethod
    def _truth_dataframe(path: str | Path) -> pd.DataFrame:
        dataframe = pd.read_csv(path)
        dataframe.columns = [str(column).strip().lower() for column in dataframe.columns]
        return dataframe

    def evaluate(
        self,
        estimates: Iterable[PoseEstimate] | pd.DataFrame | str | Path,
        ground_truth_csv: str | Path,
        *,
        zero_time_origins: bool = True,
    ) -> EvaluationReport:
        estimated = self._estimate_dataframe(estimates)
        truth = self._truth_dataframe(ground_truth_csv)
        estimate_time_column = _first_column(estimated, ("source_timestamp_s", "timestamp_s", "time_s"))
        truth_time_column = _first_column(truth, ("timestamp_s", "timestamp_ms", "timestamp", "time_s", "time"))
        if estimate_time_column is None or truth_time_column is None:
            raise ValueError("Both estimates and ground truth require timestamp columns.")
        estimate_unit = "ms" if estimate_time_column.endswith("_ms") else "s"
        truth_unit = (
            "ms"
            if truth_time_column.endswith("_ms")
            else "s" if truth_time_column.endswith("_s") else None
        )
        estimate_time = TimestampAligner.normalize(
            estimated[estimate_time_column], zero_origin=zero_time_origins, unit=estimate_unit
        )
        truth_time = TimestampAligner.normalize(
            truth[truth_time_column], zero_origin=zero_time_origins, unit=truth_unit
        )
        status = estimated.get("status", pd.Series(["measured"] * len(estimated))).astype(str).to_numpy()
        valid_pose = status != PoseStatus.INVALID.value
        measured = status == PoseStatus.MEASURED.value

        angle_metrics: dict[str, ErrorMetric] = {}
        aligned_truth: dict[str, np.ndarray] = {}
        estimate_values: dict[str, np.ndarray] = {}
        for name, truth_candidates in ANGLE_COLUMNS.items():
            estimate_candidates = ("yaw_ned_deg", "yaw_deg", "yaw") if name == "yaw" else (f"{name}_deg", name)
            estimate_column = _first_column(estimated, estimate_candidates)
            truth_column = _first_column(truth, truth_candidates)
            if estimate_column is None or truth_column is None:
                continue
            values = pd.to_numeric(estimated[estimate_column], errors="coerce").to_numpy(dtype=np.float64)
            truth_values = pd.to_numeric(truth[truth_column], errors="coerce").to_numpy(dtype=np.float64)
            aligned = TimestampAligner.angle(truth_time, truth_values, estimate_time)
            error = _yaw_error(values, aligned) if name == "yaw" else values - aligned
            error[~valid_pose] = np.nan
            angle_metrics[name] = self._metric(error)
            aligned_truth[name] = aligned
            estimate_values[name] = values

        position_metrics: dict[str, ErrorMetric] = {}
        position_errors: dict[str, np.ndarray] = {}
        position_truth_valid = None
        if "position_truth_valid" in truth:
            position_truth_valid = (
                pd.to_numeric(truth["position_truth_valid"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
                > 0.5
            )
        for name, truth_candidates in POSITION_COLUMNS.items():
            estimate_column = _first_column(estimated, (name,))
            truth_column = _first_column(truth, truth_candidates)
            if estimate_column is None or truth_column is None:
                continue
            values = pd.to_numeric(estimated[estimate_column], errors="coerce").to_numpy(dtype=np.float64)
            truth_values = pd.to_numeric(truth[truth_column], errors="coerce").to_numpy(dtype=np.float64)
            if position_truth_valid is not None:
                truth_values[~position_truth_valid] = np.nan
            if np.sum(np.isfinite(truth_values)) < 2:
                continue
            if name == "height_above_runway_m" and truth_column == "runway_z_m":
                truth_values = -truth_values
            aligned = TimestampAligner.linear(truth_time, truth_values, estimate_time)
            if name == "slant_range_m":
                error = (values - aligned) / np.maximum(np.abs(aligned), 1e-9) * 100.0
                metric_name = "slant_range_relative_percent"
            else:
                error = values - aligned
                metric_name = name
            error[~valid_pose] = np.nan
            position_metrics[metric_name] = self._metric(error)
            position_errors[metric_name] = error
            aligned_truth[name] = aligned

        distance_bins: dict[str, dict[str, ErrorMetric]] = {}
        distance = aligned_truth.get("slant_range_m")
        if distance is not None:
            combined_errors: dict[str, np.ndarray] = dict(position_errors)
            for name in angle_metrics:
                error = (
                    _yaw_error(estimate_values[name], aligned_truth[name])
                    if name == "yaw"
                    else estimate_values[name] - aligned_truth[name]
                )
                error[~valid_pose] = np.nan
                combined_errors[name] = error
            for lower, upper, label in self.DISTANCE_BINS_M:
                mask = (distance >= lower) & (distance < upper)
                distance_bins[label] = {
                    name: self._metric(np.where(mask, error, np.nan)) for name, error in combined_errors.items()
                }

        attitude_pass = None
        if all(name in angle_metrics for name in ("roll", "pitch", "yaw")):
            attitude_pass = all(
                angle_metrics[name].rmse <= 1.0 and angle_metrics[name].p95_absolute <= 2.0
                for name in ("roll", "pitch", "yaw")
            )
        cross_track_pass = (
            position_metrics["cross_track_m"].mae <= 10.0 if "cross_track_m" in position_metrics else None
        )
        height_pass = (
            position_metrics["height_above_runway_m"].mae <= 10.0
            if "height_above_runway_m" in position_metrics
            else None
        )
        range_pass = (
            position_metrics["slant_range_relative_percent"].mae <= 5.0
            if "slant_range_relative_percent" in position_metrics
            else None
        )
        return EvaluationReport(
            angle_metrics,
            position_metrics,
            distance_bins,
            float(np.mean(measured)) if len(measured) else 0.0,
            float(np.mean(valid_pose)) if len(valid_pose) else 0.0,
            {
                "attitude_rmse_and_p95": attitude_pass,
                "cross_track_mae": cross_track_pass,
                "height_mae": height_pass,
                "slant_range_relative_mae": range_pass,
                "all_available_metrics": (
                    all(value for value in (attitude_pass, cross_track_pass, height_pass, range_pass))
                    if None not in (attitude_pass, cross_track_pass, height_pass, range_pass)
                    else None
                ),
            },
        )


def aligned_error_dataframe(
    estimates_csv: str | Path,
    ground_truth_csv: str | Path,
    *,
    zero_time_origins: bool = True,
) -> pd.DataFrame:
    """Return per-sample aligned values used by plots and independent analysis."""
    estimated = PoseEvaluator._estimate_dataframe(estimates_csv)
    truth = PoseEvaluator._truth_dataframe(ground_truth_csv)
    estimate_time_column = _first_column(estimated, ("source_timestamp_s", "timestamp_s", "time_s"))
    truth_time_column = _first_column(truth, ("timestamp_s", "timestamp_ms", "timestamp", "time_s", "time"))
    if estimate_time_column is None or truth_time_column is None:
        raise ValueError("Both estimates and ground truth require timestamp columns.")
    estimate_time = TimestampAligner.normalize(
        estimated[estimate_time_column],
        zero_origin=zero_time_origins,
        unit="ms" if estimate_time_column.endswith("_ms") else "s",
    )
    truth_time = TimestampAligner.normalize(
        truth[truth_time_column],
        zero_origin=zero_time_origins,
        unit="ms" if truth_time_column.endswith("_ms") else "s" if truth_time_column.endswith("_s") else None,
    )
    status = estimated.get("status", pd.Series(["measured"] * len(estimated))).astype(str).to_numpy()
    valid_pose = status != PoseStatus.INVALID.value
    output = pd.DataFrame(
        {
            "frame": estimated.get("frame", pd.Series(np.arange(len(estimated)))),
            "source_timestamp_s": estimate_time,
            "status": status,
        }
    )
    for name, truth_candidates in ANGLE_COLUMNS.items():
        estimate_column = _first_column(
            estimated,
            ("yaw_ned_deg", "yaw_deg", "yaw") if name == "yaw" else (f"{name}_deg", name),
        )
        truth_column = _first_column(truth, truth_candidates)
        if estimate_column is None or truth_column is None:
            continue
        values = pd.to_numeric(estimated[estimate_column], errors="coerce").to_numpy(dtype=float)
        truth_values = pd.to_numeric(truth[truth_column], errors="coerce").to_numpy(dtype=float)
        aligned = TimestampAligner.angle(truth_time, truth_values, estimate_time)
        error = _yaw_error(values, aligned) if name == "yaw" else values - aligned
        values[~valid_pose] = np.nan
        aligned[~valid_pose] = np.nan
        error[~valid_pose] = np.nan
        output[f"estimated_{name}_deg"] = values
        output[f"truth_{name}_deg"] = aligned
        output[f"error_{name}_deg"] = error

    position_valid = np.ones(len(truth), dtype=bool)
    if "position_truth_valid" in truth:
        position_valid = (
            pd.to_numeric(truth["position_truth_valid"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            > 0.5
        )
    for axis in ("x", "y", "z"):
        estimate_column = _first_column(estimated, (f"runway_{axis}_m",))
        truth_column = _first_column(truth, (f"runway_{axis}_m",))
        if estimate_column is None or truth_column is None:
            continue
        values = pd.to_numeric(estimated[estimate_column], errors="coerce").to_numpy(dtype=float)
        truth_values = pd.to_numeric(truth[truth_column], errors="coerce").to_numpy(dtype=float)
        truth_values[~position_valid] = np.nan
        aligned = TimestampAligner.linear(truth_time, truth_values, estimate_time)
        error = values - aligned
        values[~valid_pose] = np.nan
        aligned[~valid_pose] = np.nan
        error[~valid_pose] = np.nan
        output[f"estimated_runway_{axis}_m"] = values
        output[f"truth_runway_{axis}_m"] = aligned
        output[f"error_runway_{axis}_m"] = error
    return output


def generate_evaluation_artifacts(
    estimates_csv: str | Path,
    ground_truth_csv: str | Path,
    output_directory: str | Path,
    *,
    zero_time_origins: bool = True,
) -> EvaluationReport:
    """Run the optional post-video test and save metrics, aligned data and curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    report = PoseEvaluator().evaluate(
        estimates_csv,
        ground_truth_csv,
        zero_time_origins=zero_time_origins,
    )
    report.save_json(output / "evaluation_metrics.json")
    aligned = aligned_error_dataframe(
        estimates_csv,
        ground_truth_csv,
        zero_time_origins=zero_time_origins,
    )
    aligned.to_csv(output / "aligned_errors.csv", index=False, encoding="utf-8-sig")
    time_s = aligned["source_timestamp_s"].to_numpy(dtype=float)

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for axis, name in zip(axes, ("roll", "pitch", "yaw")):
        estimate_column = f"estimated_{name}_deg"
        truth_column = f"truth_{name}_deg"
        if estimate_column in aligned and truth_column in aligned:
            axis.plot(time_s, aligned[estimate_column], label="Estimate", linewidth=1.0)
            axis.plot(time_s, aligned[truth_column], label="Ground truth", linewidth=1.0)
        axis.set_ylabel(f"{name} (deg)")
        axis.grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set_xlabel("Source time (s)")
    figure.suptitle("Attitude estimate and timestamp-aligned ground truth")
    figure.tight_layout()
    figure.savefig(output / "attitude_comparison.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for axis, name in zip(axes, ("roll", "pitch", "yaw")):
        column = f"error_{name}_deg"
        if column in aligned:
            axis.plot(time_s, aligned[column], linewidth=0.9)
        axis.axhline(2.0, color="red", linestyle=":", linewidth=0.8)
        axis.axhline(-2.0, color="red", linestyle=":", linewidth=0.8)
        axis.set_ylabel(f"{name} error (deg)")
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Source time (s)")
    figure.suptitle("Attitude errors")
    figure.tight_layout()
    figure.savefig(output / "attitude_errors.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    any_position = False
    for axis_plot, axis_name in zip(axes, ("x", "y", "z")):
        column = f"error_runway_{axis_name}_m"
        if column in aligned and np.isfinite(aligned[column].to_numpy(dtype=float)).any():
            axis_plot.plot(time_s, aligned[column], linewidth=0.9)
            any_position = True
        axis_plot.set_ylabel(f"runway {axis_name} error (m)")
        axis_plot.grid(alpha=0.25)
    if not any_position:
        axes[1].text(
            0.5,
            0.5,
            "Position truth is unavailable (position_truth_valid=0).",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
        )
    axes[-1].set_xlabel("Source time (s)")
    figure.suptitle("Runway-frame XYZ errors")
    figure.tight_layout()
    figure.savefig(output / "position_errors.png", dpi=180)
    plt.close(figure)
    return report


@dataclass(frozen=True)
class AblationSummary:
    variant: str
    measured_fraction: float
    valid_fraction: float
    median_pnp_ms: float
    p95_pnp_ms: float
    evaluation: EvaluationReport | None


class _UnusedBackend:
    def infer(self, frame: np.ndarray) -> KeypointDetection:
        raise RuntimeError("A cached-keypoint estimator must not invoke the image backend.")


@dataclass(frozen=True)
class _LegacyResult:
    success: bool
    transform: np.ndarray
    inlier_mask: np.ndarray
    rmse_px: float
    spread_px: float
    number_used: int
    method: str
    reason: str = ""


class _LegacyDualSolver:
    """Minimal reproduction of the former RANSAC/ITERATIVE competition."""

    def __init__(self, config: SystemConfig) -> None:
        self.camera_matrix = config.camera.camera_matrix
        self.distortion = config.camera.distortion_coefficients
        self.model_points = config.aircraft.model_points_flu_m
        self.config = config.solver

    @staticmethod
    def _spread(points: np.ndarray) -> float:
        finite = points[np.isfinite(points).all(axis=1)]
        if len(finite) < 2:
            return 0.0
        differences = finite[:, None, :] - finite[None, :, :]
        return float(np.max(np.linalg.norm(differences, axis=2)))

    def _errors(self, model: np.ndarray, image: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        projected, _ = cv2.projectPoints(model, rvec, tvec, self.camera_matrix, self.distortion)
        return np.linalg.norm(projected.reshape(-1, 2) - image, axis=1)

    def solve(
        self,
        points: np.ndarray,
        confidences: np.ndarray,
        warmstart: np.ndarray | None,
    ) -> _LegacyResult:
        number = len(self.model_points)
        empty = np.zeros(number, dtype=bool)
        points = np.asarray(points, dtype=np.float64)
        confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)
        if points.shape != (number, 2) or confidences.shape != (number,):
            return _LegacyResult(False, np.eye(4), empty, np.nan, 0.0, 0, "none", "invalid_keypoint_shape")

        finite = np.isfinite(points).all(axis=1)
        selected = finite
        for threshold in self.config.confidence_thresholds:
            candidate = finite & (confidences >= threshold)
            if int(np.sum(candidate)) >= 4:
                selected = candidate
                break
        number_used = int(np.sum(selected))
        spread = self._spread(points[selected])
        if number_used < 4:
            return _LegacyResult(False, np.eye(4), empty, np.nan, spread, number_used, "none", "too_few_valid_keypoints")

        model = self.model_points[selected]
        image = points[selected]
        ransac_threshold = float(np.clip(6.0 + (300.0 - spread) * 0.03, 6.0, 15.0))
        best: tuple[np.ndarray, np.ndarray, float, float, str] | None = None

        def consider(rvec: np.ndarray, tvec: np.ndarray, method: str) -> None:
            nonlocal best
            if not np.all(np.isfinite(tvec)) or float(tvec[2, 0]) <= 0.0:
                return
            errors = self._errors(model, image, rvec, tvec)
            rmse = float(np.sqrt(np.mean(errors**2)))
            score = rmse
            if warmstart is not None and np.all(np.isfinite(warmstart)):
                candidate_transform = rvec_tvec_to_transform(rvec, tvec)
                relative_rvec, _ = cv2.Rodrigues(warmstart[:3, :3].T @ candidate_transform[:3, :3])
                rotation_difference_deg = float(np.rad2deg(np.linalg.norm(relative_rvec)))
                reference_range = max(float(np.linalg.norm(warmstart[:3, 3])), 10.0)
                translation_difference = float(
                    np.linalg.norm(candidate_transform[:3, 3] - warmstart[:3, 3]) / reference_range
                )
                score += 0.04 * rotation_difference_deg + 2.0 * translation_difference
            if best is None or score < best[3]:
                best = (rvec.copy(), tvec.copy(), rmse, score, method)

        try:
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                model,
                image,
                self.camera_matrix,
                self.distortion,
                flags=cv2.SOLVEPNP_SQPNP,
                iterationsCount=self.config.ransac_iterations,
                reprojectionError=ransac_threshold,
                confidence=self.config.ransac_confidence,
            )
            if ok:
                consider(rvec, tvec, "sqpnp_ransac")
        except cv2.error:
            pass

        if warmstart is not None and np.all(np.isfinite(warmstart)):
            try:
                guess_rvec, guess_tvec = transform_to_rvec_tvec(warmstart)
                ok, rvec, tvec = cv2.solvePnP(
                    model,
                    image,
                    self.camera_matrix,
                    self.distortion,
                    rvec=guess_rvec.copy(),
                    tvec=guess_tvec.copy(),
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok:
                    consider(rvec, tvec, "warmstart_iterative")
            except cv2.error:
                pass

        if best is None:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    model, image, self.camera_matrix, self.distortion, flags=cv2.SOLVEPNP_SQPNP
                )
                if ok:
                    consider(rvec, tvec, "sqpnp_direct")
            except cv2.error:
                pass
        if best is None:
            return _LegacyResult(False, np.eye(4), empty, np.nan, spread, number_used, "none", "pnp_all_strategies_failed")

        rvec, tvec, rmse, _, method = best
        residuals = self._errors(model, image, rvec, tvec)
        local_inliers = residuals < max(ransac_threshold, 8.0)
        inlier_mask = np.zeros(number, dtype=bool)
        inlier_mask[np.flatnonzero(selected)[local_inliers]] = True
        return _LegacyResult(
            True,
            rvec_tvec_to_transform(rvec, tvec),
            inlier_mask,
            rmse,
            spread,
            number_used,
            method,
        )


def _legacy_dual_solver_estimates(
    cache: "CachedKeypointSequence", config: SystemConfig
) -> list[PoseEstimate]:
    """Run the former RANSAC/ITERATIVE competition for an isolated ablation only."""
    solver = _LegacyDualSolver(config)
    converter = CoordinateConverter(config.camera, config.aircraft, config.runway)
    previous_transform: np.ndarray | None = None
    estimates: list[PoseEstimate] = []
    for index in range(len(cache)):
        detection = cache.detection(index)
        start = time.perf_counter()
        result = solver.solve(detection.points_px, detection.confidences, previous_transform)
        pnp_ms = (time.perf_counter() - start) * 1000.0
        if result.success:
            previous_transform = result.transform.copy()
            products = converter.convert(previous_transform)
            estimate = PoseEstimate(
                frame_id=int(cache.frame_ids[index]),
                source_timestamp_s=float(cache.timestamps_s[index]),
                status=PoseStatus.MEASURED,
                pose_age_s=0.0,
                raw_roll_deg=products.roll_deg,
                raw_pitch_deg=products.pitch_deg,
                raw_yaw_ned_deg=products.yaw_ned_deg,
                roll_deg=products.roll_deg,
                pitch_deg=products.pitch_deg,
                yaw_ned_deg=products.yaw_ned_deg,
                runway_relative_yaw_deg=products.runway_relative_yaw_deg,
                cross_track_m=products.cross_track_m,
                height_above_runway_m=products.height_above_runway_m,
                slant_range_m=products.slant_range_m,
                runway_x_m=products.runway_x_m,
                distance_to_threshold_m=products.distance_to_threshold_m,
                number_keypoints_used=result.number_used,
                number_inliers=int(np.sum(result.inlier_mask)),
                keypoint_spread_px=result.spread_px,
                reprojection_rmse_px=result.rmse_px,
                all_point_reprojection_rmse_px=result.rmse_px,
                solver_method=result.method,
                inference_backend=detection.backend,
                inference_ms=detection.inference_ms,
                pnp_ms=pnp_ms,
                total_ms=pnp_ms,
                raw_transform_camera_body_flu=previous_transform.copy(),
                filtered_transform_camera_body_flu=previous_transform.copy(),
            )
        else:
            estimate = PoseEstimate(
                frame_id=int(cache.frame_ids[index]),
                source_timestamp_s=float(cache.timestamps_s[index]),
                status=PoseStatus.INVALID,
                pose_age_s=np.nan,
                number_keypoints_used=result.number_used,
                number_inliers=0,
                keypoint_spread_px=result.spread_px,
                solver_method=result.method,
                rejection_reason=result.reason,
                inference_backend=detection.backend,
                inference_ms=detection.inference_ms,
                pnp_ms=pnp_ms,
                total_ms=pnp_ms,
            )
        estimates.append(estimate)
    return estimates


def _ablation_summary(
    variant: str,
    estimates: Sequence[PoseEstimate],
    ground_truth_csv: str | Path | None,
) -> AblationSummary:
    pnp_times = np.asarray([estimate.pnp_ms for estimate in estimates], dtype=np.float64)
    measured = np.asarray([estimate.measurement_valid for estimate in estimates], dtype=bool)
    valid = np.asarray([estimate.pose_valid for estimate in estimates], dtype=bool)
    evaluation = PoseEvaluator().evaluate(estimates, ground_truth_csv) if ground_truth_csv else None
    return AblationSummary(
        variant,
        float(np.mean(measured)) if len(measured) else 0.0,
        float(np.mean(valid)) if len(valid) else 0.0,
        float(np.median(pnp_times)) if len(pnp_times) else np.nan,
        float(np.percentile(pnp_times, 95)) if len(pnp_times) else np.nan,
        evaluation,
    )


def run_cached_ablation(
    cache: "CachedKeypointSequence",
    config: SystemConfig,
    ground_truth_csv: str | Path | None = None,
) -> list[AblationSummary]:
    """Compare legacy dual-solve and compact variants on identical detections."""
    summaries = [
        _ablation_summary(
            "legacy_dual_ransac_iterative",
            _legacy_dual_solver_estimates(cache, config),
            ground_truth_csv,
        )
    ]
    variants = (
        ("direct_sqpnp", "direct", False),
        ("ransac_sqpnp", "ransac", False),
        ("ransac_sqpnp_refine", "ransac_refine", False),
        ("production_filter_hold", "ransac_refine", True),
    )
    for variant, solver_mode, use_filter in variants:
        solver = replace(config.solver, mode=solver_mode)
        filter_config = config.pose_filter if use_filter else FilterConfig(1e-9, 1e-9, 0.0)
        variant_config = replace(config, solver=solver, pose_filter=filter_config)
        estimator = PoseEstimator(variant_config, backend=_UnusedBackend())
        estimates: list[PoseEstimate] = []
        for index in range(len(cache)):
            estimates.append(
                estimator.process_keypoints(
                    cache.detection(index),
                    float(cache.timestamps_s[index]),
                    frame_id=int(cache.frame_ids[index]),
                )
            )
        summaries.append(_ablation_summary(variant, estimates, ground_truth_csv))
    return summaries


def save_ablation_json(summaries: Sequence[AblationSummary], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "variant": item.variant,
            "measured_fraction": item.measured_fraction,
            "valid_fraction": item.valid_fraction,
            "median_pnp_ms": item.median_pnp_ms,
            "p95_pnp_ms": item.p95_pnp_ms,
            "evaluation": item.evaluation.to_dict() if item.evaluation else None,
        }
        for item in summaries
    ]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
