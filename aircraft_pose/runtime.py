"""Streaming recorded-video runner and compact output/cache I/O."""

from __future__ import annotations

import csv
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

import cv2
import numpy as np

from .core import KeypointBackend, KeypointDetection, PoseEstimate, PoseEstimator, PoseStatus


@dataclass(frozen=True)
class RuntimeSummary:
    output_frames: int
    measured_frames: int
    held_frames: int
    invalid_frames: int
    source_duration_s: float
    processing_wall_time_s: float
    source_rate_hz: float
    output_rate_hz: float
    median_total_ms: float
    p95_total_ms: float
    maximum_total_ms: float
    rss_start_mb: float
    rss_peak_mb: float
    rss_end_mb: float
    rss_growth_mb: float

    @property
    def meets_30hz_100ms(self) -> bool:
        """True only for real wall-clock throughput, never source timestamps alone."""
        return self.output_rate_hz >= 29.5 and self.p95_total_ms <= 100.0


class VideoPoseRunner:
    """Read a video incrementally and yield estimates at a source-time output rate."""

    def __init__(self, estimator: PoseEstimator) -> None:
        self.estimator = estimator

    def warmup(self, video_path: str | Path, iterations: int = 3) -> None:
        """Warm inference on the first source frame; excluded from runtime metrics."""
        if iterations <= 0:
            return
        capture = cv2.VideoCapture(str(video_path))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise FileNotFoundError(f"Cannot decode a warmup frame from: {video_path}")
        self.estimator.warmup(frame, iterations)

    def run(
        self,
        video_path: str | Path,
        output_rate_hz: float = 30.0,
        *,
        evaluation_mode: bool = False,
    ) -> Iterator[PoseEstimate]:
        if output_rate_hz <= 0:
            raise ValueError("output_rate_hz must be positive.")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(source_fps) or source_fps <= 0:
            capture.release()
            raise ValueError("Video does not provide a valid frame rate.")
        stride = 1 if evaluation_mode else max(1, int(round(source_fps / output_rate_hz)))
        decoded: queue.Queue[tuple[int, float, float, np.ndarray] | BaseException | None] = queue.Queue(maxsize=2)
        stop = threading.Event()

        def put_message(message: tuple[int, float, float, np.ndarray] | BaseException | None) -> bool:
            while not stop.is_set():
                try:
                    decoded.put(message, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def decode_video() -> None:
            frame_id = 0
            previous_timestamp = -np.inf
            interval_start = time.perf_counter()
            try:
                while not stop.is_set():
                    if frame_id % stride != 0:
                        if not capture.grab():
                            break
                        frame_id += 1
                        continue
                    ok, frame = capture.read()
                    decode_ms = (time.perf_counter() - interval_start) * 1000.0
                    interval_start = time.perf_counter()
                    if not ok:
                        break
                    reported_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                    timestamp_s = reported_ms / 1000.0 if np.isfinite(reported_ms) and reported_ms >= 0 else NAN
                    expected_timestamp = frame_id / source_fps
                    if not np.isfinite(timestamp_s) or timestamp_s <= previous_timestamp:
                        timestamp_s = expected_timestamp
                    previous_timestamp = timestamp_s
                    if not put_message((frame_id, timestamp_s, decode_ms, frame)):
                        return
                    frame_id += 1
            except BaseException as exc:
                put_message(exc)
            finally:
                capture.release()
                put_message(None)

        decoder = threading.Thread(target=decode_video, name="aircraft-pose-video-decoder", daemon=True)
        decoder.start()
        try:
            while True:
                item = decoded.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                frame_id, timestamp_s, decode_ms, frame = item
                yield self.estimator.process_frame(
                    frame,
                    timestamp_s,
                    frame_id=frame_id,
                    decode_ms=decode_ms,
                )
        finally:
            stop.set()
            decoder.join(timeout=2.0)
            if decoder.is_alive():
                capture.release()

    def save_csv(
        self,
        video_path: str | Path,
        output_path: str | Path,
        output_rate_hz: float = 30.0,
        *,
        evaluation_mode: bool = False,
        include_matrices: bool = False,
        diagnostic_output_path: str | Path | None = None,
        print_each_estimate: bool = False,
        flush_each_row: bool = True,
        subscribers: Sequence[Callable[[PoseEstimate], None]] = (),
    ) -> RuntimeSummary:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        timings: list[float] = []
        counts = {status: 0 for status in PoseStatus}
        first_timestamp: float | None = None
        last_timestamp: float | None = None
        output_frames = 0
        writer: csv.DictWriter | None = None
        diagnostic_writer: csv.DictWriter | None = None
        diagnostic_stream = None
        try:
            import psutil

            process = psutil.Process()
            rss_start = process.memory_info().rss / (1024.0 * 1024.0)
        except (ImportError, OSError):
            process = None
            rss_start = NAN
        rss_peak = rss_start
        processing_start = time.perf_counter()
        try:
            if diagnostic_output_path is not None:
                diagnostic_path = Path(diagnostic_output_path)
                diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
                diagnostic_stream = diagnostic_path.open("w", newline="", encoding="utf-8-sig")
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                for estimate in self.run(video_path, output_rate_hz, evaluation_mode=evaluation_mode):
                    row = estimate.to_dict(include_matrices=include_matrices)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    if diagnostic_stream is not None:
                        diagnostic_row = estimate.to_dict(include_matrices=True)
                        if diagnostic_writer is None:
                            diagnostic_writer = csv.DictWriter(diagnostic_stream, fieldnames=list(diagnostic_row))
                            diagnostic_writer.writeheader()
                        diagnostic_writer.writerow(diagnostic_row)
                        if flush_each_row:
                            diagnostic_stream.flush()
                    if flush_each_row:
                        stream.flush()
                    if print_each_estimate:
                        print(format_pose_estimate(estimate), flush=True)
                    for subscriber in subscribers:
                        subscriber(estimate)
                    timings.append(estimate.total_ms)
                    counts[estimate.status] += 1
                    output_frames += 1
                    if process is not None:
                        try:
                            rss_peak = max(rss_peak, process.memory_info().rss / (1024.0 * 1024.0))
                        except OSError:
                            process = None
                    first_timestamp = estimate.source_timestamp_s if first_timestamp is None else first_timestamp
                    last_timestamp = estimate.source_timestamp_s
        finally:
            if diagnostic_stream is not None:
                diagnostic_stream.close()
        processing_wall_time = time.perf_counter() - processing_start
        if process is not None:
            try:
                rss_end = process.memory_info().rss / (1024.0 * 1024.0)
            except OSError:
                rss_end = NAN
        else:
            rss_end = NAN
        duration = max(0.0, (last_timestamp or 0.0) - (first_timestamp or 0.0))
        source_rate = (output_frames - 1) / duration if output_frames > 1 and duration > 0 else 0.0
        achieved_rate = output_frames / processing_wall_time if processing_wall_time > 0 else 0.0
        timing_array = np.asarray(timings, dtype=np.float64)
        return RuntimeSummary(
            output_frames,
            counts[PoseStatus.MEASURED],
            counts[PoseStatus.HELD],
            counts[PoseStatus.INVALID],
            duration,
            processing_wall_time,
            source_rate,
            achieved_rate,
            float(np.median(timing_array)) if len(timing_array) else NAN,
            float(np.percentile(timing_array, 95)) if len(timing_array) else NAN,
            float(np.max(timing_array)) if len(timing_array) else NAN,
            rss_start,
            rss_peak,
            rss_end,
            rss_end - rss_start if np.isfinite(rss_end) and np.isfinite(rss_start) else NAN,
        )


def format_pose_estimate(estimate: PoseEstimate) -> str:
    """Compact one-line message suitable for real-time ground-station logs."""
    return (
        f"frame={estimate.frame_id:06d} t={estimate.source_timestamp_s:8.3f}s "
        f"status={estimate.status.value:8s} age={estimate.pose_age_s:5.3f}s "
        f"rpy=({estimate.roll_deg:7.2f},{estimate.pitch_deg:7.2f},{estimate.yaw_ned_deg:7.2f})deg "
        f"xyz=({estimate.runway_x_m:8.1f},{estimate.runway_y_m:7.1f},{estimate.runway_z_m:7.1f})m "
        f"kp/in={estimate.number_keypoints_used}/{estimate.number_inliers} "
        f"total={estimate.total_ms:6.2f}ms"
    )


NAN = float("nan")


@dataclass(frozen=True)
class CachedKeypointSequence:
    frame_ids: np.ndarray
    timestamps_s: np.ndarray
    points_px: np.ndarray
    confidences: np.ndarray
    inference_ms: np.ndarray
    object_confidences: np.ndarray
    backend: str

    def __len__(self) -> int:
        return len(self.frame_ids)

    def detection(self, index: int) -> KeypointDetection:
        return KeypointDetection(
            self.points_px[index].copy(),
            self.confidences[index].copy(),
            float(self.inference_ms[index]),
            float(self.object_confidences[index]),
            self.backend,
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            frame_ids=self.frame_ids,
            timestamps_s=self.timestamps_s,
            points_px=self.points_px,
            confidences=self.confidences,
            inference_ms=self.inference_ms,
            object_confidences=self.object_confidences,
            backend=np.asarray(self.backend),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CachedKeypointSequence":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["frame_ids"].astype(np.int64),
                data["timestamps_s"].astype(np.float64),
                data["points_px"].astype(np.float64),
                data["confidences"].astype(np.float64),
                data["inference_ms"].astype(np.float64),
                data["object_confidences"].astype(np.float64),
                str(data["backend"].item()),
            )


def cache_video_keypoints(
    video_path: str | Path,
    backend: KeypointBackend,
    number_of_keypoints: int,
    *,
    stride: int = 1,
) -> CachedKeypointSequence:
    """Run detection once and return a deterministic cache for solver ablations."""
    if stride < 1:
        raise ValueError("stride must be at least one.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[int] = []
    timestamps: list[float] = []
    points: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    inference_times: list[float] = []
    object_confidences: list[float] = []
    backend_name = "unknown"
    frame_id = 0
    previous_timestamp = -np.inf
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_id % stride == 0:
                detection = backend.infer(frame)
                if detection.points_px.shape != (number_of_keypoints, 2):
                    raise ValueError("Backend returned an unexpected keypoint shape.")
                frames.append(frame_id)
                reported_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                timestamp_s = reported_ms / 1000.0 if np.isfinite(reported_ms) and reported_ms >= 0 else NAN
                if not np.isfinite(timestamp_s) or timestamp_s <= previous_timestamp:
                    timestamp_s = frame_id / fps
                previous_timestamp = timestamp_s
                timestamps.append(timestamp_s)
                points.append(detection.points_px)
                confidences.append(detection.confidences)
                inference_times.append(detection.inference_ms)
                object_confidences.append(detection.object_confidence)
                backend_name = detection.backend
            frame_id += 1
    finally:
        capture.release()
    return CachedKeypointSequence(
        np.asarray(frames, dtype=np.int64),
        np.asarray(timestamps, dtype=np.float64),
        np.asarray(points, dtype=np.float64).reshape(-1, number_of_keypoints, 2),
        np.asarray(confidences, dtype=np.float64).reshape(-1, number_of_keypoints),
        np.asarray(inference_times, dtype=np.float64),
        np.asarray(object_confidences, dtype=np.float64),
        backend_name,
    )
