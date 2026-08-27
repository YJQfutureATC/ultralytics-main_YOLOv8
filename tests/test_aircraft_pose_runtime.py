import cv2
import numpy as np

from aircraft_pose.core import PoseEstimate, PoseStatus
from aircraft_pose.artifacts import create_run_directory
from aircraft_pose.runtime import VideoPoseRunner


class RecordingEstimator:
    def __init__(self):
        self.frame_ids = []

    def process_frame(self, frame, source_timestamp_s, *, frame_id=None, decode_ms=0.0):
        self.frame_ids.append(frame_id)
        return PoseEstimate(
            frame_id=frame_id,
            source_timestamp_s=source_timestamp_s,
            status=PoseStatus.MEASURED,
            pose_age_s=0.0,
            total_ms=decode_ms,
        )


def test_sixty_fps_video_is_processed_every_other_frame_at_thirty_hz(tmp_path):
    video_path = tmp_path / "sixty_fps.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        60.0,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_id in range(12):
        writer.write(np.full((48, 64, 3), frame_id, dtype=np.uint8))
    writer.release()

    estimator = RecordingEstimator()
    records = list(VideoPoseRunner(estimator).run(video_path, output_rate_hz=30.0))

    assert [record.frame_id for record in records] == [0, 2, 4, 6, 8, 10]
    assert estimator.frame_ids == [0, 2, 4, 6, 8, 10]
    np.testing.assert_allclose(
        [record.source_timestamp_s for record in records],
        np.arange(0, 12, 2) / 60.0,
        atol=1e-6,
    )


def test_evaluation_mode_processes_every_frame(tmp_path):
    video_path = tmp_path / "all_frames.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        60.0,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_id in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    estimator = RecordingEstimator()
    records = list(
        VideoPoseRunner(estimator).run(video_path, output_rate_hz=30.0, evaluation_mode=True)
    )

    assert [record.frame_id for record in records] == [0, 1, 2, 3, 4]


def test_save_csv_streams_rows_and_notifies_subscriber(tmp_path):
    video_path = tmp_path / "stream.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (64, 48))
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    received = []
    output = tmp_path / "pose_estimates.csv"

    summary = VideoPoseRunner(RecordingEstimator()).save_csv(
        video_path,
        output,
        subscribers=(received.append,),
        flush_each_row=True,
    )

    assert summary.output_frames == 3
    assert len(received) == 3
    assert output.read_text(encoding="utf-8-sig").count("\n") == 4


def test_result_directories_increment_without_overwrite(tmp_path):
    first = create_run_directory(tmp_path)
    second = create_run_directory(tmp_path)

    assert first.name.endswith("_001")
    assert second.name.endswith("_002")
