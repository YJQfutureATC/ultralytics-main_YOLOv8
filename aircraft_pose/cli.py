"""Command-line interface for streaming inference, evaluation and deployment."""

from __future__ import annotations

import argparse
import json
import sys
import shutil
from dataclasses import asdict, replace
from pathlib import Path

from .config import SystemConfig
from .core import PoseEstimator, UltralyticsKeypointBackend
from .artifacts import copy_config_snapshot, create_run_directory, plot_latency_curves, save_json
from .evaluation import PoseEvaluator, generate_evaluation_artifacts, run_cached_ablation, save_ablation_json
from .mqtt import MqttPosePublisher
from .runtime import CachedKeypointSequence, VideoPoseRunner, cache_video_keypoints


DEFAULT_CONFIG = Path(__file__).resolve().parent / "default_config.yaml"


def _load_config(
    path: str | Path,
    device: str | None = None,
    backend: str = "auto",
) -> SystemConfig:
    config = SystemConfig.from_yaml(path)
    if config.inference is None:
        if device is not None or backend != "auto":
            raise ValueError("The selected configuration has no inference section.")
        return config
    inference = config.inference
    if device is not None:
        inference = replace(inference, device=device, half=device != "cpu")
    if backend == "pytorch":
        inference = replace(inference, engine_path=None)
    elif backend == "tensorrt":
        if inference.engine_path is None or not inference.engine_path.exists():
            raise FileNotFoundError(f"Configured TensorRT engine not found: {inference.engine_path}")
        inference = replace(inference, allow_pytorch_fallback=False)
    elif backend != "auto":
        raise ValueError("backend must be auto, pytorch, or tensorrt")
    config = replace(config, inference=inference)
    return config


def _source(config: SystemConfig, override: str | None) -> Path:
    path = Path(override).resolve() if override else config.source_path
    if path is None:
        raise ValueError("A video path must be given by --video or source_path in the configuration.")
    return path


def command_run(args: argparse.Namespace) -> int:
    config = _load_config(args.config, args.device, args.backend)
    video = _source(config, args.video)
    results_root = Path(args.results_root).resolve() if args.results_root else config.results.root_directory
    estimator = PoseEstimator(config)
    runner = VideoPoseRunner(estimator)
    runner.warmup(video, args.warmup_iterations)
    run_directory = create_run_directory(results_root, args.run_id)
    copy_config_snapshot(args.config, run_directory)
    output_path = Path(args.output).resolve() if args.output else run_directory / "pose_estimates.csv"
    include_diagnostics = bool(args.legacy_matrices or config.results.include_matrices)
    diagnostic_path = run_directory / "diagnostic_matrices.csv" if include_diagnostics else None
    mqtt_publisher = None
    subscribers = ()
    if args.mqtt_host:
        mqtt_publisher = MqttPosePublisher(
            args.mqtt_host,
            port=args.mqtt_port,
            topic=args.mqtt_topic,
            username=args.mqtt_username,
            password=args.mqtt_password,
            qos=args.mqtt_qos,
        )
        subscribers = (mqtt_publisher,)
    try:
        summary = runner.save_csv(
            video,
            output_path,
            output_rate_hz=args.output_rate or config.runtime.output_rate_hz,
            evaluation_mode=args.all_frames,
            include_matrices=False,
            diagnostic_output_path=diagnostic_path,
            print_each_estimate=(config.runtime.print_each_estimate and not args.quiet),
            flush_each_row=(config.runtime.flush_each_row and not args.no_flush),
            subscribers=subscribers,
        )
    finally:
        if mqtt_publisher is not None:
            mqtt_publisher.close()
    summary_payload = asdict(summary) | {"meets_30hz_100ms": summary.meets_30hz_100ms}
    save_json(summary_payload, run_directory / "runtime_summary.json")
    plot_latency_curves(output_path, run_directory / "latency_curves.png")

    ground_truth = Path(args.ground_truth).resolve() if args.ground_truth else config.offline_test.ground_truth_path
    offline_enabled = config.offline_test.enabled and not args.no_offline_test
    offline_status: dict[str, object] = {"enabled": offline_enabled, "ground_truth": str(ground_truth or "")}
    if offline_enabled:
        if ground_truth is None or not ground_truth.exists():
            offline_status["error"] = "ground_truth_not_found"
            print(f"Offline test skipped: ground truth not found: {ground_truth}", file=sys.stderr)
        else:
            report = generate_evaluation_artifacts(
                output_path,
                ground_truth,
                run_directory,
                zero_time_origins=config.offline_test.zero_time_origins,
            )
            offline_status["acceptance"] = report.acceptance
    save_json(
        {
            "run_directory": str(run_directory),
            "video": str(video),
            "pose_estimates": str(output_path),
            "diagnostic_matrices": str(diagnostic_path or ""),
            "offline_test": offline_status,
        },
        run_directory / "run_manifest.json",
    )
    print(json.dumps(summary_payload, indent=2))
    print(f"Results directory: {run_directory}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    report = PoseEvaluator().evaluate(args.estimates, args.ground_truth)
    report.save_json(args.output)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def command_cache(args: argparse.Namespace) -> int:
    config = _load_config(args.config, args.device, args.backend)
    if config.inference is None:
        raise ValueError("Inference configuration is required.")
    backend = UltralyticsKeypointBackend(config.inference, len(config.aircraft.keypoint_names))
    sequence = cache_video_keypoints(
        _source(config, args.video),
        backend,
        len(config.aircraft.keypoint_names),
        stride=args.stride,
    )
    sequence.save(args.output)
    print(f"Saved {len(sequence)} cached detections to {Path(args.output).resolve()}")
    return 0


def command_ablate(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    cache = CachedKeypointSequence.load(args.cache)
    summaries = run_cached_ablation(cache, config, args.ground_truth)
    save_ablation_json(summaries, args.output)
    print(
        json.dumps(
            [
                {
                    "variant": item.variant,
                    "measured_fraction": item.measured_fraction,
                    "valid_fraction": item.valid_fraction,
                    "median_pnp_ms": item.median_pnp_ms,
                    "p95_pnp_ms": item.p95_pnp_ms,
                    "acceptance": item.evaluation.acceptance if item.evaluation else None,
                }
                for item in summaries
            ],
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def command_export_engine(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    if config.inference is None:
        raise ValueError("Inference configuration is required.")
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("GPU PyTorch and Ultralytics must be installed before TensorRT export.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this Python environment. Use deployment/setup_gpu_env.ps1 "
            "and run the export inside the generated Python 3.11 environment."
        )
    model = YOLO(str(config.inference.model_path))
    exported = Path(
        model.export(
            format="engine",
            imgsz=config.inference.image_size,
            half=True,
            dynamic=False,
            batch=1,
            device=0,
            workspace=args.workspace,
            simplify=True,
        )
    ).resolve()
    target = config.inference.engine_path
    if target is not None and exported != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, target)
        exported = target.resolve()
    print(f"TensorRT FP16 engine: {exported}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aircraft real-time six-DoF pose kernel")
    parser.set_defaults(handler=None)
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Stream a recorded video to compact pose CSV")
    run_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    run_parser.add_argument("--video")
    run_parser.add_argument("--output", help="Optional exact compact CSV path; defaults inside the run directory")
    run_parser.add_argument("--output-rate", type=float)
    run_parser.add_argument("--results-root", help="Override configured results root")
    run_parser.add_argument("--run-id", help="Explicit unique run directory name")
    run_parser.add_argument("--ground-truth", help="Override the configured offline-test truth CSV")
    run_parser.add_argument("--no-offline-test", action="store_true", help="Disable all post-video truth evaluation")
    run_parser.add_argument("--quiet", action="store_true", help="Do not print every PoseEstimate")
    run_parser.add_argument("--no-flush", action="store_true", help="Disable per-row CSV flush")
    run_parser.add_argument("--device", help="Override inference device, e.g. 0 or cpu")
    run_parser.add_argument(
        "--backend", choices=("auto", "pytorch", "tensorrt"), default="auto"
    )
    run_parser.add_argument("--all-frames", action="store_true", help="Evaluation mode: process every frame")
    run_parser.add_argument(
        "--warmup-iterations",
        type=int,
        default=3,
        help="Inference warmup iterations excluded from performance metrics (default: 3)",
    )
    run_parser.add_argument("--legacy-matrices", action="store_true", help="Include raw/filtered 4x4 matrix fields")
    run_parser.add_argument("--mqtt-host", help="Publish each six-DoF output row to this MQTT broker")
    run_parser.add_argument("--mqtt-port", type=int, default=1883)
    run_parser.add_argument("--mqtt-topic", default="aircraft/pose/6d")
    run_parser.add_argument("--mqtt-username")
    run_parser.add_argument("--mqtt-password")
    run_parser.add_argument("--mqtt-qos", type=int, choices=(0, 1, 2), default=0)
    run_parser.set_defaults(handler=command_run)

    evaluate_parser = subparsers.add_parser("evaluate", help="Timestamp-align output and X-Plane truth")
    evaluate_parser.add_argument("estimates")
    evaluate_parser.add_argument("ground_truth")
    evaluate_parser.add_argument("--output", default="pose_evaluation.json")
    evaluate_parser.set_defaults(handler=command_evaluate)

    cache_parser = subparsers.add_parser("cache-keypoints", help="Cache YOLO keypoints for deterministic ablations")
    cache_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    cache_parser.add_argument("--video")
    cache_parser.add_argument("--output", default="keypoints_cache.npz")
    cache_parser.add_argument("--stride", type=int, default=1)
    cache_parser.add_argument("--device", help="Override inference device")
    cache_parser.add_argument(
        "--backend", choices=("auto", "pytorch", "tensorrt"), default="auto"
    )
    cache_parser.set_defaults(handler=command_cache)

    ablation_parser = subparsers.add_parser("ablate", help="Compare solver/filter variants on cached keypoints")
    ablation_parser.add_argument("cache")
    ablation_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    ablation_parser.add_argument("--ground-truth")
    ablation_parser.add_argument("--output", default="pose_ablation.json")
    ablation_parser.set_defaults(handler=command_ablate)

    export_parser = subparsers.add_parser("export-engine", help="Build a fixed 1280 TensorRT FP16 engine")
    export_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    export_parser.add_argument("--workspace", type=float, default=4.0)
    export_parser.set_defaults(handler=command_export_engine)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    commands = {"run", "evaluate", "cache-keypoints", "ablate", "export-engine"}
    if not arguments:
        arguments = ["run"]
    elif arguments[0] not in commands and arguments[0] not in {"-h", "--help"}:
        # Preserve the original script's flat command-line style: options passed
        # without a subcommand are interpreted as real-time/video run options.
        arguments.insert(0, "run")
    parser = build_parser()
    args = parser.parse_args(arguments)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
