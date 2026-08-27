"""Per-run result directories, configuration snapshots and latency plots."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def create_run_directory(root: str | Path, run_id: str | None = None) -> Path:
    """Create ``YYYYMMDD_NNN`` atomically so separate runs never overwrite each other."""
    root_path = Path(root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    if run_id:
        target = root_path / run_id
        target.mkdir(parents=False, exist_ok=False)
        return target
    prefix = datetime.now().strftime("%Y%m%d")
    for index in range(1, 1000):
        target = root_path / f"{prefix}_{index:03d}"
        try:
            target.mkdir(parents=False, exist_ok=False)
            return target
        except FileExistsError:
            continue
    raise RuntimeError(f"No free result directory remains for {prefix} under {root_path}")


def copy_config_snapshot(config_path: str | Path, run_directory: str | Path) -> Path:
    target = Path(run_directory) / "config_snapshot.yaml"
    shutil.copy2(Path(config_path), target)
    return target


def save_json(data: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(data, "__dataclass_fields__"):
        data = asdict(data)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def plot_latency_curves(estimates_csv: str | Path, output_path: str | Path) -> Path:
    """Plot the measured online stages after the video has finished."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = pd.read_csv(estimates_csv)
    time_s = pd.to_numeric(data["source_timestamp_s"], errors="coerce").to_numpy(dtype=float)
    columns = (
        ("decode_ms", "Decode"),
        ("inference_ms", "YOLO inference"),
        ("pnp_ms", "PnP"),
        ("filter_ms", "SE(3) filter"),
        ("total_ms", "Total"),
    )
    figure, axis = plt.subplots(figsize=(12, 6))
    for column, label in columns:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)
        axis.plot(time_s, values, linewidth=0.8, label=label)
        finite = values[np.isfinite(values)]
        if finite.size:
            p95 = float(np.percentile(finite, 95))
            axis.axhline(p95, linewidth=0.6, linestyle="--", alpha=0.35)
    axis.axhline(100.0, color="red", linewidth=1.0, linestyle=":", label="100 ms target")
    axis.set(title="Per-frame processing latency", xlabel="Source time (s)", ylabel="Latency (ms)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=3)
    figure.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)
    plt.close(figure)
    return target
